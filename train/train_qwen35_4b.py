#!/usr/bin/env python3
"""
Fine-tune pruned text-only Qwen3.5-4B (Unsloth QLoRA) on next_egg 16-tool `slm_compact` Bengali/Banglish MCP data.
Designed for 100% T4 GPU utilization and crash-proof async Hugging Face Hub checkpoint backup & auto-resume.
"""
from __future__ import annotations

import argparse
import inspect
import io
import json
import os
import queue
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def load_hf_env(env_path: Optional[Path] = None) -> None:
    """Load HF_* variables from `.hf.env` into `os.environ` without logging secrets."""
    target = env_path or (WORKSPACE_ROOT / ".hf.env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _stage_checkpoint_hardlink(src: Path, dst: Path) -> None:
    """Copy a checkpoint directory using fast hardlinks when on the same filesystem."""
    if dst.exists():
        shutil.rmtree(dst)
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_root = dst / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (target_root / d).mkdir(exist_ok=True)
        for fn in files:
            src_file = Path(root) / fn
            dst_file = target_root / fn
            try:
                os.link(src_file, dst_file)
            except OSError:
                shutil.copy2(src_file, dst_file)


_RELATED_CLUSTERS = [
    {"create_sale", "add_cash_sale_remainder", "list_sales", "search_customers", "get_customer_snapshot", "get_business_context"},
    {"create_collection", "list_collections", "create_cash_out", "get_collection_cash_out_status", "get_cash_book", "search_customers", "get_customer_snapshot"},
    {"create_expense", "list_expenses", "get_daily_cash_report", "get_daily_summary", "get_daily_stock_report", "get_cash_book", "get_business_context"},
]


def select_tools_for_row(
    rec: Dict[str, Any],
    openai_tools: List[Dict[str, Any]],
    rng: random.Random,
    k: int,
    full_ratio: float,
) -> List[Dict[str, Any]]:
    """Select all tools (with probability `full_ratio`) or used tools + hard distractors up to `k`."""
    if rng.random() < full_ratio or k >= len(openai_tools):
        return openai_tools

    by_name = {t["function"]["name"]: t for t in openai_tools}
    used_names: List[str] = []
    for msg in rec.get("messages", []):
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if name and name in by_name and name not in used_names:
                used_names.append(name)

    chosen_names = list(used_names)
    distractor_pool: List[str] = []
    for uname in used_names:
        for cluster in _RELATED_CLUSTERS:
            if uname in cluster:
                for cand in sorted(cluster):
                    if cand in by_name and cand not in chosen_names and cand not in distractor_pool:
                        distractor_pool.append(cand)
    rng.shuffle(distractor_pool)

    target_k = max(k, len(chosen_names))
    for cand in distractor_pool:
        if len(chosen_names) >= target_k:
            break
        chosen_names.append(cand)

    if len(chosen_names) < target_k:
        remaining = [t["function"]["name"] for t in openai_tools if t["function"]["name"] not in chosen_names]
        rng.shuffle(remaining)
        chosen_names.extend(remaining[: target_k - len(chosen_names)])

    rng.shuffle(chosen_names)
    return [by_name[n] for n in chosen_names]


def download_latest_checkpoint_from_hub(
    checkpoint_repo: str,
    ckpt_dir: Path,
    hf_token: Optional[str],
) -> Optional[str]:
    """Download the latest saved checkpoint directory from Hugging Face Hub if present."""
    if not checkpoint_repo or not hf_token:
        return None
    from huggingface_hub import hf_hub_download, snapshot_download

    try:
        latest_meta_path = hf_hub_download(
            repo_id=checkpoint_repo,
            filename="latest_checkpoint.json",
            repo_type="model",
            token=hf_token,
        )
    except Exception as exc:
        print(f"No remote latest_checkpoint.json found in {checkpoint_repo} (starting fresh): {exc}")
        return None

    meta = json.loads(Path(latest_meta_path).read_text(encoding="utf-8"))
    latest_name = str(meta.get("latest_checkpoint") or "").strip()
    if not latest_name:
        return None

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading remote resume checkpoint {latest_name} from {checkpoint_repo} ...")
    snapshot_download(
        repo_id=checkpoint_repo,
        repo_type="model",
        allow_patterns=[f"{latest_name}/*"],
        local_dir=str(ckpt_dir),
        token=hf_token,
    )
    local_ckpt = ckpt_dir / latest_name
    if local_ckpt.is_dir():
        print(f"Resuming from downloaded checkpoint: {local_ckpt}")
        return str(local_ckpt)
    return None


def main() -> int:
    load_hf_env()

    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5-4B on next_egg Bengali MCP tool calls")
    parser.add_argument(
        "--model-name",
        default=os.environ.get("HF_BASE_REPO", "Shahariar6566/next-egg-qwen35-4b-text-bn-base"),
    )
    parser.add_argument("--train-file", type=Path, default=WORKSPACE_ROOT / "dataset" / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=WORKSPACE_ROOT / "dataset" / "val.jsonl")
    parser.add_argument("--tools-file", type=Path, default=WORKSPACE_ROOT / "schemas" / "slm_tools.json")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE_ROOT / "outputs" / "qwen35_4b_egg")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional >0 cap for smoke tests")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=60)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument(
        "--dynamic-tool-subset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include confusable tool subsets on 75%% of train rows and all tools on 25%% (eval always uses all 16)",
    )
    parser.add_argument("--subset-tools-k", type=int, default=6)
    parser.add_argument("--full-tools-ratio", type=float, default=0.25)
    parser.add_argument("--eval-max-samples", type=int, default=40, help="Subsample val rows for fast mid-training eval (0=all)")
    parser.add_argument("--skip-final-eval", action="store_true", help="Skip final trainer.evaluate() (for fast smoke calibration)")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--resume-from-checkpoint", default="auto", help="'auto', explicit path, or 'none'")
    parser.add_argument(
        "--checkpoint-repo",
        default=os.environ.get("HF_CHECKPOINT_REPO", "Shahariar6566/next-egg-qwen35-4b-checkpoints"),
        help="Private HF Hub repo for live async checkpoint backups (pass '' to disable)",
    )
    parser.add_argument("--no-resume-from-hub", action="store_true", help="Skip checking HF Hub for resume checkpoints")
    parser.add_argument("--init-from-hub-checkpoint", default="", help="Download & continue training weights from a specific Hub checkpoint folder (e.g. checkpoint-180)")
    parser.add_argument("--init-revision", default="main", help="Revision/tag for --init-from-hub-checkpoint")
    parser.add_argument("--hub-sync-prefix", default="", help="Optional prefix for synced Hub checkpoints (e.g. 'polish-') so earlier checkpoints are untouched")
    parser.add_argument("--final-hub-dir", default="final_lora", help="Target directory name in checkpoint repo for final LoRA")
    parser.add_argument("--hf-repo", default=None, help="Optional extra HF Hub repo to push final LoRA adapter")
    args = parser.parse_args()

    t_start = time.time()
    hf_token = os.environ.get("HF_TOKEN")

    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class HubCheckpointSyncCallback(TrainerCallback):
        """Asynchronous checkpoint backup to HF Hub so GPU compute never blocks on uploads."""

        def __init__(self, repo_id: str, token: str, keep_remote: int = 2, prefix: str = "") -> None:
            self.repo_id = repo_id
            self.token = token
            self.keep_remote = keep_remote
            self.prefix = prefix
            self.meta_filename = f"{prefix.rstrip('-')}_latest_checkpoint.json" if prefix else "latest_checkpoint.json"
            self.api = HfApi(token=token)
            self._q: "queue.Queue[Optional[tuple[int, Optional[float], Path]]]" = queue.Queue()
            self._worker = threading.Thread(target=self._run, name="hf-ckpt-sync", daemon=True)
            self._repo_ready = False
            self._worker.start()

        def _ensure_repo(self) -> None:
            if not self._repo_ready:
                self.api.create_repo(repo_id=self.repo_id, repo_type="model", private=True, exist_ok=True)
                self._repo_ready = True

        def _prune_old_remote_checkpoints(self) -> None:
            files = self.api.list_repo_files(repo_id=self.repo_id, repo_type="model")
            match_prefix = f"{self.prefix}checkpoint-"
            steps: Dict[int, str] = {}
            for fp in files:
                top = fp.split("/", 1)[0]
                if top.startswith(match_prefix):
                    suffix = top.split(match_prefix, 1)[1]
                    if suffix.isdigit():
                        steps[int(suffix)] = top
            ordered = sorted(steps.keys(), reverse=True)
            for old_step in ordered[self.keep_remote :]:
                old_dir = steps[old_step]
                try:
                    self.api.delete_folder(
                        path_in_repo=old_dir,
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"Prune old backup {old_dir}",
                    )
                    print(f"[HubSync] Pruned remote old checkpoint: {old_dir}")
                except Exception as exc:
                    print(f"[HubSync WARN] Failed deleting old remote {old_dir}: {exc}")

        def _run(self) -> None:
            while True:
                item = self._q.get()
                try:
                    if item is None:
                        return
                    step, epoch, stage_dir = item
                    ckpt_name = f"{self.prefix}checkpoint-{step}"
                    try:
                        self._ensure_repo()
                        print(f"[HubSync] Uploading {ckpt_name} -> {self.repo_id} ...")
                        self.api.upload_folder(
                            folder_path=str(stage_dir),
                            path_in_repo=ckpt_name,
                            repo_id=self.repo_id,
                            repo_type="model",
                            commit_message=f"Backup {ckpt_name}",
                        )
                        meta = {
                            "latest_checkpoint": ckpt_name,
                            "global_step": step,
                            "epoch": epoch,
                            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                        self.api.upload_file(
                            path_or_fileobj=io.BytesIO(json.dumps(meta, indent=2).encode("utf-8")),
                            path_in_repo=self.meta_filename,
                            repo_id=self.repo_id,
                            repo_type="model",
                            commit_message=f"Point {self.meta_filename} -> {ckpt_name}",
                        )
                        print(f"[HubSync] Backup complete: {ckpt_name}")
                        self._prune_old_remote_checkpoints()
                    except Exception as exc:
                        print(f"[HubSync ERROR] Upload failed for {ckpt_name}: {exc}")
                    finally:
                        shutil.rmtree(stage_dir, ignore_errors=True)
                finally:
                    self._q.task_done()

        def on_save(self, args, state, control, **kwargs):
            ckpt_name = f"checkpoint-{state.global_step}"
            src_ckpt = Path(args.output_dir) / ckpt_name
            if not src_ckpt.is_dir():
                return control
            stage_dir = Path(args.output_dir).parent / "_hub_stage" / ckpt_name
            try:
                _stage_checkpoint_hardlink(src_ckpt, stage_dir)
                self._q.put((int(state.global_step), state.epoch, stage_dir))
                print(f"[HubSync] Queued background upload for {ckpt_name}")
            except Exception as exc:
                print(f"[HubSync ERROR] Could not stage {ckpt_name}: {exc}")
            return control

        def wait_all(self) -> None:
            print("[HubSync] Waiting for pending HF Hub uploads to complete ...")
            self._q.join()
            self._q.put(None)
            self._worker.join(timeout=600)

    tools_bundle = json.loads(args.tools_file.read_text(encoding="utf-8"))
    openai_tools = tools_bundle["openai_tools"]
    train_raw = load_jsonl(args.train_file)
    val_raw_all = load_jsonl(args.val_file)
    if args.eval_max_samples and args.eval_max_samples > 0 and len(val_raw_all) > args.eval_max_samples:
        val_raw = random.Random(args.seed).sample(val_raw_all, args.eval_max_samples)
    else:
        val_raw = val_raw_all
    print(
        f"Loaded {len(train_raw)} train examples, {len(val_raw)}/{len(val_raw_all)} val examples, "
        f"{len(openai_tools)} OpenAI tools (dynamic_tool_subset={args.dynamic_tool_subset})."
    )

    init_ckpt_arg = (args.init_from_hub_checkpoint or "").strip()
    load_target = args.model_name
    if init_ckpt_arg:
        ckpt_repo_src = (args.checkpoint_repo or os.environ.get("HF_CHECKPOINT_REPO", "")).strip()
        if not ckpt_repo_src:
            raise RuntimeError("--init-from-hub-checkpoint requires --checkpoint-repo or HF_CHECKPOINT_REPO.")
        from huggingface_hub import snapshot_download

        sub = init_ckpt_arg.strip("/")
        dl_dir = args.output_dir / "_init_hub_ckpt"
        dl_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading initial LoRA weights {sub}/ from {ckpt_repo_src} (revision={args.init_revision}) ...")
        snapshot_download(
            repo_id=ckpt_repo_src,
            repo_type="model",
            revision=args.init_revision or "main",
            allow_patterns=[f"{sub}/*"],
            local_dir=str(dl_dir),
            token=hf_token,
        )
        load_target = str(dl_dir / sub)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_target,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
        token=hf_token,
    )

    if hasattr(model, "peft_config"):
        print("Loaded existing PeftModel LoRA adapter; enabling Unsloth training mode directly.")
        FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "in_proj_qkv",
                "in_proj_z",
                "out_proj",
            ],
            lora_alpha=args.lora_r,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
            use_rslora=False,
            loftq_config=None,
        )

    # IMPORTANT: Preserve Qwen3.5-4B's native chat_template (XML <tool_call><function=...> + enable_thinking)
    assert getattr(tokenizer, "chat_template", None), "Tokenizer has no native chat_template!"

    def format_rows(raw_list: List[Dict[str, Any]], *, is_train: bool) -> Dataset:
        rng = random.Random(args.seed)
        texts: List[str] = []
        tok_lens: List[int] = []
        full_count = 0
        for rec in raw_list:
            row_tools = (
                select_tools_for_row(rec, openai_tools, rng, args.subset_tools_k, args.full_tools_ratio)
                if (is_train and args.dynamic_tool_subset)
                else openai_tools
            )
            if len(row_tools) == len(openai_tools):
                full_count += 1
            rendered = tokenizer.apply_chat_template(
                rec["messages"],
                tools=row_tools,
                enable_thinking=bool(rec.get("enable_thinking", False)),
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(rendered)
            tok_lens.append(len(tokenizer.encode(rendered, add_special_tokens=False)))
        truncated = sum(1 for ln in tok_lens if ln > args.max_seq_len)
        print(
            f"  Token length stats: min={min(tok_lens)}, median={sorted(tok_lens)[len(tok_lens)//2]}, "
            f"max={max(tok_lens)}, full_tool_rows={full_count}/{len(tok_lens)}, exceeding max_seq_len({args.max_seq_len})={truncated}/{len(tok_lens)}"
        )
        return Dataset.from_dict({"text": texts})

    print("Formatting training dataset with native Qwen3.5 template...")
    train_ds = format_rows(train_raw, is_train=True)
    print("Formatting validation dataset (always all 16 tools)...")
    val_ds = format_rows(val_raw, is_train=False)

    sample0 = train_ds[0]["text"]
    assert "<|im_start|>assistant\n" in sample0, "Unexpected chat template missing '<|im_start|>assistant\\n'"
    print("Sample 0 rendered length:", len(sample0), "chars; tool_call tag present:", "<tool_call>" in sample0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"
    final_lora_dir = args.output_dir / "final_lora"

    # Use native FP16 Tensor Cores on Turing T4 (sm_75); reserve BF16 for Ampere+ (sm_80+)
    major_cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    use_bf16 = bool(major_cc >= 8 and is_bfloat16_supported())

    sft_kwargs: Dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_ratio": 0.05,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": 1 if (args.max_steps and 0 < args.max_steps <= 20) else 5,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_total_limit": args.save_total_limit,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "seed": args.seed,
        "report_to": "none",
        "packing": False,
        "group_by_length": True,
        "dataloader_num_workers": 2,
        "dataloader_pin_memory": True,
        "dataset_num_proc": 2,
    }
    if args.max_steps and args.max_steps > 0:
        sft_kwargs["max_steps"] = args.max_steps

    # Handle TRL version differences cleanly via signature inspection
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    if "dataset_text_field" in sft_params:
        sft_kwargs["dataset_text_field"] = "text"
    if "max_length" in sft_params:
        sft_kwargs["max_length"] = args.max_seq_len
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = args.max_seq_len
    if "eval_strategy" in sft_params:
        sft_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sft_params:
        sft_kwargs["evaluation_strategy"] = "steps"
    sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_params}

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": SFTConfig(**sft_kwargs),
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params and "dataset_text_field" not in sft_kwargs:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params and "max_seq_length" not in sft_kwargs:
        trainer_kwargs["max_seq_length"] = args.max_seq_len

    hub_cb: Optional[HubCheckpointSyncCallback] = None
    checkpoint_repo = (args.checkpoint_repo or "").strip()
    if checkpoint_repo and hf_token:
        hub_cb = HubCheckpointSyncCallback(
            repo_id=checkpoint_repo,
            token=hf_token,
            keep_remote=2,
            prefix=args.hub_sync_prefix,
        )
        trainer_kwargs["callbacks"] = [hub_cb]

    trainer = SFTTrainer(**trainer_kwargs)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # Verify response-only loss masking actually preserved assistant tokens
    sample_labels = trainer.train_dataset[0]["labels"]
    supervised_count = sum(1 for x in sample_labels if x != -100)
    print(f"Masking check sample 0: total_tokens={len(sample_labels)}, supervised_tokens={supervised_count}")
    assert supervised_count > 0, "train_on_responses_only masked ALL tokens!"

    resume_arg: Any = None
    if args.resume_from_checkpoint and args.resume_from_checkpoint.lower() != "none":
        if args.resume_from_checkpoint == "auto":
            has_local = ckpt_dir.is_dir() and any(p.name.startswith("checkpoint-") for p in ckpt_dir.iterdir())
            if has_local:
                resume_arg = True
            elif checkpoint_repo and not args.no_resume_from_hub:
                resume_arg = download_latest_checkpoint_from_hub(checkpoint_repo, ckpt_dir, hf_token)
        else:
            resume_arg = args.resume_from_checkpoint

    print(
        f"Starting SFT training (compute_cap_major={major_cc}, fp16={not use_bf16}, bf16={use_bf16}, "
        f"batch_size={args.batch_size}, grad_accum={args.grad_accum}, resume={resume_arg})..."
    )
    train_res = trainer.train(resume_from_checkpoint=resume_arg)
    eval_metrics = {} if args.skip_final_eval else trainer.evaluate()

    # Ensure both <|im_end|> and <|endoftext|> terminate generation cleanly
    eos_ids = [
        tid
        for tok_s in ("<|im_end|>", "<|endoftext|>")
        for tid in [tokenizer.convert_tokens_to_ids(tok_s)]
        if isinstance(tid, int) and tid >= 0
    ]
    if eos_ids and getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = eos_ids

    final_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_lora_dir))
    tokenizer.save_pretrained(str(final_lora_dir))

    summary = {
        "model_name": load_target,
        "train_examples": len(train_raw),
        "val_examples": len(val_raw),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lora_r": args.lora_r,
        "max_seq_len": args.max_seq_len,
        "train_runtime_sec": round(time.time() - t_start, 2),
        "train_metrics": train_res.metrics,
        "eval_metrics": eval_metrics,
        "final_lora_dir": str(final_lora_dir),
    }
    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Training complete! Summary:", json.dumps(summary, ensure_ascii=False, indent=2))

    if hub_cb is not None:
        hub_cb.wait_all()
        if checkpoint_repo and hf_token:
            api = HfApi(token=hf_token)
            api.create_repo(repo_id=checkpoint_repo, repo_type="model", private=True, exist_ok=True)
            final_hub_dir = args.final_hub_dir.strip("/") or "final_lora"
            print(f"Uploading {final_hub_dir} + training_summary.json to {checkpoint_repo} ...")
            api.upload_folder(
                folder_path=str(final_lora_dir),
                path_in_repo=final_hub_dir,
                repo_id=checkpoint_repo,
                repo_type="model",
                commit_message=f"Upload {final_hub_dir} trained LoRA adapter",
            )
            api.upload_file(
                path_or_fileobj=str(summary_path),
                path_in_repo=f"{final_hub_dir}_training_summary.json" if final_hub_dir != "final_lora" else "training_summary.json",
                repo_id=checkpoint_repo,
                repo_type="model",
                commit_message="Upload training summary",
            )
            print("Checkpoint repo final artifacts uploaded!")

    if args.hf_repo and hf_token:
        print(f"Pushing LoRA adapter to Hugging Face Hub: {args.hf_repo}")
        model.push_to_hub(args.hf_repo, token=hf_token)
        tokenizer.push_to_hub(args.hf_repo, token=hf_token)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
