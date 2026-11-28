# Next Egg — Pruned Qwen3.5-4B Fine-Tuning Workspace (Colab T4 -> HF CPU Basic)

এই প্রজেক্টটি `next_egg` ১৬টি `slm_compact` বাংলা/Banglish MCP টুল কলিংয়ের জন্য **`Qwen/Qwen3.5-4B`** কে প্রি-প্রুন, ফাইন-টিউন (Google Colab Free T4 GPU), ইভ্যালুয়েট এবং `Q4_K_M` GGUF-এ এক্সপোর্ট করে Hugging Face Spaces (CPU Basic 16 GB)-এ ডিপ্লয় করার পূর্ণাঙ্গ পাইপলাইন।

## প্রি-প্রুনিং ফলাফল (`schemas/prune_report.json`)
- **মডেল আর্কিটেকচার:** `Qwen3_5ForCausalLM` (`qwen3_5_text`, টেক্সট-অনলি)
- **বাদ দেওয়া টেনসর:** `297` ভিশন (`model.visual.*`) + `15` MTP (`mtp.*`) = **৩১২টি অপ্রয়োজনীয় টেনসর বাদ**, টেক্সটের **৪২৬টি** টেনসর অক্ষত
- **প্যারামিটার হ্রাস:** `4,659,865,088` -> **`3,901,991,936`** (~৭৫৮ মিলিয়ন প্যারামিটার কম)
- **ভোকাবুলারি প্রুনিং:** `248,044` -> **`129,514`** BPE টোকেন (+ `33` স্পেশাল টোকেন = `129,547`, `129,664`-এ প্যাডেড); পুরো `21,902` কর্পাস/স্কিমা স্ট্রিংয়ে ১০০% অভিন্ন BPE টোকেনাইজেশন ভেরিফায়েড

## ফোল্ডার কাঠামো
- `bridge/colab_bridge_server.py` — Google Colab / Kaggle-এ চালানোর জন্য Cloudflare Tunnel HTTPS ব্রিজ
- `bridge/colab_bridge_client.py` — লোকাল থেকে Colab নিয়ন্ত্রণের CLI ক্লায়েন্ট (`health`, `exec`, `upload-bundle`, `sync-hf-env`, `start-job`, `job-status`, `wait-job`)
- `schemas/slm_tools.json`, `schemas/export_slm_schemas.py`, `schemas/prune_report.json` — ১৬টি `slm_compact` MCP টুল স্কিমা ও প্রুনিং রিপোর্ট
- `dataset/generate_dataset.py`, `dataset/validate_dataset.py`, `dataset/train.jsonl`, `dataset/val.jsonl`, `dataset/test_eval.jsonl` — **১,৮০০টি** Pydantic-ভেরিফায়েড বাংলা ও Banglish ডেইলি হিসাব উদাহরণ (`1440` ট্রেইন, `180` ভ্যাল, `180` টেস্ট)
- `train/prune_qwen35_4b.py` — ভিশন/MTP স্ট্রিপিং ও বাংলা/ইংরেজি লসলেস ভোকাবুলারি প্রুনিং স্ক্রিপ্ট
- `train/setup_colab.sh` — Colab T4-এ দ্রুত `unsloth`, `bitsandbytes`, `trl` ইনস্টলেশন
- `train/train_qwen35_4b.py` — QLoRA ফাইন-টিউনিং (`max-seq-len 6144`, ডাইনামিক টুল সাবসেটিং `median ~2829` টোকেন, DeltaNet + Attention LoRA, Turing T4 `group_by_length=True`, প্রতি ২০ স্টেপে async HF Hub চেকপয়েন্ট ব্যাকআপ ও ডিসকানেক্টে অটো-রিজিউম)
- `train/eval_tool_calling.py` — `test_eval.jsonl`-এ টুল নেম, আর্গুমেন্ট ও রেস্ট্রেইন্ট অ্যাকুরেসি চেক
- `train/export_gguf.py` — `final_lora/` (স্থানীয় বা `HF_CHECKPOINT_REPO` থেকে) `Q4_K_M` `.gguf`-এ এক্সপোর্ট ও `HF_GGUF_REPO`-তে আপলোড
- `deploy/mcp_agent.py` — Hugging Face Spaces CPU Basic (16 GB)-এ `llama-server` + `/api/v1/mcp?profile=slm` চালানোর এজেন্ট

## প্রাইভেট Hugging Face রেপোসমূহ
- **প্রুন করা বেস মডেল:** `Shahariar6566/next-egg-qwen35-4b-text-bn-base`
- **লাইভ চেকপয়েন্ট ও ফাইনাল LoRA ব্যাকআপ:** `Shahariar6566/next-egg-qwen35-4b-checkpoints`
- **এক্সপোর্ট করা GGUF মডেল:** `Shahariar6566/next-egg-qwen35-4b-gguf`

## বর্তমান ট্রেনিং অগ্রগতি (Colab T4 সেশন ১)
- **১ম ইপক সম্পন্ন (`step 180/360`, `epoch=1.0`):** `train_loss=0.003274` (`grad_norm=0.1723`), অদেখা ১৬-টুল **`eval_loss=0.008513`** (`step 60: 0.0492 -> step 120: 0.0169 -> step 180: 0.008513`)
- **HF Hub-এ সংরক্ষিত ব্যাকআপ:** `checkpoint-160`, `checkpoint-180`, `latest_checkpoint.json` এবং স্থায়ী ট্যাগ `step-120-eval-0.0169`, `epoch-1-step-180-eval-0.0085`
- **অটো-রিজিউম:** নতুন Colab T4 সেশনে `bridge` কানেক্ট করে `train_qwen35_4b.py` চালালেই স্বয়ংক্রিয়ভাবে `checkpoint-180` থেকে ২য় ইপক (`181 -> 360`) শুরু হবে।

## দ্রুত চালানোর কমান্ড (Colab T4)
```bash
# ১. লোকাল .hf.env তৈরি করে রিমোট ব্রিজ দিয়ে ওয়ার্কস্পেস ও সিক্রেট পাঠান
python3 bridge/colab_bridge_client.py upload-bundle /content/next_egg_train
python3 bridge/colab_bridge_client.py sync-hf-env /content/next_egg_train

# ২. Colab সেটআপ ও Gated DeltaNet কার্নেল
python3 bridge/colab_bridge_client.py start-job setup "bash train/setup_colab.sh" --cwd /content/next_egg_train

# ৩. ফাইন-টিউনিং (প্রতি ২০ স্টেপে async HF Hub ব্যাকআপ ও ডিসকানেক্ট হলে অটো-রিজিউম)
python3 bridge/colab_bridge_client.py start-job train "python3 -u train/train_qwen35_4b.py --epochs 2 --save-steps 20 --eval-steps 60 --eval-max-samples 40 --max-seq-len 6144" --cwd /content/next_egg_train

# ৪. ইভ্যালুয়েশন ও Q4_K_M GGUF এক্সপোর্ট + HF Hub আপলোড
python3 bridge/colab_bridge_client.py start-job eval "python3 -u train/eval_tool_calling.py" --cwd /content/next_egg_train
python3 bridge/colab_bridge_client.py start-job export "python3 -u train/export_gguf.py --quant q4_k_m" --cwd /content/next_egg_train
```

*নোট: নিরাপত্তার জন্য `.hf.env`, `.bridge.env` ও ওজন ফাইল `.gitignore`-এ বাদ রাখা হয়েছে; কোনো টোকেন GitHub রেপোতে রাখা হয়নি।*
