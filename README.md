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
- `train/build_imatrix_quants.py` — বাংলা+XML ক্যালিব্রেশন কর্পাস দিয়ে `llama-imatrix`, `Q4_0`, `imatrix Q3_K_M`, `imatrix IQ4_XS` তৈরি ও ৪-থ্রেড CPU স্পিড (`llama-bench`) বনাম `test_eval.jsonl` অ্যাকুরেসি তুলনা
- `deploy/mcp_agent.py` — Hugging Face Spaces CPU Basic (16 GB)-এ `llama-server` + `/api/v1/mcp?profile=slm` চালানোর এজেন্ট
- `deploy/kaggle_cpu_server.py` — Kaggle CPU (`4 vCPU, 30 GB RAM`) নোটবুকে ৪-থ্রেডে `space_app/` সার্ভার চালানোর রানার
- `space_app/` — লাইভ HF Space ([Shahariar6566/qwen-chat](https://huggingface.co/spaces/Shahariar6566/qwen-chat)) ব্যাকআপ (`ai_server/` DeltaNet slot-0 ক্যাশিং, রিপিটেশন গার্ড, `_TERMINAL_READS` ফাস্ট-পাথ + Next.js `ai_frontend/` ও Compact SLM পার্সারসহ)

## প্রাইভেট Hugging Face রেপোসমূহ
- **প্রুন করা বেস মডেল:** `Shahariar6566/next-egg-qwen35-4b-text-bn-base`
- **লাইভ চেকপয়েন্ট ও ফাইনাল LoRA ব্যাকআপ:** `Shahariar6566/next-egg-qwen35-4b-checkpoints`
- **এক্সপোর্ট করা GGUF মডেল:** `Shahariar6566/next-egg-qwen35-4b-gguf`

## প্রোডাকশন ট্রেনিং, ইভ্যালুয়েশন ও ডিপ্লয়মেন্ট (সম্পন্ন)
- **১ম ইপক (`checkpoint-180`, প্রোডাকশন মডেল হিসেবে নির্বাচিত):**
  - `eval_loss = 0.008513` (`step 60: 0.0492 -> step 120: 0.0169 -> step 180: 0.008513`)
  - অদেখা `test_eval.jsonl` (৬০টি প্রম্পট): **`96.43%`** tool-name (`54/56`), **`91.07%`** tool-args (`51/56`), **`100%`** restraint (`4/4`), **`95.83%`** non-think (`46/48`), **`75.0%`** think (`9/12`) — বিস্তারিত `schemas/eval_report_180.json`
- **Stage-2 OOD পোলিশ (`polish_180`, ৬১ স্টেপ — রেফারেন্স আর্কাইভ `final_lora_polish`):**
  - `dataset/train_ood_polish.jsonl` (`482` উদাহরণ) দিয়ে টার্গেটেড OOD ফিক্সে `16/16` (`100%`) OOD প্রোব পাস করলেও `test_eval` আর্গুমেন্ট অ্যাকুরেসি `91.07% -> 85.71%` (`think` ড্রিফট) নামায় জিরো-ড্রিফট **`checkpoint-180`** ফাইনাল GGUF-এ লক করা হয়েছে, আর OOD সেফগার্ড (`missing_sale_price`, `kalke -> yesterday`, `pay_full`) Space ইনফারেন্স সার্ভারে যোগ করা হয়েছে (`schemas/eval_report_polish.json`)।
- **GGUF এক্সপোর্ট (`Shahariar6566/next-egg-qwen35-4b-gguf`):**
  - `next-egg-qwen35-4b-imatrix-q4_k_m.gguf` (**`2.315 GiB`**) — **Kaggle CPU ডিফল্ট উইনার:** ২-থ্রেড `tg48 = 2.76 tok/s`, **`99.39%`** টুল নেম, **`87.20%`** টুল আর্গস (`+3.05%` ওভার আনক্যালিব্রেটেড `q4_k_m`), **`93.75%`** রিস্ট্রেইন্ট (`schemas/quant_benchmark_report.json`)
  - `next-egg-qwen35-4b-imatrix-iq4_xs.gguf` (**`2.140 GiB`**) — **সর্বোচ্চ একুরেসি:** **`100.0%`** টুল নেম, **`89.63%`** টুল আর্গস, **`93.75%`** রিস্ট্রেইন্ট, **`10/16`** OOD প্রোব, `pp256 = 355.0 tok/s`, `tg48 = 2.23 tok/s`
  - `next-egg-qwen35-4b-q4_k_m.gguf` (**`2.315 GiB`**) — Hugging Face Space বেসলাইন (`tg48 = 2.78 tok/s`, `98.78%` / `84.15%`)
  - `next-egg-qwen35-4b-q6_k.gguf` (**`2.988 GiB`**) — উচ্চতর বাংলা বানান ও সংখ্যা নির্ভুলতার জন্য প্রস্তুত
- **লাইভ Hugging Face Space:** [Shahariar6566/qwen-chat](https://shahariar6566-qwen-chat.hf.space/ai/) (`cpu-basic` 16 GB RAM, `-c 8192`, `Q8_0` KV cache, `/api/v1/mcp?profile=slm` + যেকোনো এক্সটার্নাল `next_egg` সার্ভারে MCP সংযোগযোগ্য)

## দ্রুত চালানোর কমান্ড (Colab T4 ও Kaggle CPU)
```bash
# ১. লোকাল .hf.env তৈরি করে রিমোট ব্রিজ দিয়ে ওয়ার্কস্পেস ও সিক্রেট পাঠান
python3 bridge/colab_bridge_client.py upload-bundle /content/next_egg_train
python3 bridge/colab_bridge_client.py sync-hf-env /content/next_egg_train

# ২. Colab সেটআপ ও Gated DeltaNet কার্নেল
python3 bridge/colab_bridge_client.py start-job setup "bash train/setup_colab.sh" --cwd /content/next_egg_train

# ৩. ফাইন-টিউনিং (প্রতি ২০ স্টেপে async HF Hub ব্যাকআপ ও ডিসকানেক্ট হলে অটো-রিজিউম)
python3 bridge/colab_bridge_client.py start-job train "python3 -u train/train_qwen35_4b.py --epochs 2 --save-steps 20 --eval-steps 60 --eval-max-samples 40 --max-seq-len 6144" --cwd /content/next_egg_train

# ৪. ইভ্যালুয়েশন ও Q4_K_M + Q6_K GGUF এক্সপোর্ট + HF Hub আপলোড
python3 bridge/colab_bridge_client.py start-job eval "python3 -u train/eval_tool_calling.py" --cwd /content/next_egg_train
python3 bridge/colab_bridge_client.py start-job export "python3 -u train/export_gguf.py --quants q4_k_m q6_k" --cwd /content/next_egg_train

# ৫. GPU-তে বাংলা imatrix + কোয়ান্ট তৈরি ও CPU স্পিড বনাম অ্যাকুরেসি বেঞ্চমার্ক
python3 -u train/build_imatrix_quants.py --quants q4_0 q4_k_m q3_k_m iq4_xs --cpu-threads 2
python3 -u train/build_imatrix_quants.py --quants imatrix-q4_k_m --append-report --cpu-threads 2

# ৬. Kaggle CPU (4 vCPU, 30 GB RAM)-এ সম্পূর্ণ Next Egg Chat UI + Cloudflared HTTPS URL চালানো (এক-লাইনের কমান্ড)
git clone --depth 1 https://github.com/shahariarmahfuz/Hugging-.git /kaggle/working/next_egg_ai && python3 -u /kaggle/working/next_egg_ai/deploy/kaggle_cpu_server.py
```

*নোট: নিরাপত্তার জন্য `.hf.env`, `.bridge.env` ও ওজন ফাইল `.gitignore`-এ বাদ রাখা হয়েছে; কোনো টোকেন GitHub রেপোতে রাখা হয়নি।*
