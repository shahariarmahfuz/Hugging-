#!/usr/bin/env python3
"""Generate targeted OOD & Banglish polish dataset (plus stratified replay from train.jsonl)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCHEMAS_PATH = WORKSPACE_ROOT / "schemas" / "slm_tools.json"
TRAIN_PATH = WORKSPACE_ROOT / "dataset" / "train.jsonl"
OUT_PATH = WORKSPACE_ROOT / "dataset" / "train_ood_polish.jsonl"


def _tc(idx: int, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": f"call_ood_{idx}",
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def _row(
    rec_id: str,
    cat: str,
    sys_prompt: str,
    user_txt: str,
    *,
    tool_name: str | None = None,
    tool_args: Dict[str, Any] | None = None,
    tool_result: Any = None,
    assistant_txt: str = "",
    enable_thinking: bool = False,
    reasoning_content: str = "",
) -> Dict[str, Any]:
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_txt},
    ]
    if tool_name:
        asst: Dict[str, Any] = {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc(1, tool_name, tool_args or {})],
        }
        if enable_thinking and reasoning_content:
            asst["reasoning_content"] = reasoning_content
        msgs.append(asst)
        msgs.append({
            "role": "tool",
            "name": tool_name,
            "content": json.dumps(tool_result or {"ok": True}, ensure_ascii=False, separators=(",", ":")),
        })
        final_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_txt}
        msgs.append(final_msg)
    else:
        final_msg = {"role": "assistant", "content": assistant_txt}
        if enable_thinking and reasoning_content:
            final_msg["reasoning_content"] = reasoning_content
        msgs.append(final_msg)

    return {
        "id": rec_id,
        "category": cat,
        "enable_thinking": enable_thinking,
        "messages": msgs,
    }


def main() -> int:
    rng = random.Random(20261129)
    bundle = json.loads(SCHEMAS_PATH.read_text(encoding="utf-8"))
    sys_prompt = bundle["system_prompt"]
    allowed = {t["name"] for t in bundle["mcp_tools"]}

    polish_rows: List[Dict[str, Any]] = []
    seq = 1

    def next_id(prefix: str) -> str:
        nonlocal seq
        seq += 1
        return f"ood_pol_{prefix}_{seq:03d}"

    customers = [
        "আসলাম", "করিম স্টোর", "রহিম ভাই", "জামাল এন্টারপ্রাইজ", "মদিনা ডিম ঘর",
        "karim traderz", "Aslam", "Rahim", "Jamal Store", "page 14", "পৃষ্ঠা ১২", "page 9", "পেজ ১৮",
    ]
    products = ["লাল ডিম", "সাদা ডিম", "হাঁসের ডিম"]

    # 1. Incomplete sales & cash-outs -> STRICT restraint (never invent customer/rate/amount!)
    missing_sale_prompts = [
        ("লাল ডিম {} টা বিক্রি হইসে এড করো", "লাল ডিম {q} পিস কোন কাস্টমার নিয়েছে এবং প্রতি পিস কত দর বা মোট কত টাকা — একটু জানালে এখনই সেল এন্ট্রি করে দিচ্ছি।"),
        ("সাদা ডিম {} পিস দিলাম লিখে রাখ", "সাদা ডিম {q} পিস কাকে দিয়েছেন, প্রতি পিস দর বা মোট কত টাকা এবং নগদ না বাকি — জানালে এখনই এন্ট্রি করে দেবো।"),
        ("হাঁসের ডিম {} টা সেল হইসে add koro", "হাঁসের ডিম {q} পিস কোন কাস্টমারের নামে এবং কত দরে বিক্রি হয়েছে — জানালে এখনই এন্ট্রি করে দিচ্ছি।"),
        ("lal dim {} ta bikri hoise likhe rakh", "লাল ডিম {q} পিস কোন কাস্টমার নিয়েছে এবং প্রতি পিস দর বা মোট কত টাকা — একটু জানালে এখনই এন্ট্রি করে দিচ্ছি।"),
        ("আজকে {} টা লাল ডিম নগদে বিক্রি করলাম এন্ট্রি দাও", "নগদে {q} পিস লাল ডিম প্রতি পিস কত টাকা দরে বা মোট কত টাকায় বিক্রি হয়েছে জানালে এখনই এন্ট্রি করে দেবো।"),
        ("আসলাম ভাই {} টা সাদা ডিম নিছে এন্ট্রি দাও", "আসলাম ভাই {q} পিস সাদা ডিম কত টাকা দরে (বা মোট কত টাকা) এবং নগদ না বাকিতে নিয়েছেন জানালে এখনই এন্ট্রি করছি।"),
        ("page 12 {} ta lal dim nise add kor", "পৃষ্ঠা ১২ কাস্টমার {q} পিস লাল ডিম কত দরে (বা মোট কত টাকা) এবং নগদ না বাকিতে নিয়েছে জানালে এখনই এন্ট্রি করে দিচ্ছি।"),
    ]
    for _ in range(36):
        tmpl, reply_tmpl = rng.choice(missing_sale_prompts)
        q = rng.choice([120, 250, 300, 450, 500, 700, 850, 1000])
        polish_rows.append(
            _row(
                next_id("rest_sale"),
                "restraint_ood_sale",
                sys_prompt,
                tmpl.format(q),
                assistant_txt=reply_tmpl.format(q=q),
            )
        )

    missing_cashout_prompts = [
        ("আজকের ক্যাশ আউট করে দাও বসের কাছে", "কোন উৎস থেকে (যেমন নগদ বিক্রি নাকি কোনো নির্দিষ্ট কাস্টমারের কালেকশন) এবং কত টাকা বসের কাছে ক্যাশ আউট করবেন জানালে এখনই এন্ট্রি করে দিচ্ছি।"),
        ("বসের কাছে টাকা জমা দিলাম ক্যাশ আউট এড কর", "কত টাকা এবং কোন উৎস থেকে (নগদ বিক্রি নাকি কোনো কাস্টমারের কালেকশন) বসের কাছে জমা দিয়েছেন জানালে এখনই এন্ট্রি করে দেবো।"),
        ("ajker cash out ta kore dao boss ke", "কোন উৎস থেকে (নগদ বিক্রি নাকি নির্দিষ্ট কাস্টমারের কালেকশন) এবং কত টাকা ক্যাশ আউট করতে হবে একটু জানালে এখনই এন্ট্রি করছি।"),
        ("boss ke kichu taka dilam cash out likho", "বসের কাছে ঠিক কত টাকা এবং কোন খাত থেকে (নগদ বিক্রি না কাস্টমার কালেকশন) দিয়েছেন জানালে এখনই এন্ট্রি করে দিচ্ছি।"),
        ("কেউ আজকে টাকা দিছে ওইটা ক্যাশ আউট কর", "কোন কাস্টমার কত টাকা দিয়েছে বা কত টাকা ক্যাশ আউট করতে হবে — নাম ও পরিমাণ জানালে এখনই করে দিচ্ছি।"),
        ("একটু পর সব টাকা বসের কাছে ক্যাশ আউট করবো হিসাব রেডি রাখো", "এখনো নির্দিষ্ট কোনো অঙ্ক বা উৎস বলেননি — কত টাকা এবং কোন খাত থেকে ক্যাশ আউট করবেন বললে আমি এন্ট্রি করে দেবো।"),
    ]
    for i in range(24):
        u_txt, a_txt = missing_cashout_prompts[i % len(missing_cashout_prompts)]
        if i >= len(missing_cashout_prompts):
            u_txt = rng.choice(["ভাই ", "শোনো, ", "দয়া করে ", ""]) + u_txt
        polish_rows.append(
            _row(
                next_id("rest_co"),
                "restraint_ood_cashout",
                sys_prompt,
                u_txt,
                assistant_txt=a_txt,
            )
        )

    # Missing daily total_amount & missing remainder_unit_price in add_cash_sale_remainder -> ask instead of grabbing item taka!
    missing_rem_prompts = [
        "নগদ বিক্রি মোত ৬৫০০ তা, সাদা ৮০০ তা ৯৬০০ তাকা, হাস ১২০ তা ১৬৮০ তাকা বাকি সব লাল এড কর আগের টা বাদ দিয়া",
        "nogod bikri total 5200 ta, sada 600 ta 6900 tk, has 100 ta 1400 tk baki lal dim add kor",
        "আজকে নগদ বিক্রি মোট ৪৮০০ টি ডিম, সাদা ৪০০ টি ৪৮০০ টাকা, বাকি লাল ডিম এন্ট্রি দাও",
        "নগদ বিক্রি সব মিলিয়ে ৩৫০০ টা, হাঁসের ডিম ২০০ টা ৩০০০ টাকা, বাকিগুলো লাল ডিম — আগের গুলা বাদ দিয়ে অ্যাড করো",
        "cash sale total 7000 pcs, white 900 pcs 10350 tk, duck 150 pcs 2100 tk rest red egg add koro",
        "মোট ৬০০০ ডিম নগদে বেচছি, সাদা ১০০০ ডিম ১১০০০ টাকা, বাকি লাল ডিম অ্যাড কর",
    ]
    for i in range(20):
        base_u = missing_rem_prompts[i % len(missing_rem_prompts)]
        if i >= len(missing_rem_prompts):
            base_u = base_u.replace("৬৫০০", str(rng.randint(4000, 8000))).replace("৮০০", str(rng.randint(400, 900)))
        polish_rows.append(
            _row(
                next_id("rest_rem"),
                "restraint_ood_remainder",
                sys_prompt,
                base_u,
                assistant_txt="সারাদিনের মোট নগদ বিক্রির টাকা অথবা বাকি লাল ডিমের প্রতি পিস বিক্রয়দর জানালে এখনই আগের এন্ট্রি বাদ দিয়ে বাকিটা হিসাব করে সেভ করে দিচ্ছি।",
            )
        )

    # 2. Banglish kalke/gotokal + payment_method on create_collection -> date="yesterday"
    yest_words = ["kalke", "kalker", "gotokal", "goto kal", "গতকাল", "গতকালকে"]
    col_methods = [("bKash e", "bKash"), ("বিকাশে", "বিকাশ"), ("nagad e", "mobile_wallet"), ("cash e", "cash"), ("নগদে", "নগদ")]
    for _ in range(42):
        cust = rng.choice(customers)
        yw = rng.choice(yest_words)
        m_phrase, m_val = rng.choice(col_methods)
        amt = rng.choice([2500, 3200, 4500, 5000, 7500, 11500, 15000, 22000])
        tmpl = rng.choice([
            f"{cust} {yw} {amt} tk {m_phrase} diche add kor",
            f"{yw} {cust} {amt} টাকা {m_phrase} দিয়েছে এন্ট্রি দাও",
            f"{cust} এর কাছ থেকে {yw} {amt} tk {m_phrase} pawa gese",
            f"ভাই {cust} {yw} {amt} তাকা {m_phrase} দিসে কালেকশন এড কর",
        ])
        polish_rows.append(
            _row(
                next_id("col_yest"),
                "create_collection_banglish_yest",
                sys_prompt,
                tmpl,
                tool_name="create_collection",
                tool_args={"customer": cust, "amount": float(amt), "payment_method": m_val, "date": "yesterday"},
                tool_result={"collection": {"customer_name": cust, "amount": float(amt), "payment_method": m_val, "date": "yesterday"}},
                assistant_txt=f"{cust}-এর গতকালের {amt} টাকা ({m_val}) কালেকশন হিসেবে এন্ট্রি হয়েছে।",
            )
        )

    # 3. create_sale pay_full=True when customer buys in cash ("নগদে নিয়েছে", "cash e nise", "নগদ পরিশোধ") + contrast with credit ("বাকিতে")
    for idx_s in range(46):
        cust = rng.choice(customers)
        prod = rng.choice(products)
        qty = rng.choice([150, 200, 300, 420, 500, 600, 800])
        rate = rng.choice([10.5, 11.0, 11.5, 12.0, 13.5, 14.0])
        total = round(qty * rate, 2)
        if idx_s % 3 == 0:
            # Explicit credit (paid_amount=0.0) contrast
            tmpl = rng.choice([
                f"{cust} আজকে {qty} তা {prod} নিছে মোট {total:g} তাকা বাকি",
                f"{cust} {qty} পিস {prod} {rate:g} টাকা দরে বাকিতে নিয়েছে",
                f"{cust} {qty} ta {prod} baki nise {total:g} tk mot",
            ])
            item = {"product": prod, "quantity": qty, "total_price": float(total)} if "মোট" in tmpl or "mot" in tmpl else {"product": prod, "quantity": qty, "unit_price": float(rate)}
            args_s = {"customer": cust, "paid_amount": 0.0, "items": [item]}
            asst_s = f"{cust}-এর নামে {qty} পিস {prod} (মোট {total:g} টাকা, বাকি) সেল এন্ট্রি হয়েছে।"
        else:
            # Full cash sale for named/page customer (MUST set pay_full=True!)
            date_part = rng.choice(["", " আজকে", " kalke"])
            d_arg = {"date": "yesterday"} if "kalke" in date_part else {}
            if idx_s % 2 == 0:
                tmpl = rng.choice([
                    f"{cust}{date_part} {qty} টি {prod} {rate:g} টাকা পিস নগদে নিয়েছে",
                    f"{cust}{date_part} {qty} ta {prod} {rate:g} tk kore cash e nise",
                    f"{cust} {qty} পিস {prod} {rate:g} করে পুরো টাকা নগদ দিয়ে নিয়েছে",
                ])
                item = {"product": prod, "quantity": qty, "unit_price": float(rate)}
            else:
                tmpl = rng.choice([
                    f"{cust}{date_part} {qty} টি {prod} মোট {total:g} টাকা নগদে নিছে",
                    f"{cust} {qty} ta {prod} mot {total:g} tk cash paid add koro",
                    f"{cust} নগদ টাকায় {qty} পিস {prod} মোট {total:g} টাকা নিয়েছে",
                ])
                item = {"product": prod, "quantity": qty, "total_price": float(total)}
            args_s = {"customer": cust, "pay_full": True, "items": [item], **d_arg}
            asst_s = f"{cust}-এর নামে {qty} পিস {prod} (মোট {total:g} টাকা, সম্পূর্ণ নগদে পরিশোধিত) সেল এন্ট্রি হয়েছে।"

        polish_rows.append(
            _row(
                next_id("sale_pf"),
                "create_sale_payfull_contrast",
                sys_prompt,
                tmpl.strip(),
                tool_name="create_sale",
                tool_args=args_s,
                tool_result={"sale": {"invoice_no": f"INV-OOD-{idx_s:03d}", "customer_name": cust, "grand_total": total}},
                assistant_txt=asst_s,
            )
        )

    # 4. add_cash_sale_remainder WITH total_amount OR WITH remainder_unit_price (never mix item amount into total_amount!)
    for idx_r in range(36):
        tq = rng.choice([4500, 5800, 6500, 7200])
        wq = rng.choice([600, 750, 800, 950])
        wa = round(wq * rng.choice([11.5, 12.0]), 1)
        dq = rng.choice([90, 120, 160])
        da = round(dq * 14.0, 1)
        if idx_r % 2 == 0:
            rem_rate = rng.choice([11.0, 11.5, 12.0, 12.5])
            tmpl = rng.choice([
                f"নগদ বিক্রি মোত {tq} তা, সাদা {wq} তা {wa:g} তাকা, হাস {dq} তা {da:g} তাকা, বাকি সব লাল ডিম {rem_rate:g} টাকা দরে এড কর আগের টা বাদ দিয়া",
                f"nogod bikri mot {tq} ta, white {wq} ta {wa:g} tk, duck {dq} ta {da:g} tk, baki lal dim {rem_rate:g} tk rate e add kor",
                f"নগদ বিক্রি মোট {tq} পিস, সাদা {wq} পিস {wa:g} টাকা, বাকি লাল প্রতি পিস {rem_rate:g} টাকা করে এন্ট্রি দাও আগেরগুলা বাদে",
            ])
            known = [{"product": "সাদা ডিম", "quantity": wq, "total_price": float(wa)}]
            if "হাস" in tmpl or "duck" in tmpl:
                known.append({"product": "হাঁসের ডিম", "quantity": dq, "total_price": float(da)})
            args_r = {
                "total_quantity": tq,
                "known_items": known,
                "remainder_product": "লাল ডিম",
                "remainder_unit_price": float(rem_rate),
                "subtract_existing_today": True,
            }
            asst_r = f"আগের এন্ট্রি বাদ দিয়ে সাদা ডিম ও বাকি লাল ডিম (দর {rem_rate:g} টাকা) নগদ বিক্রিতে সেভ হয়েছে।"
        else:
            ta = round((tq - wq - dq) * 11.5 + wa + da, 1)
            tmpl = rng.choice([
                f"নগদ বিক্রি মোত {tq} তা {ta:g} তাকা, সাদা {wq} তা {wa:g} তাকা, হাস {dq} তা {da:g} তাকা, বাকি সব লাল এড কর আগের টা বাদ দিয়া",
                f"nogod bikri total {tq} pcs {ta:g} tk, sada {wq} ta {wa:g} tk, has {dq} ta {da:g} tk, baki lal add kor",
            ])
            args_r = {
                "total_quantity": tq,
                "total_amount": float(ta),
                "known_items": [
                    {"product": "সাদা ডিম", "quantity": wq, "total_price": float(wa)},
                    {"product": "হাঁসের ডিম", "quantity": dq, "total_price": float(da)},
                ],
                "remainder_product": "লাল ডিম",
                "subtract_existing_today": True,
            }
            asst_r = f"সর্বমোট {tq} পিস ({ta:g} টাকা) থেকে সাদা ও হাঁসের ডিম এবং আগের এন্ট্রি বাদ দিয়ে বাকি লাল ডিম নগদ বিক্রিতে যুক্ত হয়েছে।"

        polish_rows.append(
            _row(
                next_id("rem"),
                "cash_sale_remainder_ood",
                sys_prompt,
                tmpl,
                tool_name="add_cash_sale_remainder",
                tool_args=args_r,
                tool_result={"saved": True, "remainder_product": "লাল ডিম"},
                assistant_txt=asst_r,
            )
        )

    # 5. Customer snapshot with ভাই/এর/Banglish + cash_book queries + search_customers(due_only=True) contrast
    snap_names = ["আসলাম", "করিম স্টোর", "রহিম ভাই", "Aslam", "Karim", "জামাল এন্টারপ্রাইজ", "পৃষ্ঠা ১২", "page 14"]
    for i in range(28):
        cname = snap_names[i % len(snap_names)]
        c_clean = cname.replace(" ভাই", "")
        tmpl = rng.choice([
            f"{cname} ভাইয়ের টোটাল বাকি কত আছে এখন?",
            f"{c_clean} er baki koto ase akhon?",
            f"{cname}-এর বর্তমান বকেয়া ও আজকের হিসাব দেখাও",
            f"চেক করো তো {c_clean} এর কাছে আজ মোট কত টাকা পাই",
        ])
        polish_rows.append(
            _row(
                next_id("snap"),
                "get_customer_snapshot_ood",
                sys_prompt,
                tmpl,
                tool_name="get_customer_snapshot",
                tool_args={"customer": c_clean, "date": "today"},
                tool_result={"customer": {"name": c_clean, "current_balance": 14500.0}, "today_sales": [], "today_collections": []},
                assistant_txt=f"{c_clean}-এর বর্তমান মোট বাকি 14500 টাকা।",
            )
        )

    cashbook_prompts = [
        "এখন আমার হাতে টোটাল কত নগদ ক্যাশ আছে?",
        "hate koto nogod taka ase akhon?",
        "আজকের ক্যাশবুক ও হাতের নগদ টাকা দেখাও",
        "kalke hate koto cash chilo cash book dekhao",
        "হাতে ক্যাশ ইন হ্যান্ড কত আছে এখন?",
        "cash book dekhao ajke koto cash hate ase",
    ]
    for i in range(18):
        u_cb = cashbook_prompts[i % len(cashbook_prompts)]
        d_cb = "yesterday" if "kalke" in u_cb else "today"
        polish_rows.append(
            _row(
                next_id("cb"),
                "get_cash_book_ood",
                sys_prompt,
                u_cb,
                tool_name="get_cash_book",
                tool_args={"date": d_cb},
                tool_result={"date": d_cb, "cash_in_hand": 32450.0, "entries": []},
                assistant_txt="ক্যাশবুক অনুযায়ী হাতে নগদ ক্যাশ রয়েছে 32450 টাকা।",
            )
        )

    # List due customers contrast (no specific customer name -> search_customers(due_only=True))
    for u_due in [
        "কার কার কাছে টাকা বাকি আছে দেখাও?",
        "sob baki thaka customer er list dekhao",
        "বকেয়া কাস্টমারদের তালিকা দাও তো",
        "kader kache taka baki ase?",
        "সব ডিউ কাস্টমার দেখাও",
        "due customer list dekhao",
    ] * 2:
        polish_rows.append(
            _row(
                next_id("due_list"),
                "search_customers_due_ood",
                sys_prompt,
                u_due,
                tool_name="search_customers",
                tool_args={"due_only": True, "size": 20},
                tool_result={"items": [{"name": "আসলাম", "current_balance": 14500.0}], "total": 1},
                assistant_txt="বকেয়া থাকা কাস্টমারদের মধ্যে আসলাম-এর 14500 টাকা বাকি রয়েছে।",
            )
        )

    # Combine with stratified replay from train.jsonl (preserving all 16 tools + thinking + non-thinking!)
    orig_rows = [json.loads(ln) for ln in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    replay_rows = rng.sample(orig_rows, min(220, len(orig_rows)))

    # Validate every tool name is in slm_compact 16 tools
    for r in polish_rows:
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                assert tc["function"]["name"] in allowed, f"Bad tool: {tc['function']['name']}"

    combined = polish_rows + replay_rows
    rng.shuffle(combined)
    OUT_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(polish_rows)} targeted OOD polish + {len(replay_rows)} replay = {len(combined)} rows -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
