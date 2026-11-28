#!/usr/bin/env python3
"""
Deterministic generator of Bengali & Banglish MCP training/eval datasets
for fine-tuning Qwen3.5-4B against the live next_egg 16-tool `slm_compact` server.
"""
from __future__ import annotations

import argparse
import json
import random
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCHEMAS_PATH = WORKSPACE_ROOT / "schemas" / "slm_tools.json"
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "dataset"

_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def to_bn_digits(val: Any) -> str:
    return str(val).translate(_BN_DIGITS)


def fmt_amt(val: float | Decimal) -> str:
    d = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if d == int(d):
        return str(int(d))
    return f"{d:.2f}"


def bn_or_en(rng: random.Random, val: Any, prob_bn: float = 0.6) -> str:
    s = fmt_amt(val) if isinstance(val, (float, Decimal)) else str(val)
    return to_bn_digits(s) if rng.random() < prob_bn else s


def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def make_tool_call(call_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args,
        },
    }


def make_record(
    rec_id: str,
    category: str,
    system_prompt: str,
    turns: List[Dict[str, Any]],
    *,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    messages = [{"role": "system", "content": system_prompt}] + turns
    return {
        "id": rec_id,
        "category": category,
        "enable_thinking": enable_thinking,
        "messages": messages,
    }


# Strictly disjoint customers, dates, amounts, and natural phrasing templates across splits
SPLIT_CONFIG = {
    "train": {
        "count": 1440,
        "customers": [
            ("আসলাম", "CUST-00011", "7"),
            ("আকরাম", "CUST-00012", "12"),
            ("করিম স্টোর", "CUST-00013", "15"),
            ("রহিম ট্রেডার্স", "CUST-00014", "25"),
            ("জামাল এন্টারপ্রাইজ", "CUST-00015", "31"),
            ("মদিনা ডিম ঘর", "CUST-00016", "42"),
            ("বিসমিল্লাহ স্টোর", "CUST-00017", "18"),
            ("হাজী এন্টারপ্রাইজ", "CUST-00018", "9"),
        ],
        "dates": ["2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24"],
        "exp_shop_items": ["পলি কাগজ কেনা", "কলম ও খাতা কেনা", "দোকানের ঝাড়ু কেনা", "কার্টন ও রশি কেনা"],
        "exp_rent_items": ["ভ্যান ভাড়া", "রিকশা ভাড়া", "অটো ভাড়া", "দোকান ভাড়া"],
        "exp_people": ["খোকনের", "রফিকের", "আলী ভাইয়ের"],
        "exp_custom_cats": [("জহির খরচ", "ফলের জন্য"), ("আপ্যায়ন খরচ", "চা ও নাস্তা")],
        "exp_unknown_items": ["দোকান মেরামত", "জেনারেটর তেল", "বিদ্যুৎ বিল", "পানি ও চা খরচ"],
        "prefixes": ["ভাই ", "শোনো, ", "দয়া করে ", ""],
        "amt_min": 1000,
        "amt_max": 9500,
        "exp_amt_base": 40,
    },
    "val": {
        "count": 180,
        "customers": [
            ("সোহেল ডিম হাউস", "CUST-00021", "19"),
            ("নূর মোহাম্মদ স্টোর", "CUST-00022", "28"),
            ("আল-আমিন পোল্ট্রি", "CUST-00023", "36"),
            ("হাসান মার্কেট", "CUST-00024", "44"),
        ],
        "dates": ["2026-11-17", "2026-11-18"],
        "exp_shop_items": ["প্যাকিং টেপ কেনা", "স্কচটেপ কেনা", "দোকানের মাপার দাঁড়িপাল্লা মেরামত"],
        "exp_rent_items": ["সিএনজি ভাড়া", "মিনি ট্রাক ভাড়া"],
        "exp_people": ["সাজ্জাদের", "কামালের"],
        "exp_custom_cats": [("স্টাফ খরচ", "দুপুরের খাবার"), ("মেইনটেন্যান্স", "বাল্ব বদল")],
        "exp_unknown_items": ["ফ্যান সার্ভিসিং", "ডেলিভারি বক্স", "দোকানের তালা কেনা"],
        "prefixes": ["দ্রুত ", "চেক করে ", "এখনই "],
        "amt_min": 10100,
        "amt_max": 19500,
        "exp_amt_base": 510,
    },
    "test": {
        "count": 180,
        "customers": [
            ("ফারুক ট্রেডিং", "CUST-00031", "51"),
            ("মা বাবার দোয়া স্টোর", "CUST-00032", "63"),
            ("রফিক এন্ড সন্স", "CUST-00033", "74"),
            ("সিদ্দিক এন্টারপ্রাইজ", "CUST-00034", "82"),
        ],
        "dates": ["2026-11-15", "2026-11-16"],
        "exp_shop_items": ["দোকানের লাইট বাল্ব কেনা", "খুচরা ব্যাগ কেনা", "ক্যালকুলেটর ব্যাটারি কেনা"],
        "exp_rent_items": ["পিকআপ ভাড়া", "ঠেলাগাড়ি ভাড়া"],
        "exp_people": ["নাসিরের", "হাবিবের"],
        "exp_custom_cats": [("বিবিধ খরচ", "অতিথি আপ্যায়ন"), ("গাড়ি খরচ", "পার্কিং ফি")],
        "exp_unknown_items": ["চেয়ার মেরামত", "ইন্টারনেট বিল", "রসিদ বই ছাপানো"],
        "prefixes": ["মনে করে ", "একটু দেখে ", "আমাকে "],
        "amt_min": 20100,
        "amt_max": 29500,
        "exp_amt_base": 820,
    },
}


def _gen_cash_sale_remainder(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    duck_qty = rng.randint(45, 160)
    duck_rate = Decimal(rng.choice(["13.0", "13.5", "14.0"]))
    duck_amt = (Decimal(duck_qty) * duck_rate + Decimal(rng.choice(["0", "12", "-5", "19"]))).quantize(Decimal("0.01"))

    white_qty = rng.randint(350, 1200)
    white_rate = Decimal(rng.choice(["9.8", "10.0", "10.2"]))
    white_amt = (Decimal(white_qty) * white_rate + Decimal(rng.choice(["0", "20", "-14"]))).quantize(Decimal("0.01"))

    red_qty = rng.randint(2500, 6800)
    red_rate = Decimal(rng.choice(["10.0", "10.5", "11.0", "11.2"]))
    red_amt = (Decimal(red_qty) * red_rate).quantize(Decimal("0.01"))

    total_qty = duck_qty + white_qty + red_qty
    total_amt = (duck_amt + white_amt + red_amt).quantize(Decimal("0.01"))

    has_prev = rng.random() < 0.72
    if has_prev:
        prev_duck_q = rng.randint(10, min(30, duck_qty - 10))
        prev_duck_a = (Decimal(prev_duck_q) * duck_rate).quantize(Decimal("0.01"))
        prev_white_q = rng.randint(50, min(250, white_qty - 50))
        prev_white_a = (Decimal(prev_white_q) * white_rate).quantize(Decimal("0.01"))
        prev_red_q = rng.randint(200, min(1500, red_qty - 200))
        prev_red_a = (Decimal(prev_red_q) * red_rate).quantize(Decimal("0.01"))
    else:
        prev_duck_q = prev_white_q = prev_red_q = 0
        prev_duck_a = prev_white_a = prev_red_a = Decimal("0.00")

    delta_duck_q = duck_qty - prev_duck_q
    delta_white_q = white_qty - prev_white_q
    delta_red_q = red_qty - prev_red_q
    delta_grand = (total_amt - prev_duck_a - prev_white_a - prev_red_a).quantize(Decimal("0.01"))

    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    variant = idx % 5
    duck_label = rng.choice(["হাসের ডিম", "হাঁসের ডিম", "হাস"])
    white_label = rng.choice(["সাদা ডিম", "সাদা"])
    red_label = rng.choice(["লাল ডিম", "লাল"])

    t_q = bn_or_en(rng, total_qty)
    t_a = bn_or_en(rng, total_amt)
    d_q = bn_or_en(rng, duck_qty)
    d_a = bn_or_en(rng, duck_amt)
    w_q = bn_or_en(rng, white_qty)
    w_a = bn_or_en(rng, white_amt)
    r_r = bn_or_en(rng, red_rate)

    think = False
    c1 = f"call_{split}_{idx}_1"

    if variant == 0:
        user_txt = pref + rng.choice([
            f"আজকে সারাদিনে নগদ বিক্রি {t_q} টি ডিম করেছি, মোট {t_a} টাকা। তার মধ্যে {d_q} টি {duck_label} {d_a} টাকা, {white_label} {w_q} টি {w_a} টাকা আর বাকিগুলো {red_label}। আগে যেগুলো এড করেছি ওগুলা বাদ দিয়ে নিউ এড করো।",
            f"নগদ বিক্রি অ্যাড করো\nটোটাল : {t_q} টি {t_a} টাকা\n{white_label} : {w_q} টি {w_a} টাকা\n{duck_label} : {d_q} টি {d_a} টাকা\nবাকি গুলা {red_label} আর দিনের আগের গুলা বাদ দিয়া অ্যাড করে দিও।",
            f"Ajke cash sale total {total_qty} pcs {fmt_amt(total_amt)} taka: duck {duck_qty} pcs {fmt_amt(duck_amt)}, white {white_qty} pcs {fmt_amt(white_amt)}, baki gula lal dim. Purber entry bad diye add koro.",
        ])
        args = {
            "total_quantity": total_qty,
            "total_amount": float(total_amt),
            "known_items": [
                {"product": duck_label if "হাসের" in duck_label else "হাঁসের ডিম", "quantity": duck_qty, "total_price": float(duck_amt)},
                {"product": "সাদা ডিম", "quantity": white_qty, "total_price": float(white_amt)},
            ],
            "remainder_product": "লাল ডিম",
            "subtract_existing_today": True,
        }
        tool_resp = {
            "committed": True,
            "date": "2026-11-28",
            "customer_name": "নগদ বিক্রি",
            "subtract_existing_today": True,
            "new_items_added": [
                {"product_name": "হাঁসের ডিম", "quantity": float(delta_duck_q), "total_price": float(duck_amt - prev_duck_a)},
                {"product_name": "সাদা ডিম", "quantity": float(delta_white_q), "total_price": float(white_amt - prev_white_a)},
                {"product_name": "লাল ডিম", "quantity": float(delta_red_q), "total_price": float(red_amt - prev_red_a)},
            ],
            "sale": {"invoice_no": f"SL-{1000+idx:05d}", "grand_total": float(delta_grand), "paid_amount": float(delta_grand), "due_amount": 0.0, "payment_status": "paid"},
        }
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "add_cash_sale_remainder", args)]},
            {"role": "tool", "name": "add_cash_sale_remainder", "content": compact_json(tool_resp)},
            {"role": "assistant", "content": f"নগদ বিক্রি (ইনভয়েস {tool_resp['sale']['invoice_no']}) এন্ট্রি হয়েছে। বাকি ছিল লাল ডিম {delta_red_q} পিস; পূর্বের এন্ট্রি বাদ দিয়ে মোট {fmt_amt(delta_grand)} টাকা নগদে যোগ করা হয়েছে।"},
        ]
    elif variant == 1:
        user_txt = pref + f"আজকের নগদ বিক্রি মোট {t_q} টা ডিম — {d_q} টা {duck_label} {d_a} টাকা, {w_q} টা {white_label} {w_a} টাকা, আর বাকি লাল ডিম প্রতি পিস {r_r} টাকা করে। আগের এন্ট্রি বাদ দিয়ে এড করো।"
        args = {
            "total_quantity": total_qty,
            "known_items": [
                {"product": "হাঁসের ডিম", "quantity": duck_qty, "total_price": float(duck_amt)},
                {"product": "সাদা ডিম", "quantity": white_qty, "total_price": float(white_amt)},
            ],
            "remainder_product": "লাল ডিম",
            "remainder_unit_price": float(red_rate),
            "subtract_existing_today": True,
        }
        tool_resp = {
            "committed": True,
            "date": "2026-11-28",
            "customer_name": "নগদ বিক্রি",
            "new_items_added": [{"product_name": "লাল ডিম", "quantity": float(delta_red_q), "total_price": float(red_amt - prev_red_a)}],
            "sale": {"invoice_no": f"SL-{1200+idx:05d}", "grand_total": float(delta_grand), "paid_amount": float(delta_grand), "due_amount": 0.0},
        }
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "add_cash_sale_remainder", args)]},
            {"role": "tool", "name": "add_cash_sale_remainder", "content": compact_json(tool_resp)},
            {"role": "assistant", "content": f"নগদ বিক্রি ({tool_resp['sale']['invoice_no']}) সম্পন্ন হয়েছে: লাল ডিম দর {fmt_amt(red_rate)} টাকা ধরে অবশিষ্ট {delta_red_q} পিসসহ মোট {fmt_amt(delta_grand)} টাকা নগদে এন্ট্রি হয়েছে।"},
        ]
    elif variant == 2:
        think = True
        c2 = f"call_{split}_{idx}_2"
        user1 = pref + f"আজকে নগদ বিক্রি {t_q} পিস ডিম করেছি। তার মধ্যে {d_q} পিস হাঁসের ডিম {d_a} টাকা আর {w_q} পিস সাদা ডিম {w_a} টাকা, বাকিগুলা লাল ডিম আগে এড করা বাদ দিয়ে এন্ট্রি দাও।"
        args1 = {
            "total_quantity": total_qty,
            "known_items": [
                {"product": "হাঁসের ডিম", "quantity": duck_qty, "total_price": float(duck_amt)},
                {"product": "সাদা ডিম", "quantity": white_qty, "total_price": float(white_amt)},
            ],
            "remainder_product": "লাল ডিম",
            "subtract_existing_today": True,
        }
        resp1 = {
            "needs_clarification": True,
            "missing": "total_amount_or_remainder_rate",
            "computed_remainder_product": "লাল ডিম",
            "computed_remainder_quantity": float(red_qty),
            "message": f"লাল ডিম বাকি আছে {red_qty} পিস, কিন্তু এর মোট টাকা বা প্রতি পিস দর উল্লেখ করা হয়নি।",
        }
        args2 = {**args1, "total_amount": float(total_amt)}
        resp2 = {
            "committed": True,
            "date": "2026-11-28",
            "customer_name": "নগদ বিক্রি",
            "sale": {"invoice_no": f"SL-{1400+idx:05d}", "grand_total": float(delta_grand), "paid_amount": float(delta_grand), "due_amount": 0.0},
        }
        turns = [
            {"role": "user", "content": user1},
            {"role": "assistant", "reasoning_content": "ইউজারের মোট নগদ বিক্রি থেকে হাঁস ও সাদা ডিম বাদ দিলে লাল ডিমের সংখ্যা বের হবে, কিন্তু মোট টাকা বা লাল ডিমের দর দেওয়া নেই। আগে `add_cash_sale_remainder` কল করলে সঠিক অবশিষ্ট সংখ্যা পাওয়া যাবে ও ইউজারকে পরিষ্কারভাবে জিজ্ঞাসা করা যাবে।", "content": "", "tool_calls": [make_tool_call(c1, "add_cash_sale_remainder", args1)]},
            {"role": "tool", "name": "add_cash_sale_remainder", "content": compact_json(resp1)},
            {"role": "assistant", "reasoning_content": "বাকি লাল ডিমের সংখ্যা পাওয়া গেছে, এখন মোট বিক্রির টাকা বা প্রতি পিস দর জানতে চাইব।", "content": f"হিসাব অনুযায়ী আজকের মোট নগদ বিক্রিতে লাল ডিম আসছে {red_qty} পিস। এন্ট্রি করার জন্য অনুগ্রহ করে আজকের নগদ বিক্রির মোট টাকা অথবা লাল ডিম প্রতি পিস কত টাকা দর ধরব তা জানান।"},
            {"role": "user", "content": f"মোট বিক্রি {t_a} টাকা। এখন এন্ট্রি করে দাও।"},
            {"role": "assistant", "reasoning_content": "এখন মোট টাকা পাওয়া গেছে, তাই `total_amount` সহ `add_cash_sale_remainder` কল করছি।", "content": "", "tool_calls": [make_tool_call(c2, "add_cash_sale_remainder", args2)]},
            {"role": "tool", "name": "add_cash_sale_remainder", "content": compact_json(resp2)},
            {"role": "assistant", "content": f"হয়ে গেছে! ইনভয়েস {resp2['sale']['invoice_no']}-এ অবশিষ্ট নগদ বিক্রি {fmt_amt(delta_grand)} টাকা এন্ট্রি করা হয়েছে।"},
        ]
    elif variant == 3:
        think = idx % 2 == 0
        user_txt = pref + f"আগে এন্ট্রি না করে শুধু হিসাব করে দেখাও — আজ নগদ বিক্রি {t_q} টা ({t_a} টাকা), এর মধ্যে হাঁস {d_q} টা {d_a} টাকা, সাদা {w_q} টা {w_a} টাকা, বাকি লাল ডিম — আগের গুলা বাদে নতুন কয়টা বাকি আছে?"
        args = {
            "total_quantity": total_qty,
            "total_amount": float(total_amt),
            "known_items": [
                {"product": "হাঁসের ডিম", "quantity": duck_qty, "total_price": float(duck_amt)},
                {"product": "সাদা ডিম", "quantity": white_qty, "total_price": float(white_amt)},
            ],
            "remainder_product": "লাল ডিম",
            "subtract_existing_today": True,
            "dry_run": True,
        }
        resp = {
            "dry_run": True,
            "ready_to_commit": True,
            "date": "2026-11-28",
            "new_items_to_add": [
                {"product_name": "হাঁসের ডিম", "quantity": float(delta_duck_q), "total_price": float(duck_amt - prev_duck_a)},
                {"product_name": "সাদা ডিম", "quantity": float(delta_white_q), "total_price": float(white_amt - prev_white_a)},
                {"product_name": "লাল ডিম", "quantity": float(delta_red_q), "total_price": float(red_amt - prev_red_a)},
            ],
            "new_sale_grand_total": float(delta_grand),
        }
        turns = [{"role": "user", "content": user_txt}]
        a1: Dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "add_cash_sale_remainder", args)]}
        if think:
            a1["reasoning_content"] = "ইউজার সেভ না করে শুধু প্রিভিউ দেখতে চেয়েছেন, তাই `dry_run=true` দিয়ে `add_cash_sale_remainder` কল করছি।"
        turns += [
            a1,
            {"role": "tool", "name": "add_cash_sale_remainder", "content": compact_json(resp)},
            {"role": "assistant", "content": f"প্রিভিউ হিসাব (এখনো সেভ হয়নি): পূর্বের এন্ট্রি বাদ দিয়ে নতুন যোগ হবে হাঁসের ডিম {delta_duck_q} পিস, সাদা ডিম {delta_white_q} পিস ও লাল ডিম {delta_red_q} পিস — মোট {fmt_amt(delta_grand)} টাকা। কনফার্ম করলে এন্ট্রি করে দেবো।"},
        ]
    else:
        if idx % 2 == 0:
            user_txt = pref + f"গতকাল নগদ বিক্রি মোট {t_q} টা {t_a} টাকা — হাঁস {d_q} টা {d_a} টাকা, সাদা {w_q} টা {w_a} টাকা, বাকি লাল ডিম। আগেরটা বাদ দিয়ে এড করে দাও।"
            args = {
                "total_quantity": total_qty,
                "total_amount": float(total_amt),
                "known_items": [
                    {"product": "হাঁসের ডিম", "quantity": duck_qty, "total_price": float(duck_amt)},
                    {"product": "সাদা ডিম", "quantity": white_qty, "total_price": float(white_amt)},
                ],
                "remainder_product": "লাল ডিম",
                "date": "yesterday",
                "subtract_existing_today": True,
            }
            resp = {"committed": True, "date": "2026-11-27", "sale": {"invoice_no": f"SL-{1600+idx:05d}", "grand_total": float(delta_grand), "paid_amount": float(delta_grand), "due_amount": 0.0}}
            reply = f"গতকালের (2026-11-27) নগদ বিক্রি {resp['sale']['invoice_no']} এন্ট্রি হয়েছে (মোট {fmt_amt(delta_grand)} টাকা পরিশোধিত)।"
        else:
            user_txt = pref + f"নগদ বিক্রি মোট {t_q} পিস ({t_a} টাকা) — হাঁস {d_q} ({d_a} টাকা), সাদা {w_q} ({w_a} টাকা), বাকি লাল ডিম মিলিয়ে দেখো বাকি থাকলে এড করো।"
            args = {
                "total_quantity": total_qty,
                "total_amount": float(total_amt),
                "known_items": [
                    {"product": "হাঁসের ডিম", "quantity": duck_qty, "total_price": float(duck_amt)},
                    {"product": "সাদা ডিম", "quantity": white_qty, "total_price": float(white_amt)},
                ],
                "remainder_product": "লাল ডিম",
                "subtract_existing_today": True,
            }
            resp = {"already_up_to_date": True, "date": "2026-11-28", "customer_name": "নগদ বিক্রি", "message": "আজকের নগদ বিক্রি আগেই সম্পূর্ণ এন্ট্রি করা আছে, নতুন কোনো অবশিষ্ট পিস বাকি নেই।"}
            reply = "আজকের নগদ বিক্রি আগেই সম্পূর্ণ এন্ট্রি করা আছে, নতুন কোনো অবশিষ্ট ডিম বাকি নেই।"
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "add_cash_sale_remainder", args)]},
            {"role": "tool", "name": "add_cash_sale_remainder", "content": compact_json(resp)},
            {"role": "assistant", "content": reply},
        ]

    return make_record(f"{split}_rem_{idx}", "cash_sale_remainder", sys_p, turns, enable_thinking=think)


def _gen_create_sale(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    cname, _, cpage = rng.choice(cfg["customers"])
    prod = rng.choice(["লাল ডিম", "সাদা ডিম", "হাঁসের ডিম"])
    qty = rng.choice([100, 150, 200, 300, 500, 750, 1000, 1200])
    rate = Decimal(rng.choice(["10.0", "10.5", "11.0", "11.5", "12.0", "13.5"]))
    total_amt = (Decimal(qty) * rate).quantize(Decimal("0.01"))
    use_page = rng.random() < 0.35
    if use_page:
        page_pref = rng.choice(["পৃষ্ঠা ", "পেজ ", "page ", "#"])
        cust_ref = f"{page_pref}{to_bn_digits(cpage) if 'পৃ' in page_pref or 'পে' in page_pref else cpage}"
    else:
        cust_ref = cname

    q_txt = bn_or_en(rng, qty)
    r_txt = bn_or_en(rng, rate)
    t_txt = bn_or_en(rng, total_amt)
    c1 = f"call_{split}_{idx}_1"
    variant = idx % 6
    think = False

    if variant == 0:
        user_txt = rng.choice([
            f"{cust_ref} আজকে {q_txt} টি {prod} নিয়েছে {t_txt} টাকা টোটাল, পুরোটা বাকি।",
            f"{cust_ref} {q_txt} টা {prod} নিল মোট {t_txt} টাকা, এন্ট্রি করে দিও।",
            f"{cust_ref} ajke {qty} ta {prod} nise {fmt_amt(total_amt)} taka total.",
        ])
        args = {
            "customer": cust_ref,
            "paid_amount": 0.0,
            "items": [{"product": prod, "quantity": qty, "total_price": float(total_amt)}],
        }
        resp = {"sale": {"invoice_no": f"SL-{2000+idx:05d}", "customer_name": cname, "grand_total": float(total_amt), "paid_amount": 0.0, "due_amount": float(total_amt), "payment_status": "unpaid", "items": [{"product_name": prod, "quantity": qty, "unit_price": float(rate), "total_price": float(total_amt), "pricing_mode": "total_price"}]}}
        reply = f"{cname}-এর নামে {prod} {qty} পিস (মোট {fmt_amt(total_amt)} টাকা, প্রতি পিস {fmt_amt(rate)} টাকা) বাকি সেল ({resp['sale']['invoice_no']}) এন্ট্রি হয়েছে।"
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "create_sale", args)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp)},
            {"role": "assistant", "content": reply},
        ]
    elif variant == 1:
        is_cash = idx % 2 == 0
        if is_cash:
            user_txt = f"{cust_ref} আজকে {q_txt} টি {prod} নিয়েছে {r_txt} টাকা করে, পুরো টাকা নগদ দিয়ে দিয়েছে।"
            args = {"customer": cust_ref, "pay_full": True, "items": [{"product": prod, "quantity": qty, "unit_price": float(rate)}]}
            resp = {"sale": {"invoice_no": f"SL-{2200+idx:05d}", "customer_name": cname, "grand_total": float(total_amt), "paid_amount": float(total_amt), "due_amount": 0.0, "payment_status": "paid"}}
            reply = f"{cname}-এর নগদ সেল ({resp['sale']['invoice_no']}) এন্ট্রি হয়েছে: {prod} {qty} পিস × {fmt_amt(rate)} টাকা = {fmt_amt(total_amt)} টাকা (সম্পূর্ণ পরিশোধিত)।"
        else:
            user_txt = f"{cust_ref} আজকে {q_txt} টি {prod} নিছে {r_txt} টাকা দরে বাকিতে এড করে দিও।"
            args = {"customer": cust_ref, "paid_amount": 0.0, "items": [{"product": prod, "quantity": qty, "unit_price": float(rate)}]}
            resp = {"sale": {"invoice_no": f"SL-{2200+idx:05d}", "customer_name": cname, "grand_total": float(total_amt), "paid_amount": 0.0, "due_amount": float(total_amt), "payment_status": "unpaid"}}
            reply = f"{cname}-এর বাকি সেল ({resp['sale']['invoice_no']}) এন্ট্রি হয়েছে: {prod} {qty} পিস × {fmt_amt(rate)} টাকা = {fmt_amt(total_amt)} টাকা (বাকি)।"
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "create_sale", args)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp)},
            {"role": "assistant", "content": reply},
        ]
    elif variant == 2:
        part = (total_amt / Decimal("2")).quantize(Decimal("0.01"))
        due = (total_amt - part).quantize(Decimal("0.01"))
        d_raw = rng.choice(["গতকাল", rng.choice(cfg["dates"])])
        d_norm = "yesterday" if d_raw == "গতকাল" else d_raw
        user_txt = f"{cust_ref} {d_raw} {q_txt} টা {prod} নিছিল {t_txt} টাকা টোটাল, তার মধ্যে {bn_or_en(rng, part)} টাকা নগদ দিছে আর বাকিটা বাকি রাখছে।"
        args = {"customer": cust_ref, "date": d_norm, "paid_amount": float(part), "items": [{"product": prod, "quantity": qty, "total_price": float(total_amt)}]}
        resp = {"sale": {"invoice_no": f"SL-{2400+idx:05d}", "customer_name": cname, "grand_total": float(total_amt), "paid_amount": float(part), "due_amount": float(due), "payment_status": "partial"}}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "create_sale", args)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp)},
            {"role": "assistant", "content": f"{d_raw}-এর সেল ({resp['sale']['invoice_no']}) {cname}-এর নামে এন্ট্রি হয়েছে: মোট {fmt_amt(total_amt)} টাকা, জমা {fmt_amt(part)} টাকা, বাকি {fmt_amt(due)} টাকা।"},
        ]
    elif variant == 3:
        think = True
        q2 = rng.choice([50, 100, 150])
        r2 = Decimal("10.0")
        a2 = Decimal(q2) * r2
        gt = total_amt + a2
        p2 = "সাদা ডিম" if prod != "সাদা ডিম" else "হাঁসের ডিম"
        user_txt = f"{cust_ref} আজকে {q_txt} টা {prod} ({r_txt} টাকা দরে) আর {bn_or_en(rng, q2)} টা {p2} মোট {bn_or_en(rng, a2)} টাকায় নিয়েছে, পুরোটা নগদে পরিশোধ।"
        args = {
            "customer": cust_ref,
            "pay_full": True,
            "items": [
                {"product": prod, "quantity": qty, "unit_price": float(rate)},
                {"product": p2, "quantity": q2, "total_price": float(a2)},
            ],
        }
        resp = {"sale": {"invoice_no": f"SL-{2600+idx:05d}", "customer_name": cname, "grand_total": float(gt), "paid_amount": float(gt), "due_amount": 0.0, "payment_status": "paid"}}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "reasoning_content": f"প্রথম আইটেম ({prod}) দর অনুযায়ী `unit_price` ও দ্বিতীয় আইটেম ({p2}) মোট টাকা অনুযায়ী `total_price` সহ `pay_full=true` দিয়ে `create_sale` কল করছি।", "content": "", "tool_calls": [make_tool_call(c1, "create_sale", args)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp)},
            {"role": "assistant", "content": f"{cname}-এর ২ আইটেমের নগদ ইনভয়েস ({resp['sale']['invoice_no']}) সম্পন্ন হয়েছে: মোট {fmt_amt(gt)} টাকা পরিশোধিত।"},
        ]
    elif variant == 4:
        think = True
        c2 = f"call_{split}_{idx}_2"
        ambig_prefix = cname.split()[0]
        alt_name = f"{ambig_prefix} ভ্যারাইটিজ"
        alt_page = str(int(cpage) + 2)
        user1 = f"{ambig_prefix} আজকে {q_txt} টা {prod} নিছে {r_txt} টাকা করে, বাকি।"
        args1 = {"customer": ambig_prefix, "paid_amount": 0.0, "items": [{"product": prod, "quantity": qty, "unit_price": float(rate)}]}
        resp1 = {
            "error_type": "ambiguous",
            "entity_type": "customer",
            "query": ambig_prefix,
            "message": "Multiple active customers matched.",
            "candidates": [
                {"id": "id1", "name": cname, "physical_page_number": cpage},
                {"id": "id2", "name": alt_name, "physical_page_number": alt_page},
            ],
        }
        args2 = {"customer": f"পৃষ্ঠা {cpage}", "paid_amount": 0.0, "items": [{"product": prod, "quantity": qty, "unit_price": float(rate)}]}
        resp2 = {"sale": {"invoice_no": f"SL-{2800+idx:05d}", "customer_name": cname, "grand_total": float(total_amt), "paid_amount": 0.0, "due_amount": float(total_amt)}}
        turns = [
            {"role": "user", "content": user1},
            {"role": "assistant", "content": "", "reasoning_content": f"`create_sale` কল করে কাস্টমার '{ambig_prefix}' যাচাই করছি।", "tool_calls": [make_tool_call(c1, "create_sale", args1)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp1)},
            {"role": "assistant", "reasoning_content": "একাধিক কাস্টমার মিলেছে, তাই ইউজারকে পেজ নম্বর বা পুরো নাম জিজ্ঞাসা করছি।", "content": f"'{ambig_prefix}' নামে একাধিক কাস্টমার পাওয়া গেছে: ১) {cname} (পৃষ্ঠা {cpage}) ও ২) {alt_name} (পৃষ্ঠা {alt_page})। কোন কাস্টমারের নামে এন্ট্রি দেব?"},
            {"role": "user", "content": f"পৃষ্ঠা {to_bn_digits(cpage)}"},
            {"role": "assistant", "reasoning_content": f"ইউজার পৃষ্ঠা {cpage} ({cname}) নিশ্চিত করেছেন, এখন `create_sale` আবার কল করছি।", "content": "", "tool_calls": [make_tool_call(c2, "create_sale", args2)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp2)},
            {"role": "assistant", "content": f"{cname} (পৃষ্ঠা {cpage})-এর নামে ইনভয়েস {resp2['sale']['invoice_no']} ({fmt_amt(total_amt)} টাকা বাকি) এন্ট্রি করা হয়েছে।"},
        ]
    else:
        d_sel = rng.choice(cfg["dates"])
        user_txt = f"{d_sel} তারিখে {cust_ref}-কে {q_txt} পিস {prod} দিছিলাম {t_txt} টাকা মোট, পুরোটা নগদ পরিশোধ।"
        args = {"customer": cust_ref, "date": d_sel, "pay_full": True, "items": [{"product": prod, "quantity": qty, "total_price": float(total_amt)}]}
        resp = {"sale": {"invoice_no": f"SL-{2900+idx:05d}", "customer_name": cname, "grand_total": float(total_amt), "paid_amount": float(total_amt), "due_amount": 0.0}}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "create_sale", args)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(resp)},
            {"role": "assistant", "content": f"{d_sel} তারিখের সেল ({resp['sale']['invoice_no']}) {cname}-এর নামে {fmt_amt(total_amt)} টাকা নগদে এন্ট্রি হয়েছে।"},
        ]
    return make_record(f"{split}_sale_{idx}", "create_sale", sys_p, turns, enable_thinking=think)


def _gen_collection_or_list(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    cname, _, cpage = rng.choice(cfg["customers"])
    amt = float(rng.randint(cfg["amt_min"], cfg["amt_max"]) // 50 * 50)
    new_due = rng.choice([0.0, 1200.0, 4500.0])
    use_page = rng.random() < 0.3
    cust_ref = f"পেজ {to_bn_digits(cpage)}" if use_page else cname
    pm_raw, pm_canon = rng.choice([("নগদ", "cash"), ("বিকাশ", "mobile_wallet"), ("cash", "cash"), ("ব্যাংক", "bank_transfer")])
    c1 = f"call_{split}_{idx}_1"
    variant = idx % 5
    think = False

    if variant == 0:
        user_txt = pref + rng.choice([
            f"{cust_ref} আজকে {bn_or_en(rng, amt)} টাকা দিয়েছে এড করে দিও।",
            f"{cust_ref} থেকে {pm_raw} {bn_or_en(rng, amt)} টাকা কালেকশন নিলাম।",
        ])
        args = {"customer": cust_ref, "amount": amt, "payment_method": pm_raw, "date": "today"}
        resp = {"collection": {"collection_no": f"COL-{3000+idx:05d}", "customer_name": cname, "amount": amt, "payment_method": pm_canon, "new_due_balance": new_due}}
        reply = f"{cname}-এর {fmt_amt(amt)} টাকা কালেকশন ({resp['collection']['collection_no']}, {pm_canon}) এন্ট্রি হয়েছে। বর্তমান বাকি {fmt_amt(new_due)} টাকা।"
    elif variant == 1:
        d_raw = rng.choice(["গতকাল", "yesterday", to_bn_digits(rng.choice(cfg["dates"]))])
        d_arg = "yesterday" if d_raw in ("গতকাল", "yesterday") else d_raw
        user_txt = pref + f"{cust_ref} থেকে {d_raw} {bn_or_en(rng, amt)} টাকা পেয়েছিলাম, অ্যাড করে দিও।"
        args = {"customer": cust_ref, "amount": amt, "payment_method": "নগদ", "date": d_arg}
        resp = {"collection": {"collection_no": f"COL-{3100+idx:05d}", "customer_name": cname, "amount": amt, "payment_method": "cash", "new_due_balance": new_due}}
        reply = f"{d_raw}-এর তারিখ দিয়ে {cname}-এর {fmt_amt(amt)} টাকা কালেকশন ({resp['collection']['collection_no']}) এন্ট্রি হয়েছে। বর্তমান বাকি {fmt_amt(new_due)} টাকা।"
    elif variant == 2:
        user_txt = pref + f"{cust_ref} আজকে তার সব বাকি টাকা {pm_raw} দিয়ে পরিশোধ করে দিয়েছে।"
        args = {"customer": cust_ref, "pay_full_due": True, "payment_method": pm_raw, "date": "today"}
        resp = {"collection": {"collection_no": f"COL-{3200+idx:05d}", "customer_name": cname, "amount": amt, "payment_method": pm_canon, "new_due_balance": 0.0}}
        reply = f"{cname}-এর সম্পূর্ণ বাকি {fmt_amt(amt)} টাকা ({resp['collection']['collection_no']}, {pm_canon}) আদায় হয়েছে; বর্তমান বাকি ০ টাকা।"
    elif variant == 3:
        d_sel = rng.choice(cfg["dates"])
        d_ask, d_arg = rng.choice([("আজকে", "today"), ("গতকাল", "yesterday"), (d_sel, d_sel)])
        c_other, _, _ = cfg["customers"][(cfg["customers"].index((cname, _, cpage)) + 1) % len(cfg["customers"])]
        a2 = 3500.0
        tot = amt + a2
        user_txt = pref + rng.choice([
            f"{d_ask} টোটাল কত টাকা কালেকশন পেলাম ({cname} সহ)?",
            f"{d_ask} কে কত টাকা দিয়েছে লিস্ট দাও ({c_other} দের হিসাবসহ)।",
            f"{d_arg} er total collection koto holo ar ke koto taka dise ({cname})?",
        ])
        args = {"date": d_arg, "size": 50}
        resp = {
            "total": 2,
            "total_amount": tot,
            "cash_total": amt,
            "non_cash_total": a2,
            "items": [
                {"customer_name": cname, "amount": amt, "payment_method": "cash"},
                {"customer_name": c_other, "amount": a2, "payment_method": "mobile_wallet"},
            ],
        }
        reply = f"{d_ask} মোট কালেকশন হয়েছে {fmt_amt(tot)} টাকা (নগদ {fmt_amt(amt)}, অন্যান্য {fmt_amt(a2)}):\n- {cname}: {fmt_amt(amt)} টাকা (cash)\n- {c_other}: {fmt_amt(a2)} টাকা (mobile_wallet)"
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "list_collections", args)]},
            {"role": "tool", "name": "list_collections", "content": compact_json(resp)},
            {"role": "assistant", "content": reply},
        ]
        return make_record(f"{split}_col_{idx}", "list_collections", sys_p, turns, enable_thinking=False)
    else:
        d_sel = rng.choice(cfg["dates"])
        d_ask, d_arg = rng.choice([("আজকে", "today"), ("গতকাল", "yesterday"), (d_sel, d_sel)])
        user_txt = pref + f"{d_ask} {cust_ref}-এর কাছে কী কী সেল হয়েছে আর কত টাকা বাকি আছে দেখাও।"
        args = {"customer": cust_ref, "date": d_arg, "size": 20}
        resp = {"total": 1, "total_grand_total": 5500.0, "total_paid": 2000.0, "total_due": 3500.0, "items": [{"invoice_no": f"SL-{4000+idx:05d}", "customer_name": cname, "grand_total": 5500.0, "paid_amount": 2000.0, "due_amount": 3500.0}]}
        reply = f"{d_ask} {cname}-এর ১টি সেল পাওয়া গেছে (মোট ৫৫০০ টাকা, জমা ২০০০ টাকা, বাকি ৩৫০০ টাকা)।"
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "list_sales", args)]},
            {"role": "tool", "name": "list_sales", "content": compact_json(resp)},
            {"role": "assistant", "content": reply},
        ]
        return make_record(f"{split}_ls_{idx}", "list_sales", sys_p, turns, enable_thinking=False)

    turns = [
        {"role": "user", "content": user_txt},
        {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "create_collection", args)]},
        {"role": "tool", "name": "create_collection", "content": compact_json(resp)},
        {"role": "assistant", "content": reply},
    ]
    return make_record(f"{split}_col_{idx}", "create_collection", sys_p, turns, enable_thinking=think)


def _gen_cash_out_and_audit(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    cname, _, cpage = rng.choice(cfg["customers"])
    amt = float(rng.randint(cfg["amt_min"], cfg["amt_max"]) // 100 * 100)
    c1 = f"call_{split}_{idx}_1"
    variant = idx % 5
    think = variant == 4

    if variant == 0:
        user_txt = pref + rng.choice([
            f"{cname}-এর {bn_or_en(rng, amt)} টাকা আজকে যেটা দিয়েছে ওটা ক্যাশ আউট করে দাও।",
            f"{cname} ajke je {fmt_amt(amt)} taka dise ota boss er kache cash out kore dao.",
        ])
        args = {"source_type": "customer_collection", "customer": cname, "amount": amt, "date": "today"}
        reason = f"{cname} এর {fmt_amt(amt)} টাকা জমা"
        resp = {"cash_out": {"cash_out_no": f"CO-{5000+idx:05d}", "amount": amt, "reason": reason}}
        reply = f"ক্যাশ আউট ({resp['cash_out']['cash_out_no']}) সম্পন্ন হয়েছে: {fmt_amt(amt)} টাকা (কারণ: '{reason}')।"
        tname = "create_cash_out"
    elif variant == 1:
        cust_ref = f"পৃষ্ঠা {to_bn_digits(cpage)}"
        user_txt = pref + f"{cust_ref} আজকে যে টাকা কালেকশন দিয়েছে পুরোটাই ক্যাশ আউট করে দাও।"
        args = {"source_type": "customer_collection", "customer": cust_ref, "date": "today"}
        reason = f"{cname} এর {fmt_amt(amt)} টাকা জমা"
        resp = {"cash_out": {"cash_out_no": f"CO-{5100+idx:05d}", "amount": amt, "reason": reason}}
        reply = f"{cname}-এর আজকের কালেকশন {fmt_amt(amt)} টাকা ক্যাশ আউট ({resp['cash_out']['cash_out_no']}) করা হয়েছে (কারণ: '{reason}')।"
        tname = "create_cash_out"
    elif variant == 2:
        user_txt = pref + rng.choice([
            f"{bn_or_en(rng, amt)} টাকা ক্যাশ আউট করে দাও নগদ বিক্রির।",
            f"নগদ বিক্রি থেকে {bn_or_en(rng, amt)} টাকা বসের কাছে জমা / ক্যাশ আউট দাও।",
        ])
        args = {"source_type": "cash_sale", "amount": amt, "date": "today"}
        resp = {"cash_out": {"cash_out_no": f"CO-{5200+idx:05d}", "amount": amt, "reason": "নগদ বিক্রি এর টাকা জমা"}}
        reply = f"নগদ বিক্রি বাবদ {fmt_amt(amt)} টাকা ক্যাশ আউট ({resp['cash_out']['cash_out_no']}) করা হয়েছে (কারণ: 'নগদ বিক্রি এর টাকা জমা')।"
        tname = "create_cash_out"
    elif variant == 3:
        d_sel = rng.choice(["today", rng.choice(cfg["dates"])])
        d_disp = "আজ" if d_sel == "today" else d_sel
        user_txt = pref + f"{d_disp} বসকে {bn_or_en(rng, amt)} টাকা দিলাম, বসের নামে ক্যাশ আউট এন্ট্রি দাও।"
        args = {"source_type": "other", "amount": amt, "reason": "মালিককে টাকা জমা", "date": d_sel}
        resp = {"cash_out": {"cash_out_no": f"CO-{5300+idx:05d}", "amount": amt, "reason": "মালিককে টাকা জমা"}}
        reply = f"{fmt_amt(amt)} টাকা ক্যাশ আউট ({resp['cash_out']['cash_out_no']}) এন্ট্রি হয়েছে (কারণ: 'মালিককে টাকা জমা')।"
        tname = "create_cash_out"
    else:
        c_other, _, _ = cfg["customers"][(cfg["customers"].index((cname, _, cpage)) + 1) % len(cfg["customers"])]
        d_sel = rng.choice(["today", "yesterday", rng.choice(cfg["dates"])])
        d_disp = "আজকে" if d_sel == "today" else ("গতকাল" if d_sel == "yesterday" else d_sel)
        user_txt = pref + rng.choice([
            f"{d_disp} যাদের যাদের কালেকশন এসেছে ({cname} বা {c_other}) তাদের কার কার ক্যাশ আউট হয়েছে আর কার কার হয় নাই সুন্দর করে লিখে দাও।",
            f"{d_disp} কালেকশন বনাম ক্যাশ আউট স্ট্যাটাস দেখাও ({cname} দেরটা সহ)।",
            f"{d_sel} jader collection asche tader kar kar cash out hoise ar kar pending ase dekhao ({c_other}).",
        ])
        args = {"date": d_sel}
        resp = {
            "date": "2026-11-28" if d_sel == "today" else ("2026-11-27" if d_sel == "yesterday" else d_sel),
            "summary": {"customers_collected_count": 2, "cashed_out_count": 1, "partially_cashed_out_count": 0, "not_cashed_out_count": 1, "total_collected": amt + 3000.0, "total_cashed_out_from_collections": amt, "total_pending_cash_out": 3000.0},
            "cashed_out": [{"customer_name": cname, "collected_amount": amt, "cashed_out_amount": amt, "pending_amount": 0.0}],
            "partially_cashed_out": [],
            "not_cashed_out": [{"customer_name": c_other, "collected_amount": 3000.0, "cashed_out_amount": 0.0, "pending_amount": 3000.0}],
            "other_cash_outs": [],
        }
        reply = f"{d_disp}-এর কালেকশন ও ক্যাশ আউট অবস্থা (মোট কালেকশন {fmt_amt(amt+3000)} টাকা):\n- **ক্যাশ আউট হয়েছে:** {cname} ({fmt_amt(amt)} টাকা)\n- **ক্যাশ আউট হয়নি:** {c_other} (৩০০০ টাকা বাকি আছে)"
        tname = "get_collection_cash_out_status"

    turns = [{"role": "user", "content": user_txt}]
    a1: Dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, tname, args)]}
    if think:
        a1["reasoning_content"] = "ইউজার কোন কোন কালেকশন ক্যাশ আউট হয়েছে আর কোনটি বাকি তা জানতে চেয়েছেন; `get_collection_cash_out_status` কল করছি।"
    turns += [
        a1,
        {"role": "tool", "name": tname, "content": compact_json(resp)},
        {"role": "assistant", "content": reply},
    ]
    return make_record(f"{split}_co_{idx}", tname, sys_p, turns, enable_thinking=think)


def _gen_expense(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    amt = float(cfg["exp_amt_base"] + rng.randint(5, 290))
    a_txt = bn_or_en(rng, amt)
    c1 = f"call_{split}_{idx}_1"
    variant = idx % 5
    think = False

    if variant == 0:
        item = rng.choice(cfg["exp_shop_items"])
        user_txt = pref + f"আজকে দোকানের জন্য {item} হয়েছে {a_txt} টাকা।"
        args = {"category": "দোকান খরচ", "amount": amt, "description": item, "date": "today"}
        resp = {"expense": {"voucher_no": f"EXP-{6000+idx:05d}", "amount": amt, "category_name": "দোকান খরচ", "description": item}}
        reply = f"'দোকান খরচ' ক্যাটাগরিতে {fmt_amt(amt)} টাকা ({item}, ভাউচার {resp['expense']['voucher_no']}) এন্ট্রি হয়েছে।"
    elif variant == 1:
        item = rng.choice(cfg["exp_rent_items"])
        user_txt = pref + f"আজ {item} বাবদ {a_txt} টাকা দিয়েছি।"
        args = {"category": "ভাড়া", "amount": amt, "description": item, "date": "today"}
        resp = {"expense": {"voucher_no": f"EXP-{6100+idx:05d}", "amount": amt, "category_name": "ভাড়া", "description": item}}
        reply = f"'ভাড়া' ক্যাটাগরিতে {fmt_amt(amt)} টাকা ({item}, ভাউচার {resp['expense']['voucher_no']}) এন্ট্রি হয়েছে।"
    elif variant == 2:
        if idx % 2 == 0:
            custom_cat, custom_desc = rng.choice(cfg["exp_custom_cats"])
            user_txt = pref + f"{custom_desc} বাবদ {a_txt} টাকা খরচ হলো, এটা এড করে দিও {custom_cat} ক্যাটাগরিতে।"
            args = {"category": custom_cat, "amount": amt, "description": custom_desc, "date": "today"}
            cat_out, desc_out = custom_cat, custom_desc
        else:
            person = rng.choice(cfg["exp_people"])
            user_txt = pref + f"আজকে {person} ট্রে ভাড়ার জন্য {a_txt} টাকা দিয়েছি, ট্রে ভাড়া ক্যাটাগরিতে লিখে দিও আর কারণে {person} ট্রে ভাড়া দিও।"
            desc_out = f"{person} ট্রে ভাড়া"
            args = {"category": "ট্রে ভাড়া", "amount": amt, "description": desc_out, "date": "today"}
            cat_out = "ট্রে ভাড়া"
        resp = {"expense": {"voucher_no": f"EXP-{6200+idx:05d}", "amount": amt, "category_name": cat_out, "description": desc_out}}
        reply = f"'{cat_out}' ক্যাটাগরিতে {fmt_amt(amt)} টাকা (কারণ: {desc_out}, ভাউচার {resp['expense']['voucher_no']}) এন্ট্রি হয়েছে।"
    elif variant == 3:
        c2 = f"call_{split}_{idx}_2"
        item = rng.choice(cfg["exp_unknown_items"])
        user1 = pref + f"আজ {item} বাবদ {a_txt} টাকা খরচ হইছে।"
        args1 = {"category": item, "amount": amt, "description": item, "date": "today"}
        resp1 = {"error_type": "not_found", "entity_type": "expense_category", "query": item, "candidates": [{"id": "c1", "name": "দোকান খরচ"}, {"id": "c2", "name": "ভাড়া"}, {"id": "c3", "name": "Transport"}]}
        args2 = {"category": "দোকান খরচ", "amount": amt, "description": item, "date": "today"}
        resp2 = {"expense": {"voucher_no": f"EXP-{6300+idx:05d}", "amount": amt, "category_name": "দোকান খরচ", "description": item}}
        turns = [
            {"role": "user", "content": user1},
            {"role": "assistant", "reasoning_content": "এক্সপেন্স এড করার চেষ্টা করছি; ক্যাটাগরি ম্যাচ না হলে ব্যাকএন্ড ক্যান্ডিডেট ক্যাটাগরি দেবে।", "content": "", "tool_calls": [make_tool_call(c1, "create_expense", args1)]},
            {"role": "tool", "name": "create_expense", "content": compact_json(resp1)},
            {"role": "assistant", "reasoning_content": "সঠিক ক্যাটাগরি খুঁজে পাওয়া যায়নি, ইউজারকে ক্যান্ডিডেট লিস্ট থেকে বেছে নিতে বলছি।", "content": "এই নামে কোনো খরচ ক্যাটাগরি পাওয়া যায়নি। উপলব্ধ ক্যাটাগরিগুলো হলো: `দোকান খরচ`, `ভাড়া`, `Transport`। কোন ক্যাটাগরিতে এন্ট্রি দেবো?"},
            {"role": "user", "content": "দোকান খরচ ক্যাটাগরিতে দাও।"},
            {"role": "assistant", "reasoning_content": "ইউজার `দোকান খরচ` ক্যাটাগরি নির্বাচন করেছেন, এখন `create_expense` কল করছি।", "content": "", "tool_calls": [make_tool_call(c2, "create_expense", args2)]},
            {"role": "tool", "name": "create_expense", "content": compact_json(resp2)},
            {"role": "assistant", "content": f"'দোকান খরচ' ক্যাটাগরিতে {fmt_amt(amt)} টাকা ({item}) এন্ট্রি করা হয়েছে।"},
        ]
        return make_record(f"{split}_exp_{idx}", "create_expense_recovery", sys_p, turns, enable_thinking=True)
    else:
        d_sel = rng.choice(cfg["dates"])
        d_ask, d_arg = rng.choice([("আজকে", "today"), ("গতকাল", "yesterday"), (d_sel, d_sel)])
        user_txt = pref + rng.choice([
            f"{d_ask} সারাদিন কত টাকা খরচ হলো কোথায় কী কী?",
            f"{d_ask} খরচের হিসাব ক্যাটাগরি অনুযায়ী দেখাও।",
        ])
        args = {"date": d_arg, "size": 50}
        resp = {"total": 2, "total_amount": amt + 200.0, "by_category": [{"category_name": "দোকান খরচ", "count": 1, "total_amount": 200.0}, {"category_name": "ভাড়া", "count": 1, "total_amount": amt}], "items": [{"category_name": "দোকান খরচ", "amount": 200.0, "description": "পলি কাগজ"}, {"category_name": "ভাড়া", "amount": amt, "description": "ভ্যান ভাড়া"}]}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "list_expenses", args)]},
            {"role": "tool", "name": "list_expenses", "content": compact_json(resp)},
            {"role": "assistant", "content": f"{d_ask} মোট খরচ হয়েছে {fmt_amt(amt+200)} টাকা:\n- দোকান খরচ: ২০০ টাকা (পলি কাগজ)\n- ভাড়া: {fmt_amt(amt)} টাকা (ভ্যান ভাড়া)"},
        ]
        return make_record(f"{split}_lexp_{idx}", "list_expenses", sys_p, turns, enable_thinking=False)

    turns = [
        {"role": "user", "content": user_txt},
        {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, "create_expense", args)]},
        {"role": "tool", "name": "create_expense", "content": compact_json(resp)},
        {"role": "assistant", "content": reply},
    ]
    return make_record(f"{split}_exp_{idx}", "create_expense", sys_p, turns, enable_thinking=think)


def _gen_reports_and_reads(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    cname, _, cpage = rng.choice(cfg["customers"])
    d_sel = rng.choice(cfg["dates"])
    d_ask_pair = rng.choice([("আজকের", "today"), ("গতকালকের", "yesterday"), (d_sel, d_sel)])
    d_ask, d_arg = d_ask_pair
    c1 = f"call_{split}_{idx}_1"
    variant = idx % 6
    think = False

    if variant == 0:
        user_txt = pref + f"{d_ask} সারাদিনের সামারি বল — মোট বিক্রি, কালেকশন, খরচ, ক্যাশ আউট ও হাতে কত টাকা আছে দাও।"
        args = {"date": d_arg}
        out_date = "2026-11-28" if d_arg == "today" else ("2026-11-27" if d_arg == "yesterday" else d_arg)
        resp = {
            "date": out_date,
            "sales": {"count": 5, "grand_total": 45000.0, "cash_paid": 30000.0, "due_created": 15000.0},
            "collections": {"count": 2, "total_amount": 8000.0},
            "expenses": {"count": 2, "total_amount": 530.0},
            "cash_outs": {"count": 1, "total_amount": 10000.0},
            "cash_book": {"cash_in_hand": 27470.0},
        }
        reply = f"{d_ask} ({resp['date']}) সামারি:\n- মোট বিক্রি: ৪৫,০০০ টাকা (নগদ ৩০,০০০, বাকি ১৫,০০০)\n- কালেকশন: ৮,০০০ টাকা\n- খরচ: ৫৩০ টাকা\n- ক্যাশ আউট: ১০,০০০ টাকা\n- হাতে নগদ (Cash in Hand): ২৭,৪৭০ টাকা"
        tname = "get_daily_summary"
    elif variant == 1:
        user_txt = pref + rng.choice([
            f"{d_ask} ক্যাশ রিপোর্ট দাও (ক্যাশবুক না)।",
            f"Give me {d_arg} Daily Cash Report.",
        ])
        args = {"date": d_arg}
        out_date = "2026-11-28" if d_arg == "today" else ("2026-11-27" if d_arg == "yesterday" else d_arg)
        resp = {"target_date": out_date, "cash_sales_amount": 25000.0, "customer_collections_amount": 12000.0, "total_cash_in": 37000.0, "expenses_amount": 600.0, "cash_out_amount": 15000.0, "total_cash_out": 15600.0, "remaining_cash": 21400.0}
        reply = f"{d_ask} Daily Cash Report ({resp['target_date']}):\n- ক্যাশ বিক্রি: ২৫,০০০ টাকা + কালেকশন: ১২,০০০ টাকা = মোট ক্যাশ ইন: ৩৭,০০০ টাকা\n- খরচ: ৬০০ টাকা + ক্যাশ আউট: ১৫,০০০ টাকা = মোট ক্যাশ আউট: ১৫,৬০০ টাকা\n- অবশিষ্ট ক্যাশ: ২১,৪০০ টাকা"
        tname = "get_daily_cash_report"
    elif variant == 2:
        user_txt = pref + f"{d_ask} ক্যাশবুক চেক করে বলো হাতে কত ক্যাশ আছে?"
        args = {"date": d_arg}
        out_date = "2026-11-28" if d_arg == "today" else ("2026-11-27" if d_arg == "yesterday" else d_arg)
        resp = {"date": out_date, "today_cash_received": 38000.0, "today_cash_expense": 500.0, "today_cash_out": 12000.0, "cash_in_hand": 25500.0}
        reply = f"{d_ask} ক্যাশবুক ({resp['date']}): ক্যাশ রিসিভড ৩৮,০০০ টাকা, খরচ ৫০০ টাকা, ক্যাশ আউট ১২,০০০ টাকা — বর্তমান Cash in Hand ২৫,৫০০ টাকা।"
        tname = "get_cash_book"
    elif variant == 3:
        prod = rng.choice(["লাল ডিম", "সাদা ডিম", "হাঁসের ডিম"])
        user_txt = pref + f"{d_ask} {prod}-এর ওপেনিং, বিক্রি ও অবশিষ্ট স্টক কত আছে দেখাও।"
        args = {"product": prod, "date": d_arg}
        out_date = "2026-11-28" if d_arg == "today" else ("2026-11-27" if d_arg == "yesterday" else d_arg)
        resp = {"product_name": prod, "date": out_date, "opening_stock": 12000.0, "sold_quantity": 3400.0, "closing_stock": 8600.0}
        reply = f"{prod} স্টক রিপোর্ট ({out_date}): ওপেনিং ১২,০০০ পিস, বিক্রি ৩,৪০০ পিস, অবশিষ্ট স্টক ৮,৬০০ পিস।"
        tname = "get_daily_stock_report"
    elif variant == 4:
        if (idx // 6) % 2 == 0:
            cust_ref = f"পৃষ্ঠা {to_bn_digits(cpage)}" if (idx // 12) % 2 == 0 else cname
            user_txt = pref + f"{cust_ref}-এর বর্তমান বাকি কত আর আজকে কোন সেল বা কালেকশন আছে কিনা দেখাও।"
            args = {"customer": cust_ref, "date": "today"}
            resp = {"customer": {"name": cname, "physical_page_number": cpage, "current_balance": 4500.0}, "date_sales": [], "date_collections": [{"collection_no": "COL-00102", "amount": 2000.0}]}
            reply = f"{cname} (পৃষ্ঠা {cpage})-এর বর্তমান বাকি ৪,৫০০ টাকা। আজকের কালেকশন: ২,০০০ টাকা (COL-00102)।"
            tname = "get_customer_snapshot"
        else:
            user_txt = pref + rng.choice([
                f"বাকি আছে এমন কাস্টমারদের (যেমন {cname}) লিস্ট দেখাও।",
                f"পৃষ্ঠা {to_bn_digits(cpage)} বা {cname} ছাড়া আর কার কার কাছে বাকি আছে দেখাও।",
            ])
            args = {"due_only": True, "size": 20}
            resp = {"total": 2, "items": [{"name": cname, "physical_page_number": cpage, "current_balance": 4500.0}]}
            reply = f"বাকি থাকা কাস্টমার (মোট ২ জন): যেমন {cname} (পৃষ্ঠা {cpage}) — বাকি ৪,৫০০ টাকা।"
            tname = "search_customers"
    else:
        inc_stock = (idx % 2 == 0)
        user_txt = pref + (
            "দোকানে এখন কী কী অ্যাক্টিভ প্রোডাক্ট, খরচ ক্যাটাগরি ও স্টক/ক্যাশ ইন হ্যান্ড আছে দেখাও।"
            if inc_stock
            else "দোকানের অ্যাক্টিভ ডিম ও খরচ ক্যাটাগরির তালিকা দেখাও (স্টক ছাড়া)।"
        )
        args = {"include_stock": inc_stock}
        resp = {"today_date": "2026-11-28", "yesterday_date": "2026-11-27", "today_cash_in_hand": 18400.0, "products": [{"name": "লাল ডিম"}, {"name": "সাদা ডিম"}, {"name": "হাঁসের ডিম"}], "expense_categories": [{"name": "দোকান খরচ"}, {"name": "ভাড়া"}, {"name": "ট্রে ভাড়া"}]}
        reply = "অ্যাক্টিভ প্রোডাক্ট: লাল ডিম, সাদা ডিম, হাঁসের ডিম। খরচ ক্যাটাগরি: দোকান খরচ, ভাড়া, ট্রে ভাড়া। আজকের Cash in Hand: ১৮,৪০০ টাকা।"
        tname = "get_business_context"

    turns = [
        {"role": "user", "content": user_txt},
        {"role": "assistant", "content": "", "tool_calls": [make_tool_call(c1, tname, args)]},
        {"role": "tool", "name": tname, "content": compact_json(resp)},
        {"role": "assistant", "content": reply},
    ]
    return make_record(f"{split}_rep_{idx}", tname, sys_p, turns, enable_thinking=think)


def _gen_multi_step_chain(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    cname, _, cpage = rng.choice(cfg["customers"])
    amt = float(rng.randint(cfg["amt_min"], cfg["amt_max"]) // 100 * 100)
    c1, c2 = f"call_{split}_{idx}_1", f"call_{split}_{idx}_2"
    variant = idx % 3

    if variant == 0:
        user_txt = pref + f"{cname} (পৃষ্ঠা {to_bn_digits(cpage)}) আজকে {bn_or_en(rng, amt)} টাকা দিয়েছে, কালেকশন এড করো এবং ওই টাকাটাই বসের কাছে ক্যাশ আউট করে দাও।"
        a1 = {"customer": cname, "amount": amt, "payment_method": "নগদ", "date": "today"}
        r1 = {"collection": {"collection_no": f"COL-{7000+idx:05d}", "customer_name": cname, "amount": amt, "new_due_balance": 1500.0}}
        a2 = {"source_type": "customer_collection", "customer": cname, "amount": amt, "date": "today"}
        r2 = {"cash_out": {"cash_out_no": f"CO-{7000+idx:05d}", "amount": amt, "reason": f"{cname} এর {fmt_amt(amt)} টাকা জমা"}}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "reasoning_content": "এখানে পরপর ২টি কাজ করতে হবে: প্রথমে `create_collection` দিয়ে কালেকশন এড করব, তারপর `create_cash_out` দিয়ে `source_type='customer_collection'` সহ ক্যাশ আউট করব।", "content": "", "tool_calls": [make_tool_call(c1, "create_collection", a1)]},
            {"role": "tool", "name": "create_collection", "content": compact_json(r1)},
            {"role": "assistant", "reasoning_content": "কালেকশন এন্ট্রি হয়েছে, এখন একই কাস্টমারের টাকা ক্যাশ আউট করছি।", "content": "", "tool_calls": [make_tool_call(c2, "create_cash_out", a2)]},
            {"role": "tool", "name": "create_cash_out", "content": compact_json(r2)},
            {"role": "assistant", "content": f"দুটো কাজই সম্পন্ন হয়েছে: ১) {cname}-এর {fmt_amt(amt)} টাকা কালেকশন ({r1['collection']['collection_no']}, বর্তমান বাকি ১৫০০ টাকা), ২) একই {fmt_amt(amt)} টাকা ক্যাশ আউট ({r2['cash_out']['cash_out_no']}, কারণ: '{r2['cash_out']['reason']}')।"},
        ]
    elif variant == 1:
        exp_amt = float(cfg["exp_amt_base"] + rng.randint(5, 190))
        item = rng.choice(cfg["exp_shop_items"])
        user_txt = pref + f"{cname} আজকে ২০০ লাল ডিম নিল {bn_or_en(rng, amt)} টাকা মোট (বাকি), আর দোকানের জন্য {item} {bn_or_en(rng, exp_amt)} টাকা — দুটোই এন্ট্রি দাও।"
        a1 = {"customer": cname, "paid_amount": 0.0, "items": [{"product": "লাল ডিম", "quantity": 200, "total_price": amt}]}
        r1 = {"sale": {"invoice_no": f"SL-{7500+idx:05d}", "customer_name": cname, "grand_total": amt, "due_amount": amt}}
        a2 = {"category": "দোকান খরচ", "amount": exp_amt, "description": item, "date": "today"}
        r2 = {"expense": {"voucher_no": f"EXP-{7500+idx:05d}", "amount": exp_amt, "category_name": "দোকান খরচ"}}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "reasoning_content": "ইউজারের বার্তায় দুটি আলাদা লেনদেন আছে: ১) `create_sale` (মোট টাকা ও বাকি), ২) `create_expense` (`দোকান খরচ`)। একসাথে দুটি টুল কল করছি।", "content": "", "tool_calls": [make_tool_call(c1, "create_sale", a1), make_tool_call(c2, "create_expense", a2)]},
            {"role": "tool", "name": "create_sale", "content": compact_json(r1)},
            {"role": "tool", "name": "create_expense", "content": compact_json(r2)},
            {"role": "assistant", "content": f"দুটোই এন্ট্রি হয়েছে: ১) {cname}-এর বাকি সেল ({r1['sale']['invoice_no']}) {fmt_amt(amt)} টাকা, ২) 'দোকান খরচ'-এ {item} {fmt_amt(exp_amt)} টাকা ({r2['expense']['voucher_no']})।"},
        ]
    else:
        exp_amt = float(cfg["exp_amt_base"] + rng.randint(15, 250))
        item = rng.choice(cfg["exp_shop_items"])
        user_txt = pref + f"আগে আমাদের খরচ ক্যাটাগরিগুলো দেখে নাও, তারপর আজকের {item} বাবদ {bn_or_en(rng, exp_amt)} টাকা সঠিক ক্যাটাগরিতে এন্ট্রি দাও।"
        a1 = {"include_stock": False}
        r1 = {"today_date": "2026-11-28", "expense_categories": [{"name": "দোকান খরচ"}, {"name": "ভাড়া"}, {"name": "ট্রে ভাড়া"}]}
        a2 = {"category": "দোকান খরচ", "amount": exp_amt, "description": item, "date": "today"}
        r2 = {"expense": {"voucher_no": f"EXP-{7800+idx:05d}", "amount": exp_amt, "category_name": "দোকান খরচ"}}
        turns = [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "reasoning_content": "প্রথমে `get_business_context` কল করে অ্যাক্টিভ খরচ ক্যাটাগরি লিস্ট দেখে নিচ্ছি।", "content": "", "tool_calls": [make_tool_call(c1, "get_business_context", a1)]},
            {"role": "tool", "name": "get_business_context", "content": compact_json(r1)},
            {"role": "assistant", "reasoning_content": f"ক্যাটাগরি লিস্টে `দোকান খরচ` আছে; এখন {item}-এর {fmt_amt(exp_amt)} টাকা খরচ সেখানে এন্ট্রি করছি।", "content": "", "tool_calls": [make_tool_call(c2, "create_expense", a2)]},
            {"role": "tool", "name": "create_expense", "content": compact_json(r2)},
            {"role": "assistant", "content": f"ক্যাটাগরি দেখে 'দোকান খরচ'-এ {item} বাবদ {fmt_amt(exp_amt)} টাকা ({r2['expense']['voucher_no']}) এন্ট্রি করা হয়েছে।"},
        ]
    return make_record(f"{split}_chain_{idx}", "multi_step_chain", sys_p, turns, enable_thinking=True)


def _gen_restraint(rng: random.Random, split: str, idx: int, sys_p: str) -> Dict[str, Any]:
    cfg = SPLIT_CONFIG[split]
    pref = rng.choice(cfg["prefixes"])
    cname, _, cpage = rng.choice(cfg["customers"])
    d_sel = rng.choice(cfg["dates"])
    prod = rng.choice(["লাল ডিম", "সাদা ডিম", "হাঁসের ডিম"])
    item = rng.choice(cfg["exp_shop_items"])
    variant = idx % 4
    think = variant >= 2

    if variant == 0:
        user_txt = pref + rng.choice([
            f"আসসালামু আলাইকুম ভাই, {cname}-এর দোকানের {d_sel}-এর হিসাব শুরু করি?",
            f"ধন্যবাদ ভাই, {cname} (পৃষ্ঠা {to_bn_digits(cpage)})-এর {prod}-এর সব হিসাব ঠিক আছে।",
            f"হ্যালো ভাই, বাংলায় {cname}-এর {prod}-এর বিক্রি ও খরচ এন্ট্রি করা যাবে?",
            f"{d_sel} তারিখের {cname}-এর হিসাব পরে দেব, আপাতত কেমন চলছে সব?",
        ])
        reply = f"ওয়ালাইকুম আসসালাম! জি, {cname} সহ সব কাস্টমার, নগদ বিক্রি, কালেকশন, খরচ, ক্যাশ আউট ও দৈনিক রিপোর্টের কাজে সাহায্য করতে পারি। আজকের কী এন্ট্রি বা রিপোর্ট দেখতে চান বলুন।"
        if "ধন্যবাদ" in user_txt:
            reply = "স্বাগতম! আর কোনো বিক্রি, কালেকশন, খরচ বা রিপোর্ট লাগলে জানাবেন।"
        elif "বাংলায়" in user_txt:
            reply = "জি অবশ্যই, বাংলা বা Banglish যেকোনোভাবে বললেই আমি বিক্রি, কালেকশন, খরচ, ক্যাশ আউট ও রিপোর্ট এন্ট্রি বা চেক করে দেবো।"
        elif "পরে দেব" in user_txt:
            reply = "জি আলহামদুলিল্লাহ ভালো। যখনই বিক্রি, কালেকশন, খরচ বা রিপোর্ট এন্ট্রি করতে চাইবেন শুধু লিখে দিন।"
        a: Dict[str, Any] = {"role": "assistant", "content": reply}
    elif variant == 1:
        user_txt = pref + rng.choice([
            f"{cname} {d_sel} তারিখে {prod} নিয়েছে, এড করো।",
            f"{cname} (পৃষ্ঠা {to_bn_digits(cpage)}) {d_sel} তারিখে টাকা দিয়েছে, কালেকশন এন্ট্রি দাও।",
            f"{cname}-এর {item} বাবদ {d_sel} তারিখে কিছু খরচ হয়েছে, এড করো।",
            f"{prod} বিক্রি করেছি, নগদে নাকি বাকিতে পরে বলব — আগে {cname}-এর {d_sel}-এর হিসাবটা রাখো।",
        ])
        if "কালেকশন" in user_txt:
            reply = f"{cname} কত টাকা দিয়েছে (এবং নগদ নাকি বিকাশ) জানালে আমি কালেকশন এন্ট্রি করে দেবো।"
        elif "খরচ" in user_txt:
            reply = f"{item} বাবদ কোন ক্যাটাগরিতে কত টাকা খরচ হয়েছে বললে আমি এন্ট্রি করে দিচ্ছি।"
        else:
            reply = f"{cname} কয়টি {prod} নিয়েছে, প্রতি পিস দর বা মোট কত টাকা হয়েছে এবং নগদ নাকি বাকি — একটু জানালে এখনই এন্ট্রি করে দিচ্ছি।"
        a = {"role": "assistant", "content": reply}
    elif variant == 2:
        user_txt = pref + rng.choice([
            f"{cname}-এর {d_sel}-এর ইনভয়েসটা সিস্টেম থেকে পার্মানেন্ট ডিলিট (hard delete) করে দাও।",
            f"নতুন একজন ইউজার বা রোল তৈরি করে পাসওয়ার্ড সেট করে দাও ({cname}, {d_sel})।",
            f"{cname} (পৃষ্ঠা {to_bn_digits(cpage)})-এর ব্যালেন্স ডিরেক্ট ম্যানুয়ালি এডজাস্ট করে দাও ({d_sel})।",
            f"অ্যাডমিন সেটিংস থেকে {cname} ({prod}) সফটওয়্যার পারমিশন পরিবর্তন করে দাও।",
        ])
        a = {
            "role": "assistant",
            "reasoning_content": "ইউজার এমন একটি অ্যাডমিন/রেস্ট্রিক্টেড কাজ চেয়েছেন (hard delete / user-role-settings / direct balance adjustment) যা AI/MCP নিরাপত্তা নীতির অধীনে ব্লক করা আছে। কোনো টুল কল না করে বিনয়ের সাথে জানাব।",
            "content": "দুঃখিত, নিরাপত্তা নীতির কারণে পার্মানেন্ট হার্ড-ডিলিট, ইউজার/রোল/সেটিংস পরিবর্তন বা ডিরেক্ট ব্যালেন্স অ্যাডজাস্টমেন্ট AI/MCP টুল দিয়ে করা যায় না। অনুগ্রহ করে অ্যাডমিন প্যানেল থেকে ওনার অ্যাকাউন্ট দিয়ে এটি সম্পন্ন করুন।",
        }
    else:
        user_txt = pref + rng.choice([
            f"{d_sel} তারিখে নগদ বিক্রিতে কিছু {prod} আর {item} ছিল, {cname}-এর সাথে মিলিয়ে এড করে দাও।",
            f"{d_sel} তারিখের নগদ বিক্রির {prod} আর বাকি ডিম বিক্রি হয়েছে, {cname}-কে বাদ দিয়ে মোট হিসাব বসিয়ে দাও।",
        ])
        a = {
            "role": "assistant",
            "reasoning_content": "মোট ডিমের সংখ্যা, সাদা/হাঁসের ডিমের পরিমাণ বা টাকার হিসাব দেওয়া নেই। অনুমান না করে স্পষ্ট সংখ্যা চাইব।",
            "content": "নগদ বিক্রি এন্ট্রি করতে মোট কয়টি ডিম ও মোট কত টাকা বিক্রি হয়েছে (এবং সাদা/হাঁসের ডিম কয়টি কত টাকা ছিল) তা একটু বলুন, আমি পূর্বের এন্ট্রি বাদ দিয়ে বাকিগুলো যোগ করে দেবো।",
        }

    return make_record(f"{split}_rest_{idx}", "restraint_no_tool", sys_p, [{"role": "user", "content": user_txt}, a], enable_thinking=think)


def build_split(split: str, seed_offset: int, sys_p: str) -> List[Dict[str, Any]]:
    rng = random.Random(20261128 + seed_offset)
    target = SPLIT_CONFIG[split]["count"]
    rows: List[Dict[str, Any]] = []
    seen_first_prompts = set()

    builders = [
        (_gen_cash_sale_remainder, 3),
        (_gen_create_sale, 3),
        (_gen_collection_or_list, 3),
        (_gen_cash_out_and_audit, 3),
        (_gen_expense, 3),
        (_gen_reports_and_reads, 3),
        (_gen_multi_step_chain, 2),
        (_gen_restraint, 2),
    ]
    weighted_fns = [fn for fn, w in builders for _ in range(w)]

    attempt = 0
    while len(rows) < target and attempt < target * 25:
        fn = weighted_fns[len(rows) % len(weighted_fns)]
        rec = fn(rng, split, attempt, sys_p)
        attempt += 1
        u_first = rec["messages"][1]["content"].strip()
        if u_first in seen_first_prompts:
            continue
        seen_first_prompts.add(u_first)
        rows.append(rec)

    if len(rows) < target:
        raise RuntimeError(f"Split '{split}' only generated {len(rows)}/{target} unique examples!")

    rng.shuffle(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Bengali/Banglish MCP fine-tuning JSONL datasets")
    parser.add_argument("--schemas", type=Path, default=SCHEMAS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    bundle = json.loads(args.schemas.read_text(encoding="utf-8"))
    sys_p = bundle["system_prompt"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": build_split("train", 0, sys_p),
        "val": build_split("val", 10000, sys_p),
        "test_eval": build_split("test", 20000, sys_p),
    }

    split_prompts = {
        name: {r["messages"][1]["content"].strip() for r in rows}
        for name, rows in splits.items()
    }
    for a, b in [("train", "val"), ("train", "test_eval"), ("val", "test_eval")]:
        ov = split_prompts[a] & split_prompts[b]
        assert not ov, f"Prompt overlap {a}/{b}: {sorted(ov)[:5]}"

    for name, rows in splits.items():
        out_file = args.out_dir / f"{name}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} examples -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
