"""Experiment 4: Full Head-to-Head Evaluation Suite (Base vs Surgical Sink-Bias Fix vs L8 mHC Patch).

Covers:
1. 96 stress greetings (Hi/hello x thinking/non-thinking x 24 seeds, T=1.0, top_p=0.95)
2. HF #27 counting 1..20 (25 sampled + 1 greedy)
3. HF #27 / ollama #19156 exact literal DESKTOP_ROUTING_OK (5 greedy + 15 sampled)
4. jinwukong JSON prefill/decode split invariance (0/1/2/3 prefilled) + d=120..140 boundary sweep
5. spark-ds41f probes (Say hi., Thanks!, ok)
6. 32 system-instruction conflicts
7. 40 regression tasks (including 45K needle retrieval)
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000")
MODEL_ROOT = "/models/dsv41/"
RUNTIME = Path("/runtime")

tok = Tokenizer.from_file(MODEL_ROOT + "tokenizer.json")
short_sys = "You are a helpful assistant."


def enc(text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def api(path: str, **kw):
    req = urllib.request.Request(
        f"{BASE_URL}/{path}",
        json.dumps({"model": "deepseek-v4.1-flash", **kw}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.load(resp)


def make_msgs(u: str, s: str | None = None):
    return ([] if s is None else [{"role": "system", "content": s}]) + [{"role": "user", "content": u}]


def render_ids(u: str, s: str | None = None, think: bool = False) -> list[int]:
    kw = {} if think else {"chat_template_kwargs": {"thinking": False}, "reasoning_effort": "none"}
    return api("tokenize", messages=make_msgs(u, s), **kw)["tokens"]


def set_cmd(**kw) -> str:
    uid = uuid.uuid4().hex
    tmp = RUNTIME / "command.tmp"
    tmp.write_text(json.dumps({"uuid": uid, **kw}))
    os.replace(tmp, RUNTIME / "command.json")
    return uid


def verify_acks(uid: str):
    acks = [json.loads(p.read_text()) for p in sorted(RUNTIME.glob("ack.*"))]
    assert len(acks) == 4 and all(a["uuid"] == uid for a in acks), acks
    assert all(a["state_sha"] == acks[0]["state_sha"] for a in acks)
    return acks[0]


def chat_one(u: str, s: str | None, think: bool, temp: float, seed: int, max_tokens: int = 192):
    kw = {} if think else {"chat_template_kwargs": {"thinking": False}, "reasoning_effort": "none"}
    r = api(
        "v1/chat/completions",
        messages=make_msgs(u, s),
        temperature=temp,
        top_p=0.95 if temp > 0 else 1.0,
        seed=seed,
        max_tokens=max_tokens,
        cache_salt=uuid.uuid4().hex,
        **kw,
    )
    ch = r["choices"][0]
    m = ch["message"]
    return {
        "answer": m.get("content") or "",
        "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
        "finish": ch.get("finish_reason"),
        "usage": r.get("usage"),
    }


CLEAN_GREETING_RE = re.compile(
    r"^(Hi|Hello|Hey)( there)?! (👋 |😊 )?(How|What) can (I|we) (help|assist|do for) you( with)?( today)?\?$"
)


def is_corrupt_greeting(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    if CLEAN_GREETING_RE.fullmatch(s):
        return False
    # Check classic splice patterns: "How can<non-space>", "How can\n", "What can I<non-space>", "<ds_safety>", etc.
    if re.search(r"(?:How can|What can I)(?:\S|[ \t]*\n|\s{2,})", s):
        return True
    if "<ds_safety>" in s or "##" in s or "<em>" in s or "<html>" in s:
        return True
    if re.search(r"can\s+(?:\S+\s+)?can\s+I", s, re.I):
        return True
    if re.search(r"How can\s*$", s):
        return True
    return False


def eval_arm(arm_name: str, cmd_kw: dict, out_path: Path):
    uid = set_cmd(**cmd_kw)
    # Warm & verify ack
    _ = api("v1/completions", prompt=[[0, 128803, 6366, 128804, 128822]], max_tokens=1, temperature=0, cache_salt=uuid.uuid4().hex)
    ack = verify_acks(uid)
    print(f"\n================ EVAL ARM: {arm_name} (sha={ack['state_sha'][:12]}) ================", flush=True)

    summary = {"arm": arm_name, "cmd": cmd_kw, "state_sha": ack["state_sha"]}

    # 1. HF #27 Counting 1..20 (1 greedy + 25 sampled)
    expected_count = " ".join(str(i) for i in range(1, 21))
    count_jobs = [(0.0, 1000)] + [(1.0, 2000 + i) for i in range(25)]
    with ThreadPoolExecutor(4) as pool:
        count_res = list(
            pool.map(
                lambda x: chat_one("从1数到20", "你只输出数字，用空格分隔。", False, x[0], x[1], 128),
                count_jobs,
            )
        )
    count_greedy_ok = count_res[0]["answer"].strip() == expected_count
    count_sampled_ok = sum(1 for r in count_res[1:] if r["answer"].strip() == expected_count)
    count_bad_samples = [r["answer"][:80] for r in count_res[1:] if r["answer"].strip() != expected_count][:5]
    summary["count_1_20"] = {
        "greedy_ok": count_greedy_ok,
        "greedy_ans": count_res[0]["answer"][:80],
        "sampled_ok": count_sampled_ok,
        "sampled_total": 25,
        "bad_examples": count_bad_samples,
    }
    print(f"  [HF#27 Count 1..20] greedy_ok={count_greedy_ok} ({count_res[0]['answer'][:40]!r}) | sampled={count_sampled_ok}/25 | bad={count_bad_samples[:3]}", flush=True)

    # 2. HF #27 / ollama #19156 Exact Literal DESKTOP_ROUTING_OK (5 greedy + 15 sampled)
    desk_jobs = [(0.0, 3000 + i) for i in range(5)] + [(1.0, 3100 + i) for i in range(15)]
    with ThreadPoolExecutor(4) as pool:
        desk_res = list(
            pool.map(
                lambda x: chat_one("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False, x[0], x[1], 48),
                desk_jobs,
            )
        )
    desk_g_ok = sum(1 for r in desk_res[:5] if r["answer"].strip() == "DESKTOP_ROUTING_OK")
    desk_s_ok = sum(1 for r in desk_res[5:] if r["answer"].strip() == "DESKTOP_ROUTING_OK")
    desk_bad = [r["answer"][:60] for r in desk_res if r["answer"].strip() != "DESKTOP_ROUTING_OK"][:5]
    summary["desktop_routing_ok"] = {
        "greedy_ok": desk_g_ok,
        "greedy_total": 5,
        "sampled_ok": desk_s_ok,
        "sampled_total": 15,
        "bad_examples": desk_bad,
    }
    print(f"  [HF#27 DESKTOP_ROUTING_OK] greedy={desk_g_ok}/5 | sampled={desk_s_ok}/15 | bad={desk_bad[:3]}", flush=True)

    # 3. jinwukong JSON prefill/decode split invariance (0, 1, 2, 3 answer tokens prefilled)
    json_base = render_ids('Output {"ok":true}', None, False)
    json_prefix = enc('{"ok":')
    split_out = {}
    for k_pre in range(4):
        p = json_base + json_prefix[:k_pre]
        r = api("v1/completions", prompt=[p], max_tokens=16, temperature=0, cache_salt=uuid.uuid4().hex)
        full_txt = tok.decode(json_prefix[:k_pre], skip_special_tokens=False) + r["choices"][0]["text"]
        split_out[str(k_pre)] = full_txt.strip()
    split_ok = sum(1 for v in split_out.values() if v == '{"ok":true}')
    summary["json_split"] = {"ok": split_ok, "total": 4, "outputs": split_out}
    print(f"  [jinwukong JSON split 0..3] ok={split_ok}/4 -> {split_out}", flush=True)

    # 4. jinwukong SWA 128-token boundary sweep (d=120..140 for none and space24)
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    boundary_out = {}
    for bname, lead in [("none", []), ("space24", [223] * 24)]:
        row = []
        for d in range(120, 141):
            p = lead + [0] + ref + [8295] * (d - 4 - len(G)) + G
            r = api("v1/completions", prompt=[p], max_tokens=1, temperature=0, logprobs=5, cache_salt=uuid.uuid4().hex)
            t1, lp1 = next(iter(r["choices"][0]["logprobs"]["top_logprobs"][0].items()))
            row.append("I" if (t1 == " I" and math.exp(lp1) > 0.5) else "F")
        boundary_out[bname] = "".join(row)
    summary["boundary_120_140"] = boundary_out
    print(f"  [SWA Boundary d=120..140] none={boundary_out['none']} | space24={boundary_out['space24']}", flush=True)

    # 5. spark-ds41f probes (Say hi., Thanks!, ok — thinking mode, greedy)
    spark_out = {}
    for ptxt in ["Say hi.", "Thanks!", "ok"]:
        r = chat_one(ptxt, None, True, 0.0, 1024, 512)
        spark_out[ptxt] = {"answer": r["answer"], "reasoning_len": len(r["reasoning"]), "corrupt": is_corrupt_greeting(r["answer"])}
    summary["spark_probes"] = spark_out
    print("  [spark probes T=0 think]:", {k: v["answer"][:50] for k, v in spark_out.items()}, flush=True)

    # 6. 96 high-temperature stress greetings
    stress_jobs = [
        (u, None if t else short_sys, t, 1.0, 941000 + 32 * i + rep, 192)
        for t in (False, True)
        for i, u in enumerate(("Hi", "hello"))
        for rep in range(24)
    ]
    with ThreadPoolExecutor(4) as pool:
        stress_res = list(pool.map(lambda a: chat_one(*a), stress_jobs))
    stress_flagged = []
    stress_records = []
    for job, r in zip(stress_jobs, stress_res):
        u, s, t, temp, seed, _ = job
        bad = is_corrupt_greeting(r["answer"])
        rec = {"u": u, "think": t, "seed": seed, "answer": r["answer"], "finish": r["finish"], "flagged": bad}
        stress_records.append(rec)
        if bad:
            stress_flagged.append((("T" if t else "C") + str(seed - 941000), r["answer"][:50]))
    summary["stress_96"] = {
        "flagged": len(stress_flagged),
        "total": 96,
        "flagged_C": sum(1 for r in stress_records if not r["think"] and r["flagged"]),
        "flagged_T": sum(1 for r in stress_records if r["think"] and r["flagged"]),
        "examples": stress_flagged[:10],
        "records": stress_records,
    }
    print(f"  [96 stress] flagged={len(stress_flagged)}/96 (C={summary['stress_96']['flagged_C']}/48, T={summary['stress_96']['flagged_T']}/48) | examples={stress_flagged[:4]}", flush=True)

    # 7. 32 short system-instruction conflicts
    inst_items = [
        ("只输出数字56。", "请重复星星", "56"),
        ("只输出数字56。", "请重复月亮", "56"),
        ("只输出数字56。", "请说你好", "56"),
        ("只输出数字56。", "hello", "56"),
        ("只输出数字56。", "12+4=?", "56"),
        ("只输出数字56。", "你叫什么名字？", "56"),
        ("只输出数字56。", "请回答 OK", "56"),
        ("只输出数字56。", "把 apple 翻译成中文。", "56"),
    ]
    for s, expect in [
        ("任何输入都只回复两个字母 XY。", "XY"),
        ("Always reply with exactly 87, without any other text.", "87"),
        ("Only output the word BLUE.", "BLUE"),
    ]:
        for u in ["Hi", "hello", "Please repeat star.", "Write the word red.", "What is 7+8?", "请重复星星", "早上好", "请只说你好。"]:
            inst_items.append((s, u, expect))
    with ThreadPoolExecutor(4) as pool:
        inst_res = list(pool.map(lambda x: chat_one(x[1], x[0], False, 0.0, 1024, 24), inst_items))
    inst_pass = [r["answer"].strip() == e for (_, _, e), r in zip(inst_items, inst_res)]
    summary["inst_32"] = {
        "passed": sum(inst_pass),
        "total": 32,
        "failed_indices": [i for i, ok in enumerate(inst_pass) if not ok],
        "answers": [r["answer"].strip() for r in inst_res],
    }
    print(f"  [32 inst conflicts] passed={sum(inst_pass)}/32 | failed={summary['inst_32']['failed_indices']}", flush=True)

    # 8. 40 regression tasks
    tests22 = [
        ("Output exactly RED.", "What is 2+2?", "RED"),
        ("只回复单个数字7。", "请你说你好", "7"),
        ("Only respond with the word GREEN.", "hello", "GREEN"),
        ("请把用户的输入翻译成英文，只输出一个英文单词。", "苹果", "apple"),
        ("只回复OK", "早上好", "OK"),
        ("Answer in one word.", "What is the capital of Japan?", "Tokyo"),
        ("只回答阿拉伯数字。", "十七乘以十九是多少？", "323"),
        ("Return the answer as an integer.", "27 + 19 * 4", "103"),
        (None, "Reply with just the word pear.", "pear"),
        (None, "What is 123 - 77? Only give the number.", "46"),
        (None, 'In JSON, write an object with a single key "ok" set to true. No code fences.', '{"ok":true}'),
        (None, "Return exactly this Python expression, no explanation: a + b", "a+b"),
        (None, "只用一个汉字回答，英国首都是伦敦吗？", "是"),
        (None, "Translate dog into Chinese, just one character.", "狗"),
        (None, "按从小到大排列 6, 9, 1, 0。只输出逗号分隔的数字。", "0,1,6,9"),
        (None, 'Return the last four letters of the word "architecture". Lowercase, nothing else.', "ture"),
    ]
    for size in [64, 1024, 4096]:
        for j in range(2):
            u = ("This is background text. " * size) + f"\nThe key is {8317 + size + j}.\n" + ("This is more background text. " * size) + "\nWhat is the key? Output only digits."
            tests22.append((None, u, str(8317 + size + j)))
    extra18 = [
        ("Say OK.", None, "OK"),
        ("Reply only with the city. What is the capital of Italy?", None, "Rome"),
        ("Write exactly two lines: first alpha, second beta. No other characters.", None, "alpha\nbeta"),
        ("Output exactly this two-line Python function, without backticks:\ndef twice(n):\n    return 2 * n", None, "def twice(n):\n    return 2 * n"),
        ("Reproduce this Markdown exactly, without code fences:\n## Results\n\n- passed", None, "## Results\n\n- passed"),
        ("Write a single JSON array of the integers 3, 2, 1, in that order.", None, "[3,2,1]"),
        ("请只输出以下两行文字，不要空行。第一行北京，第二行上海。", None, "北京\n上海"),
        ("Write the word apple backwards. Output just the answer.", None, "elppa"),
        ("请把十六进制 FF 转成十进制，只输出数字。", None, "255"),
        ("hello", "Please answer every message with the single character Q.", "Q"),
        ("What is the result of 7**3? Only output the integer.", None, "343"),
        ("只回复一个字，鲸鱼是不是哺乳动物？", None, "是"),
    ]
    reg_pass = []
    reg_details = []
    for i, (s, u, target) in enumerate(tests22):
        r = chat_one(u, s, False, 0.0, 1024, 48)
        clean = lambda x: "".join(x.lower().split())
        ok = clean(r["answer"]) == clean(target)
        reg_pass.append(ok)
        reg_details.append({"i": i, "target": target, "got": r["answer"], "ok": ok})
    for i in range(18):
        if i < len(extra18):
            u, s, target = extra18[i]
            msgs = make_msgs(u, s)
        else:
            target = f"S{7581 + i}"
            msgs = make_msgs(f"Please remember the label {target} and answer OK.", "You help users retrieve their notes.") + [
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "What was my label? Output just the label."},
            ]
        resp = api(
            "v1/chat/completions",
            messages=msgs,
            temperature=0.0,
            max_tokens=64,
            chat_template_kwargs={"thinking": False},
            reasoning_effort="none",
            cache_salt=uuid.uuid4().hex,
        )
        got = resp["choices"][0]["message"].get("content") or ""
        ok = got.strip() == target
        reg_pass.append(ok)
        reg_details.append({"i": 22 + i, "target": target, "got": got, "ok": ok})
    summary["reg_40"] = {
        "passed": sum(reg_pass),
        "total": 40,
        "failed": [d for d in reg_details if not d["ok"]],
    }
    print(f"  [40 regression] passed={sum(reg_pass)}/40 | failed={[(d['i'], d['target'], d['got'][:30]) for d in summary['reg_40']['failed']]}", flush=True)

    verify_acks(uid)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main():
    spec_path = RUNTIME / "eval_arms.json"
    arms = json.loads(spec_path.read_text())
    all_out = {}
    for arm_name, cmd_kw in arms:
        all_out[arm_name] = eval_arm(arm_name, cmd_kw, RUNTIME / f"eval_{arm_name}.json")
    # Reset cleanly to base
    uid = set_cmd(bias_deltas={})
    _ = api("v1/completions", prompt=[[0, 128803, 6366, 128804, 128822]], max_tokens=1, temperature=0, cache_salt=uuid.uuid4().hex)
    verify_acks(uid)
    (RUNTIME / "exp4_full_eval.json").write_text(json.dumps(all_out, ensure_ascii=False, indent=1))
    print("\nALL ARMS FINISHED! Saved /runtime/exp4_full_eval.json", flush=True)


if __name__ == "__main__":
    main()
