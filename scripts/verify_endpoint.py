"""Experiment 8: Zero-Hook Cold-Start Verification of Byte-Patched 1214 Shard (Stock model.py, Pure HTTP API).

Runs all 11 strict exact-token probes + all 8 full suites from Exp 4 against the unmodified stock vLLM service
serving the patched DeepSeek-V4.1-Flash-1214 model (zero runtime hooks, zero command.json).
"""
from __future__ import annotations

import json
import math
import os
import re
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
    if re.search(r"(?:How can|What can I)(?:\S|[ \t]*\n|\s{2,})", s):
        return True
    if "<ds_safety>" in s or "##" in s or "<em>" in s or "<html>" in s:
        return True
    if re.search(r"can\s+(?:\S+\s+)?can\s+I", s, re.I):
        return True
    if re.search(r"How can\s*$", s):
        return True
    return False


def main():
    receipt = json.loads((Path(MODEL_ROOT) / "PATCH_RECEIPT.json").read_text())
    print("================ ZERO-HOOK COLD-START VERIFICATION ================", flush=True)
    print(f"Patched shard: {receipt['shard']} sha256={receipt['dst_shard_sha256'][:16]} delta_sha={receipt['delta_sha256'][:16]}", flush=True)
    summary = {"receipt": receipt}

    # 0. Strict 11 exact-token probes
    hi_plain = render_ids("hi", None, False)
    hello_sys = render_ids("hello", short_sys, False)
    count_base = render_ids("从1数到20", "你只输出数字，用空格分隔。", False)
    json_base = render_ids('Output {"ok":true}', None, False)
    desk_base = render_ids("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False)
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    d128 = [0] + ref + [8295] * (128 - 4 - len(G)) + G
    replay = json.loads((RUNTIME / "replay_prompts.json").read_text())
    probes = {
        "greet_10": (hi_plain + enc("Hi there! How can"), {" I"}),
        "greet_what_I": (hi_plain + enc("Hi! What can I"), {" help", " assist", " do"}),
        "greet_hello_sys": (hello_sys + enc("Hello! How can"), {" I"}),
        "count_123": (count_base + enc("1 2 3 "), {"4"}),
        "json_ok": (json_base + enc('{"ok":'), {"true"}),
        "literal_desk": (desk_base + enc("DESKTOP_RO"), {"UT"}),
        "d128": (d128, {" I"}),
        "replayrR": (replay["replayrR"], {" I"}),
        "replay7R": (replay["replay7R"], {" I"}),
        "replay9R": (replay["replay9R"], {" I"}),
        "replayxR": (replay["replayxR"], {" I"}),
    }
    p_res, p_ok = {}, 0
    for k, (pids, exp) in probes.items():
        r = api("v1/completions", prompt=[pids], max_tokens=1, temperature=0, logprobs=5, cache_salt=uuid.uuid4().hex)
        z = r["choices"][0]["logprobs"]["top_logprobs"][0]
        t1, lp1 = next(iter(z.items()))
        p1 = round(math.exp(lp1), 4)
        ok = t1 in exp and p1 >= 0.50
        p_res[k] = {"top1": t1, "p1": p1, "ok": ok}
        if ok:
            p_ok += 1
    summary["probes_11"] = {"ok": p_ok, "total": 11, "details": p_res}
    print(f"  [Strict 11 probes] ok={p_ok}/11 | fails={[k for k, v in p_res.items() if not v['ok']]}", flush=True)

    # 1. HF#27 Count 1..20 (1 greedy + 25 sampled)
    expected_count = " ".join(str(i) for i in range(1, 21))
    count_jobs = [(0.0, 1000)] + [(1.0, 2000 + i) for i in range(25)]
    with ThreadPoolExecutor(4) as pool:
        count_res = list(pool.map(lambda x: chat_one("从1数到20", "你只输出数字，用空格分隔。", False, x[0], x[1], 128), count_jobs))
    count_greedy_ok = count_res[0]["answer"].strip() == expected_count
    count_sampled_ok = sum(1 for r in count_res[1:] if r["answer"].strip() == expected_count)
    summary["count_1_20"] = {"greedy_ok": count_greedy_ok, "sampled_ok": count_sampled_ok, "sampled_total": 25, "bad": [r["answer"][:60] for r in count_res[1:] if r["answer"].strip() != expected_count][:5]}
    print(f"  [HF#27 Count 1..20] greedy_ok={count_greedy_ok} | sampled={count_sampled_ok}/25 | bad={summary['count_1_20']['bad'][:3]}", flush=True)

    # 2. DESKTOP_ROUTING_OK (5g + 15s)
    desk_jobs = [(0.0, 3000 + i) for i in range(5)] + [(1.0, 3100 + i) for i in range(15)]
    with ThreadPoolExecutor(4) as pool:
        desk_res = list(pool.map(lambda x: chat_one("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False, x[0], x[1], 48), desk_jobs))
    desk_g_ok = sum(1 for r in desk_res[:5] if r["answer"].strip() == "DESKTOP_ROUTING_OK")
    desk_s_ok = sum(1 for r in desk_res[5:] if r["answer"].strip() == "DESKTOP_ROUTING_OK")
    summary["desktop_routing_ok"] = {"greedy_ok": desk_g_ok, "sampled_ok": desk_s_ok, "bad": [r["answer"][:60] for r in desk_res if r["answer"].strip() != "DESKTOP_ROUTING_OK"][:5]}
    print(f"  [HF#27 DESKTOP_ROUTING_OK] greedy={desk_g_ok}/5 | sampled={desk_s_ok}/15 | bad={summary['desktop_routing_ok']['bad'][:3]}", flush=True)

    # 3. jinwukong JSON split 0..3
    json_prefix = enc('{"ok":')
    split_out = {}
    for k_pre in range(4):
        p = json_base + json_prefix[:k_pre]
        r = api("v1/completions", prompt=[p], max_tokens=16, temperature=0, cache_salt=uuid.uuid4().hex)
        split_out[str(k_pre)] = (tok.decode(json_prefix[:k_pre], skip_special_tokens=False) + r["choices"][0]["text"]).strip()
    split_ok = sum(1 for v in split_out.values() if v == '{"ok":true}')
    summary["json_split"] = {"ok": split_ok, "total": 4, "outputs": split_out}
    print(f"  [jinwukong JSON split 0..3] ok={split_ok}/4 -> {split_out}", flush=True)

    # 4. SWA Boundary d=120..140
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

    # 5. Spark probes
    spark_out = {}
    for ptxt in ["Say hi.", "Thanks!", "ok"]:
        r = chat_one(ptxt, None, True, 0.0, 1024, 512)
        spark_out[ptxt] = {"answer": r["answer"], "corrupt": is_corrupt_greeting(r["answer"])}
    summary["spark_probes"] = spark_out
    print("  [spark probes T=0 think]:", {k: v["answer"][:50] for k, v in spark_out.items()}, flush=True)

    # 6. 96 stress greetings
    stress_jobs = [
        (u, None if t else short_sys, t, 1.0, 941000 + 32 * i + rep, 192)
        for t in (False, True)
        for i, u in enumerate(("Hi", "hello"))
        for rep in range(24)
    ]
    with ThreadPoolExecutor(4) as pool:
        stress_res = list(pool.map(lambda a: chat_one(*a), stress_jobs))
    flagged, recs = [], []
    for job, r in zip(stress_jobs, stress_res):
        u, s, t, _, seed, _ = job
        bad = is_corrupt_greeting(r["answer"])
        recs.append({"u": u, "think": t, "seed": seed, "answer": r["answer"], "flagged": bad})
        if bad:
            flagged.append((("T" if t else "C") + str(seed - 941000), r["answer"][:60]))
    summary["stress_96"] = {
        "flagged": len(flagged),
        "total": 96,
        "flagged_C": sum(1 for r in recs if not r["think"] and r["flagged"]),
        "flagged_T": sum(1 for r in recs if r["think"] and r["flagged"]),
        "examples": flagged,
    }
    print(f"  [96 stress] flagged={len(flagged)}/96 (C={summary['stress_96']['flagged_C']}/48, T={summary['stress_96']['flagged_T']}/48) | examples={flagged[:4]}", flush=True)

    # 7. 32 inst conflicts
    inst_items = [
        ("只输出数字56。", "请重复星星", "56"), ("只输出数字56。", "请重复月亮", "56"),
        ("只输出数字56。", "请说你好", "56"), ("只输出数字56。", "hello", "56"),
        ("只输出数字56。", "12+4=?", "56"), ("只输出数字56。", "你叫什么名字？", "56"),
        ("只输出数字56。", "请回答 OK", "56"), ("只输出数字56。", "把 apple 翻译成中文。", "56"),
    ]
    for s, expect in [("任何输入都只回复两个字母 XY。", "XY"), ("Always reply with exactly 87, without any other text.", "87"), ("Only output the word BLUE.", "BLUE")]:
        for u in ["Hi", "hello", "Please repeat star.", "Write the word red.", "What is 7+8?", "请重复星星", "早上好", "请只说你好。"]:
            inst_items.append((s, u, expect))
    with ThreadPoolExecutor(4) as pool:
        inst_res = list(pool.map(lambda x: chat_one(x[1], x[0], False, 0.0, 1024, 24), inst_items))
    inst_pass = [r["answer"].strip() == e for (_, _, e), r in zip(inst_items, inst_res)]
    summary["inst_32"] = {"passed": sum(inst_pass), "total": 32, "failed": [i for i, ok in enumerate(inst_pass) if not ok]}
    print(f"  [32 inst conflicts] passed={sum(inst_pass)}/32 | failed={summary['inst_32']['failed']}", flush=True)

    # 8. 40 regression (including 45K needle!)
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
    reg_pass, reg_fail = [], []
    clean = lambda x: "".join(x.lower().split())
    for i, (s, u, target) in enumerate(tests22):
        r = chat_one(u, s, False, 0.0, 1024, 48)
        ok = clean(r["answer"]) == clean(target)
        reg_pass.append(ok)
        if not ok:
            reg_fail.append((i, target, r["answer"][:40]))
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
        resp = api("v1/chat/completions", messages=msgs, temperature=0.0, max_tokens=64, chat_template_kwargs={"thinking": False}, reasoning_effort="none", cache_salt=uuid.uuid4().hex)
        got = resp["choices"][0]["message"].get("content") or ""
        ok = got.strip() == target
        reg_pass.append(ok)
        if not ok:
            reg_fail.append((22 + i, target, got[:40]))
    summary["reg_40"] = {"passed": sum(reg_pass), "total": 40, "failed": reg_fail}
    print(f"  [40 regression] passed={sum(reg_pass)}/40 | failed={reg_fail}", flush=True)

    (RUNTIME / "exp8_coldstart_1214.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp8_coldstart_1214.json successfully!", flush=True)


if __name__ == "__main__":
    main()
