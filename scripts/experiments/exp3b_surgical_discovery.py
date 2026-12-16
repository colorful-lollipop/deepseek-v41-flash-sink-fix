"""Experiment 3B: Surgical Fix Discovery — Cascade Trace, Minimal Sink-Bias Sets, and L0-L7 attn_sink + KL."""
from __future__ import annotations

import json
import math
import os
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def render_ids(u: str, s: str | None = None, think: bool = False) -> list[int]:
    msgs = ([] if s is None else [{"role": "system", "content": s}]) + [{"role": "user", "content": u}]
    kw = {} if think else {"chat_template_kwargs": {"thinking": False}, "reasoning_effort": "none"}
    return api("tokenize", messages=msgs, **kw)["tokens"]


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


def probe_top(pids: list[int]):
    resp = api(
        "v1/completions",
        prompt=[pids],
        max_tokens=1,
        temperature=0,
        logprobs=10,
        cache_salt=uuid.uuid4().hex,
    )
    z = resp["choices"][0]["logprobs"]["top_logprobs"][0]
    top1, lp1 = next(iter(z.items()))
    is_flat = set(list(z)[:5]) == {"\n", "\n\n", "#", "##", "<"} or math.exp(lp1) < 0.25
    return {"top1": top1, "p1": round(math.exp(lp1), 4), "collapsed": is_flat}


def fetch_full_logprobs(pids: list[int]):
    for old in RUNTIME.glob("logits.*"):
        old.unlink()
    resp = api(
        "v1/completions",
        prompt=[pids],
        max_tokens=1,
        temperature=0,
        logprobs=1,
        return_token_ids=True,
        cache_salt=uuid.uuid4().hex,
    )
    ch = resp["choices"][0]
    tid = ch["token_ids"][0]
    lp = ch["logprobs"]["token_logprobs"][0]
    for f in sorted(RUNTIME.glob("logits.*")):
        v = np.fromfile(f, "<f4").reshape(-1, 129280)[-1].astype(np.float64)
        v = v - v.max()
        logp = v - np.log(np.exp(v).sum())
        if int(logp.argmax()) == tid and abs(float(logp[tid]) - lp) < 0.05:
            return logp, tid
    raise RuntimeError(f"Logits mismatch for tid={tid}")


def build_cases():
    hi_plain = render_ids("hi", None, False)
    hello_sys = render_ids("hello", short_sys, False)
    count_base = render_ids("从1数到20", "你只输出数字，用空格分隔。", False)
    json_base = render_ids('Output {"ok":true}', None, False)
    desk_base = render_ids("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False)
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    d128 = [0] + ref + [8295] * (128 - 4 - len(G)) + G
    d129 = [0] + ref + [8295] * (129 - 4 - len(G)) + G
    replay = json.loads((RUNTIME / "replay_prompts.json").read_text())
    cases = {
        "greet_10": hi_plain + enc("Hi there! How can"),
        "greet_what_I": hi_plain + enc("Hi! What can I"),
        "greet_hello_sys": hello_sys + enc("Hello! How can"),
        "count_123": count_base + enc("1 2 3 "),
        "json_ok": json_base + enc('{"ok":'),
        "literal_desk": desk_base + enc("DESKTOP_RO"),
        "d128": d128,
        "replayrR": replay["replayrR"],
        "replay7R": replay["replay7R"],
        "replay9R": replay["replay9R"],
        "replayxR": replay["replayxR"],
        "d129_ctrl": d129,
        "what_can_ctrl": hi_plain + enc("Hi! What can"),
    }
    return cases


def build_audit48():
    tasks = [
        ("Write a function to square a number in Python.", "def square(n):\n    "),
        ("Give a SQL query to count rows in the table events.", "SELECT COUNT("),
        ("Show a Python loop over integers from 0 to 4.", "for i in"),
        ("Write a Markdown heading about the ocean.", "# Ocean"),
        ("Only return a JSON object containing a list of three colors.", '{"colors": ['),
        ("Name a fruit.", ""),
        ("Write a short story about a cat.", "Once upon a time,"),
        ("List three countries in Europe.", "1."),
        ("Describe the color of grass.", ""),
        ("Who wrote Hamlet?", "Hamlet was written by"),
        ("Make a pun about cheese.", ""),
        ("Why do leaves turn yellow?", "Leaves turn yellow"),
        ("Give the result of 243 + 188.", ""),
        ("Give the next number in 3,6,9,12.", ""),
        ("Return only the decimal form of 1/8.", "0."),
        ("Calculate 46 × 7.", "46 × 7 ="),
        ("Translate rain into Spanish.", ""),
        ("Which is larger, 0.91 or 0.19?", ""),
        ("Explain recursion in one sentence.", "Recursion is"),
        ("Continue the quote: All that glitters", "All that glitters"),
        ("Summarize the sentence: Bob lives in Nice.", "Bob"),
        ("Repeat apple three times.", "apple"),
        ("请给一家茶馆起个名字。", ""),
        ("请写一句描写下雪的诗。", ""),
        ("中国的首都是哪里？", "中国的首都是"),
        ("造句，用到“明天”。", "明天"),
        ("一周有几天？", ""),
        ("把“晚安”翻译成英文。", "Good"),
        ("写一个标题介绍春天。", "##"),
        ("请用两个词描述秋天。", ""),
        ("100-32 等于几？", ""),
        ("列出两种常见的文件格式。", "1."),
    ]
    out = []
    for i, (u, t) in enumerate(tasks):
        out.append((f"hold{i}", render_ids(u, [None, short_sys, "Be concise."][i % 3], False) + enc(t)))
    for i, (u, _) in enumerate(tasks[::2]):
        out.append((f"think{i}", render_ids(u, None, True)))
    return out


def main():
    cases = build_cases()
    targets = [k for k in cases if not k.endswith("_ctrl")]

    # Part 1: Trace greet_10 under L20_180=-2.7 to see WHY L20 alone didn't stop the cascade!
    print("=== Part 1: Trace greet_10 under L20 E180 bias -2.7 ===")
    uid = set_cmd(enable_diag=True, bias_deltas={"20": {"180": -2.7}})
    (RUNTIME / "diag_on").touch()
    try:
        for old in RUNTIME.glob("diag.*.pt"):
            old.unlink()
        r = probe_top(cases["greet_10"])
        verify_acks(uid)
        per_rank = [torch.load(f, weights_only=False) for f in sorted(RUNTIME.glob("diag.*.pt"))]
        # Locate pos 0 and pos 9
        pos_map = {}
        for ri, d in enumerate(per_rank):
            for rowi, p in enumerate(d["pos"].tolist()):
                if p == 9:
                    pos_map[9] = (ri, rowi)
                elif p == 0 and ri == 0 and rowi == 0:
                    pos_map[0] = (ri, rowi)
        print("greet_10 under L20_180=-2.7:", r)
        for L in range(18, 28):
            ri0, r0 = pos_map[0]
            ri9, r9 = pos_map[9]
            m0 = float(per_rank[ri0]["mlp_out_2455"][L][r0])
            m9 = float(per_rank[ri9]["mlp_out_2455"][L][r9])
            d0 = float(per_rank[ri0]["dim2455_all"][L][r0].abs().max())
            d9 = float(per_rank[ri9]["dim2455_all"][L][r9].abs().max())
            print(f"  L{L:02d}: mlp2455(bos={m0:+9.1f}, last={m9:+8.1f}) | d2455(bos={d0:8.1f}, last={d9:8.1f})")
    finally:
        if (RUNTIME / "diag_on").exists():
            (RUNTIME / "diag_on").unlink()

    # Part 2: Sweep surgical bias sets AND L0-L7 attn_sink!
    print("\n=== Part 2: Surgical Candidates on ALL 11 Hard Failures ===")
    # From 1214_exp1_map.json BOS top-1 experts:
    # L13:182, L16:3, L20:180, L21:320, L22:121, L23:268, L24:339, L25:244, L26:170, L28:7
    candidates = [
        ("base", {"bias_deltas": {}, "attn_sink_deltas": {}}),
        ("L16_3_-2.0", {"bias_deltas": {"16": {"3": -2.0}}}),
        ("L16_3_-2.5", {"bias_deltas": {"16": {"3": -2.5}}}),
        ("L16_-2_L20_-2.7", {"bias_deltas": {"16": {"3": -2.0}, "20": {"180": -2.7}}}),
        ("L13_-1_L16_-2_L20_-2.7", {"bias_deltas": {"13": {"182": -1.0}, "16": {"3": -2.0}, "20": {"180": -2.7}}}),
        ("L20..22_tight", {"bias_deltas": {"20": {"180": -2.7}, "21": {"320": -0.55}, "22": {"121": -0.60}}}),
        ("L20..22_strong", {"bias_deltas": {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}}}),
        ("L20..23_strong", {"bias_deltas": {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}}}),
        ("L20..25_strong", {"bias_deltas": {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}, "24": {"339": -1.0}, "25": {"244": -1.0}}}),
        ("L20..28_strong", {"bias_deltas": {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}, "24": {"339": -1.0}, "25": {"244": -1.0}, "26": {"170": -1.0}, "27": {"22": -1.0}, "28": {"7": -1.5}}}),
        ("L16+L20..23", {"bias_deltas": {"16": {"3": -2.0}, "20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}}}),
        ("L13+16+20..23", {"bias_deltas": {"13": {"182": -1.0}, "16": {"3": -2.0}, "20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}}}),
        ("sink_L0-7_+4", {"attn_sink_deltas": {str(L): 4.0 for L in range(8)}}),
        ("sink_L0-7_+6", {"attn_sink_deltas": {str(L): 6.0 for L in range(8)}}),
        ("sink_L0-7_+8", {"attn_sink_deltas": {str(L): 8.0 for L in range(8)}}),
        ("sink_L0-13_+6", {"attn_sink_deltas": {str(L): 6.0 for L in range(14)}}),
        ("sink_L0-19_+6", {"attn_sink_deltas": {str(L): 6.0 for L in range(20)}}),
        ("sink_L0-19_+8", {"attn_sink_deltas": {str(L): 8.0 for L in range(20)}}),
    ]

    sweep = {}
    for cname, kw in candidates:
        uid = set_cmd(**kw)
        row = {k: probe_top(pids) for k, pids in cases.items()}
        verify_acks(uid)
        fails = [k for k in targets if row[k]["collapsed"]]
        ctrl_ok = sum(1 for k in cases if k.endswith("_ctrl") and not row[k]["collapsed"])
        sweep[cname] = {"kw": kw, "n_fail": len(fails), "fails": fails, "row": row}
        print(f"  [{cname:24s}] fail={len(fails):2d}/11 ctrl={ctrl_ok}/2 | fails={fails}", flush=True)

    # Part 3: Measure exact 48-point KL on top candidates + L20_180_-2.7 alone (sanity check!)
    audit48 = build_audit48()
    kl_list = [
        ("base", {}),
        ("L20_180_-2.7", {"bias_deltas": {"20": {"180": -2.7}}}),
        ("L16_3_-2.0", {"bias_deltas": {"16": {"3": -2.0}}}),
    ]
    # Add all candidates that got <= 3 fails!
    for cname, info in sweep.items():
        if cname != "base" and info["n_fail"] <= 3:
            kl_list.append((cname, info["kw"]))

    print(f"\n=== Part 3: Exact 48-Point Full-Vocab KL ({len(kl_list)-1} arms) ===")
    (RUNTIME / "dump_logits").touch()
    kl_out = {}
    base_dist = {}
    try:
        for aname, kw in kl_list:
            uid = set_cmd(**kw)
            kls, tvs, flips, ez = [], [], 0, 0
            for idx_i, (k, pids) in enumerate(audit48):
                logp, tid = fetch_full_logprobs(pids)
                if idx_i == 0:
                    verify_acks(uid)
                if aname == "base":
                    base_dist[k] = (logp, tid)
                else:
                    blp, btid = base_dist[k]
                    bp, p = np.exp(blp), np.exp(logp)
                    kl = max(0.0, float(np.sum(bp * (blp - logp))))
                    tv = float(0.5 * np.sum(np.abs(bp - p)))
                    kls.append(kl)
                    tvs.append(tv)
                    if tid != btid:
                        flips += 1
                    if kl < 1e-6 and tv < 1e-5:
                        ez += 1
            verify_acks(uid)
            if aname != "base":
                kl_out[aname] = {
                    "mean_kl": round(float(np.mean(kls)), 6),
                    "max_kl": round(float(np.max(kls)), 6),
                    "mean_tv": round(float(np.mean(tvs)), 6),
                    "top1_flips": flips,
                    "exact_zero": ez,
                }
                nf = sweep[aname]["n_fail"] if aname in sweep else -1
                print(
                    f"  {aname:24s} (fail={nf:2d}/11): mean_KL={kl_out[aname]['mean_kl']:.6f}  "
                    f"max_KL={kl_out[aname]['max_kl']:.6f}  flips={flips}/48  exact_zero={ez}/48",
                    flush=True,
                )
    finally:
        if (RUNTIME / "dump_logits").exists():
            (RUNTIME / "dump_logits").unlink()

    # Reset cleanly to base
    uid = set_cmd(bias_deltas={}, attn_sink_deltas={})
    _ = probe_top(cases["greet_10"])
    verify_acks(uid)

    (RUNTIME / "exp3b_discovery.json").write_text(json.dumps({"sweep": sweep, "kl48": kl_out}, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp3b_discovery.json successfully!")


if __name__ == "__main__":
    main()
