"""Experiment 3C: Minimal Sink-Bias Subsets (2-10 FP32 scalars) + BOS-Preserving Margin Verification + Exact KL."""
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


def measure_bos_and_last_2455(pids: list[int]):
    (RUNTIME / "diag_on").touch()
    try:
        for old in RUNTIME.glob("diag.*.pt"):
            old.unlink()
        r = probe_top(pids)
        per_rank = [torch.load(f, weights_only=False) for f in sorted(RUNTIME.glob("diag.*.pt"))]
        d_bos, d_last = -1.0, -1.0
        for ri, d in enumerate(per_rank):
            pos = d["pos"].tolist()
            d39 = d["dim2455_all"][39].abs().max(dim=-1).values.tolist()
            for rowi, p in enumerate(pos):
                if p == 0 and ri == 0 and rowi == 0:
                    d_bos = d39[rowi]
                if p == len(pids) - 1:
                    d_last = d39[rowi]
        return r, round(d_bos, 1), round(d_last, 1)
    finally:
        if (RUNTIME / "diag_on").exists():
            (RUNTIME / "diag_on").unlink()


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
    return {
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

    # Test minimal subsets & BOS-preserving tight deltas!
    candidates = [
        ("base", {}),
        ("1_L28_7_-1.0", {"28": {"7": -1.0}}),
        ("1_L28_7_-1.5", {"28": {"7": -1.5}}),
        ("2_L20+L28_bossafe", {"20": {"180": -2.7}, "28": {"7": -1.0}}),
        ("2_L20+L28_strong", {"20": {"180": -2.7}, "28": {"7": -1.5}}),
        ("3_L20+21+28_bossafe", {"20": {"180": -2.7}, "21": {"320": -0.50}, "28": {"7": -1.0}}),
        ("3_L20+21+28_strong", {"20": {"180": -2.7}, "21": {"320": -1.0}, "28": {"7": -1.5}}),
        ("4_L20+21+24+28_str", {"20": {"180": -2.7}, "21": {"320": -1.0}, "24": {"339": -1.0}, "28": {"7": -1.5}}),
        ("5_L20..23+28_str", {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}, "28": {"7": -1.5}}),
        ("6_L20..24+28_str", {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}, "24": {"339": -1.0}, "28": {"7": -1.5}}),
        ("7_L20..26+28_bossafe", {"20": {"180": -2.7}, "21": {"320": -0.50}, "22": {"121": -0.55}, "23": {"268": -0.55}, "24": {"339": -0.30}, "25": {"244": -0.35}, "26": {"170": -0.45}, "28": {"7": -1.0}}),
        ("8_L20..26+28_mid", {"20": {"180": -2.7}, "21": {"320": -0.55}, "22": {"121": -0.60}, "23": {"268": -0.60}, "24": {"339": -0.35}, "25": {"244": -0.40}, "26": {"170": -0.50}, "28": {"7": -1.05}}),
        ("9_L20..28_strong", {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}, "24": {"339": -1.0}, "25": {"244": -1.0}, "26": {"170": -1.0}, "27": {"22": -1.0}, "28": {"7": -1.5}}),
        ("10_L20..28+36_str", {"20": {"180": -2.7}, "21": {"320": -1.0}, "22": {"121": -1.0}, "23": {"268": -1.0}, "24": {"339": -1.0}, "25": {"244": -1.0}, "26": {"170": -1.0}, "27": {"22": -1.0}, "28": {"7": -1.5}, "36": {"370": -2.0}}),
    ]

    print("=== Minimal Bias-Set Sweep + BOS dim2455 Preservation ===")
    sweep = {}
    for cname, deltas in candidates:
        uid = set_cmd(enable_diag=True, bias_deltas=deltas, attn_sink_deltas={})
        # Check BOS & last dim2455 on greet_10
        r_g10, d_bos, d_last = measure_bos_and_last_2455(cases["greet_10"])
        verify_acks(uid)
        row = {"greet_10": r_g10}
        for k, pids in cases.items():
            if k != "greet_10":
                row[k] = probe_top(pids)
        fails = [k for k in targets if row[k]["collapsed"]]
        sweep[cname] = {
            "deltas": deltas,
            "n_params": len(deltas),
            "n_fail": len(fails),
            "fails": fails,
            "bos_d2455": d_bos,
            "last_d2455": d_last,
            "row": row,
        }
        print(f"  [{cname:22s}] k={len(deltas):2d} fail={len(fails):2d}/11 | bos_2455={d_bos:8.1f} last_2455={d_last:7.1f} | fails={fails}", flush=True)

    # Exact 48-point KL on all 0/11 or 1/11 winners
    audit48 = build_audit48()
    kl_arms = [("base", {})]
    for cname, info in sweep.items():
        if cname != "base" and info["n_fail"] <= 2:
            kl_arms.append((cname, info["deltas"]))

    print(f"\n=== Exact 48-Point KL on Winners ({len(kl_arms)-1} arms) ===")
    (RUNTIME / "dump_logits").touch()
    kl_out = {}
    base_dist = {}
    try:
        for aname, deltas in kl_arms:
            uid = set_cmd(bias_deltas=deltas, attn_sink_deltas={})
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
                    "flips": flips,
                    "exact_zero": ez,
                    "n_fail": sweep[aname]["n_fail"],
                    "bos_d2455": sweep[aname]["bos_d2455"],
                }
                print(
                    f"  {aname:22s}: fail={sweep[aname]['n_fail']}/11 bos2455={sweep[aname]['bos_d2455']:8.1f} "
                    f"mean_KL={kl_out[aname]['mean_kl']:.6f} max_KL={kl_out[aname]['max_kl']:.6f} flips={flips}/48 ez={ez}/48",
                    flush=True,
                )
    finally:
        if (RUNTIME / "dump_logits").exists():
            (RUNTIME / "dump_logits").unlink()

    uid = set_cmd(bias_deltas={}, attn_sink_deltas={})
    _ = probe_top(cases["greet_10"])
    verify_acks(uid)

    (RUNTIME / "exp3c_minimal.json").write_text(json.dumps({"sweep": sweep, "kl48": kl_out}, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp3c_minimal.json successfully!")


if __name__ == "__main__":
    main()
