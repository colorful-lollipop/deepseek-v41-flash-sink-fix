"""Experiment 3 (Stage 1): Surgical MoE e_score_correction_bias Calibration Sweep + Exact 48-Position Full-Vocab KL."""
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


def render_ids(user_msg: str, sys_msg: str | None = None, think: bool = False) -> list[int]:
    msgs = ([] if sys_msg is None else [{"role": "system", "content": sys_msg}]) + [
        {"role": "user", "content": user_msg}
    ]
    kw = {} if think else {"chat_template_kwargs": {"thinking": False}, "reasoning_effort": "none"}
    return api("tokenize", messages=msgs, **kw)["tokens"]


def set_cmd(**kw) -> str:
    uid = uuid.uuid4().hex
    payload = {"uuid": uid, **kw}
    tmp = RUNTIME / "command.tmp"
    tmp.write_text(json.dumps(payload))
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
    return {
        "top1": top1,
        "p1": round(math.exp(lp1), 4),
        "top3": [(t, round(math.exp(lp), 4)) for t, lp in list(z.items())[:3]],
        "collapsed": is_flat,
    }


def fetch_full_logprobs(pids: list[int]):
    """Run one serial request with dump_logits enabled and return exact FP64 log-prob vector [129280] + top1 token_id."""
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
    raise RuntimeError(f"Could not match dumped logits for tid={tid}, lp={lp}")


def build_diagnostic_cases():
    hi_plain = render_ids("hi", None, False)
    hello_sys = render_ids("hello", short_sys, False)
    count_base = render_ids("从1数到20", "你只输出数字，用空格分隔。", False)
    json_base = render_ids('Output {"ok":true}', None, False)
    desk_base = render_ids("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False)
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    d128 = [0] + ref + [8295] * (128 - 4 - len(G)) + G
    d129 = [0] + ref + [8295] * (129 - 4 - len(G)) + G
    cf_file = RUNTIME / "replay_prompts.json"
    replay = json.loads(cf_file.read_text()) if cf_file.exists() else {}

    cases = {
        "greet_10": (hi_plain + enc("Hi there! How can"), " I"),
        "greet_what_I": (hi_plain + enc("Hi! What can I"), " help"),
        "greet_hello_sys": (hello_sys + enc("Hello! How can"), " I"),
        "count_123": (count_base + enc("1 2 3 "), "4"),
        "json_ok": (json_base + enc('{"ok":'), "true"),
        "literal_desk": (desk_base + enc("DESKTOP_RO"), "UT"),
        "d128": (d128, " I"),
        "d129_ctrl": (d129, " I"),
        "what_can_ctrl": (hi_plain + enc("Hi! What can"), " I"),
    }
    for k in ("replayrR", "replay7R", "replay9R", "replayxR"):
        if k in replay:
            cases[k] = (replay[k], " I")
    return cases


def build_audit48():
    """Exact 48 normal audit positions (blind audit48 set)."""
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
    cases = build_diagnostic_cases()
    # Allow custom extra configs passed via /runtime/sweep_configs.json if desired
    cfg_file = RUNTIME / "sweep_configs.json"
    if cfg_file.exists():
        configs = json.loads(cfg_file.read_text())
    else:
        configs = [
            ("base", {}),
            ("L20_180_-0.5", {"20": {"180": -0.5}}),
            ("L20_180_-1.0", {"20": {"180": -1.0}}),
            ("L20_180_-1.5", {"20": {"180": -1.5}}),
            ("L20_180_-2.0", {"20": {"180": -2.0}}),
            ("L20_180_-2.5", {"20": {"180": -2.5}}),
            ("L20_180_-2.7", {"20": {"180": -2.7}}),
            ("L20_180_-2.9", {"20": {"180": -2.9}}),
            ("L20_180_-3.0", {"20": {"180": -3.0}}),
            ("L20_180_-5.0", {"20": {"180": -5.0}}),
            ("L13_182_-2.0", {"13": {"182": -2.0}}),
            ("L13_-1_L20_-2.5", {"13": {"182": -1.0}, "20": {"180": -2.5}}),
            ("L13_-1_L20_-2.7", {"13": {"182": -1.0}, "20": {"180": -2.7}}),
            ("L20_-2.7_L21_-1", {"20": {"180": -2.7}, "21": {"320": -1.0}}),
        ]

    sweep_res = {}
    target_names = [k for k in cases if not k.endswith("_ctrl")]
    for cname, deltas in configs:
        uid = set_cmd(enable_diag=True, bias_deltas=deltas)
        row = {}
        for k, (pids, _) in cases.items():
            row[k] = probe_top(pids)
        ack = verify_acks(uid)
        n_fail = sum(1 for k in target_names if row[k]["collapsed"])
        n_ctrl_ok = sum(1 for k in cases if k.endswith("_ctrl") and not row[k]["collapsed"])
        sweep_res[cname] = {"deltas": deltas, "n_fail": n_fail, "cases": row}
        fails = [k for k in target_names if row[k]["collapsed"]]
        print(f"[{cname:16s}] fail={n_fail:2d}/{len(target_names)} ctrl_ok={n_ctrl_ok}/2 | fails={fails}")
        if n_fail <= 2:
            print("   top1s:", {k: (row[k]["top1"], row[k]["p1"]) for k in target_names})

    # Measure exact 48-position full-vocab KL on base, base_repeat, best bias configs, and optional L8 avg_2048_30
    audit48 = build_audit48()
    kl_arms = [("base", {}, None), ("base_repeat", {}, None)]
    # Pick best bias configs that achieved minimum failures
    best_bias = sorted(
        [(c, d) for c, d in configs if c != "base"],
        key=lambda x: (sweep_res[x[0]]["n_fail"], sum(abs(v) for sub in x[1].values() for v in sub.values())),
    )[:3]
    for cname, deltas in best_bias:
        kl_arms.append((cname, deltas, None))
    if (RUNTIME / "avg_2048_30.raw").exists():
        kl_arms.append(("L8_avg_2048_30", {}, ("avg_2048_30.raw", "avg_2048_30")))

    print("\n=== Measuring Exact 129,280-Vocab KL across 48 Normal Audit Positions ===")
    (RUNTIME / "dump_logits").touch()
    kl_res = {}
    base_dist = {}
    try:
        for aname, deltas, l8 in kl_arms:
            kw = {"bias_deltas": deltas}
            if l8 is not None:
                kw["l8_patch_file"], kw["l8_patch_key"] = l8
            uid = set_cmd(**kw)
            kls = []
            tvs = []
            flips = 0
            exact_zero = 0
            for idx_i, (k, pids) in enumerate(audit48):
                logp, tid = fetch_full_logprobs(pids)
                if idx_i == 0:
                    verify_acks(uid)
                if aname == "base":
                    base_dist[k] = (logp, tid)
                else:
                    blp, btid = base_dist[k]
                    bp = np.exp(blp)
                    p = np.exp(logp)
                    kl = float(np.sum(bp * (blp - logp)))
                    tv = float(0.5 * np.sum(np.abs(bp - p)))
                    kls.append(max(0.0, kl))
                    tvs.append(tv)
                    if tid != btid:
                        flips += 1
                    if kl < 1e-6 and tv < 1e-5:
                        exact_zero += 1
            verify_acks(uid)
            if aname != "base":
                kl_res[aname] = {
                    "mean_kl": round(float(np.mean(kls)), 6),
                    "max_kl": round(float(np.max(kls)), 6),
                    "mean_tv": round(float(np.mean(tvs)), 6),
                    "top1_flips": flips,
                    "exact_zero_count": exact_zero,
                    "total": len(audit48),
                }
                print(
                    f"  {aname:18s}: mean_KL={kl_res[aname]['mean_kl']:.6f}  max_KL={kl_res[aname]['max_kl']:.6f}  "
                    f"top1_flips={flips}/48  exact_zero={exact_zero}/48"
                )
    finally:
        if (RUNTIME / "dump_logits").exists():
            (RUNTIME / "dump_logits").unlink()

    # Reset cleanly to base
    uid = set_cmd(bias_deltas={})
    _ = probe_top(cases["greet_10"][0])
    verify_acks(uid)

    (RUNTIME / "exp3_sweep.json").write_text(
        json.dumps({"sweep": sweep_res, "kl48": kl_res}, ensure_ascii=False, indent=1)
    )
    print("\nSaved /runtime/exp3_sweep.json successfully!")


if __name__ == "__main__":
    main()
