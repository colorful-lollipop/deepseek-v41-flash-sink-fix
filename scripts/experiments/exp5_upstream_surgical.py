"""Experiment 5: True-Token Upstream Discovery — Sparse Per-Head attn_sink (L0-L7) & Static mHC hc_attn_base.

Uses STRICT EXACT-TOKEN ORACLE (never is_flat!) across all 11 failure cases:
  greet_10 -> ' I', greet_what_I -> ' help'/' do'/' assist', greet_hello_sys -> ' I',
  count_123 -> '4', json_ok -> 'true', literal_desk -> 'UT', d128 -> ' I',
  replayrR/7R/9R/xR -> ' I'.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch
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
        logprobs=5,
        cache_salt=uuid.uuid4().hex,
    )
    z = resp["choices"][0]["logprobs"]["top_logprobs"][0]
    top1, lp1 = next(iter(z.items()))
    return {"top1": top1, "p1": round(math.exp(lp1), 4)}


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
    replay = json.loads((RUNTIME / "replay_prompts.json").read_text())
    cases = {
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
    return cases


def is_clean(res: dict, expected: set[str], min_p: float = 0.50) -> bool:
    return res["top1"] in expected and res["p1"] >= min_p


def eval_cases(cases: dict, subset: list[str], cmd_kw: dict, min_p: float = 0.50):
    uid = set_cmd(**cmd_kw)
    out = {}
    ok = 0
    for idx_i, k in enumerate(subset):
        pids, exp = cases[k]
        r = probe_top(pids)
        if idx_i == 0:
            verify_acks(uid)
        passed = is_clean(r, exp, min_p)
        out[k] = {**r, "ok": passed}
        if passed:
            ok += 1
    return ok, out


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
    all11 = list(cases.keys())
    core6 = ["greet_10", "greet_hello_sys", "count_123", "json_ok", "literal_desk", "d128"]
    results = {}

    # 1. Verify base & L0-7 attn_sink uniform sweep (+4, +5, +5.5, +6, +7, +8)
    print("=== Part A: Layer-level attn_sink scan (strict exact-token oracle!) ===", flush=True)
    part_a = {}
    for name, sd in [
        ("base", {}),
        ("L0-7_+5.0", {str(L): 5.0 for L in range(8)}),
        ("L0-7_+5.5", {str(L): 5.5 for L in range(8)}),
        ("L0-7_+6.0", {str(L): 6.0 for L in range(8)}),
        ("L0-7_+7.0", {str(L): 7.0 for L in range(8)}),
        ("L0-7_+8.0", {str(L): 8.0 for L in range(8)}),
        ("L0-3_+6.0", {str(L): 6.0 for L in range(4)}),
        ("L0-3_+8.0", {str(L): 8.0 for L in range(4)}),
        ("L0-1_+8.0", {"0": 8.0, "1": 8.0}),
        ("L0-1_+12.0", {"0": 12.0, "1": 12.0}),
        ("L2-7_+8.0", {str(L): 8.0 for L in range(2, 8)}),
        ("L0_+10.0", {"0": 10.0}),
        ("L1_+10.0", {"1": 10.0}),
        ("L2_+10.0", {"2": 10.0}),
        ("L3_+10.0", {"3": 10.0}),
        ("L4_+10.0", {"4": 10.0}),
        ("L5_+10.0", {"5": 10.0}),
        ("L6_+10.0", {"6": 10.0}),
        ("L7_+10.0", {"7": 10.0}),
        ("L8_+10.0", {"8": 10.0}),
    ]:
        ok, out = eval_cases(cases, all11, {"attn_sink_deltas": sd})
        fails = [k for k in all11 if not out[k]["ok"]]
        part_a[name] = {"ok": ok, "fails": fails, "out": out}
        print(f"  {name:14s}: {ok:2d}/11 | fails={fails}", flush=True)

    # Leave-one-layer-out from L0-7_+7.0 to find exact minimal layer set
    print("\n=== Part A2: Leave-one-layer-out from L0-7 (+7.0) ===", flush=True)
    active_layers = list(range(8))
    for L in range(8):
        trial = [x for x in active_layers if x != L]
        ok, out = eval_cases(cases, all11, {"attn_sink_deltas": {str(x): 7.0 for x in trial}})
        status = "DROP" if ok == 11 else "KEEP"
        print(f"  drop L{L} -> {ok:2d}/11 ({status}) fails={[k for k in all11 if not out[k]['ok']]}", flush=True)
        if ok == 11:
            active_layers = trial
    print(f"  >>> Minimal layer set at +7.0: {active_layers}", flush=True)

    # Also test greedy minimal layer set at +8.0 and +10.0
    for amp in (8.0, 10.0):
        al = list(range(8))
        for L in range(7, -1, -1):
            trial = [x for x in al if x != L]
            ok, _ = eval_cases(cases, all11, {"attn_sink_deltas": {str(x): amp for x in trial}})
            if ok == 11:
                al = trial
        print(f"  >>> Greedy minimal layer set (drop high->low) at +{amp}: {al}", flush=True)
        part_a[f"min_layers_{amp}"] = al
    results["part_a"] = part_a

    # 2. Part B: Static mHC hc_attn_base[6] scan at L0..L11
    print("\n=== Part B: Static mHC hc_attn_base[6] (H_post[2]) scan ===", flush=True)
    part_b = {}
    for name, hb in [
        ("L8_b6_-1.0", {"8": {"6": -1.0}}),
        ("L8_b6_-2.0", {"8": {"6": -2.0}}),
        ("L8_b6_-3.0", {"8": {"6": -3.0}}),
        ("L8_b6_-5.0", {"8": {"6": -5.0}}),
        ("L8_b6_+2.0", {"8": {"6": +2.0}}),
        ("L8_b6_+5.0", {"8": {"6": +5.0}}),
        ("L0-7_b6_-2", {str(L): {"6": -2.0} for L in range(8)}),
        ("L8-11_b6_-2", {str(L): {"6": -2.0} for L in range(8, 12)}),
    ]:
        ok, out = eval_cases(cases, core6, {"hc_attn_base_deltas": hb})
        part_b[name] = {"ok": ok, "out": out}
        print(f"  {name:14s}: {ok}/6 | {[(k, out[k]['top1'], out[k]['p1']) for k in core6]}", flush=True)
    results["part_b"] = part_b

    # 3. Part C: Per-Head attn_sink Sparse Pruning!
    # Start from best minimal layer set (or L0..L7 at +7.0) and prune 8-head chunks -> single heads!
    start_layers = part_a.get("min_layers_8.0", active_layers)
    if not start_layers:
        start_layers = list(range(8))
    amp = 8.0
    print(f"\n=== Part C: Per-Head attn_sink Pruning on layers {start_layers} (amp=+{amp}) ===", flush=True)
    # Represent active heads per layer as dict[int, set[int]]
    active_heads = {L: set(range(64)) for L in start_layers}

    def heads_to_cmd(ah: dict[int, set[int]], a: float):
        return {
            "attn_sink_head_deltas": {
                str(L): {str(h): a for h in sorted(hs)} for L, hs in ah.items() if hs
            }
        }

    # Coarse pass: prune 8-head chunks
    for L in start_layers:
        kept_chunks = []
        for c in range(8):
            chunk = set(range(8 * c, 8 * c + 8))
            trial = {k: set(v) for k, v in active_heads.items()}
            trial[L] -= chunk
            ok, _ = eval_cases(cases, all11, heads_to_cmd(trial, amp))
            if ok == 11:
                active_heads = trial
            else:
                kept_chunks.append(c)
        print(f"  L{L}: kept 8-head chunks = {kept_chunks} ({len(active_heads[L])} heads remain)", flush=True)

    # Fine pass: prune individual heads within remaining chunks!
    total_rem = sum(len(v) for v in active_heads.values())
    print(f"  Fine single-head pruning ({total_rem} candidates)...", flush=True)
    for L in start_layers:
        for h in sorted(list(active_heads[L])):
            trial = {k: set(v) for k, v in active_heads.items()}
            trial[L].remove(h)
            ok, _ = eval_cases(cases, all11, heads_to_cmd(trial, amp))
            if ok == 11:
                active_heads = trial
        print(f"  L{L}: final minimal heads = {sorted(active_heads[L])}", flush=True)

    n_min_heads = sum(len(v) for v in active_heads.values())
    print(f"  >>> MINIMAL SPARSE attn_sink HEADS: {n_min_heads} FP32 scalars = { {L: sorted(v) for L, v in active_heads.items() if v} }", flush=True)

    # Also test amplitude sweep on minimal head set (+6, +7, +8, +10, +12) and check single-head importance
    part_c = {
        "start_layers": start_layers,
        "minimal_heads": {str(L): sorted(v) for L, v in active_heads.items() if v},
        "n_heads": n_min_heads,
        "amp_sweep": {},
    }
    for test_amp in (5.0, 6.0, 7.0, 8.0, 10.0, 12.0):
        ok, out = eval_cases(cases, all11, heads_to_cmd(active_heads, test_amp))
        fails = [k for k in all11 if not out[k]["ok"]]
        part_c["amp_sweep"][str(test_amp)] = {"ok": ok, "fails": fails}
        print(f"  min_heads +{test_amp:4.1f}: {ok:2d}/11 | fails={fails}", flush=True)
    results["part_c"] = part_c

    # 4. Part D: Exact 48-point KL + BOS/last dim2455 check on winners vs unprotected L8 mean baseline
    print("\n=== Part D: Exact 48-Point KL & BOS Preservation on Upstream Winners ===", flush=True)
    audit48 = build_audit48()
    kl_arms = [
        ("base", {}),
        (f"sparse_sink_{n_min_heads}h_+8", heads_to_cmd(active_heads, 8.0)),
        (f"sparse_sink_{n_min_heads}h_+10", heads_to_cmd(active_heads, 10.0)),
        ("uniform_L0-7_+6", {"attn_sink_deltas": {str(L): 6.0 for L in range(8)}}),
        ("L8_avg_2048_30", {"l8_patch_file": "avg_2048_30.raw", "l8_patch_key": "avg_2048_30"}),
    ]
    # Include static L8 hc_attn_base if any passed 6/6
    for bname, binfo in part_b.items():
        if binfo["ok"] == 6:
            kl_arms.append((bname, {"hc_attn_base_deltas": {"8": {"6": float(bname.split("_")[-1])}}}))

    # Measure bos_2455 & last_2455 on greet_10 for each KL arm
    d2455_check = {}
    for aname, cmd_kw in kl_arms:
        uid = set_cmd(enable_diag=True, **cmd_kw)
        r_g10, db, dl = measure_bos_and_last_2455(cases["greet_10"][0])
        verify_acks(uid)
        d2455_check[aname] = {"greet_10": r_g10, "bos_2455": db, "last_2455": dl}
        print(f"  [dim2455] {aname:24s}: top1={r_g10['top1']!r:6s} p1={r_g10['p1']:.4f} | bos_2455={db:8.1f} last_2455={dl:7.1f}", flush=True)

    (RUNTIME / "dump_logits").touch()
    kl_out = {}
    base_dist = {}
    try:
        for aname, cmd_kw in kl_arms:
            uid = set_cmd(**cmd_kw)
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
                    "median_kl": round(float(np.median(kls)), 6),
                    "flips": flips,
                    "exact_zero": ez,
                    **d2455_check[aname],
                }
                print(
                    f"  [KL48]    {aname:24s}: mean_KL={kl_out[aname]['mean_kl']:.6f} med_KL={kl_out[aname]['median_kl']:.6f} "
                    f"max_KL={kl_out[aname]['max_kl']:.6f} flips={flips}/48",
                    flush=True,
                )
    finally:
        if (RUNTIME / "dump_logits").exists():
            (RUNTIME / "dump_logits").unlink()

    # Reset cleanly to base
    uid = set_cmd()
    _ = probe_top(cases["greet_10"][0])
    verify_acks(uid)

    results["d2455_check"] = d2455_check
    results["kl48"] = kl_out
    (RUNTIME / "exp5_upstream.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp5_upstream.json successfully!", flush=True)


if __name__ == "__main__":
    main()
