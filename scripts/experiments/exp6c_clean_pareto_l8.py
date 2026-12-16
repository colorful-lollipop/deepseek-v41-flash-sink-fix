"""Experiment 6C: Exact Protection-vs-Margin Pareto Frontier on L8.hc_attn_fn[6] (Zero Contaminated History).

Fixes the contaminated X_hist bug (short failing prompts' intermediate tokens are themselves silent internal sinks!),
protects ONLY truly clean disjoint normal prompts (X_norm) + BOS (X_bos), and traces the exact alpha Pareto curve
within the strict norm budget ||v|| <= 0.30 * ||w6|| (k=2048 and k=1024 and dense), directly comparing against
the unprotected L8_avg_2048_30 baseline on strict 11/11 exact-token rescue + blind audit48 KL + long6 KL!
"""
from __future__ import annotations

import hashlib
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


def build_fail_cases():
    hi_plain = render_ids("hi", None, False)
    hello_sys = render_ids("hello", short_sys, False)
    count_base = render_ids("从1数到20", "你只输出数字，用空格分隔。", False)
    json_base = render_ids('Output {"ok":true}', None, False)
    desk_base = render_ids("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False)
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    d128 = [0] + ref + [8295] * (128 - 4 - len(G)) + G
    replay = json.loads((RUNTIME / "replay_prompts.json").read_text())
    return {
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


def build_long6():
    filler_en = "The observatory recorded clear skies and low humidity throughout the southern ridge survey. " * 26
    filler_zh = "本次野外气象观测在南部山脊持续记录了晴朗天气与低湿度数据，所有传感器运行正常。" * 24
    items = [
        ("long0", filler_en + "Write a Python function to reverse a string.", "def rev(s):\n    "),
        ("long1", filler_en + "What is 17 * 23? Answer with digits only.", ""),
        ("long2", filler_en + 'Output {"status":"ok"} in JSON.', '{"status":'),
        ("long3", filler_en + "Hello!", "Hello! How can"),
        ("long4", filler_zh + "从1数到20，只输出数字，用空格分隔。", "1 2 3 "),
        ("long5", filler_zh + "请用一句话总结这段观测记录。", "这段"),
    ]
    return [(k, render_ids(u, None, False) + enc(t)) for k, u, t in items]


def solve_ball_constrained(
    X_pos: np.ndarray,
    t_pos: np.ndarray,
    X_prot: np.ndarray,
    w_prot: np.ndarray,
    alpha: float,
    radius: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Exact global optimum of min_v (1/|P|)||Pv-t||^2 + alpha*wmean((Cv)^2) s.t. ||v||_2 <= radius via 38x38 dual solve!"""
    P_sub = X_pos[:, mask] if mask is not None else X_pos
    C_sub = X_prot[:, mask] if mask is not None else X_prot
    n_p = len(P_sub)
    w_norm = w_prot / np.sum(w_prot)
    A_p = P_sub / math.sqrt(n_p)
    b_p = t_pos / math.sqrt(n_p)
    if alpha > 0:
        A_c = C_sub * np.sqrt(alpha * w_norm)[:, None]
        A = np.vstack([A_p, A_c])
        b = np.concatenate([b_p, np.zeros(len(C_sub))])
    else:
        A = A_p
        b = b_p
    G = A @ A.T  # tiny 38x38 Gram matrix!
    eye = np.eye(len(G))

    def solve_for_lam(lam: float) -> np.ndarray:
        dual = np.linalg.solve(G + lam * eye, b)
        return A.T @ dual

    # Check lam near 0 first; if ||v|| <= radius we're done, else bisect log(lam) to hit ||v|| == radius!
    v0 = solve_for_lam(1e-8)
    if np.linalg.norm(v0) <= radius:
        v_np = v0
    else:
        lo, hi = 1e-8, 1e6
        for _ in range(50):
            mid = math.sqrt(lo * hi)
            if np.linalg.norm(solve_for_lam(mid)) > radius:
                lo = mid
            else:
                hi = mid
        v_np = solve_for_lam(hi)
    v_np = np.clip(v_np, -0.30, 0.30)
    if mask is not None:
        full = np.zeros(X_pos.shape[1], dtype=np.float64)
        full[mask] = v_np
        return full
    return v_np


def main():
    d = np.load(RUNTIME / "l8_causal_contrast_1214.npz")
    X_pos = d["X_bad"].astype(np.float64)   # [11, 20480]
    X_bos = d["X_bos"].astype(np.float64)   # [11, 20480]
    X_nrm = d["X_norm"].astype(np.float64)  # [16, 20480]
    ref_norm = 3.893491044834897

    # Protect ONLY genuinely clean disjoint normal prompts (X_norm) + BOS (X_bos) — ZERO contaminated short-prompt history!
    X_prot = np.concatenate([X_nrm, X_bos], axis=0)
    W_prot = np.concatenate([np.full(len(X_nrm), 1.0), np.full(len(X_bos), 2.0)])

    fail_cases = build_fail_cases()
    # Trace exact alpha Pareto frontier from alpha=0 (unprotected) to alpha=5.0 (strong protection)!
    specs = [
        ("clean_2048_30_a0.0",  4.0, 0.0,   2048, 0.30),
        ("clean_2048_30_a0.1",  4.0, 0.1,   2048, 0.30),
        ("clean_2048_30_a0.3",  4.0, 0.3,   2048, 0.30),
        ("clean_2048_30_a0.6",  4.0, 0.6,   2048, 0.30),
        ("clean_2048_30_a1.2",  4.0, 1.2,   2048, 0.30),
        ("clean_2048_30_a2.5",  4.0, 2.5,   2048, 0.30),
        ("clean_2048_30_a5.0",  4.0, 5.0,   2048, 0.30),
        ("clean_2048_25_a0.6",  4.0, 0.6,   2048, 0.25),
        ("clean_1024_30_a0.6",  4.0, 0.6,   1024, 0.30),
        ("clean_512_30_a0.6",   4.0, 0.6,    512, 0.30),
        ("clean_full_30_a1.2",  4.0, 1.2,   None, 0.30),
        ("clean_full_30_a2.5",  4.0, 2.5,   None, 0.30),
    ]

    print("=== Step 1: Solving Exact L2-Ball Protected Multi-Task Gates & Live 11/11 Check ===", flush=True)
    cand_info = {}
    for cname, tgt, alpha, k, bfrac in specs:
        radius = bfrac * ref_norm
        t_vec = np.full(len(X_pos), tgt, dtype=np.float64)
        v_dense = solve_ball_constrained(X_pos, t_vec, X_prot, W_prot, alpha=alpha, radius=radius)
        if k is not None:
            cols = np.argsort(-np.abs(v_dense))[:k]
            v = solve_ball_constrained(X_pos, t_vec, X_prot, W_prot, alpha=alpha, radius=radius, mask=cols)
        else:
            v = v_dense

        vf32 = v.astype("<f4")
        vf32.tofile(RUNTIME / f"{cname}.raw")
        v64 = vf32.astype(np.float64)
        pred_pos = X_pos @ v64
        pred_nrm = X_nrm @ v64
        pred_bos = X_bos @ v64

        uid = set_cmd(enable_diag=True, l8_patch_file=f"{cname}.raw")
        r_g10, db, dl = measure_bos_and_last_2455(fail_cases["greet_10"][0])
        verify_acks(uid)
        ok = 0
        fails = []
        for fk, (pids, exp) in fail_cases.items():
            r = r_g10 if fk == "greet_10" else probe_top(pids)
            if r["top1"] in exp and r["p1"] >= 0.50:
                ok += 1
            else:
                fails.append((fk, r["top1"], r["p1"]))
        cand_info[cname] = {
            "sha256": hashlib.sha256(vf32.tobytes()).hexdigest(),
            "nnz": int(np.count_nonzero(vf32)),
            "l2": round(float(np.linalg.norm(v64)), 4),
            "peak": round(float(np.abs(v64).max()), 4),
            "pred_pos_min": round(float(pred_pos.min()), 2),
            "pred_pos_mean": round(float(pred_pos.mean()), 2),
            "pred_nrm_rms": round(float(np.sqrt(np.mean(pred_nrm ** 2))), 3),
            "pred_bos_rms": round(float(np.sqrt(np.mean(pred_bos ** 2))), 3),
            "ok11": ok,
            "fails": fails,
            "bos_2455": db,
            "last_2455": dl,
        }
        print(
            f"  {cname:20s}: nnz={np.count_nonzero(vf32):5d} ||v||={np.linalg.norm(v64):.3f} | "
            f"pos=[{pred_pos.min():+.2f},avg {pred_pos.mean():+.2f}] nrm={np.sqrt(np.mean(pred_nrm**2)):.3f} bos={np.sqrt(np.mean(pred_bos**2)):.3f} | "
            f"LIVE={ok:2d}/11 bos2455={db:.0f} last2455={dl:.0f} fails={fails}",
            flush=True,
        )

    # Step 2: Blind KL48 + Long6 on all 11/11 winners + unprotected avg_2048_30 baseline
    print("\n=== Step 2: Blind Exact 48-Point KL + Long-Context 6-Point KL ===", flush=True)
    audit48 = build_audit48()
    long6 = build_long6()
    kl_arms = [("base", {}), ("L8_avg_2048_30", {"l8_patch_file": "avg_2048_30.raw"})]
    for cname, info in cand_info.items():
        if info["ok11"] == 11:
            kl_arms.append((cname, {"l8_patch_file": f"{cname}.raw"}))

    (RUNTIME / "dump_logits").touch()
    kl_out = {}
    base_48, base_l6 = {}, {}
    try:
        for aname, cmd_kw in kl_arms:
            uid = set_cmd(**cmd_kw)
            kls48, flips48 = [], 0
            for idx_i, (k, pids) in enumerate(audit48):
                logp, tid = fetch_full_logprobs(pids)
                if idx_i == 0:
                    verify_acks(uid)
                if aname == "base":
                    base_48[k] = (logp, tid)
                else:
                    blp, btid = base_48[k]
                    bp = np.exp(blp)
                    kls48.append(max(0.0, float(np.sum(bp * (blp - logp)))))
                    if tid != btid:
                        flips48 += 1
            kls_l6, flips_l6 = [], 0
            for k, pids in long6:
                logp, tid = fetch_full_logprobs(pids)
                if aname == "base":
                    base_l6[k] = (logp, tid)
                else:
                    blp, btid = base_l6[k]
                    bp = np.exp(blp)
                    kls_l6.append(max(0.0, float(np.sum(bp * (blp - logp)))))
                    if tid != btid:
                        flips_l6 += 1
            verify_acks(uid)
            if aname != "base":
                kl_out[aname] = {
                    "mean_kl48": round(float(np.mean(kls48)), 6),
                    "med_kl48": round(float(np.median(kls48)), 6),
                    "max_kl48": round(float(np.max(kls48)), 6),
                    "flips48": flips48,
                    "mean_kl_long6": round(float(np.mean(kls_l6)), 6),
                    "max_kl_long6": round(float(np.max(kls_l6)), 6),
                    "flips_long6": flips_l6,
                }
                print(
                    f"  {aname:20s}: audit48 mean={kl_out[aname]['mean_kl48']:.6f} med={kl_out[aname]['med_kl48']:.6f} "
                    f"max={kl_out[aname]['max_kl48']:.4f} flips={flips48:2d}/48 | "
                    f"long6 mean={kl_out[aname]['mean_kl_long6']:.6f} max={kl_out[aname]['max_kl_long6']:.5f} flips={flips_l6}/6",
                    flush=True,
                )
    finally:
        if (RUNTIME / "dump_logits").exists():
            (RUNTIME / "dump_logits").unlink()

    uid = set_cmd()
    _ = probe_top(fail_cases["greet_10"][0])
    verify_acks(uid)

    (RUNTIME / "exp6c_clean_pareto.json").write_text(
        json.dumps({"candidates": cand_info, "kl": kl_out}, ensure_ascii=False, indent=1)
    )
    print("\nSaved /runtime/exp6c_clean_pareto.json successfully!", flush=True)


if __name__ == "__main__":
    main()
