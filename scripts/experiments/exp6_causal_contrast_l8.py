"""Experiment 6: Layer-8 Causal-Contrast Geometry + Protected Mechanistic Gate Derivation & Blind KL Eval.

1. Captures exact Layer-8 mHC inputs (x = hc_attn_scale[1] * rms_norm(h_4stream)) for:
   - 11 failing prefixes (greet/count/json/literal/d128/think) under BOTH base (x_bad) and Stage-1 L0-L7 BOS-swap (x_clean)
   - 16 completely disjoint normal/code/math/long/number prompts (ZERO overlap with audit48, stress96, inst32, reg40!)
2. Analyzes the exact Stage-1 BOS-contagion shift Delta_z = z_bad - z_clean across mHC streams 0..3 and across tasks,
   plus baseline H_post[2] logits on z_bad vs z_clean vs normal tokens!
3. Derives mechanistic protected L8.hc_attn_fn[6] candidates (pure causal diff, dense protected, sparse 2048/512/256)
   and evaluates all head-to-head vs unprotected L8_avg_2048_30 baseline on strict 11/11 exact-token oracle, bos/last dim2455,
   blind 48-point audit48 KL (with per-item worst-case diagnosis), and long-context (>300 tok) KL!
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
        logprobs=5,
        cache_salt=uuid.uuid4().hex,
    )
    z = resp["choices"][0]["logprobs"]["top_logprobs"][0]
    top1, lp1 = next(iter(z.items()))
    return {"top1": top1, "p1": round(math.exp(lp1), 4), "top3": [(k, round(math.exp(v), 4)) for k, v in list(z.items())[:3]]}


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


def capture_l8_all_pos(pids: list[int]) -> tuple[np.ndarray, dict]:
    """Capture L8 input h [N, 4, 5120] across all 4 PCP ranks, ordered by position 0..N-1."""
    for old in RUNTIME.glob("l8_in.*.pt"):
        old.unlink()
    (RUNTIME / "l8_in_on").touch()
    try:
        r = probe_top(pids)
        by_pos = {}
        for f in sorted(RUNTIME.glob("l8_in.*.pt")):
            d = torch.load(f, weights_only=False)
            pos = d["pos"].tolist()
            h = d["h"].numpy()  # [m, 4, 5120]
            for j, p in enumerate(pos):
                if p not in by_pos:
                    by_pos[p] = h[j]
        assert len(by_pos) == len(pids), f"got {len(by_pos)} != {len(pids)}"
        arr = np.stack([by_pos[p] for p in range(len(pids))], axis=0)  # [N, 4, 5120]
        return arr, r
    finally:
        if (RUNTIME / "l8_in_on").exists():
            (RUNTIME / "l8_in_on").unlink()


def capture_l8_with_l0_7_swap(pids: list[int], key: str) -> tuple[np.ndarray, dict]:
    """Capture L8 input for pids when pos=0 self_attn input is swapped with <space> in L0..L7."""
    space_pids = [223] + pids[1:]
    # 1. Save <space> pos=0 donor in L0..L7
    uid = set_cmd(
        enable_bos_attn=True,
        enable_l8_in=True,
        bos_attn_cfg={"action": "save", "key": key, "layers": list(range(8)), "pos": 0},
    )
    (RUNTIME / "bos_attn_on").touch()
    try:
        _ = probe_top(space_pids)
        verify_acks(uid)
        # 2. Swap pos=0 in L0..L7 and capture L8 input on original pids!
        uid2 = set_cmd(
            enable_bos_attn=True,
            enable_l8_in=True,
            bos_attn_cfg={"action": "swap", "key": key, "layers": list(range(8)), "pos": 0},
        )
        arr, r = capture_l8_all_pos(pids)
        verify_acks(uid2)
        return arr, r
    finally:
        if (RUNTIME / "bos_attn_on").exists():
            (RUNTIME / "bos_attn_on").unlink()


def h_to_z(h_flat: np.ndarray) -> np.ndarray:
    """Exact npu_hc_pre_v3 RMS normalization over 20480 dims (hc_eps = 1e-20)."""
    rms = np.sqrt(np.mean(h_flat.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-20)
    return h_flat.astype(np.float64) / rms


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


def load_l8_params():
    idx = json.loads((Path(MODEL_ROOT) / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for k in ("layers.8.hc_attn_fn", "layers.8.hc_attn_base", "layers.8.hc_attn_scale"):
        with safe_open(MODEL_ROOT + idx[k], framework="pt") as f:
            out[k] = f.get_tensor(k).float().numpy()
    return out["layers.8.hc_attn_fn"][6].astype(np.float64), float(out["layers.8.hc_attn_base"][6]), float(out["layers.8.hc_attn_scale"][1])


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


def build_disjoint_normal():
    """16 normal prompts COMPLETELY DISJOINT from audit48, stress96, inst32, reg40."""
    items = [
        ("Explain the difference between TCP and UDP in two sentences.", None, "TCP is"),
        ("Write a C function that computes factorial iteratively.", None, "int fact(int n) {\n"),
        ("Summarize why glaciers retreat when temperatures rise.", short_sys, "Glaciers retreat"),
        ("What is the boiling point of ethanol at standard pressure?", None, "The boiling point"),
        ("List three properties of prime numbers.", "Be clear.", "1. Every prime"),
        ("Write a YAML snippet defining a Kubernetes Service on port 8080.", None, "apiVersion: v1\nkind:"),
        ("Convert 3.5 kilometers to meters.", None, "3.5 kilometers is"),
        ("Complete the measurements: between 1.0 and 2.5 m, H2 1.3%, 2023:", None, " 96%"),
        ("用两句话解释光合作用的基本过程。", None, "光合作用是"),
        ("写一段简短的古风句子描绘秋夜。", None, "秋夜微凉，"),
        ("简述二叉树前序遍历的步骤。", short_sys, "前序遍历"),
        ("Explain how hash tables handle collisions using chaining.", None, "In separate chaining,"),
        ("Given a list of temperatures in Celsius, write a bash awk one-liner to average them.", None, "awk '{"),
        ("Describe the role of ATP synthase in cellular respiration.", None, "ATP synthase"),
        # Long-context (>300 tokens) prompts (outside SWA window)
        ("Background notes: " + ("The sensor logged stable pressure readings across sector alpha during morning calibration. " * 25) + "What sector was calibrated?", None, "Sector"),
        ("Document excerpt: " + ("In distributed consensus protocols, leaders append entries to replicated logs before committing. " * 25) + "Summarize in one sentence.", None, "In distributed"),
    ]
    return [(f"norm{i}", render_ids(u, s, False) + enc(t)) for i, (u, s, t) in enumerate(items)]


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
    """6 completely clean long-context (>300 tokens) blind prompts to measure KL outside 128-token SWA window."""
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


def solve_protected_hinge(
    X_pos: np.ndarray,
    t_pos: np.ndarray,
    X_protect: np.ndarray,
    w_protect: np.ndarray,
    lam: float = 1e-2,
    steps: int = 800,
    lr: float = 0.05,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convex protected hinge-squared + weighted quadratic protection + L2 ridge via L-BFGS."""
    P = torch.from_numpy(X_pos).double()
    T = torch.from_numpy(t_pos).double()
    C = torch.from_numpy(X_protect).double()
    W = torch.from_numpy(w_protect).double()
    if mask is not None:
        idx = torch.from_numpy(mask).long()
        P_sub = P[:, idx]
        C_sub = C[:, idx]
        d = len(mask)
    else:
        P_sub, C_sub = P, C
        d = P.shape[1]

    v = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([v], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        hinge = torch.clamp(T - P_sub @ v, min=0.0)
        loss_p = (hinge ** 2).mean()
        loss_c = (W * ((C_sub @ v) ** 2)).sum() / W.sum()
        loss_r = lam * (v ** 2).sum()
        loss = loss_p + loss_c + loss_r
        loss.backward()
        return loss

    opt.step(closure)
    v_np = v.detach().numpy()
    if mask is not None:
        full = np.zeros(X_pos.shape[1], dtype=np.float64)
        full[mask] = v_np
        return full
    return v_np


def main():
    w6, b6, scale1 = load_l8_params()
    w6_norm = float(np.linalg.norm(w6))
    print(f"L8 params: ||w6||={w6_norm:.4f}, b6={b6:+.4f}, scale[1]={scale1:.6f}", flush=True)

    fail_cases = build_fail_cases()
    normal_cases = build_disjoint_normal()

    # 1. Capture base (x_bad) and Stage-1 L0-L7 swapped (x_clean) for all 11 failing cases!
    print("\n=== Step 1: Capturing L8 Causal-Contrast Pairs (base vs L0-L7 BOS-swap) ===", flush=True)
    uid = set_cmd(enable_l8_in=True, enable_bos_attn=True)
    _ = probe_top(fail_cases["greet_10"][0])
    verify_acks(uid)

    X_bad_list, X_clean_list, X_hist_list, X_bos_list = [], [], [], []
    z_bad_list, z_clean_list, dz_list = [], [], []
    geom = {}

    for k, (pids, exp) in fail_cases.items():
        h_bad, r_bad = capture_l8_all_pos(pids)
        h_cln, r_cln = capture_l8_with_l0_7_swap(pids, f"cc_{k}")
        zb = h_to_z(h_bad.reshape(len(pids), -1))
        zc = h_to_z(h_cln.reshape(len(pids), -1))
        xb = scale1 * zb
        xc = scale1 * zc

        # Baseline H_post[2] logit = w6 @ x + b6
        logit_bad = float(w6 @ xb[-1] + b6)
        logit_cln = float(w6 @ xc[-1] + b6)
        p2_bad = 2.0 / (1.0 + math.exp(-logit_bad))
        p2_cln = 2.0 / (1.0 + math.exp(-logit_cln))

        dz = zb[-1] - zc[-1]
        stream_energy = [float(np.sum(dz[s * 5120 : (s + 1) * 5120] ** 2)) for s in range(4)]
        tot_e = sum(stream_energy) + 1e-12
        stream_frac = [round(e / tot_e, 4) for e in stream_energy]

        geom[k] = {
            "base_top": (r_bad["top1"], r_bad["p1"]),
            "swap_top": (r_cln["top1"], r_cln["p1"]),
            "logit_bad": round(logit_bad, 4),
            "logit_clean": round(logit_cln, 4),
            "p2_bad": round(p2_bad, 4),
            "p2_clean": round(p2_cln, 4),
            "dz_norm": round(float(np.linalg.norm(dz)), 3),
            "dz_stream_frac": stream_frac,
        }
        print(
            f"  {k:16s}: base={r_bad['top1']!r:5s}({r_bad['p1']:.2f}) -> swap={r_cln['top1']!r:6s}({r_cln['p1']:.2f}) | "
            f"H_post[2]: {p2_bad:.3f} vs clean {p2_cln:.3f} (logit {logit_bad:+.2f} vs {logit_cln:+.2f}) | "
            f"||dz||={np.linalg.norm(dz):.1f} streams={stream_frac}",
            flush=True,
        )
        X_bad_list.append(xb[-1])
        X_clean_list.append(xc[-1])
        X_bos_list.append(xb[0])
        z_bad_list.append(zb[-1])
        z_clean_list.append(zc[-1])
        dz_list.append(dz)
        # Collect intermediate history tokens (skip pos=0 and last)
        if len(pids) > 3:
            step = max(1, (len(pids) - 2) // 6)
            for idx_h in range(1, len(pids) - 1, step):
                X_hist_list.append(xb[idx_h])

    # Pairwise cosine similarity of Delta_z across tasks!
    names11 = list(fail_cases.keys())
    dz_mat = np.stack(dz_list)
    dz_unit = dz_mat / (np.linalg.norm(dz_mat, axis=1, keepdims=True) + 1e-12)
    cos_mat = dz_unit @ dz_unit.T
    print("\n=== Step 2: Cross-Task Cosine Similarity of Stage-1 Contagion Shift (Delta_z at L8) ===", flush=True)
    key_show = ["greet_10", "count_123", "json_ok", "literal_desk", "d128", "replayrR"]
    idxs = [names11.index(k) for k in key_show]
    print("               " + " ".join(f"{k[:8]:>8s}" for k in key_show))
    for i, k in zip(idxs, key_show):
        print(f"  {k:12s} " + " ".join(f"{cos_mat[i, j]:8.3f}" for j in idxs))

    # Capture 16 disjoint normal prompts
    print("\n=== Step 3: Capturing 16 Disjoint Normal Prompts at L8 ===", flush=True)
    X_norm_list = []
    norm_logits = []
    for k, pids in normal_cases:
        h_n, r_n = capture_l8_all_pos(pids)
        zn = h_to_z(h_n.reshape(len(pids), -1))
        xn = scale1 * zn
        X_norm_list.append(xn[-1])
        norm_logits.append(float(w6 @ xn[-1] + b6))
        step = max(1, (len(pids) - 2) // 4)
        for idx_h in range(1, len(pids) - 1, step):
            X_hist_list.append(xn[idx_h])
    print(f"  Normal H_post[2] logit: mean={np.mean(norm_logits):+.3f}, min={np.min(norm_logits):+.3f}, max={np.max(norm_logits):+.3f}", flush=True)

    # Save captured activations so we can also analyze/cross-validate offline!
    np.savez(
        RUNTIME / "l8_causal_contrast_1214.npz",
        names=np.array(names11),
        X_bad=np.stack(X_bad_list),
        X_clean=np.stack(X_clean_list),
        X_bos=np.stack(X_bos_list),
        X_norm=np.stack(X_norm_list),
        X_hist=np.stack(X_hist_list),
        scale1=np.array(scale1),
        w6=w6,
        b6=np.array(b6),
    )

    # 3. Derive mechanistic candidates!
    X_pos = np.stack(X_bad_list)  # [11, 20480]
    X_cln = np.stack(X_clean_list)  # [11, 20480]
    X_bos = np.stack(X_bos_list)  # [11, 20480]
    X_nrm = np.stack(X_norm_list)  # [16, 20480]
    X_hst = np.stack(X_hist_list)  # [~100, 20480]

    # Combined protection set with weights:
    # - Clean twins (same prompt without BOS contagion): weight 4.0 each
    # - Normal disjoint prompts: weight 4.0 each
    # - BOS itself: weight 8.0 each
    # - History tokens: weight 0.5 each
    X_prot = np.concatenate([X_cln, X_nrm, X_bos, X_hst], axis=0)
    W_prot = np.concatenate([
        np.full(len(X_cln), 4.0),
        np.full(len(X_nrm), 4.0),
        np.full(len(X_bos), 8.0),
        np.full(len(X_hst), 0.5),
    ])

    # Target logit shift: +3.8 across all 11 failing cases (conservative margin above +2.0..+3.1 threshold!)
    t_pos = np.full(len(X_pos), 3.8, dtype=np.float64)

    # Compute dense solution first for coordinate ranking
    v_dense_raw = solve_protected_hinge(X_pos, t_pos, X_prot, W_prot, lam=2e-2)
    # Also pure causal difference mean (zero regression!)
    m_diff = (X_pos - X_cln).mean(axis=0)

    def make_bounded(vec: np.ndarray, k: int | None, budget_frac: float, clip_val: float = 0.30, re_solve: bool = False) -> np.ndarray:
        if k is not None and k < len(vec):
            cols = np.argsort(-np.abs(vec))[:k]
            if re_solve:
                v = solve_protected_hinge(X_pos, t_pos, X_prot, W_prot, lam=2e-2, mask=cols)
            else:
                v = np.zeros_like(vec)
                v[cols] = vec[cols]
        else:
            v = vec.copy()
        radius = budget_frac * 3.893491044834897  # min reference norm across 1017 & 1214
        nrm = float(np.linalg.norm(v))
        if nrm > radius:
            v = v * (radius / nrm)
        elif not re_solve and k is not None:
            # For pure diff, scale to radius
            v = v * (radius / (nrm + 1e-12))
        v = np.clip(v, -clip_val, clip_val)
        return v.astype("<f4")

    candidates = {
        "cc_pure_diff_2048_30": make_bounded(m_diff, 2048, 0.30, re_solve=False),
        "cc_prot_full_25": make_bounded(v_dense_raw, None, 0.25, re_solve=False),
        "cc_prot_full_30": make_bounded(v_dense_raw, None, 0.30, re_solve=False),
        "cc_prot_2048_25": make_bounded(v_dense_raw, 2048, 0.25, re_solve=True),
        "cc_prot_2048_30": make_bounded(v_dense_raw, 2048, 0.30, re_solve=True),
        "cc_prot_512_30": make_bounded(v_dense_raw, 512, 0.30, re_solve=True),
        "cc_prot_256_30": make_bounded(v_dense_raw, 256, 0.30, re_solve=True),
    }
    # Also test a higher-target (+4.5) protected 2048_30 in case +3.8 leaves any hard replay case near boundary
    v_dense_45 = solve_protected_hinge(X_pos, np.full(len(X_pos), 4.5), X_prot, W_prot, lam=1e-2)
    candidates["cc_prot45_2048_30"] = make_bounded(v_dense_45, 2048, 0.30, re_solve=True)
    candidates["cc_prot45_512_30"] = make_bounded(v_dense_45, 512, 0.30, re_solve=True)

    print("\n=== Step 4: Predicted Gate Shifts & Live Strict 11/11 Verification ===", flush=True)
    cand_results = {}
    for cname, vec in candidates.items():
        fpath = RUNTIME / f"{cname}.raw"
        vec.tofile(fpath)
        v64 = vec.astype(np.float64)
        pred_pos = X_pos @ v64
        pred_cln = X_cln @ v64
        pred_nrm = X_nrm @ v64
        pred_bos = X_bos @ v64

        uid = set_cmd(enable_diag=True, l8_patch_file=f"{cname}.raw")
        ok = 0
        fails = []
        r_g10, db, dl = measure_bos_and_last_2455(fail_cases["greet_10"][0])
        verify_acks(uid)
        for k, (pids, exp) in fail_cases.items():
            r = r_g10 if k == "greet_10" else probe_top(pids)
            if r["top1"] in exp and r["p1"] >= 0.50:
                ok += 1
            else:
                fails.append((k, r["top1"], r["p1"]))
        cand_results[cname] = {
            "nnz": int(np.count_nonzero(vec)),
            "l2": round(float(np.linalg.norm(v64)), 4),
            "peak": round(float(np.abs(v64).max()), 4),
            "pred_pos_min": round(float(pred_pos.min()), 2),
            "pred_pos_mean": round(float(pred_pos.mean()), 2),
            "pred_cln_rms": round(float(np.sqrt(np.mean(pred_cln ** 2))), 3),
            "pred_nrm_rms": round(float(np.sqrt(np.mean(pred_nrm ** 2))), 3),
            "pred_bos_rms": round(float(np.sqrt(np.mean(pred_bos ** 2))), 3),
            "ok11": ok,
            "fails": fails,
            "bos_2455": db,
            "last_2455": dl,
        }
        print(
            f"  {cname:22s}: nnz={np.count_nonzero(vec):5d} ||v||={np.linalg.norm(v64):.3f} | "
            f"pos=[{pred_pos.min():+.2f},avg {pred_pos.mean():+.2f}] nrm_rms={np.sqrt(np.mean(pred_nrm**2)):.3f} bos_rms={np.sqrt(np.mean(pred_bos**2)):.3f} | "
            f"LIVE={ok:2d}/11 bos={db:.0f} last={dl:.0f} fails={fails}",
            flush=True,
        )

    # 4. Blind KL48 + Long6 KL on ALL 11/11 winners + unprotected L8_avg_2048_30 baseline
    print("\n=== Step 5: Blind Exact 48-Point KL + Long-Context 6-Point KL ===", flush=True)
    audit48 = build_audit48()
    long6 = build_long6()
    kl_arms = [("base", {}), ("L8_avg_2048_30", {"l8_patch_file": "avg_2048_30.raw"})]
    for cname, info in cand_results.items():
        if info["ok11"] == 11:
            kl_arms.append((cname, {"l8_patch_file": f"{cname}.raw"}))

    (RUNTIME / "dump_logits").touch()
    kl_summary = {}
    base_48, base_l6 = {}, {}
    base_48_top = {}
    try:
        for aname, cmd_kw in kl_arms:
            uid = set_cmd(**cmd_kw)
            kls48, flips48, per_item48 = [], 0, []
            for idx_i, (k, pids) in enumerate(audit48):
                logp, tid = fetch_full_logprobs(pids)
                if idx_i == 0:
                    verify_acks(uid)
                if aname == "base":
                    base_48[k] = (logp, tid)
                    base_48_top[k] = (tok.decode([tid]), round(float(math.exp(logp[tid])), 4))
                else:
                    blp, btid = base_48[k]
                    bp = np.exp(blp)
                    kl = max(0.0, float(np.sum(bp * (blp - logp))))
                    kls48.append(kl)
                    flipped = tid != btid
                    if flipped:
                        flips48 += 1
                    per_item48.append((kl, k, base_48_top[k], (tok.decode([tid]), round(float(math.exp(logp[tid])), 4)), flipped))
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
                per_item48.sort(reverse=True)
                kl_summary[aname] = {
                    "mean_kl48": round(float(np.mean(kls48)), 6),
                    "med_kl48": round(float(np.median(kls48)), 6),
                    "max_kl48": round(float(np.max(kls48)), 6),
                    "flips48": flips48,
                    "mean_kl_long6": round(float(np.mean(kls_l6)), 6),
                    "max_kl_long6": round(float(np.max(kls_l6)), 6),
                    "flips_long6": flips_l6,
                    "worst5": [(round(x[0], 4), x[1], x[2], x[3]) for x in per_item48[:5]],
                }
                print(
                    f"  {aname:22s}: audit48 mean={kl_summary[aname]['mean_kl48']:.6f} med={kl_summary[aname]['med_kl48']:.6f} "
                    f"max={kl_summary[aname]['max_kl48']:.4f} flips={flips48}/48 | "
                    f"long6 mean={kl_summary[aname]['mean_kl_long6']:.6f} flips={flips_l6}/6",
                    flush=True,
                )
        print("\n=== Worst-5 audit48 items on L8_avg_2048_30 (diagnosing if base was collapsing!) ===")
        for item in kl_summary["L8_avg_2048_30"]["worst5"]:
            print(" ", item)
    finally:
        if (RUNTIME / "dump_logits").exists():
            (RUNTIME / "dump_logits").unlink()

    # Reset cleanly to base
    uid = set_cmd()
    _ = probe_top(fail_cases["greet_10"][0])
    verify_acks(uid)

    out = {
        "l8_params": {"w6_norm": w6_norm, "b6": b6, "scale1": scale1},
        "geometry": geom,
        "dz_cos_names": names11,
        "dz_cos_matrix": [[round(float(x), 4) for x in row] for row in cos_mat],
        "normal_logits": {"mean": round(float(np.mean(norm_logits)), 4), "min": round(float(np.min(norm_logits)), 4), "max": round(float(np.max(norm_logits)), 4)},
        "candidates": cand_results,
        "kl_summary": kl_summary,
    }
    (RUNTIME / "exp6_causal_contrast.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp6_causal_contrast.json successfully!", flush=True)


if __name__ == "__main__":
    main()
