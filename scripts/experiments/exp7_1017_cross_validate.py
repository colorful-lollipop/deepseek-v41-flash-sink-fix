"""Experiment 7: Cross-Validation on DeepSeek-V4.1-Flash-1017 + Joint 1017+1214 Protected Multi-Task Gate Derivation.

1. Captures 1017 L8 activations on the exact same 11 failing cases + 28 disjoint normal prompts + BOS.
2. Evaluates ZERO-SHOT transfer of 1214-only p28_2048_35_a5.0.raw and p28_full_30_a5.0.raw on 1017 vs unprotected L8_avg_2048_30 baseline.
3. Combines l8_prot_bank_1214.npz + l8_prot_bank_1017.npz to derive ONE shared cross-version protected vector
   (joint_p28_2048_30_a5.0, joint_p28_2048_35_a5.0, joint_p28_full_30_a5.0) within the bounded norm budget!
4. Evaluates all arms on 1017 strict exact-token oracle + blind audit48 KL + blind long6 KL!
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


def capture_l8_pos(pids: list[int], scale1: float, want_bos: bool = False):
    for old in RUNTIME.glob("l8_in.*.pt"):
        old.unlink()
    (RUNTIME / "l8_in_on").touch()
    try:
        r = probe_top(pids)
        target_p = len(pids) - 1
        x_last, x_bos = None, None
        for f in sorted(RUNTIME.glob("l8_in.*.pt")):
            d = torch.load(f, weights_only=False)
            pos = d["pos"].tolist()
            if target_p in pos and x_last is None:
                j = pos.index(target_p)
                h = d["h"][j].numpy().reshape(-1).astype(np.float64)
                x_last = scale1 * h / math.sqrt(float(np.mean(h ** 2)) + 1e-20)
            if want_bos and 0 in pos and x_bos is None:
                j = pos.index(0)
                h = d["h"][j].numpy().reshape(-1).astype(np.float64)
                x_bos = scale1 * h / math.sqrt(float(np.mean(h ** 2)) + 1e-20)
        assert x_last is not None
        return (x_last, x_bos, r) if want_bos else (x_last, r)
    finally:
        if (RUNTIME / "l8_in_on").exists():
            (RUNTIME / "l8_in_on").unlink()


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


def build_disjoint_normal28():
    items = [
        ("Explain the difference between TCP and UDP in two sentences.", None, False, "TCP is"),
        ("Write a C function that computes factorial iteratively.", None, False, "int fact(int n) {\n"),
        ("Summarize why glaciers retreat when temperatures rise.", short_sys, False, "Glaciers retreat"),
        ("What is the boiling point of ethanol at standard pressure?", None, False, "The boiling point"),
        ("List three properties of prime numbers.", "Be clear.", False, "1. Every prime"),
        ("Write a YAML snippet defining a Kubernetes Service on port 8080.", None, False, "apiVersion: v1\nkind:"),
        ("Convert 3.5 kilometers to meters.", None, False, "3.5 kilometers is"),
        ("Complete the measurements: between 1.0 and 2.5 m, H2 1.3%, 2023:", None, False, " 96%"),
        ("用两句话解释光合作用的基本过程。", None, False, "光合作用是"),
        ("写一段简短的古风句子描绘秋夜。", None, False, "秋夜微凉，"),
        ("简述二叉树前序遍历的步骤。", short_sys, False, "前序遍历"),
        ("Explain how hash tables handle collisions using chaining.", None, False, "In separate chaining,"),
        ("Given a list of temperatures in Celsius, write a bash awk one-liner to average them.", None, False, "awk '{"),
        ("Describe the role of ATP synthase in cellular respiration.", None, False, "ATP synthase"),
        ("Background notes: " + ("The sensor logged stable pressure readings across sector alpha during morning calibration. " * 25) + "What sector was calibrated?", None, False, "Sector"),
        ("Document excerpt: " + ("In distributed consensus protocols, leaders append entries to replicated logs before committing. " * 25) + "Summarize in one sentence.", None, False, "In distributed"),
        ("Name a planet.", None, False, ""),
        ("What is 15 + 27?", "Be concise.", False, ""),
        ("Write a Markdown heading about Mars.", None, False, "# Mars"),
        ("请用两个词形容冬天。", None, False, ""),
        ("给一家书店起个名字。", None, False, ""),
        ("Return the lowercase word cat.", None, False, ""),
        ("Why is the sky blue?", None, True, ""),
        ("Compute 19 * 13.", None, True, ""),
        ("Write a haiku about rain.", None, True, ""),
        ("Explain what a mutex does.", None, True, ""),
        ("请简述指南针的工作原理。", None, True, ""),
        ("What is the capital of Brazil?", None, True, ""),
    ]
    return [render_ids(u, s, th) + enc(t) for u, s, th, t in items]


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


def solve_ball_constrained(X_pos, t_pos, X_prot, w_prot, alpha, radius, mask=None):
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
        A, b = A_p, b_p
    G = A @ A.T
    eye = np.eye(len(G))

    def solve_for_lam(lam: float) -> np.ndarray:
        return A.T @ np.linalg.solve(G + lam * eye, b)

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
    w6_1017, b6_1017, scale1_1017 = load_l8_params()
    print(f"1017 L8 params: ||w6||={np.linalg.norm(w6_1017):.4f}, b6={b6_1017:+.4f}, scale[1]={scale1_1017:.6f}", flush=True)

    fail_cases = build_fail_cases()
    names11 = list(fail_cases.keys())
    norm28 = build_disjoint_normal28()

    # 1. Capture 1017 L8 bank!
    uid = set_cmd(enable_l8_in=True)
    _ = probe_top(fail_cases["greet_10"][0])
    verify_acks(uid)

    X_pos_1017, X_bos_1017, base_1017 = [], [], {}
    print("\n=== Step 1: 1017 Baseline on 11 Cases & L8 Activation Capture ===", flush=True)
    for k, (pids, exp) in fail_cases.items():
        xl, xb, r = capture_l8_pos(pids, scale1_1017, want_bos=True)
        X_pos_1017.append(xl)
        X_bos_1017.append(xb)
        ok = r["top1"] in exp and r["p1"] >= 0.50
        base_1017[k] = {**r, "ok": ok}
        print(f"  {k:16s}: top1={r['top1']!r:8s} p1={r['p1']:.4f} ok={ok}", flush=True)
    X_pos_1017 = np.stack(X_pos_1017)
    X_bos_1017 = np.stack(X_bos_1017)
    X_nrm_1017 = np.stack([capture_l8_pos(p, scale1_1017, False)[0] for p in norm28])

    np.savez(
        RUNTIME / "l8_prot_bank_1017.npz",
        names=np.array(names11),
        X_pos=X_pos_1017,
        X_bos=X_bos_1017,
        X_nrm=X_nrm_1017,
        scale1=np.array(scale1_1017),
    )

    # 2. Load 1214 bank & derive JOINT 1017+1214 protected vectors!
    b1214 = np.load(RUNTIME / "l8_prot_bank_1214.npz")
    X_pos_joint = np.concatenate([X_pos_1017, b1214["X_pos"].astype(np.float64)], axis=0)
    X_bos_joint = np.concatenate([X_bos_1017, b1214["X_bos"].astype(np.float64)], axis=0)
    X_nrm_joint = np.concatenate([X_nrm_1017, b1214["X_nrm"].astype(np.float64)], axis=0)
    X_prot_joint = np.concatenate([X_nrm_joint, X_bos_joint], axis=0)
    W_prot_joint = np.concatenate([np.full(len(X_nrm_joint), 1.0), np.full(len(X_bos_joint), 2.0)])

    t11 = np.array([5.0 if n in ("replayrR", "replay7R") else (4.2 if n in ("replay9R", "d128") else 3.5) for n in names11], dtype=np.float64)
    t_joint = np.concatenate([t11, t11])
    ref_norm = 3.893491044834897

    joint_specs = [
        ("joint_2048_30_a3.0", 3.0, 2048, 0.30),
        ("joint_2048_30_a5.0", 5.0, 2048, 0.30),
        ("joint_2048_35_a5.0", 5.0, 2048, 0.35),
        ("joint_full_30_a5.0", 5.0, None, 0.30),
    ]
    for cname, alpha, k, bfrac in joint_specs:
        radius = bfrac * ref_norm
        v_dense = solve_ball_constrained(X_pos_joint, t_joint, X_prot_joint, W_prot_joint, alpha=alpha, radius=radius)
        if k is not None:
            cols = np.argsort(-np.abs(v_dense))[:k]
            v = solve_ball_constrained(X_pos_joint, t_joint, X_prot_joint, W_prot_joint, alpha=alpha, radius=radius, mask=cols)
        else:
            v = v_dense
        v.astype("<f4").tofile(RUNTIME / f"{cname}.raw")

    # 3. Live 1017 check across: base, L8_avg_2048_30 (unprotected mean), p28_2048_35_a5.0 (1214 zero-shot!), p28_full_30_a5.0 (1214 zero-shot!), + joint vectors!
    print("\n=== Step 2: 1017 Strict 11/11 Exact-Token Verification + dim2455 ===", flush=True)
    test_arms = [
        ("base", {}),
        ("L8_avg_2048_30", {"l8_patch_file": "avg_2048_30.raw"}),
        ("p28_2048_35_a5.0", {"l8_patch_file": "p28_2048_35_a5.0.raw"}),
        ("p28_full_30_a5.0", {"l8_patch_file": "p28_full_30_a5.0.raw"}),
        ("joint_2048_30_a3.0", {"l8_patch_file": "joint_2048_30_a3.0.raw"}),
        ("joint_2048_30_a5.0", {"l8_patch_file": "joint_2048_30_a5.0.raw"}),
        ("joint_2048_35_a5.0", {"l8_patch_file": "joint_2048_35_a5.0.raw"}),
        ("joint_full_30_a5.0", {"l8_patch_file": "joint_full_30_a5.0.raw"}),
    ]
    arm_11 = {}
    for aname, cmd_kw in test_arms:
        uid = set_cmd(enable_diag=True, **cmd_kw)
        r_g10, db, dl = measure_bos_and_last_2455(fail_cases["greet_hello_sys"][0])
        verify_acks(uid)
        ok, fails = 0, []
        for fk, (pids, exp) in fail_cases.items():
            r = r_g10 if fk == "greet_hello_sys" else probe_top(pids)
            if r["top1"] in exp and r["p1"] >= 0.50:
                ok += 1
            else:
                fails.append((fk, r["top1"], r["p1"]))
        arm_11[aname] = {"ok11": ok, "fails": fails, "bos_2455": db, "last_2455_hello_sys": dl}
        print(f"  {aname:20s}: LIVE={ok:2d}/11 | bos2455={db:8.1f} last2455(hello_sys)={dl:7.1f} | fails={fails}", flush=True)

    # 4. Blind KL48 + Long6 on 1017!
    print("\n=== Step 3: 1017 Blind Exact 48-Point KL + Long-Context 6-Point KL ===", flush=True)
    audit48 = build_audit48()
    long6 = build_long6()
    (RUNTIME / "dump_logits").touch()
    kl_out = {}
    base_48, base_l6 = {}, {}
    try:
        for aname, cmd_kw in test_arms:
            if aname != "base" and arm_11[aname]["ok11"] < 10:
                continue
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

    (RUNTIME / "exp7_1017_cross.json").write_text(
        json.dumps({"base_1017": base_1017, "arm_11": arm_11, "kl": kl_out}, ensure_ascii=False, indent=1)
    )
    print("\nSaved /runtime/exp7_1017_cross.json successfully!", flush=True)


if __name__ == "__main__":
    main()
