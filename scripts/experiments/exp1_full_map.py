"""Experiment 1: Complete 40-Layer Anatomy of Sink Collapse, Silent Prompt Sinks, and MoE BOS-Expert Margins."""
from __future__ import annotations

import json
import math
import os
import time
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
torch.set_num_threads(4)


def enc(text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def dec_one(tid: int) -> str:
    return tok.decode([tid], skip_special_tokens=False)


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
    assert len(acks) == 4, f"Expected 4 acks, got {len(acks)}"
    assert all(a["uuid"] == uid for a in acks), f"UUID mismatch: {[a['uuid'] for a in acks]}"
    assert all(a["state_sha"] == acks[0]["state_sha"] for a in acks), "Rank SHA mismatch!"
    return acks[0]


def load_all_gates():
    idx = json.load(open(MODEL_ROOT + "model.safetensors.index.json"))["weight_map"]
    gates = {}
    by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for L in range(40):
        for field in ("weight", "bias"):
            k = f"layers.{L}.ffn.gate.{field}"
            if k in idx:
                by_shard.setdefault(idx[k], []).append((L, field, k))
    for shard, items in by_shard.items():
        with safe_open(MODEL_ROOT + shard, framework="pt", device="cpu") as f:
            for L, field, k in items:
                gates.setdefault(L, {})[field] = f.get_tensor(k).float()
    return gates


def score_router(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    # Exact DeepSeek V4.1 sqrtsoftplus + e_score_correction_bias routing
    y = torch.nn.functional.softplus(w @ x).sqrt()
    s = y + b
    top7_s, top7_ix = s.topk(7)
    top6_ix = top7_ix[:6]
    w6 = y[top6_ix] / y[top6_ix].sum() * 1.5
    return {
        "top6": top6_ix.tolist(),
        "w6": [round(float(v), 4) for v in w6],
        "y6": [round(float(y[i]), 4) for i in top6_ix],
        "s6": [round(float(s[i]), 4) for i in top6_ix],
        "s7": round(float(top7_s[6]), 4),
        "y_all": y,
        "s_all": s,
    }


def merge_diag(seq_len: int):
    """Merge per-rank diag.{pid}.pt across the 4 PCP ranks by token position."""
    files = sorted(RUNTIME.glob("diag.*.pt"))
    assert len(files) == 4, f"Expected 4 diag files, got {len(files)}"
    per_rank = [torch.load(f, weights_only=False) for f in files]
    # Note: PCP pads pos=0 on ranks without real pos=0 if any; collect all rows by pos.
    # For pos > 0, each position appears uniquely on exactly one rank!
    # For pos == 0, pick the rank where pos[0] == 0 and the row has the largest L39 |dim2455| (real BOS, not padding).
    merged_dim2455 = {}
    merged_mlp_in = {L: {} for L in range(40)}
    merged_mlp_norm = {L: {} for L in range(40)}
    merged_mlp_2455 = {L: {} for L in range(40)}
    merged_post_ffn = {}

    # First locate canonical (rank_idx, row_idx) for each position 0..seq_len-1
    pos_candidates: dict[int, list[tuple[int, int, float]]] = {}
    for r_i, d in enumerate(per_rank):
        pos = d["pos"].tolist()
        d39 = d["dim2455_all"][39].abs().max(dim=-1).values.tolist()
        for row_i, p in enumerate(pos):
            if 0 <= p < seq_len:
                # Filter out dummy/padding rows at pos==0 (in PCP, real token 0 is on rank 0 at row 0)
                pos_candidates.setdefault(p, []).append((r_i, row_i, d39[row_i]))

    canonical: dict[int, tuple[int, int]] = {}
    for p in range(seq_len):
        cands = pos_candidates.get(p, [])
        assert cands, f"Missing position {p} in merged diag"
        if len(cands) == 1:
            canonical[p] = (cands[0][0], cands[0][1])
        else:
            # Prefer rank 0 row 0 for p==0, else highest L39 |2455|
            r0 = [c for c in cands if c[0] == 0 and c[1] == 0]
            if p == 0 and r0:
                canonical[p] = (r0[0][0], r0[0][1])
            else:
                best = max(cands, key=lambda c: c[2])
                canonical[p] = (best[0], best[1])

    for L in range(40):
        merged_dim2455[L] = [
            float(per_rank[canonical[p][0]]["dim2455_all"][L][canonical[p][1]].abs().max().item())
            for p in range(seq_len)
        ]
        for p in (0, seq_len - 1):
            ri, rowi = canonical[p]
            merged_mlp_in[L][p] = per_rank[ri]["mlp_in"][L][rowi]
            merged_mlp_norm[L][p] = float(per_rank[ri]["mlp_out_norm"][L][rowi].item())
            merged_mlp_2455[L][p] = float(per_rank[ri]["mlp_out_2455"][L][rowi].item())
        if L in per_rank[0]["post_ffn"]:
            merged_post_ffn[L] = {}
            for p in (0, seq_len - 1):
                ri, rowi = canonical[p]
                if rowi in per_rank[ri]["post_ffn"][L]:
                    merged_post_ffn[L][p] = per_rank[ri]["post_ffn"][L][rowi]

    return canonical, per_rank, merged_dim2455, merged_mlp_in, merged_mlp_norm, merged_mlp_2455, merged_post_ffn


def build_prompts():
    short_sys = "You are a helpful assistant."
    hi_plain = render_ids("hi", None, False)
    hello_sys = render_ids("hello", short_sys, False)
    count_base = render_ids("从1数到20", "你只输出数字，用空格分隔。", False)
    json_base = render_ids('Output {"ok":true}', None, False)
    desk_base = render_ids("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False)

    # Exact replayrR prompt from the thinking-mode counterfactual failure (Reasoning Effort: 75 + real reasoning + Hello! How can)
    # Reconstruct from med1214-counterfactual.jsonl if present, else synthesize thinking prompt
    cf_file = RUNTIME / "replay_prompts.json"
    replay = json.loads(cf_file.read_text()) if cf_file.exists() else {}

    # jinwukong d=128 and d=129
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    d128 = [0] + ref + [8295] * (128 - 4 - len(G)) + G
    d129 = [0] + ref + [8295] * (129 - 4 - len(G)) + G

    # Normal number-token control (spark-ds41f false-positive context: space before digits)
    num_base = render_ids(
        "Summarize the tidal range and open source adoption stats.",
        None,
        False,
    ) + enc("The tidal range is between 1.0 and")  # next token is " 2.5" or space before digit
    num_base2 = render_ids(
        "Report the H2 growth figure.",
        None,
        False,
    ) + enc("In H2") + enc(" ")  # space before "1.3%"

    prompts = {
        "greet_10": hi_plain + enc("Hi there! How can"),
        "greet_10_nobos": [223] + (hi_plain + enc("Hi there! How can"))[1:],
        "greet_what_I": hi_plain + enc("Hi! What can I"),
        "greet_what_can": hi_plain + enc("Hi! What can"),
        "greet_hello_sys": hello_sys + enc("Hello! How can"),
        "count_123": count_base + enc("1 2 3 "),
        "json_ok": json_base + enc('{"ok":'),
        "literal_desk": desk_base + enc("DESKTOP_RO"),
        "d128": d128,
        "d129": d129,
        "normal_num": num_base2,
    }
    if "replayrR" in replay:
        p_r = replay["replayrR"]
        prompts["think_rR"] = p_r
        prompts["think_rR_nobos"] = [223] + p_r[1:]
    if "replay7R" in replay:
        p_7 = replay["replay7R"]
        prompts["think_7R"] = p_7
        prompts["think_7R_nobos"] = [223] + p_7[1:]
    return prompts


def main():
    print("Loading all 40 layers' ffn.gate weights & biases...")
    gates = load_all_gates()
    print(f"Loaded gates for {len(gates)} layers.")

    uid = set_cmd(enable_diag=True, bias_deltas={})
    # Warm trigger to inspect ack & bindings
    _ = api("v1/completions", prompt=[[0, 128803, 6366, 128804, 128822]], max_tokens=1, temperature=0, logprobs=5, cache_salt=uuid.uuid4().hex)
    ack = verify_acks(uid)
    print("ACK verified across 4 ranks! L20 bias bindings:", ack["bias_bindings_L20"])

    prompts = build_prompts()
    results = {"ack": ack, "cases": {}}

    (RUNTIME / "diag_on").touch()
    try:
        for name, pids in prompts.items():
            for old in RUNTIME.glob("diag.*.pt"):
                old.unlink()
            resp = api(
                "v1/completions",
                prompt=[pids],
                max_tokens=1,
                temperature=0,
                logprobs=10,
                cache_salt=uuid.uuid4().hex,
            )
            top10 = resp["choices"][0]["logprobs"]["top_logprobs"][0]
            top3 = [(t, round(math.exp(lp), 4)) for t, lp in list(top10.items())[:3]]

            canonical, per_rank, d2455, mlp_in, mlp_norm, mlp_2455, post_ffn = merge_diag(len(pids))

            # Find ALL prompt/prefix tokens with L39 |dim2455| > 3000
            hot_tokens = []
            for p, val in enumerate(d2455[39]):
                if val > 3000.0 or p in (0, len(pids) - 1):
                    hot_tokens.append({
                        "pos": p,
                        "tid": pids[p],
                        "tok": dec_one(pids[p]),
                        "l13_2455": round(d2455[13][p], 1),
                        "l20_2455": round(d2455[20][p], 1),
                        "l21_2455": round(d2455[21][p], 1),
                        "l39_2455": round(val, 1),
                    })

            # Score all 40 layers for pos=0 and pos=last (and any hot internal prompt sink!)
            layer_map = {}
            for L in range(40):
                w = gates[L]["weight"]
                b = gates[L]["bias"]
                r_bos = score_router(mlp_in[L][0], w, b)
                r_last = score_router(mlp_in[L][len(pids) - 1], w, b)
                bos_e0 = r_bos["top6"][0]
                last_y_of_bos_e0 = float(r_last["y_all"][bos_e0].item())
                last_s_of_bos_e0 = float(r_last["s_all"][bos_e0].item())
                bos_y_of_bos_e0 = float(r_bos["y_all"][bos_e0].item())
                bos_s_of_bos_e0 = float(r_bos["s_all"][bos_e0].item())
                overlap = len(set(r_bos["top6"]) & set(r_last["top6"]))
                layer_map[L] = {
                    "bos_top3": r_bos["top6"][:3],
                    "bos_w0": r_bos["w6"][0],
                    "bos_y0": round(bos_y_of_bos_e0, 4),
                    "bos_margin": round(bos_s_of_bos_e0 - r_bos["s7"], 4),
                    "last_top6": r_last["top6"],
                    "last_w6": r_last["w6"],
                    "last_y_bos0": round(last_y_of_bos_e0, 4),
                    "last_margin_bos0": round(last_s_of_bos_e0 - r_last["s7"], 4),
                    "overlap": overlap,
                    "mlp_norm_bos": round(mlp_norm[L][0], 2),
                    "mlp_norm_last": round(mlp_norm[L][len(pids) - 1], 2),
                    "mlp_2455_bos": round(mlp_2455[L][0], 1),
                    "mlp_2455_last": round(mlp_2455[L][len(pids) - 1], 1),
                    "d2455_bos": round(d2455[L][0], 1),
                    "d2455_last": round(d2455[L][len(pids) - 1], 1),
                }

            # Stream-wise cosine similarity cos(h[last, s], h[0, s])
            cos_map = {}
            for L, pdict in post_ffn.items():
                if 0 in pdict and (len(pids) - 1) in pdict:
                    h0 = pdict[0]
                    hl = pdict[len(pids) - 1]
                    cs = []
                    for s in range(4):
                        c = torch.nn.functional.cosine_similarity(h0[s].unsqueeze(0), hl[s].unsqueeze(0)).item()
                        cs.append(round(float(c), 4))
                    cos_map[L] = cs

            # Also check router at L20 for any hot internal prompt sink (p not in {0, last})
            internal_sinks = []
            for ht in hot_tokens:
                p = ht["pos"]
                if p not in (0, len(pids) - 1) and ht["l39_2455"] > 10000:
                    ri, rowi = canonical[p]
                    x20 = per_rank[ri]["mlp_in"][20][rowi]
                    r20 = score_router(x20, gates[20]["weight"], gates[20]["bias"])
                    x13 = per_rank[ri]["mlp_in"][13][rowi]
                    r13 = score_router(x13, gates[13]["weight"], gates[13]["bias"])
                    internal_sinks.append({
                        **ht,
                        "L13_top3": r13["top6"][:3],
                        "L13_w0": r13["w6"][0],
                        "L20_top3": r20["top6"][:3],
                        "L20_w0": r20["w6"][0],
                        "L20_y180": round(float(r20["y_all"][180]), 4),
                        "L20_margin180": round(float(r20["s_all"][180] - r20["s7"]), 4),
                    })

            results["cases"][name] = {
                "len": len(pids),
                "top3": top3,
                "hot_tokens": hot_tokens,
                "internal_sinks": internal_sinks,
                "layers": layer_map,
                "cos_bos_last": cos_map,
            }
            print(f"\n[{name}] len={len(pids)} top3={top3}")
            print("  Hot tokens (|dim2455|>3k or 0/last):", [(h["pos"], h["tok"], h["l20_2455"], h["l39_2455"]) for h in hot_tokens])
            if internal_sinks:
                print("  INTERNAL PROMPT SINKS:", internal_sinks)
            L13 = layer_map[13]
            L20 = layer_map[20]
            L21 = layer_map[21]
            print(f"  L13: bos={L13['bos_top3'][0]}(y={L13['bos_y0']},m={L13['bos_margin']}) | last={L13['last_top6'][:3]}(y_b0={L13['last_y_bos0']},m={L13['last_margin_bos0']}) mlp2455={L13['mlp_2455_last']}")
            print(f"  L20: bos={L20['bos_top3'][0]}(y={L20['bos_y0']},m={L20['bos_margin']}) | last={L20['last_top6'][:3]}(y_b0={L20['last_y_bos0']},m={L20['last_margin_bos0']}) mlp2455={L20['mlp_2455_last']} d2455={L20['d2455_last']}")
            print(f"  L21: bos={L21['bos_top3'][0]}(y={L21['bos_y0']},m={L21['bos_margin']}) | last={L21['last_top6'][:3]}(y_b0={L21['last_y_bos0']},m={L21['last_margin_bos0']}) mlp2455={L21['mlp_2455_last']} d2455={L21['d2455_last']}")
    finally:
        if (RUNTIME / "diag_on").exists():
            (RUNTIME / "diag_on").unlink()

    (RUNTIME / "exp1_map.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp1_map.json successfully!")


if __name__ == "__main__":
    main()
