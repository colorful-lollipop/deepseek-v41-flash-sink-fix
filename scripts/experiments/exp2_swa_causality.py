"""Experiment 2: Direct Causal Ablation of pos=0 (<bos>) SWA KV across Layer Ranges + attn_sink + Multi-hop Boundary."""
from __future__ import annotations

import json
import math
import os
import urllib.request
import uuid
from pathlib import Path

from tokenizers import Tokenizer

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000")
MODEL_ROOT = "/models/dsv41/"
RUNTIME = Path("/runtime")

tok = Tokenizer.from_file(MODEL_ROOT + "tokenizer.json")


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


def main():
    hi_plain = render_ids("hi", None, False)
    count_base = render_ids("从1数到20", "你只输出数字，用空格分隔。", False)
    json_base = render_ids('Output {"ok":true}', None, False)
    desk_base = render_ids("Connection check.", "Reply only with DESKTOP_ROUTING_OK.", False)
    G = [128803, 33310, 128804, 128822, 19923, 3, 1730, 588]
    ref = [128799, 26376, 16]
    d128 = [0] + ref + [8295] * (128 - 4 - len(G)) + G

    cases = {
        "greet_10": (hi_plain + enc("Hi there! How can"), " I"),
        "count_123": (count_base + enc("1 2 3 "), "4"),
        "json_ok": (json_base + enc('{"ok":'), "true"),
        "literal_desk": (desk_base + enc("DESKTOP_RO"), "UT"),
        "d128": (d128, " I"),
    }

    layer_groups = [
        ("L0-1 (pure SWA)", list(range(0, 2))),
        ("L2-7 (KVsrc L2)", list(range(2, 8))),
        ("L8-13 (KVsrc L8)", list(range(8, 14))),
        ("L14-19 (KVsrc L14)", list(range(14, 20))),
        ("L20-39 (KVsrc L20)", list(range(20, 40))),
        ("L0-7", list(range(0, 8))),
        ("L0-13", list(range(0, 14))),
        ("L0-19 (all C0/C2)", list(range(0, 20))),
        ("L8-19", list(range(8, 20))),
        ("L0-39 (all)", list(range(0, 40))),
        ("KVsrc [2]", [2]),
        ("KVsrc [8]", [8]),
        ("KVsrc [14]", [14]),
        ("KVsrc [20]", [20]),
        ("KVsrcs [2,8,14]", [2, 8, 14]),
        ("L0 only", [0]),
        ("L1 only", [1]),
    ]

    results = {"bos_kv_swap": {}, "single_layer_scan": {}, "attn_sink_sweep": {}}

    # Part A: Causal swap of pos=0 self_attn input (input_ids 100% unchanged!)
    (RUNTIME / "bos_attn_on").touch()
    try:
        for name, (pids, expect) in cases.items():
            assert pids[0] == 0
            space_pids = [223] + pids[1:]
            # 1. Baseline & space reference
            uid = set_cmd(enable_bos_attn=True, bos_attn_cfg=None, bias_deltas={})
            base_res = probe_top(pids)
            verify_acks(uid)
            space_res = probe_top(space_pids)
            print(f"\n=== {name} (len={len(pids)}, expect={expect!r}) ===")
            print(f"  base : top1={base_res['top1']!r:8s} p1={base_res['p1']:.4f} collapsed={base_res['collapsed']}")
            print(f"  space: top1={space_res['top1']!r:8s} p1={space_res['p1']:.4f} collapsed={space_res['collapsed']}")

            # 2. Save pos=0 self_attn inputs from space_pids across all 40 layers
            uid = set_cmd(
                enable_bos_attn=True,
                bos_attn_cfg={"action": "save", "pos": 0, "layers": list(range(40)), "key": name},
                bias_deltas={},
            )
            _ = probe_top(space_pids)
            verify_acks(uid)

            # 3. Swap pos=0 self_attn input ONLY in each layer group, on unmodified BOS pids!
            case_out = {"base": base_res, "space": space_res, "groups": {}}
            for gname, lyrs in layer_groups:
                uid = set_cmd(
                    enable_bos_attn=True,
                    bos_attn_cfg={"action": "swap", "pos": 0, "layers": lyrs, "key": name},
                    bias_deltas={},
                )
                r = probe_top(pids)
                verify_acks(uid)
                case_out["groups"][gname] = r
                status = "RESCUED" if not r["collapsed"] else "still_flat"
                print(f"  swap {gname:22s}: top1={r['top1']!r:8s} p1={r['p1']:.4f} [{status}]")
            results["bos_kv_swap"][name] = case_out

            # Single-layer scan L0..L19 on greet_10 and count_123
            if name in ("greet_10", "count_123"):
                single = {}
                for L in range(20):
                    uid = set_cmd(
                        enable_bos_attn=True,
                        bos_attn_cfg={"action": "swap", "pos": 0, "layers": [L], "key": name},
                        bias_deltas={},
                    )
                    r = probe_top(pids)
                    verify_acks(uid)
                    single[L] = r
                rescued_layers = [L for L, r in single.items() if not r["collapsed"]]
                print(f"  Single-layer pos=0 attn-input swap rescues on {name}: {rescued_layers}")
                results["single_layer_scan"][name] = single
    finally:
        if (RUNTIME / "bos_attn_on").exists():
            (RUNTIME / "bos_attn_on").unlink()

    # Part B: Test boosting built-in learnable attn_sink across L0..L19 or L0..L39
    print("\n=== Part B: Built-in attn_sink scalar boost ===")
    for scope, lyrs in [("L0-19", range(0, 20)), ("L0-39", range(0, 40)), ("L0-1", range(0, 2))]:
        for delta in [1.0, 2.0, 4.0, 8.0]:
            uid = set_cmd(attn_sink_deltas={str(L): delta for L in lyrs}, bias_deltas={})
            row = {}
            for name, (pids, _) in cases.items():
                row[name] = probe_top(pids)
            verify_acks(uid)
            n_ok = sum(not v["collapsed"] for v in row.values())
            print(f"  attn_sink {scope:5s} +{delta:3.1f}: rescued {n_ok}/{len(cases)} -> { {k: (v['top1'], v['p1']) for k,v in row.items()} }")
            results["attn_sink_sweep"][f"{scope}+{delta}"] = row

    # Reset cleanly to base
    uid = set_cmd(bias_deltas={}, attn_sink_deltas={})
    _ = probe_top(cases["greet_10"][0])
    verify_acks(uid)

    (RUNTIME / "exp2_swa.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("\nSaved /runtime/exp2_swa.json successfully!")


if __name__ == "__main__":
    main()
