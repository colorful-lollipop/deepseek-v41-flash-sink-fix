"""Experiment 9: Full 1,319-Question GSM8K Accuracy Evaluation on Byte-Patched DeepSeek-V4.1-Flash-1214.

Evaluates the zero-hook, stock-model.py cold-start container serving the patched DeepSeek-V4.1-Flash-1214 model
(joint_2048_35_a5.0.raw, shard 11) against the full official 1,319-question GSM8K test set
(/gsm8k_data/gsm8k-test.jsonl, SHA256 verified at runtime).

Supports resumable JSONL logging, exact numeric equivalence (Decimal/Fraction), strict corruption screening,
and automatic detailed audit of all incorrect / truncated outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path

EXPECTED_DATASET_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def extract_gold(answer_field: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_field)
    if not m:
        raise ValueError(f"No #### in gold answer: {answer_field!r}")
    return m.group(1).strip()


def normalize_num(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    s = raw.strip()
    # Strip LaTeX wrappers, currency symbols, commas, percent, trailing periods/units
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".%").strip()
    # Handle simple \frac{a}{b}
    mfrac = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if mfrac:
        sign = -1 if mfrac.group(1) == "-" else 1
        try:
            return sign * Decimal(mfrac.group(2)) / Decimal(mfrac.group(3))
        except Exception:
            return None
    # Extract first signed decimal number from cleaned string
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return Decimal(m.group(0))
    except InvalidOperation:
        return None


def extract_boxed_all(text: str) -> list[str]:
    """Brace-balanced extraction of all \\boxed{...} contents."""
    out = []
    idx = 0
    needle = "\\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        start = pos + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start : i - 1])
            idx = i
        else:
            break
    return out


def extract_pred(content: str, reasoning: str = "") -> tuple[str | None, str]:
    """Extract final numeric prediction; returns (raw_str, extractor_tag)."""
    text = (content or "").strip()
    # 1. Prefer last \boxed{...} in content
    boxed = extract_boxed_all(text)
    if boxed:
        return boxed[-1].strip(), "boxed"
    # 2. Check #### <num> in content
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip(), "hash4"
    # 3. Check explicit "answer is ..." line in content
    m = re.findall(r"(?:final answer|the answer|answer)\s*(?:is|:)\s*([^\n.]+)", text, re.I)
    if m:
        cand = m[-1].strip()
        if normalize_num(cand) is not None:
            return cand, "answer_is"
    # 4. Fallback: last number in content
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1], "last_num_content"
    # 5. Last resort if content empty (e.g. hit max_tokens inside thinking): check \boxed in reasoning
    rbox = extract_boxed_all(reasoning or "")
    if rbox:
        return rbox[-1].strip(), "boxed_reasoning"
    return None, "none"


def is_equal(pred_raw: str | None, gold_raw: str) -> bool:
    p = normalize_num(pred_raw)
    g = normalize_num(gold_raw)
    if p is None or g is None:
        return False
    return abs(p - g) <= Decimal("1e-6")


def detect_sink_corruption(text: str) -> list[str]:
    flags = []
    if "<ds_safety>" in text:
        flags.append("ds_safety")
    if "<|endoftext|>" in text:
        flags.append("endoftext")
    if re.search(r"<(?:boolean|truncated|ROUTING_OK|final)>", text):
        flags.append("xml_splice")
    return flags


def call_one(base_url: str, model: str, question: str, think: bool, temp: float, top_p: float, max_tokens: int, seed: int):
    prompt = (
        f"{question}\n\n"
        "Solve the problem step by step and put your final numerical answer inside \\boxed{}."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": top_p if temp > 0 else 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_salt": uuid.uuid4().hex,
    }
    if think:
        payload["reasoning_effort"] = "max"
    else:
        payload["chat_template_kwargs"] = {"thinking": False}
        payload["reasoning_effort"] = "none"

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as resp:
        r = json.load(resp)
    dt = time.monotonic() - t0
    ch = r["choices"][0]
    msg = ch["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason"),
        "usage": r.get("usage") or {},
        "latency_s": round(dt, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/gsm8k_data/gsm8k-test.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out-jsonl", default="/runtime/gsm8k_1214_patched.jsonl")
    ap.add_argument("--out-summary", default="/runtime/gsm8k_1214_patched_summary.json")
    ap.add_argument("--limit", type=int, default=0, help="0 = full 1319 dataset")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--think", action="store_true", default=True)
    ap.add_argument("--no-think", dest="think", action="store_false")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1024)
    args = ap.parse_args()

    ds_path = Path(args.dataset)
    ds_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()
    assert ds_sha == EXPECTED_DATASET_SHA, f"Dataset SHA mismatch: {ds_sha}"
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    total = len(rows)

    receipt_path = Path("/models/dsv41/PATCH_RECEIPT.json")
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}

    out_jsonl = Path(args.out_jsonl)
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["idx"]] = rec
    print(
        f"GSM8K Eval Start: total={total} resumed={len(done)} think={args.think} "
        f"temp={args.temperature} top_p={args.top_p} max_tokens={args.max_tokens} bs={args.concurrency} "
        f"dataset_sha={ds_sha[:16]} shard_sha={receipt.get('dst_shard_sha256', '?')[:16]}",
        flush=True,
    )

    todo = [(i, rows[i]) for i in range(total) if i not in done]
    lock = threading.Lock()
    t_start = time.monotonic()
    completed_now = 0
    ok_count = sum(1 for r in done.values() if r["correct"])
    trunc_count = sum(1 for r in done.values() if r["finish_reason"] == "length")
    err_count = 0

    def worker(item):
        idx, row = item
        gold = extract_gold(row["answer"])
        for attempt in range(3):
            try:
                res = call_one(
                    args.base_url,
                    args.model,
                    row["question"],
                    args.think,
                    args.temperature,
                    args.top_p,
                    args.max_tokens,
                    args.seed + idx,
                )
                pred_raw, ext = extract_pred(res["content"], res["reasoning"])
                ok = is_equal(pred_raw, gold)
                cflags = detect_sink_corruption(res["content"] + "\n" + res["reasoning"])
                return {
                    "idx": idx,
                    "gold": gold,
                    "pred_raw": pred_raw,
                    "extractor": ext,
                    "correct": ok,
                    "finish_reason": res["finish_reason"],
                    "prompt_tokens": res["usage"].get("prompt_tokens", 0),
                    "completion_tokens": res["usage"].get("completion_tokens", 0),
                    "latency_s": res["latency_s"],
                    "corruption_flags": cflags,
                    "question": row["question"],
                    "content": res["content"],
                    "reasoning": res["reasoning"],
                }
            except Exception as e:
                if attempt == 2:
                    return {
                        "idx": idx,
                        "gold": gold,
                        "pred_raw": None,
                        "extractor": "error",
                        "correct": False,
                        "finish_reason": f"error:{e}",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "latency_s": 0.0,
                        "corruption_flags": [],
                        "question": row["question"],
                        "content": "",
                        "reasoning": "",
                    }
                time.sleep(2.0)

    with out_jsonl.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(worker, item) for item in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done[rec["idx"]] = rec
                completed_now += 1
                if rec["correct"]:
                    ok_count += 1
                if rec["finish_reason"] == "length":
                    trunc_count += 1
                if rec["extractor"] == "error":
                    err_count += 1
                n_done = len(done)
                if completed_now % 50 == 0 or n_done == total or completed_now in (16, 32):
                    elapsed = time.monotonic() - t_start
                    rate = completed_now / max(elapsed, 1e-6)
                    eta_s = (total - n_done) / max(rate, 1e-6)
                    print(
                        f"  [{n_done:4d}/{total}] acc={ok_count}/{n_done} ({100.0*ok_count/n_done:.2f}%) "
                        f"trunc={trunc_count} err={err_count} | {rate:.2f} q/s | elapsed={elapsed:.0f}s ETA={eta_s:.0f}s",
                        flush=True,
                    )

    # Final ordered summary
    ordered = [done[i] for i in range(total)]
    n_ok = sum(1 for r in ordered if r["correct"])
    n_trunc = sum(1 for r in ordered if r["finish_reason"] == "length")
    n_err = sum(1 for r in ordered if r["extractor"] == "error")
    n_corrupt = sum(1 for r in ordered if r["corruption_flags"])
    tot_comp = sum(r["completion_tokens"] for r in ordered)
    tot_prompt = sum(r["prompt_tokens"] for r in ordered)
    wall_s = round(time.monotonic() - t_start, 2)
    wrong = [
        {
            "idx": r["idx"],
            "gold": r["gold"],
            "pred_raw": r["pred_raw"],
            "extractor": r["extractor"],
            "finish_reason": r["finish_reason"],
            "completion_tokens": r["completion_tokens"],
            "corruption_flags": r["corruption_flags"],
            "question": r["question"][:200],
            "content_tail": r["content"][-260:],
        }
        for r in ordered
        if not r["correct"]
    ]
    ext_counts = {}
    for r in ordered:
        ext_counts[r["extractor"]] = ext_counts.get(r["extractor"], 0) + 1

    summary = {
        "dataset": str(ds_path),
        "dataset_sha256": ds_sha,
        "patch_receipt": receipt,
        "config": {
            "total": total,
            "think": args.think,
            "reasoning_effort": "max" if args.think else "none",
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed_base": args.seed,
            "concurrency": args.concurrency,
        },
        "results": {
            "correct": n_ok,
            "total": total,
            "accuracy_pct": round(100.0 * n_ok / total, 4),
            "first32_correct": sum(1 for r in ordered[:32] if r["correct"]),
            "truncated_length": n_trunc,
            "request_errors": n_err,
            "sink_corruption_flagged": n_corrupt,
            "extractor_counts": ext_counts,
            "total_prompt_tokens": tot_prompt,
            "total_completion_tokens": tot_comp,
            "avg_completion_tokens": round(tot_comp / total, 1),
            "wall_seconds": wall_s,
            "agg_output_tok_per_s": round(tot_comp / max(wall_s, 1e-6), 1),
        },
        "wrong_cases": wrong,
    }
    Path(args.out_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nFINAL GSM8K: {n_ok}/{total} ({summary['results']['accuracy_pct']:.2f}%) | "
        f"first32={summary['results']['first32_correct']}/32 | trunc={n_trunc} err={n_err} corrupt={n_corrupt} | "
        f"avg_out={summary['results']['avg_completion_tokens']} tok | wall={wall_s}s ({summary['results']['agg_output_tok_per_s']} tok/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
