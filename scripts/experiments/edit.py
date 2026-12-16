"""Dynamic research hook loaded by DeepseekV41Model.forward when /runtime/command.json exists.

Supports:
- Inspecting exact e_score_correction_bias tensor bindings across layer.mlp.gate / experts / router.
- In-place modification of layers.{L}.mlp.gate.e_score_correction_bias[eid] (and mirrored tensors if distinct)
  with exact original backup and SHA256 audit on every rank.
- Full 40-layer diagnostic capture (dim 2455 across all positions, mlp inputs for all 40 layers,
  post-attn and post-ffn 4-stream hidden states for pos=0 and pos=last, mlp output norms & dim 2455).
- Layer-range causal KV/self_attn input swap at pos=0 (without changing input_ids / Engram).
- Full-vocab logits dump for exact KL divergence computation.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def _find_bias_tensors(mlp):
    """Return all distinct Parameter/Tensor objects holding e_score_correction_bias in mlp."""
    seen = {}
    candidates = [
        ("gate", getattr(getattr(mlp, "gate", None), "e_score_correction_bias", None)),
        ("experts", getattr(getattr(mlp, "experts", None), "e_score_correction_bias", None)),
        ("experts.router", getattr(getattr(getattr(mlp, "experts", None), "router", None), "e_score_correction_bias", None)),
        ("experts.quant_method", getattr(getattr(getattr(mlp, "experts", None), "quant_method", None), "e_score_correction_bias", None)),
    ]
    # Also scan direct attributes of experts and experts.router
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        for obj_name, obj in [("experts", experts), ("experts.router", getattr(experts, "router", None))]:
            if obj is None:
                continue
            for attr in dir(obj):
                if "bias" in attr.lower() and "bias_vl" not in attr.lower() and not attr.startswith("__"):
                    try:
                        val = getattr(obj, attr)
                    except Exception:
                        continue
                    if isinstance(val, torch.Tensor) and val.ndim == 1 and val.shape[0] == 384:
                        candidates.append((f"{obj_name}.{attr}", val))
    out = []
    for name, t in candidates:
        if isinstance(t, torch.Tensor) and t.ndim == 1 and t.shape[0] == 384:
            tid = t.data_ptr()
            if tid not in seen:
                seen[tid] = name
                out.append((name, t))
    return out


def _install_logits_hook(model, root: Path):
    cls = sys.modules[type(model).__module__].AscendDeepseekV41LLMForCausalLM
    if getattr(cls, "_sink_save_logits", False):
        return
    original = cls.compute_logits

    def wrapper(self, *args, **kwargs):
        v = original(self, *args, **kwargs)
        if v is not None and (root / "dump_logits").exists():
            v.detach().float().cpu().numpy().tofile(root / f"logits.{os.getpid()}")
        return v

    cls._sink_save_logits = True
    cls.compute_logits = wrapper


def _install_diag_hooks(model, root: Path):
    if getattr(model, "_sink_diag_installed", False):
        return

    for idx, layer in enumerate(model.layers):
        def make_layer_pre(L, lyr):
            def pre(mod, args, kwargs):
                if not (root / "diag_on").exists():
                    return
                pos = kwargs["positions"] if "positions" in kwargs else args[0]
                lyr._diag_pos = pos.detach().cpu()
                if L == 0:
                    model._diag_buf = {
                        "pos": pos.detach().cpu(),
                        "mlp_in": {},
                        "mlp_out_norm": {},
                        "mlp_out_2455": {},
                        "post_attn": {},
                        "post_ffn": {},
                        "dim2455_all": {},
                    }
            return pre

        def make_mlp_pre(L, lyr):
            def pre(mod, args, kwargs):
                if not (root / "diag_on").exists():
                    return
                x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                buf = getattr(model, "_diag_buf", None)
                if buf is not None:
                    # Save all rows on this PCP rank (short prompts have <= 256 tokens)
                    buf["mlp_in"][L] = x.detach().float().cpu()
            return pre

        def make_mlp_post(L, lyr):
            def post(mod, args, kwargs, out):
                if not (root / "diag_on").exists():
                    return
                buf = getattr(model, "_diag_buf", None)
                if buf is not None:
                    t = out.detach().float()
                    buf["mlp_out_norm"][L] = t.norm(dim=-1).cpu()
                    buf["mlp_out_2455"][L] = t[:, 2455].cpu()
            return post

        def make_layer_post(L, lyr):
            def post(mod, args, kwargs, out):
                if not (root / "diag_on").exists():
                    return
                buf = getattr(model, "_diag_buf", None)
                if buf is None:
                    return
                h = out[0].detach().float()  # [N, 4, 5120]
                # Save dim 2455 across all 4 streams and all tokens for every layer
                buf["dim2455_all"][L] = h[:, :, 2455].cpu()
                # Save full 4-stream vector for pos==0 and max pos on this rank
                pos = lyr._diag_pos
                if pos.numel() > 0:
                    keep = set((pos == 0).nonzero().flatten().tolist())
                    maxp = int(pos.max().item())
                    keep.update((pos == maxp).nonzero().flatten().tolist())
                    # Also save any token with |dim2455| > 5000 at L39, or keep all if N <= 64
                    if L in (0, 1, 2, 5, 6, 7, 8, 11, 13, 14, 19, 20, 21, 39):
                        buf["post_ffn"][L] = {
                            int(i): h[i].cpu() for i in sorted(keep)
                        }
                if L == len(model.layers) - 1:
                    torch.save(buf, root / f"diag.{os.getpid()}.pt")
            return post

        layer.register_forward_pre_hook(make_layer_pre(idx, layer), with_kwargs=True)
        layer.mlp.register_forward_pre_hook(make_mlp_pre(idx, layer), with_kwargs=True)
        layer.mlp.register_forward_hook(make_mlp_post(idx, layer), with_kwargs=True)
        layer.register_forward_hook(make_layer_post(idx, layer), with_kwargs=True)

    model._sink_diag_installed = True


def _install_bos_attn_hook(model, root: Path):
    """Hook self_attn input at pos==target_pos for causal SWA KV ablation without changing input_ids."""
    if getattr(model, "_sink_bos_attn_installed", False):
        return
    model._bos_donor = {}

    for idx, layer in enumerate(model.layers):
        def make_attn_pre(L):
            def pre(attn_mod, args, kwargs):
                cfg = getattr(model, "_bos_attn_cfg", None)
                if not cfg or not (root / "bos_attn_on").exists():
                    return None
                if L not in cfg["layers"]:
                    return None
                # self_attn.forward(positions, hidden_states, llama_4_scaling=None)
                if "positions" in kwargs:
                    pos = kwargs["positions"]
                    x = kwargs["hidden_states"]
                    is_kw = True
                else:
                    pos = args[0]
                    x = args[1]
                    is_kw = False
                target_pos = cfg.get("pos", 0)
                inds = (pos.detach().cpu() == target_pos).nonzero().flatten().tolist()
                if cfg["action"] == "save":
                    model._bos_donor[L] = (
                        cfg["key"],
                        pos.detach().cpu().clone(),
                        [x[j].detach().cpu().clone() for j in inds],
                    )
                    return None
                elif cfg["action"] == "swap":
                    key, ref_pos, vecs = model._bos_donor[L]
                    assert key == cfg["key"], f"key mismatch {key} != {cfg['key']}"
                    assert torch.equal(pos.detach().cpu(), ref_pos), "pos layout mismatch"
                    if not inds:
                        return None
                    y = x.clone()
                    for j, vec in zip(inds, vecs):
                        y[j] = vec.to(x.device, x.dtype)
                    if is_kw:
                        new_kw = dict(kwargs)
                        new_kw["hidden_states"] = y
                        return args, new_kw
                    return (args[0], y, *args[2:]), kwargs
                elif cfg["action"] == "zero":
                    if not inds:
                        return None
                    y = x.clone()
                    for j in inds:
                        y[j].zero_()
                    if is_kw:
                        new_kw = dict(kwargs)
                        new_kw["hidden_states"] = y
                        return args, new_kw
                    return (args[0], y, *args[2:]), kwargs
                return None
            return pre

        layer.self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True)

    model._sink_bos_attn_installed = True


def _install_pos_mask_hook(model, root: Path):
    """Optional engine-side pos > 0 expert masking via temporary gate bias during mlp forward."""
    if getattr(model, "_sink_pos_mask_installed", False):
        return
    # Note: for pos>0-only masking when batch has both pos==0 and pos>0, we split or compare vs weight-only bias.
    model._sink_pos_mask_installed = True


def apply(model):
    root = Path("/runtime")
    cmd_path = root / "command.json"
    text = cmd_path.read_text()
    if getattr(model, "_sink_cmd_text", None) == text:
        return
    cmd = json.loads(text)

    _install_logits_hook(model, root)
    if cmd.get("enable_diag"):
        _install_diag_hooks(model, root)
    if cmd.get("enable_bos_attn"):
        _install_bos_attn_hook(model, root)
    model._bos_attn_cfg = cmd.get("bos_attn_cfg")

    # Backup original e_score_correction_bias for all 40 layers (once)
    if hasattr(model, "_orig_moe_biases") and any("bias_vl" in n for n, _, _ in model._orig_moe_biases.get(20, [])):
        # Restore bias_vl if previously included, then rebuild clean bindings
        for L, entries in model._orig_moe_biases.items():
            for name, tensor, orig_np in entries:
                tensor.copy_(torch.from_numpy(orig_np).to(device=tensor.device, dtype=tensor.dtype))
        del model._orig_moe_biases
    if not hasattr(model, "_orig_moe_biases"):
        orig = {}
        bindings = {}
        for L, layer in enumerate(model.layers):
            tensors = _find_bias_tensors(layer.mlp)
            bindings[L] = [name for name, _ in tensors]
            orig[L] = [(name, t, t.detach().float().cpu().numpy().copy()) for name, t in tensors]
        model._orig_moe_biases = orig
        model._bias_bindings = bindings

    # Apply requested bias_deltas: dict[str(layer), dict[str(expert_id), float(delta)]]
    bias_deltas = cmd.get("bias_deltas", {})
    changed_summary = {}
    for L, entries in model._orig_moe_biases.items():
        layer_spec = bias_deltas.get(str(L), {})
        for name, tensor, orig_np in entries:
            want = orig_np.copy()
            for eid_s, delta in layer_spec.items():
                want[int(eid_s)] += float(delta)
            tensor.copy_(torch.from_numpy(want).to(device=tensor.device, dtype=tensor.dtype))
            actual = tensor.detach().float().cpu().numpy()
            if layer_spec:
                changed_summary[f"L{L}:{name}"] = {
                    int(k): [float(orig_np[int(k)]), float(actual[int(k)])] for k in layer_spec
                }

    # Optional L8 mHC avg_2048_30 patch or custom raw vector + sparse hc_attn_fn_deltas
    if not hasattr(model, "_orig_l8_row6"):
        model._orig_l8_row6 = model.layers[8].hc_attn_fn[6].detach().float().cpu().numpy().copy()
    l8_patch = cmd.get("l8_patch_file")
    if l8_patch:
        if l8_patch.endswith(".raw"):
            v = np.fromfile(root / l8_patch, dtype="<f4")
        else:
            with np.load(root / l8_patch, allow_pickle=False) as f:
                v = f[cmd["l8_patch_key"]].astype(np.float32)
        want_row = model._orig_l8_row6 + v
    else:
        want_row = model._orig_l8_row6.copy()
    l8_sparse = cmd.get("l8_row6_sparse", {})
    for col_s, delta in l8_sparse.items():
        want_row[int(col_s)] += float(delta)
    w8 = model.layers[8].hc_attn_fn[6]
    w8.copy_(torch.from_numpy(want_row).to(device=w8.device, dtype=w8.dtype))

    # Optional hc_attn_base deltas: dict[str(layer), dict[str(row), float]]
    if not hasattr(model, "_orig_hc_attn_base"):
        model._orig_hc_attn_base = {
            L: layer.hc_attn_base.detach().float().cpu().numpy().copy()
            for L, layer in enumerate(model.layers)
        }
    hc_base_deltas = cmd.get("hc_attn_base_deltas", {})
    for L, orig_b in model._orig_hc_attn_base.items():
        want_b = orig_b.copy()
        for row_s, delta in hc_base_deltas.get(str(L), {}).items():
            want_b[int(row_s)] += float(delta)
        b_t = model.layers[L].hc_attn_base
        b_t.copy_(torch.from_numpy(want_b).to(device=b_t.device, dtype=b_t.dtype))

    # Optional attn_sink deltas: layer-uniform (attn_sink_deltas) AND per-head (attn_sink_head_deltas)
    if not hasattr(model, "_orig_attn_sink"):
        model._orig_attn_sink = {
            L: layer.self_attn.attn_sink.detach().float().cpu().numpy().copy()
            for L, layer in enumerate(model.layers)
        }
    sink_deltas = cmd.get("attn_sink_deltas", {})
    sink_head_deltas = cmd.get("attn_sink_head_deltas", {})
    for L, orig_s in model._orig_attn_sink.items():
        want_s = orig_s.copy() + float(sink_deltas.get(str(L), 0.0))
        for h_s, delta in sink_head_deltas.get(str(L), {}).items():
            want_s[int(h_s)] += float(delta)
        s_t = model.layers[L].self_attn.attn_sink
        s_t.copy_(torch.from_numpy(want_s).to(device=s_t.device, dtype=s_t.dtype))

    # Optional L8 input capture hook for normal-orthogonalized mHC gate analysis
    if cmd.get("enable_l8_in") and not getattr(model, "_sink_l8_in_installed", False):
        def _l8_pre(mod, args, kwargs):
            if not (root / "l8_in_on").exists():
                return
            pos = kwargs["positions"] if "positions" in kwargs else args[0]
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[1]
            # Save pos and last token's 4-stream vector [4, 5120] on the rank holding max pos
            torch.save(
                {"pos": pos.detach().cpu(), "h": h.detach().float().cpu()},
                root / f"l8_in.{os.getpid()}.pt",
            )
        model.layers[8].register_forward_pre_hook(_l8_pre, with_kwargs=True)
        model._sink_l8_in_installed = True

    # Compute overall hash across ALL modified biases, attn_sinks, hc_attn_base, and L8 row6
    h = hashlib.sha256()
    for L in range(len(model.layers)):
        for _, tensor, _ in model._orig_moe_biases[L]:
            h.update(tensor.detach().float().cpu().numpy().tobytes())
        h.update(model.layers[L].self_attn.attn_sink.detach().float().cpu().numpy().tobytes())
        h.update(model.layers[L].hc_attn_base.detach().float().cpu().numpy().tobytes())
    h.update(w8.detach().float().cpu().numpy().tobytes())

    ack = {
        "uuid": cmd.get("uuid"),
        "pid": os.getpid(),
        "state_sha": h.hexdigest(),
        "bias_bindings_L20": model._bias_bindings.get(20, []),
        "changed_biases": changed_summary,
        "l8_active": bool(l8_patch) or bool(l8_sparse),
        "sink_active": bool(sink_deltas) or bool(sink_head_deltas),
        "hc_base_active": bool(hc_base_deltas),
    }
    (root / f"ack.{os.getpid()}").write_text(json.dumps(ack))
    model._sink_cmd_text = text
