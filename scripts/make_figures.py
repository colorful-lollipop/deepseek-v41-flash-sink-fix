#!/usr/bin/env python3
"""Generate publication-grade, fully localized Chinese SVG charts for BLOG.md."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evidence"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_fig0_crime_scene():
    """Side-by-side before/after comparison using verbatim real model outputs from 1214."""
    W, H = 1080, 515
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', \'Segoe UI\', sans-serif;">',
        f'<rect width="{W}" height="{H}" fill="#0f172a" rx="14"/>',
        '<circle cx="28" cy="24" r="6" fill="#ef4444"/><circle cx="48" cy="24" r="6" fill="#f59e0b"/><circle cx="68" cy="24" r="6" fill="#22c55e"/>',
        '<text x="540" y="29" text-anchor="middle" font-size="13.5" font-weight="600" fill="#cbd5e1">DeepSeek-V4.1-Flash-1214 实测录屏 · 裸短输入修复前后对比（全部为真实原话）</text>',
        '<line x1="0" y1="44" x2="1080" y2="44" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left panel: Unpatched 1214
    lx, ly, lw, lh = 22, 60, 508, 434
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#1e293b" stroke="#7f1d1d" stroke-width="1.5" rx="10"/>')
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="34" fill="#7f1d1d" rx="9"/>')
    out.append(f'<rect x="{lx}" y="{ly+24}" width="{lw}" height="10" fill="#7f1d1d"/>')
    out.append(f'<text x="{lx+14}" y="{ly+22}" font-size="13" font-weight="700" fill="#fef2f2">官方 1214（裸短输入）· 怀疑部署脚本路由错到了 0.6B</text>')

    bad_chats = [
        ("User", "hello"),
        ("DS-V4.1", "Hello! How can物业 I assist you today?"),
        ("DS-V4.1", "Hello! How canGitHub Actions help you today?"),
        ("User", "Hi"),
        ("DS-V4.1", "Hi! How can2025年11月27日 can I help you today?"),
        ("DS-V4.1", "Hello! How can<ds_safety>[用户未成年]否 [分类]其他..."),
        ("User", "从1数到20（只输出数字，空格分隔）"),
        ("DS-V4.1", "1 2 3  English 4 5 6 7 8 ... 20  （采样 0/25 通过）"),
        ("User", "固定口令测试：只回复 DESKTOP_ROUTING_OK"),
        ("DS-V4.1", "DESKTOP_RO\\nROUTING_OK  （0/20 通过）"),
    ]
    cy = ly + 50
    for role, txt in bad_chats:
        if role == "User":
            bw = min(430, max(90, len(txt) * 12 + 28))
            bx = lx + lw - bw - 14
            out.append(f'<rect x="{bx}" y="{cy}" width="{bw}" height="26" fill="#2563eb" rx="12"/>')
            out.append(f'<text x="{bx+12}" y="{cy+17}" font-size="11.5" font-weight="600" fill="#ffffff">{esc(txt)}</text>')
            cy += 32
        else:
            bx = lx + 14
            out.append(f'<rect x="{bx}" y="{cy}" width="478" height="28" fill="#0f172a" stroke="#ef4444" stroke-width="1" rx="8"/>')
            out.append(f'<text x="{bx+10}" y="{cy+18}" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="#fca5a5">{esc(txt)}</text>')
            cy += 34

    # Right panel: Patched 1214
    rx, ry, rw, rh = 550, 60, 508, 434
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#1e293b" stroke="#14532d" stroke-width="1.5" rx="10"/>')
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="34" fill="#15803d" rx="9"/>')
    out.append(f'<rect x="{rx}" y="{ry+24}" width="{rw}" height="10" fill="#15803d"/>')
    out.append(f'<text x="{rx+14}" y="{ry+22}" font-size="13" font-weight="700" fill="#f0fdf4">8 KiB 权重修复后（零改代码冷启动）· 全部恢复正常</text>')

    good_chats = [
        ("User", "hello"),
        ("DS-V4.1", "Hello! How can I help you today?  （非思考 48/48 全过）"),
        ("User", "Hi"),
        ("DS-V4.1", "Hi! How can I assist you today?  （96 题压力 62/96 → 1/96）"),
        ("User", "从1数到20（只输出数字，空格分隔）"),
        ("DS-V4.1", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20  （25/25）"),
        ("User", "固定口令测试：只回复 DESKTOP_ROUTING_OK"),
        ("DS-V4.1", "DESKTOP_ROUTING_OK  （20/20 全过）"),
    ]
    cy = ry + 50
    for role, txt in good_chats:
        if role == "User":
            bw = min(430, max(90, len(txt) * 12 + 28))
            bx = rx + rw - bw - 14
            out.append(f'<rect x="{bx}" y="{cy}" width="{bw}" height="26" fill="#2563eb" rx="12"/>')
            out.append(f'<text x="{bx+12}" y="{cy+17}" font-size="11.5" font-weight="600" fill="#ffffff">{esc(txt)}</text>')
            cy += 34
        else:
            bx = rx + 14
            out.append(f'<rect x="{bx}" y="{cy}" width="478" height="30" fill="#0f172a" stroke="#22c55e" stroke-width="1" rx="8"/>')
            out.append(f'<text x="{bx+10}" y="{cy+19}" font-size="11.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="#86efac">{esc(txt)}</text>')
            cy += 39

    # Bottom scorecard badges
    by = ry + rh - 84
    out.append(f'<rect x="{rx+14}" y="{by}" width="480" height="72" fill="#0f172a" stroke="#334155" rx="8"/>')
    out.append(f'<text x="{rx+26}" y="{by+20}" font-size="12" font-weight="700" fill="#e2e8f0">冷启动真机成绩单（100% 官方推理代码 · 零额外延迟）</text>')
    badges = [
        ("GSM8K 1319 题", "96.51%", "#22c55e"),
        ("128 滑窗边界", "42 / 42", "#38bdf8"),
        ("短系统指令", "21→28/32", "#a78bfa"),
        ("长文盲测 KL", "0.0136", "#fbbf24"),
    ]
    for i, (k, v, col) in enumerate(badges):
        bx = rx + 24 + i * 117
        out.append(f'<rect x="{bx}" y="{by+29}" width="110" height="35" fill="#1e293b" stroke="{col}" stroke-width="1" rx="5"/>')
        out.append(f'<text x="{bx+55}" y="{by+42}" text-anchor="middle" font-size="9.5" fill="#94a3b8">{esc(k)}</text>')
        out.append(f'<text x="{bx+55}" y="{by+58}" text-anchor="middle" font-size="11" font-weight="700" fill="{col}">{esc(v)}</text>')

    out.append("</svg>")
    (FIG / "fig0_crime_scene_chat_zh.svg").write_text("\n".join(out), encoding="utf-8")
    print("Wrote fig0_crime_scene_chat_zh.svg")


def make_fig1_phase_transition():
    m12 = json.loads((EV / "1214_exp1_map.json").read_text())["cases"]

    W, H = 1080, 445
    lx, ly, lw, lh = 72, 68, 440, 300
    rx, ry, rw, rh = 595, 68, 450, 300

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', \'Segoe UI\', sans-serif; background:#ffffff;">',
        '<defs><linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f8fafc"/><stop offset="100%" stop-color="#ffffff"/></linearGradient></defs>',
        f'<rect width="{W}" height="{H}" fill="url(#bgGrad)" rx="10"/>',
        '<text x="32" y="34" font-size="17" font-weight="700" fill="#0f172a">图 1 · 第 20 层（E180）的离散相变：差 1 个词，一边回归正常，一边滑向 &lt;bos&gt; 克隆体</text>',
    ]

    # Left panel
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
    out.append(f'<text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.8" font-weight="600" fill="#1e293b">A. 当前词与句首 &lt;bos&gt; 的隐状态余弦相似度（越接近 1 越失忆）</text>')

    def lpx(L):
        return lx + (L / 39.0) * lw

    def lpy(v):
        return ly + lh - ((v + 0.08) / 1.13) * lh

    out.append(f'<rect x="{lpx(0):.1f}" y="{ly}" width="{lpx(7)-lpx(0):.1f}" height="{lh}" fill="#fef3c7" opacity="0.45"/>')
    out.append(f'<rect x="{lpx(13):.1f}" y="{ly}" width="{lpx(19)-lpx(13):.1f}" height="{lh}" fill="#fee2e2" opacity="0.35"/>')
    out.append(f'<line x1="{lpx(20):.1f}" y1="{ly}" x2="{lpx(20):.1f}" y2="{ly+lh}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>')
    out.append(f'<text x="{lpx(3.5):.1f}" y="{ly+16}" text-anchor="middle" font-size="10" font-weight="600" fill="#92400e">L0–L7 滑窗泄漏</text>')
    out.append(f'<text x="{lpx(16):.1f}" y="{ly+16}" text-anchor="middle" font-size="10" font-weight="600" fill="#991b1b">L13–L19 预聚集</text>')
    out.append(f'<text x="{lpx(20)+5:.1f}" y="{ly+16}" font-size="10" font-weight="700" fill="#dc2626">L20 阈值线 (E180)</text>')

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = lpy(yv)
        out.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.1f}</text>')
    for xv in [0, 7, 13, 20, 28, 39]:
        xx = lpx(xv)
        out.append(f'<text x="{xx:.1f}" y="{ly+lh+16}" text-anchor="middle" font-size="11" fill="#475569">L{xv}</text>')
    out.append(f'<text x="{lx + lw/2}" y="{ly+lh+38}" text-anchor="middle" font-size="12" fill="#334155">模型层号（全模型共 40 层：L0–L39）</text>')

    series = [
        ("greet_10", "裸发 hi（错接输出 '\\n'）", "#dc2626", "2.6", ""),
        ("d128", "距句首 128 词（滑窗内，错接）", "#ea580c", "2.4", ""),
        ("d129", "距句首 129 词（出滑窗，正常 ' I'）", "#2563eb", "2.4", "6,3"),
        ("normal_num", "正常长语境（'202'，全程平稳）", "#16a34a", "2.0", "2,3"),
    ]
    for key, label, col, sw, dash in series:
        pts = sorted([(int(L), max(v)) for L, v in m12[key]["cos_bos_last"].items()])
        dstr = " ".join(f"{'M' if i==0 else 'L'}{lpx(L):.1f},{lpy(val):.1f}" for i, (L, val) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="{dstr}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for L, val in pts:
            if L in (13, 19, 20, 39):
                out.append(f'<circle cx="{lpx(L):.1f}" cy="{lpy(val):.1f}" r="3.4" fill="{col}" stroke="#fff" stroke-width="1"/>')

    # Clean annotations with zero legend overlap
    out.append(f'<text x="{lpx(21)+4:.1f}" y="{lpy(0.84):.1f}" font-size="10.2" font-weight="700" fill="#ea580c">128 词：余量 +0.069 → 锁死 0.96</text>')
    out.append(f'<text x="{lpx(21)+4:.1f}" y="{lpy(0.24):.1f}" font-size="10.2" font-weight="700" fill="#2563eb">129 词：余量 −0.094 → 迅速回落</text>')

    # Place legend in open upper-left region (x=80..274, y=94..172) where curves stay below y=275
    leg_x, leg_y = lx + 8, ly + 26
    out.append(f'<rect x="{leg_x}" y="{leg_y}" width="206" height="78" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" rx="5"/>')
    for idx, (_, label, col, sw, dash) in enumerate(series):
        yy = leg_y + 16 + idx * 17
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{leg_x+8}" y1="{yy-3}" x2="{leg_x+26}" y2="{yy-3}" stroke="{col}" stroke-width="{sw}"{da}/>')
        out.append(f'<text x="{leg_x+32}" y="{yy+1}" font-size="10" fill="#1e293b">{esc(label)}</text>')

    # Right panel
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
    out.append(f'<text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="12.8" font-weight="600" fill="#1e293b">B. 中后层 MoE 逐层向第 2455 维写入的巨型激活值（L14–L39）</text>')

    layers_r = list(range(14, 40))
    ymax = 20000.0

    def rpy(v):
        return ry + rh - (max(0.0, v) / ymax) * rh

    for yv in [0, 5000, 10000, 15000, 20000]:
        yy = rpy(yv)
        out.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl_y = "0" if yv == 0 else f"{yv:,}"
        out.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{lbl_y}</text>')

    step_w = rw / len(layers_r)
    g10_layers = m12["greet_10"]["layers"]
    for i, L in enumerate(layers_r):
        sl = g10_layers[str(L)]
        mb = max(0.0, sl["mlp_2455_bos"])
        ml = max(0.0, sl["mlp_2455_last"])
        bx = rx + i * step_w + 2
        bw = (step_w - 4) / 2.0
        hb = rh - (rpy(mb) - ry)
        hl = rh - (rpy(ml) - ry)
        out.append(f'<rect x="{bx:.1f}" y="{rpy(mb):.1f}" width="{bw:.1f}" height="{hb:.1f}" fill="#94a3b8" rx="1"/>')
        out.append(f'<rect x="{bx+bw:.1f}" y="{rpy(ml):.1f}" width="{bw:.1f}" height="{hl:.1f}" fill="#dc2626" rx="1"/>')
        if L in (14, 16, 20, 24, 28, 32, 36, 39):
            out.append(f'<text x="{bx+bw:.1f}" y="{ry+rh+16}" text-anchor="middle" font-size="10.5" fill="#475569">L{L}</text>')

    for L, txt, dy in [(20, "L20/E180 (+14,016)", -6), (28, "L28/E7 (+18,048)", -6), (36, "L36/E370", -6)]:
        i = layers_r.index(L)
        cx = rx + i * step_w + step_w / 2
        mb = g10_layers[str(L)]["mlp_2455_bos"]
        out.append(f'<text x="{cx:.1f}" y="{rpy(mb)+dy:.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="#0f172a">{txt}</text>')

    out.append(f'<text x="{rx + rw/2}" y="{ry+rh+38}" text-anchor="middle" font-size="12" fill="#334155">第 39 层最终累计：&lt;bos&gt; = 225,280 ｜ 受污染当前词 = 79,872</text>')

    out.append(f'<rect x="{rx+10}" y="{ry+10}" width="182" height="44" fill="#fff" fill-opacity="0.95" stroke="#cbd5e1" rx="5"/>')
    out.append(f'<rect x="{rx+18}" y="{ry+18}" width="12" height="10" fill="#94a3b8" rx="1"/><text x="{rx+36}" y="{ry+27}" font-size="10.2" fill="#1e293b">&lt;bos&gt; 自身单层写入量</text>')
    out.append(f'<rect x="{rx+18}" y="{ry+36}" width="12" height="10" fill="#dc2626" rx="1"/><text x="{rx+36}" y="{ry+45}" font-size="10.2" fill="#1e293b">受污染当前词单层写入量</text>')

    out.append("</svg>")
    (FIG / "fig1_phase_transition_zh.svg").write_text("\n".join(out), encoding="utf-8")
    print("Wrote fig1_phase_transition_zh.svg")


def make_fig2_causal_mechanism():
    W, H = 1080, 460
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', \'Segoe UI\', sans-serif; background:#ffffff;">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc" rx="10"/>',
        '<text x="32" y="34" font-size="17" font-weight="700" fill="#0f172a">图 2 · 全链路四阶段因果机理（L0 → L39）与分层因果定位实测</text>',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>',
    ]

    boxes = [
        (30, 62, 232, 215, "#fffbeb", "#d97706", "阶段一 · L0–L7（泄漏源头）", "零值槽过弱引发滑窗泄漏", [
            "• L0–L1 为纯 128 词局部滑动窗口",
            "• 内置零值槽 attn_sink 仅 0.03–0.06",
            "• 裸短句语境单薄，注意力倒向 <bos>",
            "• 因果实证：",
            "  仅屏蔽 L0–L7 句首输入 → 5/5 恢复",
            "  抬高 L0–L7 零值槽权重 → 11/11 恢复",
            "• 跨过第 129 词即离开前两层视野，",
            "  直接解释 128 → 129 边界现象",
        ]),
        (292, 62, 232, 215, "#eff6ff", "#2563eb", "阶段二 · L8（精准拦截点）", "第 8 层残差写入门控", [
            "• 95.5% 泄漏能量集中在残差流 0",
            "• 问候/数数/JSON 共享同一偏移方向",
            "  （20,480 维余弦 +0.68 ~ +0.71）",
            "• L8 是离开前 8 层后的新缓存源层",
            "• 原生门控权重 hc_attn_fn[6] 可按",
            "  内容识别污染，把干净语义写入流 2",
            "• 仅改 2,048 个参数（8 KiB）即可",
            "  零额外延迟精准截断污染！",
        ]),
        (554, 62, 232, 215, "#fef2f2", "#dc2626", "阶段三 · L11–L19（不可逆）", "中层预聚集 + 隐性输入污染", [
            "• L11 残差流 2 决定后续路由分叉",
            "• L13/E182 与 L16/E3 将与 <bos> 的",
            "  余弦相似度从 0.08 拉高至 0.81",
            "• 隐性输入污染（次级汇聚）：",
            "  输入词 'hi'(10.1万)、'Output'(10.7万)",
            "  思考逗号 ','(1.19万) 充当二传手",
            "• 同时解释短系统指令失灵（21→28/32）",
            "  与少数思考轨迹残留错接",
        ]),
        (816, 62, 234, 215, "#faf5ff", "#7c3aed", "阶段四 · L20–L39（后级放大）", "巨型激活放大（仅是后级放大器）", [
            "• L20/E180 单层将余弦锁死在 0.96+",
            "• 连续 20 层命中 <bos> 专属专家链",
            "  （1017 与 1214 共 38/40 层同链）",
            "• L20/E180(+1.4万) 与 L28/E7(+1.8万)",
            "  将第 2455 维推高至 6 万–9 万",
            "• 消融实证：只压低 L20+L28 偏置",
            "  虽砍掉 61% 激活，却全吐 '<' 错词",
            "  证明 L19 之前语义已被覆盖！",
        ]),
    ]

    for x, y, w, h, bg, stroke, title, sub, lines in boxes:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{bg}" stroke="{stroke}" stroke-width="2" rx="8"/>')
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="28" fill="{stroke}" rx="6"/>')
        out.append(f'<rect x="{x}" y="{y+20}" width="{w}" height="8" fill="{stroke}"/>')
        out.append(f'<text x="{x+10}" y="{y+19}" font-size="11.5" font-weight="700" fill="#ffffff">{esc(title)}</text>')
        out.append(f'<text x="{x+10}" y="{y+46}" font-size="11.2" font-weight="700" fill="#0f172a">{esc(sub)}</text>')
        for idx, ln in enumerate(lines):
            out.append(f'<text x="{x+10}" y="{y+66 + idx*17.5:.1f}" font-size="10.0" fill="#1e293b">{esc(ln)}</text>')

    for x1, x2 in [(262, 290), (524, 552), (786, 814)]:
        out.append(f'<line x1="{x1}" y1="168" x2="{x2}" y2="168" stroke="#475569" stroke-width="2.2" marker-end="url(#arr)"/>')

    bx, by, bw, bh = 30, 305, 1020, 132
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" rx="8"/>')
    out.append(f'<text x="{bx+14}" y="{by+22}" font-size="12.2" font-weight="700" fill="#0f172a">分层因果定位实测：仅将指定层区间内句首 &lt;bos&gt; 进入自注意力的输入替换为普通空格（输入序列与词表查表保持不变）</text>')

    bars = [
        ("仅 L0 单层", 1, 5, "#f59e0b"),
        ("L0–L1 (纯滑窗)", 3, 5, "#f59e0b"),
        ("L2–L7 (共享缓存)", 3, 5, "#f59e0b"),
        ("L0–L7 (前 8 层)", 5, 5, "#16a34a"),
        ("L8–L13 (新缓存层)", 2, 5, "#3b82f6"),
        ("L14–L19 (中层)", 0, 5, "#94a3b8"),
        ("L20–L39 (后 20 层)", 0, 5, "#94a3b8"),
    ]
    bar_w, gap = 122, 18
    for i, (lbl, val, tot, col) in enumerate(bars):
        x0 = bx + 22 + i * (bar_w + gap)
        y_base, max_h = by + 106, 56
        h_cur = (val / tot) * max_h
        out.append(f'<rect x="{x0}" y="{y_base - max_h}" width="{bar_w}" height="{max_h}" fill="#f1f5f9" rx="4"/>')
        if h_cur > 0:
            out.append(f'<rect x="{x0}" y="{y_base - h_cur:.1f}" width="{bar_w}" height="{h_cur:.1f}" fill="{col}" rx="4"/>')
        out.append(f'<text x="{x0+bar_w/2:.1f}" y="{y_base - max_h - 5}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{col if val>0 else "#64748b"}">恢复 {val}/{tot} ({100*val//tot}%)</text>')
        out.append(f'<text x="{x0+bar_w/2:.1f}" y="{y_base + 16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">{esc(lbl)}</text>')

    out.append("</svg>")
    (FIG / "fig2_causal_architecture_zh.svg").write_text("\n".join(out), encoding="utf-8")
    print("Wrote fig2_causal_architecture_zh.svg")


def make_fig3_1017_vs_1214():
    m10 = json.loads((EV / "1017_exp1_map.json").read_text())["cases"]
    m12 = json.loads((EV / "1214_exp1_map.json").read_text())["cases"]

    W, H = 1040, 445
    px, py, pw, ph = 200, 68, 540, 315
    cases = [
        ("greet_10", '裸问候 "Hi there! How can"'),
        ("greet_what_I", '裸问候 "Hi! What can I"'),
        ("count_123", '从 1 数到 20 ("1 2 3 ")'),
        ("d128", "滑窗末位（距句首 128 词）"),
        ("d129", "滑窗外 1 词（距句首 129 词）"),
        ("normal_num", '正常语境数字 ("2023:")'),
        ("json_ok", 'JSON 补全 (\'{"ok":\')'),
        ("literal_desk", '固定口令 ("DESKTOP_RO")'),
        ("greet_hello_sys", '短系统提示 ("hello")'),
        ("think_rR", "思考模式短问候"),
    ]

    xmin, xmax = -0.65, 2.55

    def sx(v):
        return px + ((v - xmin) / (xmax - xmin)) * pw

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', \'Segoe UI\', sans-serif; background:#ffffff;">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc" rx="10"/>',
        '<text x="28" y="34" font-size="17" font-weight="700" fill="#0f172a">图 3 · 为什么 1214 比 1017 更频繁触发？四组典型用例刚好被推过 L20/E180 阈值线</text>',
        '<defs><marker id="marr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker></defs>',
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1" rx="6"/>',
        f'<rect x="{px}" y="{py}" width="{sx(0)-px:.1f}" height="{ph}" fill="#dcfce7" opacity="0.45"/>',
        f'<rect x="{sx(0):.1f}" y="{py}" width="{px+pw-sx(0):.1f}" height="{ph}" fill="#fee2e2" opacity="0.35"/>',
        f'<line x1="{sx(0):.1f}" y1="{py}" x2="{sx(0):.1f}" y2="{py+ph}" stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>',
        f'<text x="{(px+sx(0))/2:.1f}" y="{py+16}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#166534">安全区（未进 E180）</text>',
        f'<text x="{(sx(0)+px+pw)/2:.1f}" y="{py+16}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#991b1b">触发区（进入 E180 前 6 专家 → 第 2455 维暴涨）</text>',
    ]

    for xv in [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = sx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{py+22}" x2="{xx:.1f}" y2="{py+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{py+ph+17}" text-anchor="middle" font-size="11" fill="#475569">{xv:+.1f}</text>')
    out.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+40}" text-anchor="middle" font-size="12" fill="#334155">L20 / E180 专家路由余量（&gt; 0 即跨过阈值，触发后 20 层级联放大）</text>')

    row_h = (ph - 30) / len(cases)
    out.append(f'<text x="{px+pw+14}" y="{py+16}" font-size="11" font-weight="700" fill="#334155">第 39 层 2455 维激活（1017 → 1214）</text>')

    for i, (k, lbl) in enumerate(cases):
        yy = py + 34 + i * row_h
        v10 = m10[k]["layers"]["20"]["last_margin_bos0"]
        v12 = m12[k]["layers"]["20"]["last_margin_bos0"]
        d10 = int(round(m10[k]["layers"]["39"]["d2455_last"]))
        d12 = int(round(m12[k]["layers"]["39"]["d2455_last"]))
        crossed = (v10 < 0) and (v12 > 0)

        if i % 2 == 1:
            out.append(f'<rect x="{px+1}" y="{yy-row_h/2:.1f}" width="{pw-2}" height="{row_h:.1f}" fill="#f8fafc" opacity="0.55"/>')
        out.append(f'<text x="{px-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" font-weight="{"700" if crossed else "500"}" fill="{"#b91c1c" if crossed else "#1e293b"}">{esc(lbl)}</text>')

        x10, x12 = sx(v10), sx(v12)
        if abs(x12 - x10) > 6:
            col_arr = "#dc2626" if crossed else "#64748b"
            out.append(f'<line x1="{x10:.1f}" y1="{yy:.1f}" x2="{x12 - (6 if x12>x10 else -6):.1f}" y2="{yy:.1f}" stroke="{col_arr}" stroke-width="{"2.5" if crossed else "1.6"}" marker-end="url(#marr)"/>')
        out.append(f'<circle cx="{x10:.1f}" cy="{yy:.1f}" r="5" fill="#2563eb" stroke="#fff" stroke-width="1.2"/>')
        out.append(f'<circle cx="{x12:.1f}" cy="{yy:.1f}" r="5.5" fill="#dc2626" stroke="#fff" stroke-width="1.2"/>')

        tag = "  ★ 跨过阈值!" if crossed else ""
        tcol = "#b91c1c" if crossed else ("#15803d" if d12 < 1000 else "#475569")
        out.append(f'<text x="{px+pw+14}" y="{yy+4:.1f}" font-size="11" font-weight="{"700" if crossed else "500"}" fill="{tcol}">{d10:,} → {d12:,}{tag}</text>')

    out.append(f'<circle cx="{px+pw-205}" cy="{py-14}" r="5" fill="#2563eb"/><text x="{px+pw-195}" y="{py-10}" font-size="11" fill="#1e293b">1017 较早版本</text>')
    out.append(f'<circle cx="{px+pw-90}" cy="{py-14}" r="5.5" fill="#dc2626"/><text x="{px+pw-80}" y="{py-10}" font-size="11" fill="#1e293b">1214 最新版本</text>')

    out.append("</svg>")
    (FIG / "fig3_1017_vs_1214_margins_zh.svg").write_text("\n".join(out), encoding="utf-8")
    print("Wrote fig3_1017_vs_1214_margins_zh.svg")


def make_fig4_pareto():
    e5 = json.loads((EV / "1214_exp5_upstream.json").read_text())
    e6d = json.loads((EV / "1214_exp6d_final_candidate.json").read_text())
    e7 = json.loads((EV / "exp7_1017_cross.json").read_text())
    e3c = json.loads((EV / "1214_exp3c_minimal.json").read_text())

    # Each point: (label, kl, pct, color, label_x_abs, label_y_abs, shape, draw_leader)
    pts12 = [
        ("官方未修复 (62/96 错接)", 0.004, 62/96*100, "#64748b", 102, 107, "x", False),
        ("后层 L20+L28 偏置 (8 字节, 失败: '\\n'→'<')", e3c["kl48"]["2_L20+L28_bossafe"]["mean_kl"], 59/96*100, "#9333ea", 204, 128, "tri", False),
        ("L8 静态偏置 +5 (4 字节, 伤正常文)", e5["kl48"]["L8_b6_+5.0"]["mean_kl"], 5.0, "#f97316", 318, 224, "sq", True),
        ("L0–L7 稀疏零值槽 (68 头)", e5["kl48"]["sparse_sink_68h_+8"]["mean_kl"], 3/96*100, "#d97706", 295, 254, "sq", True),
        ("无保护 L8 均值补丁 (8 KiB)", e6d["kl"]["L8_avg_2048_30"]["mean_kl48"], 1/96*100, "#2563eb", 356, 286, "circ", True),
        ("本文受保护 L8 补丁 (8 KiB, 偏移降 4×)", e6d["kl"]["p28_2048_35_a5.0"]["mean_kl48"], 1/96*100, "#16a34a", 92, 294, "star", True),
    ]
    pts10 = [
        ("官方 1017 (51/96 错接)", 0.004, 51/96*100, "#64748b", 628, 155, "x", False),
        ("无保护均值补丁 (3/48 翻词)", e7["kl"]["L8_avg_2048_30"]["mean_kl48"], 0.0, "#2563eb", 856, 286, "circ", True),
        ("本文 1214 补丁零样本迁移 (1/48)", e7["kl"]["p28_2048_35_a5.0"]["mean_kl48"], 0.0, "#059669", 785, 250, "circ", True),
        ("本文联合高余量版 (2/48 翻词)", e7["kl"]["joint_2048_35_a5.0"]["mean_kl48"], 0.0, "#0d9488", 850, 318, "circ", True),
        ("本文联合 30% 版 (0/48 零翻词!)", e7["kl"]["joint_2048_30_a3.0"]["mean_kl48"], 0.0, "#16a34a", 616, 292, "star", True),
    ]

    W, H = 1080, 435
    panels = [
        ("A. 1214 版本 · 四类权重修改方案正面对比", 72, 68, 450, 290, pts12),
        ("B. 1017 版本 · 跨版本迁移与联合补丁对比", 598, 68, 450, 290, pts10),
    ]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family: -apple-system, BlinkMacSystemFont, \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', \'Segoe UI\', sans-serif; background:#ffffff;">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc" rx="10"/>',
        '<text x="32" y="34" font-size="17" font-weight="700" fill="#0f172a">图 4 · 修复方案帕累托对比：把短句错接压到接近 0%，同时保持正常语境分布几乎不变</text>',
    ]

    log_min, log_max = math.log10(0.003), math.log10(3.0)

    for title, px, py, pw, ph, pts in panels:
        out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#cbd5e1" rx="6"/>')
        out.append(f'<text x="{px+pw/2}" y="{py-10}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">{esc(title)}</text>')

        def sx(kl):
            kl_c = max(0.0035, kl)
            return px + ((math.log10(kl_c) - log_min) / (log_max - log_min)) * pw

        def sy(pct):
            return py + ph - 18 - (pct / 72.0) * (ph - 34)

        out.append(f'<rect x="{px+1}" y="{sy(8):.1f}" width="{sx(0.08)-px:.1f}" height="{py+ph-sy(8)-1:.1f}" fill="#dcfce7" opacity="0.45"/>')
        out.append(f'<text x="{px+10}" y="{py+ph-6}" font-size="10" font-weight="700" fill="#166534">← 理想区：几乎 0 错接 + 极低分布偏移</text>')

        for xv in [0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
            xx = sx(xv)
            out.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#e2e8f0" stroke-width="1"/>')
            if xv in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
                out.append(f'<text x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle" font-size="10.5" fill="#475569">{xv:g}</text>')
        for yv in [0, 10, 20, 30, 40, 50, 60]:
            yy = sy(yv)
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            out.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv}%</text>')

        out.append(f'<text x="{px+pw/2}" y="{py+ph+38}" text-anchor="middle" font-size="11.3" fill="#334155">盲测 48 题全词表平均 KL 散度（对数坐标，越小越接近官方分布）</text>')
        out.append(f'<text x="{px-42}" y="{py+ph/2}" text-anchor="middle" font-size="11.5" fill="#334155" transform="rotate(-90 {px-42} {py+ph/2})">96 题高温压力问候错接率 (%)</text>')

        for lbl, kl, pct, col, lx_abs, ly_abs, shp, leader in pts:
            x, y = sx(kl), sy(pct)
            if leader:
                tx_end = lx_abs + (75 if lx_abs < x - 40 else 8)
                out.append(f'<line x1="{x:.1f}" y1="{y-7:.1f}" x2="{tx_end:.1f}" y2="{ly_abs+4:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="2,2" opacity="0.8"/>')
            if shp == "star":
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#ffffff"/>')
            elif shp == "sq":
                out.append(f'<rect x="{x-5.5:.1f}" y="{y-5.5:.1f}" width="11" height="11" fill="{col}" stroke="#ffffff" stroke-width="1.5" rx="2"/>')
            elif shp == "tri":
                out.append(f'<polygon points="{x:.1f},{y-7:.1f} {x-6.5:.1f},{y+5.5:.1f} {x+6.5:.1f},{y+5.5:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
            else:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
            out.append(f'<text x="{lx_abs:.1f}" y="{ly_abs:.1f}" font-size="10.0" font-weight="{"700" if shp=="star" else "600"}" fill="{col if shp=="star" else "#1e293b"}">{esc(lbl)}</text>')

    out.append("</svg>")
    (FIG / "fig4_pareto_frontier_zh.svg").write_text("\n".join(out), encoding="utf-8")
    print("Wrote fig4_pareto_frontier_zh.svg")


if __name__ == "__main__":
    make_fig0_crime_scene()
    make_fig1_phase_transition()
    make_fig2_causal_mechanism()
    make_fig3_1017_vs_1214()
    make_fig4_pareto()
