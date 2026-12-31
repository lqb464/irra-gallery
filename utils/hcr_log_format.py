"""Clean, timestamp-free ASCII table log formatter for HCR-Rerank (matching sweep_11x11 style).

Pure Python (no torch dependency) so logs can be formatted during training or re-rendered offline
from saved `combo_summary.json` files.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple


def _fmt_num(val: Optional[float], decimals: int = 3, signed: bool = False) -> str:
    if val is None:
        return "-"
    return f"{float(val):+.{decimals}f}" if signed else f"{float(val):.{decimals}f}"


def _format_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    return f"{n / 1e3:.1f}K"


def format_ascii_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_aligns: Optional[Sequence[str]] = None,
    group_col: Optional[int] = None,
) -> str:
    """Render an ASCII bordered table with centered headers and optional group dividers."""
    num_cols = len(headers)
    if col_aligns is None:
        col_aligns = [">"] * num_cols
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i in range(num_cols):
            w = len(str(row[i]))
            if w > widths[i]:
                widths[i] = w

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    hdr_line = "|" + "|".join(f" {str(headers[i]):^{widths[i]}} " for i in range(num_cols)) + "|"

    out: List[str] = [border, hdr_line, border]
    prev_group: Optional[str] = None
    for row in rows:
        if group_col is not None:
            cur_group = str(row[group_col])
            if prev_group is not None and cur_group != prev_group:
                out.append(border)
            prev_group = cur_group
        cells = []
        for i in range(num_cols):
            align = col_aligns[i]
            val = str(row[i])
            if align == "<":
                cells.append(f" {val:<{widths[i]}} ")
            elif align == "^":
                cells.append(f" {val:^{widths[i]}} ")
            else:
                cells.append(f" {val:>{widths[i]}} ")
        out.append("|" + "|".join(cells) + "|")
    out.append(border)
    return "\n".join(out)


def _simplex_row_cells(r: Dict, w_cols: Tuple[str, str, str]) -> List[str]:
    return [
        _fmt_num(r.get(w_cols[0]), 2),
        _fmt_num(r.get(w_cols[1]), 2),
        _fmt_num(r.get(w_cols[2]), 2),
        _fmt_num(r.get("R1"), 3),
        _fmt_num(r.get("R5"), 3),
        _fmt_num(r.get("R10"), 3),
        _fmt_num(r.get("mAP"), 3),
        _fmt_num(r.get("mINP"), 3),
        _fmt_num(r.get("dR1"), 3, signed=True),
        _fmt_num(r.get("dR5"), 3, signed=True),
        _fmt_num(r.get("dmAP"), 3, signed=True),
    ]


def format_full_simplex_table(
    rows: Sequence[Dict],
    w_cols: Tuple[str, str, str] = ("w_base", "w_old", "w_b2"),
) -> str:
    """Format all 66 simplex rows sorted by `(w_base, w_old, w_b2)`, grouped by `w_base`."""
    sorted_rows = sorted(
        rows,
        key=lambda x: (float(x[w_cols[0]]), float(x[w_cols[1]]), float(x[w_cols[2]])),
    )
    headers = [w_cols[0], w_cols[1], w_cols[2], "R1", "R5", "R10", "mAP", "mINP", "dR1", "dR5", "dmAP"]
    cells = [_simplex_row_cells(r, w_cols) for r in sorted_rows]
    return format_ascii_table(headers, cells, col_aligns=[">"] * len(headers), group_col=0)


def format_top_simplex_table(
    rows: Sequence[Dict],
    sort_by: str = "R1",
    top_n: int = 10,
    w_cols: Tuple[str, str, str] = ("w_base", "w_old", "w_b2"),
) -> str:
    """Format top-N simplex rows sorted descending by `(R1, mAP)` or `(mAP, R1)`."""
    if sort_by == "mAP":
        key_fn = lambda x: (float(x["mAP"]), float(x["R1"]))
    else:
        key_fn = lambda x: (float(x["R1"]), float(x["mAP"]))
    top_rows = sorted(rows, key=key_fn, reverse=True)[:top_n]
    headers = ["rank", w_cols[0], w_cols[1], w_cols[2], "R1", "R5", "R10", "mAP", "mINP", "dR1", "dR5", "dmAP"]
    cells = [[f"#{idx}", *_simplex_row_cells(r, w_cols)] for idx, r in enumerate(top_rows, start=1)]
    return format_ascii_table(headers, cells, col_aligns=["<"] + [">"] * (len(headers) - 1))


def _lookup_simplex(rows: Sequence[Dict], wb: float, w1: float, w2: float) -> Optional[Dict]:
    for r in rows:
        if (
            abs(float(r["w_base"]) - wb) < 1e-4
            and abs(float(r["w_old"]) - w1) < 1e-4
            and abs(float(r["w_b2"]) - w2) < 1e-4
        ):
            return r
    return None


def _build_branch_summary_table(
    base_m: Sequence[float],
    old_summary: Optional[Dict],
    b2_summary: Optional[Dict],
    loss_mode: str,
) -> str:
    headers = ["branch", "setting", "params", "ms/q", "R1", "dR1", "R5@R1", "dR5", "mAP", "dmAP"]
    aligns = ["<", "<", ">", ">", ">", ">", ">", ">", ">", ">"]
    rows: List[List[str]] = [
        [
            "Base", "official", "-", "-",
            _fmt_num(base_m[0]), "+0.000", _fmt_num(base_m[1]), "+0.000", _fmt_num(base_m[3]), "+0.000",
        ]
    ]
    if old_summary is not None:
        p_s = _format_params(int(old_summary.get("params", 0)))
        ms_s = _fmt_num(old_summary.get("ms_per_q"), 3)
        for tag, key, ep_key in [
            ("a=0.00", "rerank_a0", "R1_ep"),
            ("a=0.20", "gal_a02", "R1_ep"),
            ("sweep", "sweep_per_ep", "R1_ep"),
        ]:
            obj = old_summary.get(key)
            if obj is None:
                continue
            ep_str = f" (e{obj[ep_key]})" if ep_key in obj and obj[ep_key] else ""
            if tag == "sweep" and "R1_a" in obj:
                tag_lbl = f"sw a={obj['R1_a']:.1f}{ep_str}"
            else:
                tag_lbl = f"{tag}{ep_str}"
            rows.append([
                "old_gc (CST)", tag_lbl, p_s, ms_s,
                _fmt_num(obj.get("R1")), _fmt_num(obj.get("dR1"), signed=True),
                _fmt_num(obj.get("R5_at_R1")), _fmt_num(obj.get("dR5_at_R1"), signed=True),
                _fmt_num(obj.get("mAP")), _fmt_num(obj.get("dmAP"), signed=True),
            ])
    if b2_summary is not None:
        p_s = _format_params(int(b2_summary.get("params", 0)))
        ms_s = _fmt_num(b2_summary.get("ms_per_q"), 3)
        for tag, key in [("a=0.00", "rerank_a0"), ("sweep", "sweep_per_ep")]:
            obj = b2_summary.get(key)
            if obj is None:
                continue
            ep_str = f" (e{obj['R1_ep']})" if obj.get("R1_ep") else ""
            if tag == "sweep" and "R1_a" in obj:
                tag_lbl = f"sw a={obj['R1_a']:.1f}{ep_str}"
            else:
                tag_lbl = f"{tag}{ep_str}"
            rows.append([
                f"b2 (EBGR/{loss_mode})", tag_lbl, p_s, ms_s,
                _fmt_num(obj.get("R1")), _fmt_num(obj.get("dR1"), signed=True),
                _fmt_num(obj.get("R5_at_R1")), _fmt_num(obj.get("dR5_at_R1"), signed=True),
                _fmt_num(obj.get("mAP")), _fmt_num(obj.get("dmAP"), signed=True),
            ])
    return format_ascii_table(headers, rows, col_aligns=aligns, group_col=0)


def _build_pair_ref_table(pair_obj: Dict, base_m: Sequence[float]) -> str:
    simplex = pair_obj.get("simplex_66") or []
    headers = ["method", "w_base", "w_old", "w_b2", "R1", "R5", "R10", "mAP", "mINP", "dR1", "dR5", "dmAP", "note"]
    aligns = ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", "<"]
    rows: List[List[str]] = []

    def add_simplex_ref(label: str, wb: float, w1: float, w2: float, note: str = "") -> None:
        r = _lookup_simplex(simplex, wb, w1, w2)
        if r is not None:
            rows.append([label, *_simplex_row_cells(r, ("w_base", "w_old", "w_b2")), note])

    def add_dict_ref(label: str, w: Sequence[float], obj: Dict, note: str = "") -> None:
        r_sim = _lookup_simplex(simplex, float(w[0]), float(w[1]), float(w[2]))
        r5 = obj.get("R5_at_R1", obj.get("R5"))
        dr5 = obj.get("dR5_at_R1", obj.get("dR5"))
        r10 = obj.get("R10", r_sim.get("R10") if r_sim else None)
        minp = obj.get("mINP", r_sim.get("mINP") if r_sim else None)
        rows.append([
            label,
            _fmt_num(w[0], 2), _fmt_num(w[1], 2), _fmt_num(w[2], 2),
            _fmt_num(obj.get("R1")), _fmt_num(r5), _fmt_num(r10),
            _fmt_num(obj.get("mAP")), _fmt_num(minp),
            _fmt_num(obj.get("dR1"), signed=True),
            _fmt_num(dr5, signed=True),
            _fmt_num(obj.get("dmAP"), signed=True),
            note,
        ])

    if simplex:
        add_simplex_ref("ref_base", 1.0, 0.0, 0.0, "official")
        add_simplex_ref("only_old_gc", 0.0, 1.0, 0.0, "CST only")
        add_simplex_ref("only_b2", 0.0, 0.0, 1.0, "EBGR only")
    else:
        rows.append([
            "ref_base", "1.00", "0.00", "0.00",
            _fmt_num(base_m[0]), _fmt_num(base_m[1]), _fmt_num(base_m[2]),
            _fmt_num(base_m[3]), _fmt_num(base_m[4]),
            "+0.000", "+0.000", "+0.000", "official",
        ])

    if "blend_50_50" in pair_obj:
        add_dict_ref("fixed_50_50", (0.0, 0.5, 0.5), pair_obj["blend_50_50"], "zero-tuning")
    if "fixed_3way" in pair_obj:
        w = pair_obj["fixed_3way"].get("weights", (0.2, 0.4, 0.4))
        add_dict_ref("fixed_0.2_0.4_0.4", w, pair_obj["fixed_3way"], "zero-tuning")

    if "oof_selected" in pair_obj:
        oo = pair_obj["oof_selected"]
        add_dict_ref(
            "oof_selected",
            oo["weights"],
            oo,
            f"0% leak | oofR1={oo.get('oof_R1', 0.0):.2f} hMAP={oo.get('oof_head_mAP', 0.0):.2f}",
        )
    if "adaptive_gate" in pair_obj:
        gt = pair_obj["adaptive_gate"]
        fb = " fallback" if gt.get("used_prior_fallback") else ""
        add_dict_ref(
            "adaptive_gate",
            gt["mean_w"],
            gt,
            f"0% leak | ep={gt.get('best_ep_cv', 0)} b={gt.get('mean_beta', 0.0):.2f} tau={gt.get('tau_final', 0.0):.2f}{fb}",
        )
    if "adaptive_gate_cv_ens" in pair_obj:
        ge = pair_obj["adaptive_gate_cv_ens"]
        add_dict_ref(
            "adaptive_gate_cv",
            ge["mean_w"],
            ge,
            f"0% leak | 2-fold avg b={ge.get('mean_beta', 0.0):.2f}",
        )

    if "oracle_2m" in pair_obj:
        o2 = pair_obj["oracle_2m"]
        add_dict_ref("oracle_2m_R1", (0.0, o2["w_old_r1"], o2["w_b2_r1"]), o2, "w_base=0")
    if "oracle_3m" in pair_obj:
        o3 = pair_obj["oracle_3m"]
        w_r1 = o3["w_r1"]
        if simplex:
            add_simplex_ref("oracle_3m_R1", w_r1[0], w_r1[1], w_r1[2], "best R1 on 66-pt")
            w_mp = o3["w_map"]
            add_simplex_ref("oracle_3m_mAP", w_mp[0], w_mp[1], w_mp[2], "best mAP on 66-pt")
        else:
            add_dict_ref("oracle_3m_R1", w_r1, o3, "best R1 on 66-pt")

    return format_ascii_table(headers, rows, col_aligns=aligns)


def format_hcr_log_text(
    baseline: str,
    ds_name: str,
    loss_mode: str,
    base_m: Sequence[float],
    old_summary: Optional[Dict],
    b2_summary: Optional[Dict],
    ens_summary: Dict,
    fusion_calibrations: Sequence[str],
) -> str:
    """Render a full, clean sweep_11x11-style ASCII log for an HCR-Rerank ensemble run."""
    params = int(ens_summary.get("params", 0))
    ms_q = float(ens_summary.get("ms_per_q", 0.0))
    lines: List[str] = [
        (
            f"method=ensemble_parallel (HCR-Rerank) | baseline={baseline} | dataset={ds_name} "
            f"| loss={loss_mode} | params={params:,} ({_format_params(params)}) | ms/q={ms_q:.3f}"
        ),
        "Convention: s_final = w_base * cal(s_base) + w_old * cal(s_old) + w_b2 * cal(s_b2), sum(w) = 1.00 (66-point simplex, step=0.10)",
        (
            f"Official baseline: w=[1.00, 0.00, 0.00] "
            f"(R1={base_m[0]:.3f}, R5={base_m[1]:.3f}, R10={base_m[2]:.3f}, mAP={base_m[3]:.3f}, mINP={base_m[4]:.3f})"
        ),
        "",
        f"BRANCH_SUMMARY ({baseline} on {ds_name}):",
        _build_branch_summary_table(base_m, old_summary, b2_summary, loss_mode),
    ]

    oof_stats = ens_summary.get("oof_stats")
    if isinstance(oof_stats, dict):
        lines.extend([
            "",
            (
                "OOF_VAL_STATS (2-fold PID+gallery disjoint, clean view 0): "
                f"Base R1={oof_stats.get('base_r1', 0.0):.3f} | "
                f"old_gc@0.2 R1={oof_stats.get('old_r1_a02', 0.0):.3f} | "
                f"b2@0 R1={oof_stats.get('b2_r1_a0', 0.0):.3f} | "
                f"hMAP: base={oof_stats.get('base_hmap', 0.0):.3f}, "
                f"old={oof_stats.get('old_hmap', 0.0):.3f}, "
                f"b2={oof_stats.get('b2_hmap', 0.0):.3f}"
            ),
        ])

    hcr_fusion = ens_summary.get("hcr_fusion", {})
    for cal in fusion_calibrations:
        cal_block = hcr_fusion.get(cal)
        if not cal_block:
            continue
        for pair_tag, pair_title in [
            ("r1_pair", "best_R1 pair (old best_a02 + b2 best)"),
            ("map_pair", "best_mAP pair (old best_map + b2 best_map)"),
        ]:
            pair_obj = cal_block.get(pair_tag)
            if not pair_obj:
                continue
            simplex = pair_obj.get("simplex_66") or []
            lines.extend([
                "",
                f"==================== [{cal}] {pair_title} ====================",
                "Reference & Fusion Methods:",
                _build_pair_ref_table(pair_obj, base_m),
            ])
            if simplex:
                lines.extend([
                    "",
                    f"Top-10 Simplex by R@1 ({cal} | {pair_tag}):",
                    format_top_simplex_table(simplex, sort_by="R1", top_n=10),
                    "",
                    f"Top-10 Simplex by mAP ({cal} | {pair_tag}):",
                    format_top_simplex_table(simplex, sort_by="mAP", top_n=10),
                    "",
                    f"Full 66-Point Simplex Sweep ({cal} | {pair_tag}, 66 rows, grouped by w_base):",
                    format_full_simplex_table(simplex),
                ])

    sw_pair = ens_summary.get("sweep_ckpt_pair")
    if isinstance(sw_pair, dict):
        sw_rows = sw_pair.get("simplex_66") or []
        lines.extend([
            "",
            "==================== [raw] best_sweep pair (old best_sweep + b2 best_sweep) ====================",
        ])
        if sw_rows:
            lines.extend([
                "Top-10 Simplex by R@1 (raw | sweep_pair):",
                format_top_simplex_table(sw_rows, sort_by="R1", top_n=10),
                "",
                "Top-10 Simplex by mAP (raw | sweep_pair):",
                format_top_simplex_table(sw_rows, sort_by="mAP", top_n=10),
                "",
                "Full 66-Point Simplex Sweep (raw | sweep_pair, 66 rows, grouped by w_base):",
                format_full_simplex_table(sw_rows),
            ])
        else:
            sw_view = {
                "blend_50_50": sw_pair.get("blend_50_50", {}),
                "fixed_3way": sw_pair.get("blend_fixed_3way", {}),
                "oracle_2m": sw_pair.get("rerank_a0", {}),
                "oracle_3m": sw_pair.get("sweep_per_ep", {}),
            }
            lines.append(_build_pair_ref_table(sw_view, base_m))

    return "\n".join(lines) + "\n"
