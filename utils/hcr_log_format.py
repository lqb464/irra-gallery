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
    if n <= 0:
        return "0"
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
        for tag, key in [("a=0.00", "rerank_a0"), ("a=0.20", "gal_a02"), ("sweep", "sweep_per_ep")]:
            obj = old_summary.get(key)
            if obj is None:
                continue
            ep_str = f" (e{obj['R1_ep']})" if obj.get("R1_ep") else ""
            tag_lbl = f"sw a={obj['R1_a']:.1f}{ep_str}" if (tag == "sweep" and "R1_a" in obj) else f"{tag}{ep_str}"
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
            tag_lbl = f"sw a={obj['R1_a']:.1f}{ep_str}" if (tag == "sweep" and "R1_a" in obj) else f"{tag}{ep_str}"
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
        add_simplex_ref("fixed_50_50", 0.0, 0.5, 0.5, "equal branches")
        add_simplex_ref("fixed_0.2_0.4_0.4", 0.2, 0.4, 0.4, "preset 2/4/4")
        add_simplex_ref("fixed_0.4_0.3_0.3", 0.4, 0.3, 0.3, "preset 4/3/3")
    else:
        rows.append([
            "ref_base", "1.00", "0.00", "0.00",
            _fmt_num(base_m[0]), _fmt_num(base_m[1]), _fmt_num(base_m[2]),
            _fmt_num(base_m[3]), _fmt_num(base_m[4]),
            "+0.000", "+0.000", "+0.000", "official",
        ])
        if "blend_50_50" in pair_obj:
            add_dict_ref("fixed_50_50", (0.0, 0.5, 0.5), pair_obj["blend_50_50"], "equal branches")
        if "fixed_3way" in pair_obj:
            w = pair_obj["fixed_3way"].get("weights", (0.2, 0.4, 0.4))
            add_dict_ref("fixed_0.2_0.4_0.4", w, pair_obj["fixed_3way"], "preset 2/4/4")

    if "oracle_2m" in pair_obj:
        o2 = pair_obj["oracle_2m"]
        add_dict_ref("oracle_2m_R1", (0.0, o2["w_old_r1"], o2["w_b2_r1"]), o2, "best w_base=0")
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
) -> str:
    """Render a clean sweep_11x11-style ASCII log for one HCR-Rerank `(baseline, dataset)` pair."""
    params = int(ens_summary.get("params", 0))
    ms_q = float(ens_summary.get("ms_per_q", 0.0))
    lines: List[str] = [
        (
            f"method=HCR-Rerank (CST + EBGR) | baseline={baseline} | dataset={ds_name} "
            f"| loss={loss_mode} | params={params:,} ({_format_params(params)}) | ms/q={ms_q:.3f}"
        ),
        "Convention: s_final = w_base * s_base + w_old * s_old + w_b2 * s_b2, sum(w) = 1.00 (66-point simplex, step=0.10)",
        (
            f"Official baseline: w=[1.00, 0.00, 0.00] "
            f"(R1={base_m[0]:.3f}, R5={base_m[1]:.3f}, R10={base_m[2]:.3f}, mAP={base_m[3]:.3f}, mINP={base_m[4]:.3f})"
        ),
        "",
        f"BRANCH_SUMMARY ({baseline} on {ds_name}):",
        _build_branch_summary_table(base_m, old_summary, b2_summary, loss_mode),
    ]

    for pair_key, pair_title in [
        ("r1_pair", "best_R1 pair (old best_a02 + b2 best)"),
        ("map_pair", "best_mAP pair (old best_map + b2 best_map)"),
        ("sweep_pair", "best_sweep pair (old best_sweep + b2 best_sweep)"),
    ]:
        pair_obj = ens_summary.get(pair_key)
        if not isinstance(pair_obj, dict):
            continue
        simplex = pair_obj.get("simplex_66") or []
        lines.extend([
            "",
            f"==================== {pair_title} ====================",
            "Reference & Key Fixed Blends:",
            _build_pair_ref_table(pair_obj, base_m),
        ])
        if simplex:
            lines.extend([
                "",
                f"Top-10 Simplex by R@1 ({pair_key}):",
                format_top_simplex_table(simplex, sort_by="R1", top_n=10),
                "",
                f"Top-10 Simplex by mAP ({pair_key}):",
                format_top_simplex_table(simplex, sort_by="mAP", top_n=10),
                "",
                f"Full 66-Point Simplex Sweep ({pair_key}, 66 rows, grouped by w_base):",
                format_full_simplex_table(simplex),
            ])

    return "\n".join(lines) + "\n"


def format_global_simplex_log_text(
    records: Sequence[Dict],
    loss_mode: str = "ce_mil",
    pair_key: str = "sweep_pair",
) -> str:
    """Aggregate all 66 simplex points across all `(baseline, dataset)` records in sweep_11x11 style."""
    if not records:
        return "No records provided.\n"

    datasets = sorted({str(r["dataset"]) for r in records})
    backbones = sorted({str(r["baseline"]) for r in records})
    n_total = len(records)

    r1_maps: List[Dict[Tuple[float, float, float], Dict]] = []
    mp_maps: List[Dict[Tuple[float, float, float], Dict]] = []
    ds_indices: Dict[str, List[int]] = {d: [] for d in datasets}
    used_pair = pair_key
    for idx, rec in enumerate(records):
        ens = rec["losses"][loss_mode]["ensemble_parallel"]
        eff_pair = pair_key if pair_key in ens else "r1_pair"
        if eff_pair != pair_key:
            used_pair = eff_pair
        r1_maps.append({
            (round(float(x["w_base"]), 4), round(float(x["w_old"]), 4), round(float(x["w_b2"]), 4)): x
            for x in ens[eff_pair]["simplex_66"]
        })
        mp_maps.append({
            (round(float(x["w_base"]), 4), round(float(x["w_old"]), 4), round(float(x["w_b2"]), 4)): x
            for x in ens["map_pair"]["simplex_66"]
        })
        ds_indices[str(rec["dataset"])].append(idx)

    keys = sorted(r1_maps[0].keys())
    agg_rows: List[Dict] = []
    for k in keys:
        r1_vals = [m[k]["dR1"] for m in r1_maps]
        r5_vals = [m[k]["dR5"] for m in r1_maps]
        mp_vals = [m[k]["dmAP"] for m in mp_maps]
        entry: Dict = {
            "w_base": k[0], "w_old": k[1], "w_b2": k[2],
            "avg_dR1": sum(r1_vals) / n_total,
            "pos": sum(1 for v in r1_vals if v > 1e-6),
            "avg_dR5": sum(r5_vals) / n_total,
            "avg_dmAP": sum(mp_vals) / n_total,
            "per_ds_dR1": {
                d: sum(r1_maps[i][k]["dR1"] for i in idxs) / len(idxs)
                for d, idxs in ds_indices.items()
            },
        }
        agg_rows.append(entry)

    short_ds = [d.replace("-PEDES", "").replace("Reid", "") for d in datasets]
    base_headers = ["w_base", "w_old", "w_b2", "r1_dR1", "pos/N", "r1_dR5", "map_dmAP"]
    ds_headers = [f"{sd}_dR1" for sd in short_ds]

    def to_cells(item: Dict, prefix: Optional[List[str]] = None) -> List[str]:
        row = [
            _fmt_num(item["w_base"], 2),
            _fmt_num(item["w_old"], 2),
            _fmt_num(item["w_b2"], 2),
            _fmt_num(item["avg_dR1"], 3, signed=True),
            f"{item['pos']}/{n_total}",
            _fmt_num(item["avg_dR5"], 3, signed=True),
            _fmt_num(item["avg_dmAP"], 3, signed=True),
        ]
        for d in datasets:
            row.append(_fmt_num(item["per_ds_dR1"][d], 3, signed=True))
        return ([*prefix, *row]) if prefix is not None else row

    top_r1 = sorted(agg_rows, key=lambda x: (x["avg_dR1"], x["avg_dmAP"]), reverse=True)[:10]
    top_mp = sorted(agg_rows, key=lambda x: (x["avg_dmAP"], x["avg_dR1"]), reverse=True)[:10]

    lines: List[str] = [
        (
            f"GLOBAL_SIMPLEX_SWEEP (HCR-Rerank) | N={n_total} pairs | loss={loss_mode} "
            f"| datasets={datasets} | backbones={backbones}"
        ),
        "Convention: s_final = w_base * s_base + w_old * s_old + w_b2 * s_b2, sum(w) = 1.00 (66-point simplex, step=0.10)",
        f"Metrics: r1_dR1/pos/r1_dR5 measured on {used_pair} (old best_sweep + b2 best_sweep); map_dmAP measured on map_pair.",
        "",
        f"Top-10 Global Fixed Weights by R@1 ({used_pair}):",
        format_ascii_table(
            ["rank", *base_headers, *ds_headers],
            [to_cells(it, [f"#{i}"]) for i, it in enumerate(top_r1, start=1)],
            col_aligns=["<"] + [">"] * (len(base_headers) + len(ds_headers)),
        ),
        "",
        "Top-10 Global Fixed Weights by mAP (map_pair):",
        format_ascii_table(
            ["rank", *base_headers, *ds_headers],
            [to_cells(it, [f"#{i}"]) for i, it in enumerate(top_mp, start=1)],
            col_aligns=["<"] + [">"] * (len(base_headers) + len(ds_headers)),
        ),
        "",
        f"Full 66-Point Global Average Sweep (N={n_total} pairs, 66 rows, grouped by w_base):",
        format_ascii_table(
            [*base_headers, *ds_headers],
            [to_cells(it) for it in agg_rows],
            col_aligns=[">"] * (len(base_headers) + len(ds_headers)),
            group_col=0,
        ),
    ]
    return "\n".join(lines) + "\n"
