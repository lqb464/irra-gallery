"""Unified 16-config (2^4) Component Ablation for HCR-Rerank (`a=Type, b=Rank, c=Trans+Proj, d=EBGR`).

Reuses `engine/hcr_trainer.py` training/evaluation helpers so there is zero duplicated loop code:
  - Prebuilds the 20-epoch multi-view cache (`ep_caches`) and `TopKExactRanker` ONCE.
  - Trains `(d) EBGR / B2` (`ce_mil`) ONCE.
  - Uses `abl_00_none` = `none (base)` (0 params, no training) as the single baseline row.
  - Trains the 7 non-empty CST variants (`d = OFF`):
      a, b, c, a+b, a+c, b+c, a+b+c
    where component `(c)` bundles `input_norm + 1L Pre-LN Transformer + out_proj (512->512)`.
  - Evaluates the 8 `d = ON` configs:
      abl_08_d       : pure standalone EBGR (`w_old = 0`, `a=0.0` & Sweep)
      abl_09..abl_15 : full 66-pt raw simplex fusion of each CST variant (`a..abc`) + EBGR (`d`)
                       reporting balanced `w=(0.2, 0.6, 0.2)` as the fixed setting.

Outputs under `--output_dir`:
  - `ablation_16_summary.json` : full metrics + 66-pt summaries for all 16 configs
  - `ablation_16_table.txt`    : clean timestamp-free ASCII table (16 rows, uniform borders)
  - `ablation_16_summary.md`   : thesis-ready Markdown summary table
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from model.relational_reranker import compute_qbnorm_stats, compute_reciprocal_gallery_graph
from engine.hcr_trainer import (
    TopKExactRanker,
    build_epoch_caches,
    evaluate_ensemble_scores,
    train_old_gc_full,
    train_rel_model,
)
from engine.rerank_utils import (
    build_grid,
    build_split_relational_cache,
    compute_full_sim,
    rank_fast,
    set_seed,
)
from utils.hcr_log_format import _fmt_num, _format_params, format_ascii_table

# (run_name, comp_label, use_type (a), use_rank (b), use_trans (c))
CST_VARIANTS: List[Tuple[str, str, bool, bool, bool]] = [
    ("abl_00_none", "none (base)", False, False, False),
    ("abl_01_a", "a", True, False, False),
    ("abl_02_b", "b", False, True, False),
    ("abl_03_c", "c", False, False, True),
    ("abl_04_ab", "a+b", True, True, False),
    ("abl_05_ac", "a+c", True, False, True),
    ("abl_06_bc", "b+c", False, True, True),
    ("abl_07_abc", "a+b+c", True, True, True),
]

# Maps CST variant name -> corresponding `d = ON` ablation run name (for abl_09..abl_15)
FUSION_NAMES: Dict[str, str] = {
    "abl_01_a": "abl_09_ad",
    "abl_02_b": "abl_10_bd",
    "abl_03_c": "abl_11_cd",
    "abl_04_ab": "abl_12_abd",
    "abl_05_ac": "abl_13_acd",
    "abl_06_bc": "abl_14_bcd",
    "abl_07_abc": "abl_15_abcd",
}


def _simplex_lookup(pair_obj: Dict, wb: float, w1: float, w2: float) -> Dict:
    for r in pair_obj["simplex_66"]:
        if (
            abs(float(r["w_base"]) - wb) < 1e-4
            and abs(float(r["w_old"]) - w1) < 1e-4
            and abs(float(r["w_b2"]) - w2) < 1e-4
        ):
            return r
    raise KeyError(f"Weight {(wb, w1, w2)} not found in simplex_66")


def render_ablation_reports(
    baseline: str,
    ds_name: str,
    base_m: Tuple[float, float, float, float, float],
    rows: List[Dict],
) -> Tuple[str, str]:
    """Render clean ASCII table and Markdown summary for the 16 ablation configs."""
    headers = [
        "run", "comp", "params", "ms/q",
        "fixed_R1", "dR1", "R5@R1", "dR5", "fixed_mAP", "dmAP",
        "best_R1 (cfg)", "best_mAP (cfg)",
    ]
    aligns = ["<", "<", ">", ">", ">", ">", ">", ">", ">", ">", "<", "<"]

    ascii_rows: List[List[str]] = []
    for r in rows:
        opt_r1_str = "-" if r.get("opt_R1") is None else f"{r['opt_R1']:.3f} ({r['opt_R1_cfg']})"
        opt_map_str = "-" if r.get("opt_mAP") is None else f"{r['opt_mAP']:.3f} ({r['opt_mAP_cfg']})"
        ascii_rows.append([
            r["run"],
            r["comp"],
            _format_params(int(r["params"])),
            _fmt_num(r["ms_per_q"], 3),
            _fmt_num(r["fixed_R1"]),
            _fmt_num(r["fixed_dR1"], signed=True),
            _fmt_num(r["fixed_R5_at_R1"]),
            _fmt_num(r["fixed_dR5_at_R1"], signed=True),
            _fmt_num(r["fixed_mAP"]),
            _fmt_num(r["fixed_dmAP"], signed=True),
            opt_r1_str,
            opt_map_str,
        ])

    header_lines = [
        f"HCR-Rerank 16-Config Component Ablation (2^4) | baseline={baseline} | dataset={ds_name}",
        "Components: (a) Type Embed (1.0K) | (b) Rank Embed (+drop 0.5, 5.6K) | (c) Contextual Transformer Block (LN+1L Trans+OutProj, 2.37M) | (d) EBGR / B2 (ce_mil, 593.8K)",
        "Fixed setting: d=OFF -> a=0.2 | abl_08_d (pure EBGR) -> a=0.0 | d=ON (CST+EBGR) -> sweep_pair w=(0.2, 0.6, 0.2) on raw cosine scores",
        "Metrics: R5@R1 is strict at the best R@1 checkpoint; HCR R@1/R@5 use sweep_pair (best_sweep), mAP uses map_pair (best_mAP).",
        f"Official Base (abl_00_none): R1={base_m[0]:.3f}, R5={base_m[1]:.3f}, R10={base_m[2]:.3f}, mAP={base_m[3]:.3f}, mINP={base_m[4]:.3f}",
        "",
        format_ascii_table(headers, ascii_rows, col_aligns=aligns),
        "",
    ]
    ascii_text = "\n".join(header_lines)

    md_lines = [
        f"# Phần 1: Component Ablation `2^4 = 16` cấu hình — `{baseline}` on `{ds_name}`",
        "",
        "> Thành phần: **`(a)`** Type Embed (`1.0K`) · **`(b)`** Rank Embed (`drop=0.5`, `5.6K`) · **`(c)`** Contextual Transformer Block (`Pre-LN + 1L Transformer + Output Proj`, `2.37M`) · **`(d)`** `EBGR / B2` (`ce_mil`, `593.8K`).",
        "> Chuẩn đo: `abl_00_none` là `none (base)` (`0` params); `d=OFF` dùng `a=0.2`; `abl_08_d` là thuần `EBGR` (`a=0.0`); `d=ON` (`CST + EBGR`) dùng `sweep_pair` (`best_sweep + best_sweep`) tại trọng số tĩnh **`(0.2, 0.6, 0.2)`** (`raw`) cho cột cố định và quét 66 điểm cho cột Oracle/Sweep.",
        "> Mọi `R@5@R1` đều đo strict tại đúng checkpoint đạt đỉnh `R@1`; `mAP` của nhánh ghép lấy từ cặp checkpoint `best_mAP` (`map_pair`).",
        "",
        "| Run | Thành phần | Params | `ms/q` | Fixed R@1 (Δ) | R@5@R1 (Δ) | Fixed mAP (Δ) | Sweep/Oracle R@1 | Sweep/Oracle mAP |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        opt_r1_md = "-" if r.get("opt_R1") is None else f"{r['opt_R1']:.3f} (`{r['opt_R1_cfg']}`)"
        opt_map_md = "-" if r.get("opt_mAP") is None else f"{r['opt_mAP']:.3f} (`{r['opt_mAP_cfg']}`)"
        md_lines.append(
            f"| `{r['run']}` | `{r['comp']}` | {_format_params(int(r['params']))} | {r['ms_per_q']:.3f} "
            f"| {r['fixed_R1']:.3f} ({r['fixed_dR1']:+.3f}) "
            f"| {r['fixed_R5_at_R1']:.3f} ({r['fixed_dR5_at_R1']:+.3f}) "
            f"| {r['fixed_mAP']:.3f} ({r['fixed_dmAP']:+.3f}) "
            f"| {opt_r1_md} "
            f"| {opt_map_md} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    return ascii_text, md_text


def _build_cst_row(run_name: str, comp: str, summary: Dict) -> Dict:
    g02 = summary["gal_a02"]
    sw = summary["sweep_per_ep"]
    return {
        "run": run_name,
        "comp": comp,
        "params": int(summary["params"]),
        "ms_per_q": float(summary["ms_per_q"]),
        "fixed_R1": float(g02["R1"]),
        "fixed_dR1": float(g02["dR1"]),
        "fixed_R5_at_R1": float(g02["R5_at_R1"]),
        "fixed_dR5_at_R1": float(g02["dR5_at_R1"]),
        "fixed_mAP": float(sw["mAP"]),
        "fixed_dmAP": float(sw["dmAP"]),
        "opt_R1": float(sw["R1"]),
        "opt_R1_cfg": f"a={sw['R1_a']:.1f}",
        "opt_mAP": float(sw["mAP"]),
        "opt_mAP_cfg": f"a={sw['mAP_a']:.1f}",
    }


def _build_ebgr_row(summary: Dict) -> Dict:
    a0 = summary["rerank_a0"]
    sw = summary["sweep_per_ep"]
    return {
        "run": "abl_08_d",
        "comp": "d",
        "params": int(summary["params"]),
        "ms_per_q": float(summary["ms_per_q"]),
        "fixed_R1": float(a0["R1"]),
        "fixed_dR1": float(a0["dR1"]),
        "fixed_R5_at_R1": float(a0["R5_at_R1"]),
        "fixed_dR5_at_R1": float(a0["dR5_at_R1"]),
        "fixed_mAP": float(sw["mAP"]),
        "fixed_dmAP": float(sw["dmAP"]),
        "opt_R1": float(sw["R1"]),
        "opt_R1_cfg": f"a={sw['R1_a']:.1f}",
        "opt_mAP": float(sw["mAP"]),
        "opt_mAP_cfg": f"a={sw['mAP_a']:.1f}",
    }


def _build_fusion_row(
    run_name: str,
    comp: str,
    params: int,
    ms_per_q: float,
    r1_pair: Dict,
    map_pair: Dict,
) -> Dict:
    f50_1 = _simplex_lookup(r1_pair, 0.0, 0.5, 0.5)
    f50_m = _simplex_lookup(map_pair, 0.0, 0.5, 0.5)
    f262_1 = _simplex_lookup(r1_pair, 0.2, 0.6, 0.2)
    f262_m = _simplex_lookup(map_pair, 0.2, 0.6, 0.2)
    oc1 = r1_pair["oracle_3m"]
    ocm = map_pair["oracle_3m"]
    w1 = oc1["w_r1"]
    wm = ocm["w_map"]
    return {
        "run": run_name,
        "comp": comp,
        "params": int(params),
        "ms_per_q": float(ms_per_q),
        "fixed_R1": float(f262_1["R1"]),
        "fixed_dR1": float(f262_1["dR1"]),
        "fixed_R5_at_R1": float(f262_1["R5"]),
        "fixed_dR5_at_R1": float(f262_1["dR5"]),
        "fixed_mAP": float(f262_m["mAP"]),
        "fixed_dmAP": float(f262_m["dmAP"]),
        "sym_50_50_R1": float(f50_1["R1"]),
        "sym_50_50_dR1": float(f50_1["dR1"]),
        "sym_50_50_dR5": float(f50_1["dR5"]),
        "sym_50_50_mAP": float(f50_m["mAP"]),
        "sym_50_50_dmAP": float(f50_m["dmAP"]),
        "opt_R1": float(oc1["R1"]),
        "opt_R1_cfg": f"{w1[0]:.1f}/{w1[1]:.1f}/{w1[2]:.1f}",
        "opt_mAP": float(ocm["mAP"]),
        "opt_mAP_cfg": f"{wm[0]:.1f}/{wm[1]:.1f}/{wm[2]:.1f}",
    }


def parse_args(argv: Optional[List[str]] = None, prog: Optional[str] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Run 16-config (2^4) ablation for HCR-Rerank (a=Type, b=Rank, c=Trans, d=EBGR).",
    )
    p.add_argument("--embeddings_file", required=True)
    p.add_argument("--output_dir", default="/kaggle/working/hcr-ablation-16")
    p.add_argument("--seed", type=int, default=1)

    p.add_argument("--candidate_topk", type=int, default=10)
    p.add_argument("--k_recip", type=int, default=20)
    p.add_argument("--qb_topk", type=int, default=50)
    p.add_argument("--max_qb_bank", type=int, default=8192)

    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--res_scale", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--reg_weight", type=float, default=0.05)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--sem_lr", type=float, default=4e-5)
    p.add_argument("--sem_weight_decay", type=float, default=2e-2)
    p.add_argument("--sem_dropout", type=float, default=0.3)

    p.add_argument("--gc_lr", type=float, default=4e-5)
    p.add_argument("--gc_lr_factor", type=float, default=5.0)
    p.add_argument("--gc_bias_lr_factor", type=float, default=2.0)
    p.add_argument("--gc_weight_decay", type=float, default=1e-3)
    p.add_argument("--gc_dropout", type=float, default=0.3)
    p.add_argument("--gc_rank_dropout", type=float, default=0.5)

    p.add_argument("--num_epoch", type=int, default=20)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--train_view_mode", default="per_image", choices=["per_image", "per_epoch", "clean"])
    p.add_argument("--max_train_views", type=int, default=5)
    return p.parse_args(argv)


def run_ablation(argv: Optional[List[str]] = None, prog: Optional[str] = None) -> None:
    args = parse_args(argv, prog=prog)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        bundle = torch.load(args.embeddings_file, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(args.embeddings_file, map_location="cpu")

    baseline = str(bundle.get("baseline", "unknown"))
    ds_name = str(bundle.get("dataset_name", "unknown"))
    aux_weight = float(bundle.get("aux_weight", 0.0))
    train_split = bundle["train"]
    test_split = bundle["test"]
    has_aux = "query_aux" in test_split and "gallery_aux" in test_split and aux_weight > 0.0

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alphas = build_grid(0.0, 1.0, 0.1)
    k = min(args.candidate_topk, int(test_split["gallery_feats"].shape[0]))

    q_m_te = test_split["query_feats"]
    g_m_te = test_split["gallery_feats"]
    q_a_te = test_split.get("query_aux") if has_aux else None
    g_a_te = test_split.get("gallery_aux") if has_aux else None
    q_pids_te = test_split["query_pids"].to(torch.int64)
    g_pids_te = test_split["gallery_pids"].to(torch.int64)

    base_sim_te = compute_full_sim(q_m_te, g_m_te, q_a_te, g_a_te, aux_weight, device)
    base_m = rank_fast(base_sim_te, q_pids_te, g_pids_te, max_rank=10)
    print(f"Base ({baseline}/{ds_name}): R@1={base_m[0]:.3f} R@5={base_m[1]:.3f} mAP={base_m[3]:.3f}")

    qbnorm_te = compute_qbnorm_stats(
        q_bank_main=train_split["query_feats"], g_main=g_m_te, device=device,
        q_bank_aux=train_split.get("query_aux") if has_aux else None,
        g_aux=g_a_te, aux_weight=aux_weight, qb_topk=args.qb_topk,
        exclude_same_pid=False, max_bank=args.max_qb_bank, seed=args.seed,
    )
    graph_te = compute_reciprocal_gallery_graph(
        g_main=g_m_te, device=device, g_aux=g_a_te, aux_weight=aux_weight, k1=args.k_recip,
    )
    te_rel = build_split_relational_cache(
        q_m_te, g_m_te, q_a_te, g_a_te, q_pids_te, g_pids_te,
        aux_weight, k, qbnorm_te, graph_te, device,
        is_train=False, use_qbnorm_candidates=False, tau=args.temperature,
    )
    full_vals, _ = base_sim_te.topk(k + 1, dim=1, largest=True, sorted=True)
    outside_max_te = full_vals[:, k : k + 1].float()
    del qbnorm_te, graph_te

    exact_ranker = TopKExactRanker(
        base_sim_te, te_rel["topk_ids"], te_rel["base_topk"], outside_max_te,
        q_pids_te, g_pids_te, max_rank=10,
    )
    fast_m = exact_ranker.eval_topk(te_rel["base_topk"])
    exact_diff = max(abs(fast_m[i] - exact_ranker.scattered_base_metrics[i]) for i in range(5))
    assert exact_diff < 1e-3, f"TopKExactRanker internal exactness mismatch: {exact_diff}"
    del base_sim_te, full_vals, outside_max_te
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    test_cache = {
        "topk_ids": te_rel["topk_ids"],
        "base_topk": te_rel["base_topk"],
        "s_main_tk": te_rel["s_main_tk"],
        "node_feats": te_rel["node_feats"],
        "edge_feats": te_rel["edge_feats"],
        "q_main": q_m_te,
        "g_main": g_m_te,
        "q_pids": q_pids_te,
        "g_pids": g_pids_te,
        "base_metrics": base_m,
    }

    ep_caches = build_epoch_caches(train_split, aux_weight, k, args, device)

    # 1. Train (d) EBGR / B2 (ce_mil) ONCE
    b2_summary, s_b2_a0, s_b2_map, s_b2_sw, b2_params, b2_ms = train_rel_model(
        "b2", "ce_mil", args, baseline, ds_name, out_dir / "abl_08_d_ebgr",
        train_split, ep_caches, test_cache, exact_ranker, alphas, device,
    )

    # 2. Record abl_00_none = base (0 params), train 7 non-empty CST variants (d=OFF), & evaluate d=ON fusions
    cst_rows: List[Dict] = []
    fusion_rows: List[Dict] = []
    raw_details: Dict[str, Dict] = {"abl_08_d": b2_summary}

    for run_name, comp, u_type, u_rank, u_trans in CST_VARIANTS:
        if run_name == "abl_00_none":
            base_row = {
                "run": "abl_00_none",
                "comp": "none (base)",
                "params": 0,
                "ms_per_q": 0.0,
                "fixed_R1": float(base_m[0]),
                "fixed_dR1": 0.0,
                "fixed_R5_at_R1": float(base_m[1]),
                "fixed_dR5_at_R1": 0.0,
                "fixed_mAP": float(base_m[3]),
                "fixed_dmAP": 0.0,
                "opt_R1": None,
                "opt_R1_cfg": "-",
                "opt_mAP": None,
                "opt_mAP_cfg": "-",
            }
            cst_rows.append(base_row)
            raw_details[run_name] = base_row
            continue

        gc_summary, s_old_a02, s_old_map, s_old_sw, gc_params, gc_ms = train_old_gc_full(
            args, baseline, ds_name, out_dir / run_name,
            train_split, ep_caches, test_cache, exact_ranker, alphas, device,
            use_type_embed=u_type,
            use_rank_embed=u_rank,
            use_transformer=u_trans,
            run_tag=run_name,
        )
        cst_rows.append(_build_cst_row(run_name, comp, gc_summary))
        raw_details[run_name] = gc_summary

        tot_params = gc_params + b2_params
        tot_ms = gc_ms + b2_ms
        r1_pair = evaluate_ensemble_scores(
            exact_ranker, test_cache["base_topk"], s_old_a02, s_b2_a0,
            base_m, params=tot_params, ms_per_q=tot_ms, step=0.1,
        )
        sweep_pair = evaluate_ensemble_scores(
            exact_ranker, test_cache["base_topk"], s_old_sw, s_b2_sw,
            base_m, params=tot_params, ms_per_q=tot_ms, step=0.1,
        )
        map_pair = evaluate_ensemble_scores(
            exact_ranker, test_cache["base_topk"], s_old_map, s_b2_map,
            base_m, params=tot_params, ms_per_q=tot_ms, step=0.1,
        )
        f_name = FUSION_NAMES[run_name]
        f_comp = f"{comp}+d"
        fusion_rows.append(_build_fusion_row(f_name, f_comp, tot_params, tot_ms, sweep_pair, map_pair))
        raw_details[f_name] = {"sweep_pair": sweep_pair, "r1_pair": r1_pair, "map_pair": map_pair}

    all_rows = [*cst_rows, _build_ebgr_row(b2_summary), *fusion_rows]
    ascii_text, md_text = render_ablation_reports(baseline, ds_name, base_m, all_rows)

    (out_dir / "ablation_16_table.txt").write_text(ascii_text, encoding="utf-8")
    (out_dir / "ablation_16_summary.md").write_text(md_text, encoding="utf-8")
    payload = {
        "baseline": baseline,
        "dataset": ds_name,
        "components": {
            "a": "Type Embed",
            "b": "Rank Embed",
            "c": "Contextual Transformer Block (Pre-LN + 1L Transformer + Output Proj)",
            "d": "EBGR/B2 (ce_mil)",
        },
        "base": {"R1": base_m[0], "R5": base_m[1], "R10": base_m[2], "mAP": base_m[3], "mINP": base_m[4]},
        "rows_16": all_rows,
        "details": raw_details,
    }
    (out_dir / "ablation_16_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + ascii_text)
    print(f"Saved ablation reports under {out_dir}")


main = run_ablation


if __name__ == "__main__":
    run_ablation()
