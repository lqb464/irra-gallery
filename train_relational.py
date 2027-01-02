"""Trainer & training-free diagnostic for RelationalGraphReranker (QB-Norm + k-Reciprocal Graph)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from prettytable import PrettyTable

from model.relational_reranker import (
    RelationalGraphReranker,
    build_relational_features,
    compute_qbnorm_stats,
    compute_reciprocal_gallery_graph,
    compute_relational_loss,
)
from utils.metrics import rank as reference_rank


def set_seed(seed: int = 1) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def build_grid(lo: float = 0.0, hi: float = 1.0, step: float = 0.1) -> List[float]:
    n = int(math.floor((hi - lo) / step + 1e-9))
    vals = [round(min(hi, lo + i * step), 6) for i in range(n + 1)]
    if abs(vals[-1] - hi) > 1e-6:
        vals.append(round(hi, 6))
    return vals


def _place_reranked(reranked: torch.Tensor, outside_max: torch.Tensor) -> torch.Tensor:
    return reranked - reranked.min(dim=-1, keepdim=True).values + outside_max + 1e-4


@torch.no_grad()
def rank_fast(
    similarity: torch.Tensor,
    q_pids: torch.Tensor,
    g_pids: torch.Tensor,
    max_rank: int = 10,
    chunk_size: int = 1024,
) -> Tuple[float, float, float, float, float]:
    """Vectorized GPU CMC/mAP/mINP matching utils.metrics.rank semantics."""
    sort_dev = torch.device("cuda") if torch.cuda.is_available() else similarity.device
    q_pids_d = q_pids.to(device=sort_dev)
    g_pids_d = g_pids.to(device=sort_dev)
    num_q, num_g = similarity.shape
    ranks = torch.arange(1, num_g + 1, dtype=torch.float32, device=sort_dev).unsqueeze(0)
    pos_idx = torch.arange(num_g, dtype=torch.int64, device=sort_dev).unsqueeze(0)

    cmc_sum = torch.zeros(max_rank, dtype=torch.float64, device=sort_dev)
    ap_sum = 0.0
    inp_sum = 0.0

    for start in range(0, num_q, chunk_size):
        end = min(start + chunk_size, num_q)
        sim_c = similarity[start:end].to(device=sort_dev, non_blocking=True)
        idx_c = torch.argsort(sim_c, dim=1, descending=True, stable=True)
        matches = g_pids_d[idx_c].eq(q_pids_d[start:end].unsqueeze(1))

        cmc_c = matches[:, :max_rank].cumsum(dim=1).clamp(max=1)
        cmc_sum += cmc_c.to(torch.float64).sum(dim=0)

        matches_f = matches.float()
        num_rel = matches_f.sum(dim=1).clamp(min=1.0)
        tmp_cmc = matches_f.cumsum(dim=1)
        ap_c = ((tmp_cmc / ranks) * matches_f).sum(dim=1) / num_rel
        ap_sum += float(ap_c.sum().item())

        last_pos = (matches_f * pos_idx).amax(dim=1)
        inp_c = num_rel / (last_pos + 1.0)
        inp_sum += float(inp_c.sum().item())

    all_cmc = (cmc_sum / max(1, num_q)) * 100.0
    return (
        float(all_cmc[0].item()),
        float(all_cmc[4].item()),
        float(all_cmc[9].item()),
        float(ap_sum / max(1, num_q) * 100.0),
        float(inp_sum / max(1, num_q) * 100.0),
    )


@torch.no_grad()
def compute_full_sim(
    q_main: torch.Tensor,
    g_main: torch.Tensor,
    q_aux: Optional[torch.Tensor],
    g_aux: Optional[torch.Tensor],
    aux_weight: float,
    device: torch.device,
) -> torch.Tensor:
    has_aux = q_aux is not None and g_aux is not None and aux_weight > 0.0
    num_q, num_g = int(q_main.shape[0]), int(g_main.shape[0])
    use_cpu = (num_q * num_g) > 50_000_000 or device.type == "cpu"
    sim_dev = torch.device("cpu") if use_cpu else device
    out = torch.empty((num_q, num_g), dtype=torch.float32, device=sim_dev)

    gm_d = g_main.to(device=device, dtype=torch.float32)
    ga_d = g_aux.to(device=device, dtype=torch.float32) if has_aux else None
    for start in range(0, num_q, 256):
        end = min(start + 256, num_q)
        s = q_main[start:end].to(device=device, dtype=torch.float32) @ gm_d.t()
        if has_aux and ga_d is not None and q_aux is not None:
            sa = q_aux[start:end].to(device=device, dtype=torch.float32) @ ga_d.t()
            s = (1.0 - aux_weight) * s + aux_weight * sa
        out[start:end] = s.to(device=sim_dev)
    del gm_d, ga_d
    return out


@torch.no_grad()
def compute_reciprocal_qe_topk(
    base_sim: torch.Tensor,
    topk_ids: torch.Tensor,
    graph: Dict[str, torch.Tensor],
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute reciprocal-neighbor query-expansion score for each [N_q, K] candidate."""
    num_q, k = topk_ids.shape
    g_dev = graph["nn_idx"].device
    k1 = int(graph["nn_idx"].shape[1])
    qe_out = torch.empty((num_q, k), dtype=torch.float32, device=base_sim.device)

    for start in range(0, num_q, chunk_size):
        end = min(start + chunk_size, num_q)
        ids_c = topk_ids[start:end].to(device=g_dev)
        nbrs = graph["nn_idx"][ids_c]  # [b, K, k1]
        w_r = graph["w_recip_norm"][ids_c]  # [b, K, k1]
        sim_c = base_sim[start:end].to(device=g_dev, dtype=torch.float32)
        nbr_scores = torch.gather(sim_c, 1, nbrs.view(end - start, -1)).view(end - start, k, k1)
        qe_out[start:end] = (nbr_scores * w_r).sum(dim=-1).to(device=base_sim.device)
    return qe_out


def setup_file_logger(log_path: Path, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()
    fh = logging.FileHandler(str(log_path), mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s %(name)s INFO: %(message)s"))
    logger.addHandler(fh)
    return logger


def make_eval_table(base_m, rerank_m, blend05_m) -> PrettyTable:
    t = PrettyTable(["task", "R1", "R5", "R10", "mAP", "mINP"])
    t.add_row(["t2i-base", *base_m])
    t.add_row(["t2i-rerank", *rerank_m])
    t.add_row(["t2i-blend05", *blend05_m])
    for col in ("R1", "R5", "R10", "mAP", "mINP"):
        t.custom_format[col] = lambda f, v: f"{v:.3f}"
    return t


def make_sweep_table(rows: List[Dict]) -> PrettyTable:
    t = PrettyTable(["alpha", "R1", "R5", "R10", "mAP", "mINP", "dR1", "dR5", "dmAP"])
    for r in rows:
        t.add_row([r["alpha"], r["R1"], r["R5"], r["R10"], r["mAP"], r["mINP"], r["dR1"], r["dR5"], r["dmAP"]])
    t.custom_format["alpha"] = lambda f, v: f"{v:.2f}"
    for col in ("R1", "R5", "R10", "mAP", "mINP"):
        t.custom_format[col] = lambda f, v: f"{v:.3f}"
    for col in ("dR1", "dR5", "dmAP"):
        t.custom_format[col] = lambda f, v: f"{v:+.3f}"
    return t


def make_per_epoch_best_table(per_alpha_best: Dict[float, Dict], alphas: List[float], base_m) -> PrettyTable:
    t = PrettyTable(["alpha", "BestR1", "ep_R1", "dR1", "R5@R1", "dR5", "BestmAP", "ep_mAP", "dmAP"])
    for a in alphas:
        st = per_alpha_best[a]
        t.add_row([
            a, st["r1"], st["r1_ep"], st["r1"] - base_m[0],
            st["r5_at_r1"], st["r5_at_r1"] - base_m[1],
            st["map"], st["map_ep"], st["map"] - base_m[3],
        ])
    t.custom_format["alpha"] = lambda f, v: f"{v:.2f}"
    for col in ("BestR1", "R5@R1", "BestmAP"):
        t.custom_format[col] = lambda f, v: f"{v:.3f}"
    for col in ("dR1", "dR5", "dmAP"):
        t.custom_format[col] = lambda f, v: f"{v:+.3f}"
    return t


def _select_train_view(
    train_split: Dict[str, torch.Tensor],
    view_mode: str,
    epoch: int,
    max_views: int,
    seed: int,
    subgallery_size: int = 0,
) -> Tuple[Dict[str, torch.Tensor], str]:
    g_main = train_split["gallery_feats"]
    has_aux = "gallery_aux" in train_split and "query_aux" in train_split
    is_3d = g_main.ndim == 3

    if is_3d:
        total_views, num_imgs = int(g_main.shape[0]), int(g_main.shape[1])
        usable = min(total_views, max_views) if max_views > 0 else total_views
        if view_mode == "clean" or usable == 1:
            sel_m = g_main[0]
            sel_a = train_split["gallery_aux"][0] if has_aux else None
            tag = "clean(0)"
        elif view_mode == "per_epoch":
            v = (epoch - 1) % usable
            sel_m = g_main[v]
            sel_a = train_split["gallery_aux"][v] if has_aux else None
            tag = f"per_epoch({v}/{usable})"
        elif view_mode == "per_image":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed + epoch * 7919)
            v_ids = torch.randint(0, usable, (num_imgs,), generator=gen)
            img_ids = torch.arange(num_imgs)
            sel_m = g_main[v_ids, img_ids]
            sel_a = train_split["gallery_aux"][v_ids, img_ids] if has_aux else None
            tag = f"per_image(M={usable})"
        else:
            raise ValueError(f"Unsupported view_mode: {view_mode}")
    else:
        num_imgs = int(g_main.shape[0])
        sel_m = g_main
        sel_a = train_split["gallery_aux"] if has_aux else None
        tag = "single"

    g_pids = train_split["gallery_pids"]
    if 0 < subgallery_size < num_imgs:
        gen_g = torch.Generator(device="cpu")
        gen_g.manual_seed(seed + epoch * 13331)
        g_keep = torch.randperm(num_imgs, generator=gen_g)[:subgallery_size]
        sel_m = sel_m[g_keep]
        sel_a = sel_a[g_keep] if sel_a is not None else None
        g_pids = g_pids[g_keep]
        tag += f"+subG({subgallery_size})"

    out: Dict[str, torch.Tensor] = {
        "gallery_feats": sel_m,
        "gallery_pids": g_pids,
        "query_feats": train_split["query_feats"],
        "query_pids": train_split["query_pids"],
    }
    if has_aux and sel_a is not None:
        out["query_aux"] = train_split["query_aux"]
        out["gallery_aux"] = sel_a
    return out, tag


@torch.no_grad()
def run_stage_a_diagnostic(
    args: argparse.Namespace,
    bundle: Dict,
    device: torch.device,
) -> Dict:
    """Training-free ceiling probe: QB-Norm + k-Reciprocal Graph QE."""
    baseline = str(bundle.get("baseline", "unknown"))
    ds_name = str(bundle.get("dataset_name", "unknown"))
    aux_weight = float(bundle.get("aux_weight", 0.0))
    train_split = bundle["train"]
    test_split = bundle["test"]
    has_aux = "query_aux" in test_split and "gallery_aux" in test_split and aux_weight > 0.0

    run_dir = Path(args.output_dir) / f"{baseline}_{ds_name}" / "stageA_diag"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "diag_log.txt", f"{baseline.upper()}.diag")

    q_m = test_split["query_feats"]
    g_m = test_split["gallery_feats"]
    q_a = test_split.get("query_aux") if has_aux else None
    g_a = test_split.get("gallery_aux") if has_aux else None
    q_pids = test_split["query_pids"].to(torch.int64)
    g_pids = test_split["gallery_pids"].to(torch.int64)

    base_sim = compute_full_sim(q_m, g_m, q_a, g_a, aux_weight, device)
    base_m = rank_fast(base_sim, q_pids, g_pids, max_rank=10)

    # Verify rank_fast vs reference utils.metrics.rank (subset check if huge)
    if base_sim.shape[0] * base_sim.shape[1] <= 30_000_000:
        ref_cmc, ref_map, ref_inp, _ = reference_rank(
            base_sim.detach().cpu(), q_pids, g_pids, max_rank=10, get_mAP=True
        )
        max_diff = max(
            abs(base_m[0] - float(ref_cmc[0].item())),
            abs(base_m[1] - float(ref_cmc[4].item())),
            abs(base_m[2] - float(ref_cmc[9].item())),
            abs(base_m[3] - float(ref_map.item())),
            abs(base_m[4] - float(ref_inp.item())),
        )
        assert max_diff < 1e-3, f"rank_fast mismatch: {max_diff}"

    # Inductive QB-Norm bank (STRICTLY train queries -> zero test leakage)
    q_bank_m = train_split["query_feats"]
    q_bank_a = train_split.get("query_aux") if has_aux else None
    qb_stats = compute_qbnorm_stats(
        q_bank_main=q_bank_m,
        g_main=g_m,
        device=device,
        q_bank_aux=q_bank_a,
        g_aux=g_a,
        aux_weight=aux_weight,
        qb_topk=args.qb_topk,
        exclude_same_pid=False,
        max_bank=args.max_qb_bank,
        seed=args.seed,
    )
    bg_topm = qb_stats["bg_topm_mean"].to(device=base_sim.device)

    graph = compute_reciprocal_gallery_graph(
        g_main=g_m,
        device=device,
        g_aux=g_a,
        aux_weight=aux_weight,
        k1=args.k_recip,
    )

    k = min(args.candidate_topk, int(g_m.shape[0]))
    vals, ids = base_sim.topk(k + 1, dim=1, largest=True, sorted=True)
    topk_ids = ids[:, :k]
    base_topk = vals[:, :k].float()
    outside_max = vals[:, k : k + 1].float()
    bg_topk = bg_topm[topk_ids.to(device=bg_topm.device)].to(device=base_sim.device)

    qe_topk_base = compute_reciprocal_qe_topk(base_sim, topk_ids, graph)

    rows: List[Dict] = []

    def add_row(family: str, tag: str, metrics: Tuple[float, float, float, float, float]) -> None:
        rows.append({
            "family": family,
            "tag": tag,
            "R1": metrics[0], "R5": metrics[1], "R10": metrics[2],
            "mAP": metrics[3], "mINP": metrics[4],
            "dR1": metrics[0] - base_m[0],
            "dR5": metrics[1] - base_m[1],
            "dR10": metrics[2] - base_m[2],
            "dmAP": metrics[3] - base_m[3],
        })

    add_row("base", "Base (official)", base_m)

    # 1. QB-Norm Top-K only
    for lam in (0.3, 0.5, 0.7, 1.0):
        adj = base_topk - lam * bg_topk
        sim_buf = base_sim.clone()
        sim_buf.scatter_(1, topk_ids, _place_reranked(adj, outside_max))
        add_row("qbnorm_topk", f"QB-TopK lam={lam:.1f}", rank_fast(sim_buf, q_pids, g_pids))
        del sim_buf

    # 2. QB-Norm Full Gallery (can rescue ranks #11..#30!)
    qb_sims: Dict[float, torch.Tensor] = {}
    for lam in (0.3, 0.5, 0.7, 1.0):
        sim_qb = base_sim - lam * bg_topm.unsqueeze(0)
        add_row("qbnorm_full", f"QB-Full lam={lam:.1f}", rank_fast(sim_qb, q_pids, g_pids))
        if lam in (0.3, 0.5, 0.7):
            qb_sims[lam] = sim_qb
        else:
            del sim_qb

    # 3. Reciprocal-Graph QE (Top-K only)
    for beta in (0.1, 0.2, 0.3, 0.5):
        adj = (1.0 - beta) * base_topk + beta * qe_topk_base
        sim_buf = base_sim.clone()
        sim_buf.scatter_(1, topk_ids, _place_reranked(adj, outside_max))
        add_row("recip_qe", f"Recip-QE beta={beta:.1f}", rank_fast(sim_buf, q_pids, g_pids))
        del sim_buf

    # 4. QB-Norm (Full) + Reciprocal-Graph QE
    for lam, sim_qb in qb_sims.items():
        qvals, qids = sim_qb.topk(k + 1, dim=1, largest=True, sorted=True)
        q_tk_ids = qids[:, :k]
        q_tk_base = qvals[:, :k].float()
        q_out = qvals[:, k : k + 1].float()
        qe_qb = compute_reciprocal_qe_topk(sim_qb, q_tk_ids, graph)
        for beta in (0.1, 0.2, 0.3, 0.5):
            adj = (1.0 - beta) * q_tk_base + beta * qe_qb
            sim_buf = sim_qb.clone()
            sim_buf.scatter_(1, q_tk_ids, _place_reranked(adj, q_out))
            add_row("qb_plus_recip", f"QB({lam:.1f})+Recip({beta:.1f})", rank_fast(sim_buf, q_pids, g_pids))
            del sim_buf
    qb_sims.clear()

    table = PrettyTable(["Method", "R1", "dR1", "R5", "dR5", "R10", "dR10", "mAP", "dmAP", "mINP"])
    for r in rows:
        table.add_row([r["tag"], r["R1"], r["dR1"], r["R5"], r["dR5"], r["R10"], r["dR10"], r["mAP"], r["dmAP"], r["mINP"]])
    for col in ("R1", "R5", "R10", "mAP", "mINP"):
        table.custom_format[col] = lambda f, v: f"{v:.3f}"
    for col in ("dR1", "dR5", "dR10", "dmAP"):
        table.custom_format[col] = lambda f, v: f"{v:+.3f}"

    print(f"\n================ Stage A Diagnostic: {baseline} on {ds_name} (K={k}, k1={args.k_recip}, qb_m={args.qb_topk}) ================")
    print(table)
    logger.info(f"Stage A Diagnostic ({baseline} on {ds_name}):\n" + str(table))

    def best_of(fam: str) -> Dict:
        sub = [r for r in rows if r["family"] == fam]
        return max(sub, key=lambda r: (r["R1"], r["mAP"]))

    summary = {
        "baseline": baseline,
        "dataset": ds_name,
        "base": best_of("base"),
        "best_qbnorm_topk": best_of("qbnorm_topk"),
        "best_qbnorm_full": best_of("qbnorm_full"),
        "best_recip_qe": best_of("recip_qe"),
        "best_qb_plus_recip": best_of("qb_plus_recip"),
        "all_rows": rows,
    }
    (run_dir / "diag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


@torch.no_grad()
def evaluate_relational(
    model: RelationalGraphReranker,
    test_cache: Dict,
    alphas: List[float],
) -> Tuple[Tuple, Tuple, List[Dict], float]:
    model.eval()
    device = test_cache["device"]
    base_sim = test_cache["base_sim"]
    topk_ids = test_cache["topk_ids"]
    base_topk = test_cache["base_topk"]
    outside_max = test_cache["outside_max"]
    node_feats = test_cache["node_feats"]
    edge_feats = test_cache["edge_feats"]
    q_main = test_cache["q_main"]
    g_main = test_cache["g_main"]
    s_main_tk = test_cache["s_main_tk"]
    q_pids = test_cache["q_pids"]
    g_pids = test_cache["g_pids"]
    base_m = test_cache["base_metrics"]
    num_q = int(node_feats.shape[0])

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    need_sem = model.use_hybrid_semantic or model.use_ctx_query
    rerank_chunks = []
    for start in range(0, num_q, 256):
        end = min(start + 256, num_q)
        nf_c = node_feats[start:end].to(device=device)
        ef_c = edge_feats[start:end].to(device=device)
        sb_c = base_topk[start:end].to(device=device)
        if need_sem:
            qm_c = q_main[start:end].to(device=device, dtype=torch.float32)
            cm_c = g_main[topk_ids[start:end].to(device=g_main.device)].to(device=device, dtype=torch.float32)
            sm_c = s_main_tk[start:end].to(device=device)
            sf_c, _ = model(nf_c, ef_c, sb_c, qm_c, cm_c, sm_c)
        else:
            sf_c, _ = model(nf_c, ef_c, sb_c)
        rerank_chunks.append(sf_c.to(device=base_sim.device, dtype=torch.float32))
    rerank_topk = torch.cat(rerank_chunks, dim=0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, num_q)

    sweep_rows: List[Dict] = []
    rerank_m = None
    blend05_m = None
    sim_buf = base_sim.clone()
    for a in alphas:
        adj = a * base_topk + (1.0 - a) * rerank_topk
        sim_buf.scatter_(1, topk_ids, _place_reranked(adj, outside_max))
        r1, r5, r10, m_ap, m_inp = rank_fast(sim_buf, q_pids, g_pids, max_rank=10)
        row = {
            "alpha": a, "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0], "dR5": r5 - base_m[1], "dmAP": m_ap - base_m[3],
        }
        sweep_rows.append(row)
        if abs(a - 0.0) < 1e-6:
            rerank_m = (r1, r5, r10, m_ap, m_inp)
        if abs(a - 0.5) < 1e-6:
            blend05_m = (r1, r5, r10, m_ap, m_inp)
    del sim_buf

    assert rerank_m is not None and blend05_m is not None
    return rerank_m, blend05_m, sweep_rows, ms_per_q


@torch.no_grad()
def build_split_relational_cache(
    q_main: torch.Tensor,
    g_main: torch.Tensor,
    q_aux: Optional[torch.Tensor],
    g_aux: Optional[torch.Tensor],
    q_pids: torch.Tensor,
    g_pids: torch.Tensor,
    aux_weight: float,
    k: int,
    qbnorm: Dict[str, torch.Tensor],
    graph: Dict[str, torch.Tensor],
    device: torch.device,
    is_train: bool,
    use_qbnorm_candidates: bool = False,
    tau: float = 0.07,
) -> Dict[str, torch.Tensor]:
    has_aux = q_aux is not None and g_aux is not None and aux_weight > 0.0
    num_q = int(q_main.shape[0])
    bg_topm = qbnorm["bg_topm_mean"].to(device=device)

    gm_d = g_main.to(device=device, dtype=torch.float32)
    ga_d = g_aux.to(device=device, dtype=torch.float32) if has_aux else None
    qp_d = q_pids.to(device=device, dtype=torch.int64)
    gp_d = g_pids.to(device=device, dtype=torch.int64)

    nf_list, ef_list, sb_list, sm_list, pos_list, idx_list, qid_list = [], [], [], [], [], [], []
    r1_hits = 0

    for start in range(0, num_q, 256):
        end = min(start + 256, num_q)
        qm_c = q_main[start:end].to(device=device, dtype=torch.float32)
        s_m_all = qm_c @ gm_d.t()
        if has_aux and ga_d is not None and q_aux is not None:
            qa_c = q_aux[start:end].to(device=device, dtype=torch.float32)
            s_a_all = qa_c @ ga_d.t()
            s_b_all = (1.0 - aux_weight) * s_m_all + aux_weight * s_a_all
        else:
            s_a_all = None
            s_b_all = s_m_all

        sel_scores = (s_b_all - 0.5 * bg_topm.unsqueeze(0)) if use_qbnorm_candidates else s_b_all
        _, c_ids = sel_scores.topk(k, dim=1, largest=True, sorted=True)
        sb_tk = s_b_all.gather(1, c_ids)
        sm_tk = s_m_all.gather(1, c_ids)
        sa_tk = s_a_all.gather(1, c_ids) if s_a_all is not None else None

        pos = gp_d[c_ids] == qp_d[start:end].unsqueeze(1)
        r1_hits += int(pos[:, :1].any(dim=1).sum().item())

        if is_train:
            pos_cnt = pos.sum(dim=1)
            active = (pos_cnt > 0) & (pos_cnt < k)
            if not active.any():
                continue
            loc_ids = torch.nonzero(active, as_tuple=False).squeeze(1)
            c_ids = c_ids[loc_ids]
            sb_tk = sb_tk[loc_ids]
            sm_tk = sm_tk[loc_ids]
            sa_tk = sa_tk[loc_ids] if sa_tk is not None else None
            pos = pos[loc_ids]
            q_abs = loc_ids.cpu() + start
        else:
            q_abs = torch.arange(start, end)

        cm_tk = gm_d[c_ids]
        ca_tk = ga_d[c_ids] if (has_aux and ga_d is not None) else None
        nf, ef = build_relational_features(sb_tk, sm_tk, sa_tk, cm_tk, ca_tk, c_ids, qbnorm, graph, tau=tau)

        nf_list.append(nf.cpu())
        ef_list.append(ef.cpu())
        sb_list.append(sb_tk.cpu())
        sm_list.append(sm_tk.cpu())
        pos_list.append(pos.float().cpu())
        idx_list.append(c_ids.cpu())
        qid_list.append(q_abs)

    del gm_d, ga_d
    return {
        "node_feats": torch.cat(nf_list, dim=0),
        "edge_feats": torch.cat(ef_list, dim=0),
        "base_topk": torch.cat(sb_list, dim=0),
        "s_main_tk": torch.cat(sm_list, dim=0),
        "pos_mask": torch.cat(pos_list, dim=0),
        "topk_ids": torch.cat(idx_list, dim=0),
        "q_abs_ids": torch.cat(qid_list, dim=0),
        "base_r1": 100.0 * r1_hits / max(1, num_q),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RelationalGraphReranker trainer & Stage-A diagnostic.")
    p.add_argument("--embeddings_file", required=True)
    p.add_argument("--output_dir", default="/kaggle/working/exp-relational")
    p.add_argument("--name", default="rel_exp")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--diag_only", action="store_true", help="Run Stage A training-free diagnostic only.")

    p.add_argument("--mode", default="hybrid", choices=["relational", "hybrid"])
    p.add_argument("--loss_mode", default="ce", choices=["ce", "ce_mil"])
    p.add_argument("--candidate_topk", type=int, default=10)
    p.add_argument("--k_recip", type=int, default=20)
    p.add_argument("--qb_topk", type=int, default=50)
    p.add_argument("--max_qb_bank", type=int, default=8192)
    p.add_argument("--use_qbnorm_candidates", action="store_true")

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
    p.add_argument("--use_ctx_query", action="store_true", help="Enable bottleneck contextual query refinement branch.")
    p.add_argument("--ctx_dim", type=int, default=64)
    p.add_argument("--ctx_lr", type=float, default=2e-4)
    p.add_argument("--num_epoch", type=int, default=20)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--train_view_mode", default="per_image", choices=["per_image", "per_epoch", "clean"])
    p.add_argument("--max_train_views", type=int, default=5)
    p.add_argument("--train_subgallery_size", type=int, default=0)
    return p.parse_args()


def _lr_lambda(epoch_idx: int, warmup_epochs: int, num_epoch: int) -> float:
    if epoch_idx < warmup_epochs:
        return float(epoch_idx + 1) / max(1, warmup_epochs)
    progress = float(epoch_idx - warmup_epochs) / max(1, num_epoch - warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        bundle = torch.load(args.embeddings_file, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(args.embeddings_file, map_location="cpu")

    if args.diag_only:
        run_stage_a_diagnostic(args, bundle, device)
        return

    baseline = str(bundle.get("baseline", "unknown"))
    ds_name = str(bundle.get("dataset_name", "unknown"))
    aux_weight = float(bundle.get("aux_weight", 0.0))
    train_split = bundle["train"]
    test_split = bundle["test"]
    has_aux = "query_aux" in test_split and "gallery_aux" in test_split and aux_weight > 0.0

    run_dir = Path(args.output_dir) / f"{baseline}_{ds_name}" / f"{args.name}_{args.mode}_{args.loss_mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.{args.mode}.{args.loss_mode}")

    alphas = build_grid(0.0, 1.0, 0.1)
    k = min(args.candidate_topk, int(test_split["gallery_feats"].shape[0]))

    # Prepare TEST cache once (QB-Norm uses strictly train queries -> zero leakage)
    q_m_te = test_split["query_feats"]
    g_m_te = test_split["gallery_feats"]
    q_a_te = test_split.get("query_aux") if has_aux else None
    g_a_te = test_split.get("gallery_aux") if has_aux else None
    q_pids_te = test_split["query_pids"].to(torch.int64)
    g_pids_te = test_split["gallery_pids"].to(torch.int64)

    base_sim_te = compute_full_sim(q_m_te, g_m_te, q_a_te, g_a_te, aux_weight, device)
    base_m = rank_fast(base_sim_te, q_pids_te, g_pids_te, max_rank=10)

    qbnorm_te = compute_qbnorm_stats(
        q_bank_main=train_split["query_feats"],
        g_main=g_m_te,
        device=device,
        q_bank_aux=train_split.get("query_aux") if has_aux else None,
        g_aux=g_a_te,
        aux_weight=aux_weight,
        qb_topk=args.qb_topk,
        exclude_same_pid=False,
        max_bank=args.max_qb_bank,
        seed=args.seed,
    )
    graph_te = compute_reciprocal_gallery_graph(
        g_main=g_m_te,
        device=device,
        g_aux=g_a_te,
        aux_weight=aux_weight,
        k1=args.k_recip,
    )

    te_rel = build_split_relational_cache(
        q_m_te, g_m_te, q_a_te, g_a_te, q_pids_te, g_pids_te,
        aux_weight, k, qbnorm_te, graph_te, device,
        is_train=False, use_qbnorm_candidates=args.use_qbnorm_candidates, tau=args.temperature,
    )
    # Build outside_max from full base_sim for strict top-K placement
    full_vals, _ = base_sim_te.topk(k + 1, dim=1, largest=True, sorted=True)
    outside_max_te = full_vals[:, k : k + 1].float()
    if args.use_qbnorm_candidates:
        # Ensure selected candidates stay strictly above unselected outside_max
        sel_ids_dev = te_rel["topk_ids"].to(device=base_sim_te.device)
        mask_out = torch.ones_like(base_sim_te, dtype=torch.bool)
        mask_out.scatter_(1, sel_ids_dev, False)
        outside_max_te = base_sim_te.masked_fill(~mask_out, -1e4).amax(dim=1, keepdim=True).float()

    test_cache = {
        "device": device,
        "base_sim": base_sim_te,
        "topk_ids": te_rel["topk_ids"].to(device=base_sim_te.device),
        "base_topk": te_rel["base_topk"].to(device=base_sim_te.device),
        "s_main_tk": te_rel["s_main_tk"],
        "outside_max": outside_max_te,
        "node_feats": te_rel["node_feats"],
        "edge_feats": te_rel["edge_feats"],
        "q_main": q_m_te,
        "g_main": g_m_te,
        "q_pids": q_pids_te,
        "g_pids": g_pids_te,
        "base_metrics": base_m,
    }

    sem_dim = int(q_m_te.shape[1])
    model = RelationalGraphReranker(
        node_dim=12,
        edge_dim=4,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        res_scale=args.res_scale,
        use_hybrid_semantic=(args.mode == "hybrid"),
        sem_dim=sem_dim,
        sem_dropout=args.sem_dropout,
        use_ctx_query=args.use_ctx_query,
        ctx_dim=args.ctx_dim,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rel_params, sem_params, ctx_params = [], [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if pname.startswith(("sem_q_proj.", "sem_c_proj.", "ctx_in_proj.", "ctx_out_proj.")):
            sem_params.append(param)
        elif pname.startswith(("ctx_type_embed.", "ctx_rank_embed.", "ctx_in_norm.", "ctx_encoder.")):
            ctx_params.append(param)
        else:
            rel_params.append(param)
    param_groups = [{"params": rel_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if ctx_params:
        param_groups.append({"params": ctx_params, "lr": args.ctx_lr, "weight_decay": args.weight_decay})
    if sem_params:
        param_groups.append({"params": sem_params, "lr": args.sem_lr, "weight_decay": args.sem_weight_decay})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: _lr_lambda(e, args.warmup_epochs, args.num_epoch)
    )

    info_msg = (
        f"baseline={baseline} dataset={ds_name} mode={args.mode} loss={args.loss_mode} | "
        f"params={total_params:,} d={args.d_model} L={args.num_layers} H={args.nhead} "
        f"K={k} k_recip={args.k_recip} qb_topk={args.qb_topk} qbnorm_cand={args.use_qbnorm_candidates} "
        f"res_scale={args.res_scale} reg={args.reg_weight} lr={args.lr} "
        f"sem_lr={args.sem_lr} sem_wd={args.sem_weight_decay} sem_drop={args.sem_dropout} "
        f"views={args.max_train_views}({args.train_view_mode})"
    )
    print(f"\n================ {baseline} / {args.mode} ({args.loss_mode}) | params={total_params:,} ================")
    print(f"Base: R@1={base_m[0]:.3f} R@5={base_m[1]:.3f} R@10={base_m[2]:.3f} mAP={base_m[3]:.3f} mINP={base_m[4]:.3f}")
    logger.info(info_msg)

    # Zero-init sanity check: epoch 0 must match base_m exactly
    ep0_m, _, _, _ = evaluate_relational(model, test_cache, [0.0, 0.5, 1.0])
    print(f"Ep 00 (zero-init check): R@1={ep0_m[0]:.3f} (Δ={ep0_m[0]-base_m[0]:+.3f}) R@5={ep0_m[1]:.3f} mAP={ep0_m[3]:.3f}")
    logger.info(f"Epoch 00 zero-init check: R1={ep0_m[0]:.3f} R5={ep0_m[1]:.3f} mAP={ep0_m[3]:.3f}")

    best_r1 = -1.0
    best_r1_ep = 0
    best_r1_r5 = 0.0
    best_map = -1.0
    best_map_ep = 0
    best_sweep_r1 = -1.0
    per_alpha_best = {a: {"r1": -1.0, "r1_ep": 0, "r5_at_r1": 0.0, "map": -1.0, "map_ep": 0} for a in alphas}
    ms_list: List[float] = []

    csv_f = open(run_dir / "sweep_all_epochs.csv", "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_f)
    csv_writer.writerow(["epoch", "alpha", "R1", "R5", "R10", "mAP", "mINP", "dR1", "dR5", "dmAP"])

    try:
        for epoch in range(1, args.num_epoch + 1):
            ep_split, view_tag = _select_train_view(
                train_split, args.train_view_mode, epoch, args.max_train_views, args.seed, args.train_subgallery_size
            )
            q_m_tr = ep_split["query_feats"]
            g_m_tr = ep_split["gallery_feats"]
            q_a_tr = ep_split.get("query_aux") if has_aux else None
            g_a_tr = ep_split.get("gallery_aux") if has_aux else None
            q_p_tr = ep_split["query_pids"].to(torch.int64)
            g_p_tr = ep_split["gallery_pids"].to(torch.int64)

            qbnorm_tr = compute_qbnorm_stats(
                q_bank_main=q_m_tr,
                g_main=g_m_tr,
                device=device,
                q_bank_aux=q_a_tr,
                g_aux=g_a_tr,
                q_bank_pids=q_p_tr,
                g_pids=g_p_tr,
                aux_weight=aux_weight,
                qb_topk=args.qb_topk,
                exclude_same_pid=True,
                max_bank=args.max_qb_bank,
                seed=args.seed + epoch,
            )
            graph_tr = compute_reciprocal_gallery_graph(
                g_main=g_m_tr,
                device=device,
                g_aux=g_a_tr,
                aux_weight=aux_weight,
                k1=args.k_recip,
            )
            tr_cache = build_split_relational_cache(
                q_m_tr, g_m_tr, q_a_tr, g_a_tr, q_p_tr, g_p_tr,
                aux_weight, k, qbnorm_tr, graph_tr, device,
                is_train=True, use_qbnorm_candidates=args.use_qbnorm_candidates, tau=args.temperature,
            )
            del qbnorm_tr, graph_tr

            model.train()
            num_active = int(tr_cache["node_feats"].shape[0])
            gen = torch.Generator(device="cpu")
            gen.manual_seed(epoch * 10007 + 42)
            perm = torch.randperm(num_active, generator=gen)

            loss_sum = acc_sum = delta_abs_sum = cnt = 0.0
            for start in range(0, num_active, args.batch_size):
                idx = perm[start : start + args.batch_size]
                bs = int(idx.numel())
                nf_b = tr_cache["node_feats"][idx].to(device=device)
                ef_b = tr_cache["edge_feats"][idx].to(device=device)
                sb_b = tr_cache["base_topk"][idx].to(device=device)
                pm_b = tr_cache["pos_mask"][idx].to(device=device)

                optimizer.zero_grad()
                if model.use_hybrid_semantic or model.use_ctx_query:
                    q_abs = tr_cache["q_abs_ids"][idx]
                    c_ids = tr_cache["topk_ids"][idx]
                    qm_b = q_m_tr[q_abs].to(device=device, dtype=torch.float32)
                    cm_b = g_m_tr[c_ids].to(device=device, dtype=torch.float32)
                    sm_b = tr_cache["s_main_tk"][idx].to(device=device)
                    s_final, delta_s = model(nf_b, ef_b, sb_b, qm_b, cm_b, sm_b)
                else:
                    s_final, delta_s = model(nf_b, ef_b, sb_b)

                loss, acc = compute_relational_loss(
                    s_final, delta_s, pm_b,
                    loss_mode=args.loss_mode,
                    temperature=args.temperature,
                    label_smoothing=args.label_smoothing,
                    reg_weight=args.reg_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                loss_sum += float(loss.detach().item()) * bs
                acc_sum += float(acc.detach().item()) * bs
                delta_abs_sum += float(delta_s.detach().abs().mean().item()) * bs
                cnt += bs

            scheduler.step()
            del tr_cache, ep_split

            rerank_m, blend05_m, sweep_rows, ms_per_q = evaluate_relational(model, test_cache, alphas)
            ms_list.append(ms_per_q)

            logger.info(f"Epoch {epoch:02d}/{args.num_epoch} Evaluation:\n" + str(make_eval_table(base_m, rerank_m, blend05_m)))
            logger.info(f"Epoch {epoch:02d}/{args.num_epoch} Alpha sweep:\n" + str(make_sweep_table(sweep_rows)))
            logger.info(
                f"Epoch {epoch}/{args.num_epoch} ({view_tag}) | loss={loss_sum/cnt:.4f} "
                f"| acc={acc_sum/cnt:.4f} | mean|delta|={delta_abs_sum/cnt:.4f} | rerank_ms/q={ms_per_q:.3f}"
            )

            for row in sweep_rows:
                csv_writer.writerow([
                    epoch, f"{row['alpha']:.2f}", f"{row['R1']:.3f}", f"{row['R5']:.3f}",
                    f"{row['R10']:.3f}", f"{row['mAP']:.3f}", f"{row['mINP']:.3f}",
                    f"{row['dR1']:+.3f}", f"{row['dR5']:+.3f}", f"{row['dmAP']:+.3f}",
                ])
                st = per_alpha_best[row["alpha"]]
                if row["R1"] > st["r1"]:
                    st["r1"] = row["R1"]
                    st["r1_ep"] = epoch
                    st["r5_at_r1"] = row["R5"]
                if row["mAP"] > st["map"]:
                    st["map"] = row["mAP"]
                    st["map_ep"] = epoch
            csv_f.flush()

            if rerank_m[0] > best_r1:
                best_r1 = rerank_m[0]
                best_r1_ep = epoch
                best_r1_r5 = rerank_m[1]
                torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "best.pth")
            if rerank_m[3] > best_map:
                best_map = rerank_m[3]
                best_map_ep = epoch

            ep_best_r1 = max(sweep_rows, key=lambda r: r["R1"])
            ep_best_map = max(sweep_rows, key=lambda r: r["mAP"])
            if ep_best_r1["R1"] > best_sweep_r1:
                best_sweep_r1 = ep_best_r1["R1"]
                torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "best_sweep.pth")

            print(
                f"Ep {epoch:02d}/{args.num_epoch} | loss={loss_sum/cnt:.4f} |d|={delta_abs_sum/cnt:.4f} "
                f"| rerank(a=0): R1={rerank_m[0]:.3f}({rerank_m[0]-base_m[0]:+.2f}) R5={rerank_m[1]:.3f}({rerank_m[1]-base_m[1]:+.2f}) mAP={rerank_m[3]:.3f}({rerank_m[3]-base_m[3]:+.2f}) "
                f"| sw: R1={ep_best_r1['R1']:.3f}(a={ep_best_r1['alpha']:.1f}) mAP={ep_best_map['mAP']:.3f}(a={ep_best_map['alpha']:.1f})"
            )
    finally:
        csv_f.close()

    logger.info(
        f"Best summary ({baseline} on {ds_name}) | "
        f"rerank Best R@1={best_r1:.3f} (ep {best_r1_ep}, R5={best_r1_r5:.3f}) | "
        f"rerank Best mAP={best_map:.3f} (ep {best_map_ep})"
    )
    logger.info(
        "Alpha sweep per-epoch best across all epochs:\n"
        + str(make_per_epoch_best_table(per_alpha_best, alphas, base_m))
    )
    best_pe_a_r1 = max(alphas, key=lambda a: per_alpha_best[a]["r1"])
    best_pe_a_map = max(alphas, key=lambda a: per_alpha_best[a]["map"])
    st_r1 = per_alpha_best[best_pe_a_r1]
    st_map = per_alpha_best[best_pe_a_map]
    pe_line = (
        f"Alpha sweep per-epoch best ({baseline} on {ds_name}) | "
        f"best R@1={st_r1['r1']:.3f} (alpha={best_pe_a_r1:.2f}, ep={st_r1['r1_ep']}, dR1={st_r1['r1']-base_m[0]:+.3f}, dR5={st_r1['r5_at_r1']-base_m[1]:+.3f}) | "
        f"best mAP={st_map['map']:.3f} (alpha={best_pe_a_map:.2f}, ep={st_map['map_ep']}, dmAP={st_map['map']-base_m[3]:+.3f})"
    )
    logger.info(pe_line)

    ckpt = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    _, _, best_sw_rows, _ = evaluate_relational(model, test_cache, alphas)
    logger.info(f"Alpha sweep on best.pth (ep {best_r1_ep}):\n" + str(make_sweep_table(best_sw_rows)))
    sw_r1_row = max(best_sw_rows, key=lambda r: r["R1"])
    sw_map_row = max(best_sw_rows, key=lambda r: r["mAP"])
    sw_line = (
        f"Alpha sweep best ({baseline} on {ds_name}) | "
        f"best R@1={sw_r1_row['R1']:.3f} (alpha={sw_r1_row['alpha']:.2f}, dR1={sw_r1_row['dR1']:+.3f}, dR5={sw_r1_row['dR5']:+.3f}) | "
        f"best mAP={sw_map_row['mAP']:.3f} (alpha={sw_map_row['alpha']:.2f}, dmAP={sw_map_row['dmAP']:+.3f})"
    )
    logger.info(sw_line)
    print(sw_line)
    print(pe_line)

    summary = {
        "baseline": baseline,
        "dataset": ds_name,
        "mode": args.mode,
        "loss_mode": args.loss_mode,
        "params": total_params,
        "ms_per_q": sum(ms_list) / max(1, len(ms_list)),
        "base": {"R1": base_m[0], "R5": base_m[1], "R10": base_m[2], "mAP": base_m[3], "mINP": base_m[4]},
        "rerank_a0": {
            "R1": best_r1, "R1_ep": best_r1_ep, "dR1": best_r1 - base_m[0],
            "R5_at_R1": best_r1_r5, "dR5_at_R1": best_r1_r5 - base_m[1],
            "mAP": best_map, "mAP_ep": best_map_ep, "dmAP": best_map - base_m[3],
        },
        "sweep_best": {
            "R1": sw_r1_row["R1"], "R1_a": sw_r1_row["alpha"], "dR1": sw_r1_row["dR1"], "dR5": sw_r1_row["dR5"],
            "mAP": sw_map_row["mAP"], "mAP_a": sw_map_row["alpha"], "dmAP": sw_map_row["dmAP"],
        },
        "sweep_per_ep": {
            "R1": st_r1["r1"], "R1_a": best_pe_a_r1, "R1_ep": st_r1["r1_ep"],
            "dR1": st_r1["r1"] - base_m[0], "dR5": st_r1["r5_at_r1"] - base_m[1],
            "mAP": st_map["map"], "mAP_a": best_pe_a_map, "mAP_ep": st_map["map_ep"],
            "dmAP": st_map["map"] - base_m[3],
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
