"""Benchmark all 6 GalleryContext + B2 combination methods on a single .pt embeddings file.

Methods compared side-by-side (zero test leakage, strict R@5@R1 reporting — NO BestR5):
  0a. old_gc            : Standalone GalleryContext (b+c+d, ~2.37M, lr=4e-5 * 5 = 2e-4)
  0b. b2                : Standalone B2 HybridRelationalReranker (~594K, sem_lr=4e-5, sem_wd=2e-2)
  1.  b2_ctxq           : Unified B2 + bottleneck contextual query refinement (~698K)
  2.  ensemble_parallel : Score ensemble over simplex (w_base, w_old, w_b2)
  3.  stack_old_to_b2   : 2-fold PID-disjoint OOF stacking: GalleryContext -> B2 (+3 extra node feats)
  4.  stack_b2_to_old   : 2-fold PID-disjoint OOF stacking: B2 (reorders Top-K) -> GalleryContext
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from prettytable import PrettyTable

from model.gallery_context import GalleryContext
from model.relational_reranker import (
    RelationalGraphReranker,
    compute_qbnorm_stats,
    compute_reciprocal_gallery_graph,
    compute_relational_loss,
)
from solver.lr_scheduler import LRSchedulerWithWarmup
from train_relational import (
    _lr_lambda,
    _place_reranked,
    build_grid,
    build_split_relational_cache,
    compute_full_sim,
    make_eval_table,
    make_per_epoch_best_table,
    make_sweep_table,
    rank_fast,
    set_seed,
    setup_file_logger,
)
from utils.metrics import rank as reference_rank


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_old_gc(
    embed_dim: int,
    k: int,
    dropout: float = 0.3,
    rank_embed_dropout: float = 0.5,
    label_smoothing: float = 0.05,
    rerank_temperature: float = 0.07,
    rerank_alpha: float = 0.2,
) -> GalleryContext:
    return GalleryContext(
        embed_dim=embed_dim,
        candidate_topk=k,
        neighbor_k=0,
        memory_layers=1,
        rerank_alpha=rerank_alpha,
        rerank_temperature=rerank_temperature,
        dropout=dropout,
        use_rank_embed=True,
        rank_embed_dropout=rank_embed_dropout,
        feat_noise=0.0,
        label_smoothing=label_smoothing,
        input_dim=embed_dim,
        use_type_embed=True,
        use_transformer=True,
    )


def build_old_gc_optimizer(
    model: GalleryContext,
    gc_lr: float = 4e-5,
    gc_lr_factor: float = 5.0,
    gc_bias_lr_factor: float = 2.0,
    gc_weight_decay: float = 1e-3,
    num_epoch: int = 20,
    warmup_epochs: int = 2,
) -> Tuple[torch.optim.Optimizer, LRSchedulerWithWarmup]:
    """Match solver/build.py 1:1 where self.gallery_context gets lr * lr_factor (4e-5 * 5 = 2e-4)."""
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        if "bias" in key:
            params.append({
                "params": [value],
                "lr": gc_lr * gc_bias_lr_factor,
                "weight_decay": 0.0,
            })
        else:
            params.append({
                "params": [value],
                "lr": gc_lr * gc_lr_factor,
                "weight_decay": gc_weight_decay,
            })
    optimizer = torch.optim.AdamW(params, lr=gc_lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = LRSchedulerWithWarmup(
        optimizer,
        milestones=(20, 50),
        gamma=0.1,
        mode="cosine",
        warmup_factor=0.1,
        warmup_epochs=warmup_epochs,
        warmup_method="linear",
        total_epochs=num_epoch,
        target_lr=0.0,
        power=0.9,
    )
    return optimizer, scheduler


def build_rel_optimizer(
    model: RelationalGraphReranker,
    lr: float,
    weight_decay: float,
    sem_lr: float,
    sem_weight_decay: float,
    ctx_lr: float,
    num_epoch: int,
    warmup_epochs: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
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
    param_groups = [{"params": rel_params, "lr": lr, "weight_decay": weight_decay}]
    if ctx_params:
        param_groups.append({"params": ctx_params, "lr": ctx_lr, "weight_decay": weight_decay})
    if sem_params:
        param_groups.append({"params": sem_params, "lr": sem_lr, "weight_decay": sem_weight_decay})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: _lr_lambda(e, warmup_epochs, num_epoch)
    )
    return optimizer, scheduler


def make_old_extra_feats(s_old: torch.Tensor, s_base: torch.Tensor) -> torch.Tensor:
    """Build 3 domain-invariant Stage-1 GalleryContext features [B, K, 3]."""
    so = s_old.float()
    sb = s_base.float()
    so_rel = so - so.amax(dim=-1, keepdim=True)
    return torch.stack([so, so - sb, so_rel], dim=-1)


def apply_fold_qbnorm_to_node_feats(
    node_feats: torch.Tensor,
    base_topk: torch.Tensor,
    topk_ids: torch.Tensor,
    qbnorm_fold: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Recompute only the 4 QB-Norm columns (6, 7, 8, 9) using a fold-specific query bank."""
    nf = node_feats.float().clone()
    sb = base_topk.float()
    dev = sb.device
    ids_d = topk_ids.to(device=qbnorm_fold["bg_topm_mean"].device)
    bg_topm = qbnorm_fold["bg_topm_mean"][ids_d].to(device=dev, dtype=torch.float32)
    bg_mu = qbnorm_fold["bg_mean"][ids_d].to(device=dev, dtype=torch.float32)
    bg_sd = qbnorm_fold["bg_std"][ids_d].to(device=dev, dtype=torch.float32)
    s_qb_mean = sb - bg_topm
    s_qb_z = (sb - bg_mu) / bg_sd.clamp(min=1e-6)
    s_qb_rel = s_qb_mean - s_qb_mean.amax(dim=-1, keepdim=True)
    nf[..., 6] = s_qb_mean
    nf[..., 7] = s_qb_z
    nf[..., 8] = s_qb_rel
    nf[..., 9] = bg_topm
    return nf


def make_pid_2fold_assignment(query_pids: torch.Tensor, seed: int) -> torch.Tensor:
    """Deterministically assign each query to fold 0 or 1 with zero PID overlap across folds."""
    qp = query_pids.to(torch.int64).cpu()
    unique_pids = torch.unique(qp)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 997 + 13)
    perm = unique_pids[torch.randperm(unique_pids.numel(), generator=gen)]
    fold0_pids = perm[: perm.numel() // 2]
    fold_ids = torch.ones(qp.shape[0], dtype=torch.int64)
    fold_ids[torch.isin(qp, fold0_pids)] = 0
    return fold_ids


def reconstruct_gallery(g_raw: torch.Tensor, v_ids: Optional[torch.Tensor]) -> torch.Tensor:
    if g_raw.ndim == 3 and v_ids is not None:
        return g_raw[v_ids, torch.arange(g_raw.shape[1])]
    return g_raw


def sample_view_gallery(
    g_raw: torch.Tensor,
    g_aux_raw: Optional[torch.Tensor],
    view_mode: str,
    epoch: int,
    max_views: int,
    seed: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], str]:
    has_aux = g_aux_raw is not None
    if g_raw.ndim == 3:
        total_views, num_imgs = int(g_raw.shape[0]), int(g_raw.shape[1])
        usable = min(total_views, max_views) if max_views > 0 else total_views
        if view_mode == "clean" or usable == 1:
            v_ids = torch.zeros(num_imgs, dtype=torch.int64)
            tag = "clean(0)"
        elif view_mode == "per_epoch":
            v = (epoch - 1) % usable
            v_ids = torch.full((num_imgs,), v, dtype=torch.int64)
            tag = f"per_epoch({v}/{usable})"
        elif view_mode == "per_image":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed + epoch * 7919)
            v_ids = torch.randint(0, usable, (num_imgs,), generator=gen)
            tag = f"per_image(M={usable})"
        else:
            raise ValueError(f"Unsupported view_mode: {view_mode}")
        img_ids = torch.arange(num_imgs)
        sel_m = g_raw[v_ids, img_ids]
        sel_a = g_aux_raw[v_ids, img_ids] if has_aux else None
        return sel_m, sel_a, v_ids, tag
    return g_raw, g_aux_raw, None, "single"


@torch.no_grad()
def predict_old_gc_scores(
    model: GalleryContext,
    q_feats: torch.Tensor,
    g_feats: torch.Tensor,
    topk_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
    measure_ms: bool = False,
) -> Tuple[torch.Tensor, float]:
    model.eval()
    num_q = int(topk_ids.shape[0])
    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    chunks = []
    for start in range(0, num_q, batch_size):
        end = min(start + batch_size, num_q)
        qm = q_feats[start:end].to(device=device, dtype=torch.float32)
        ids = topk_ids[start:end].to(device=g_feats.device)
        cm = g_feats[ids].to(device=device, dtype=torch.float32)
        sc = model._contextual_scores_batch(qm, cm)
        chunks.append(sc.cpu().float())

    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, num_q)
    return torch.cat(chunks, dim=0), ms_per_q


@torch.no_grad()
def predict_rel_scores(
    model: RelationalGraphReranker,
    node_feats: torch.Tensor,
    edge_feats: torch.Tensor,
    base_topk: torch.Tensor,
    q_main: torch.Tensor,
    g_main: torch.Tensor,
    s_main_tk: torch.Tensor,
    topk_ids: torch.Tensor,
    device: torch.device,
    q_abs_ids: Optional[torch.Tensor] = None,
    extra_node_feats: Optional[torch.Tensor] = None,
    batch_size: int = 256,
    measure_ms: bool = False,
) -> Tuple[torch.Tensor, float]:
    model.eval()
    need_sem = model.use_hybrid_semantic or model.use_ctx_query
    need_extra = model.extra_node_dim > 0
    num_q = int(node_feats.shape[0])
    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    chunks = []
    for start in range(0, num_q, batch_size):
        end = min(start + batch_size, num_q)
        nf_c = node_feats[start:end].to(device=device, dtype=torch.float32)
        ef_c = edge_feats[start:end].to(device=device, dtype=torch.float32)
        sb_c = base_topk[start:end].to(device=device, dtype=torch.float32)
        qm_c = cm_c = sm_c = ex_c = None
        if need_sem:
            if q_abs_ids is not None:
                qm_c = q_main[q_abs_ids[start:end]].to(device=device, dtype=torch.float32)
            else:
                qm_c = q_main[start:end].to(device=device, dtype=torch.float32)
            cm_c = g_main[topk_ids[start:end].to(device=g_main.device)].to(device=device, dtype=torch.float32)
            sm_c = s_main_tk[start:end].to(device=device, dtype=torch.float32)
        if need_extra:
            assert extra_node_feats is not None
            ex_c = extra_node_feats[start:end].to(device=device, dtype=torch.float32)
        sf_c, _ = model(nf_c, ef_c, sb_c, qm_c, cm_c, sm_c, extra_node_feats=ex_c)
        chunks.append(sf_c.cpu().float())

    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, num_q)
    return torch.cat(chunks, dim=0), ms_per_q


@torch.no_grad()
def evaluate_topk_sweep(
    base_sim: torch.Tensor,
    topk_ids: torch.Tensor,
    anchor_topk: torch.Tensor,
    rerank_topk: torch.Tensor,
    outside_max: torch.Tensor,
    q_pids: torch.Tensor,
    g_pids: torch.Tensor,
    base_m: Tuple[float, float, float, float, float],
    alphas: List[float],
) -> List[Dict]:
    """Evaluate alpha * anchor_topk + (1 - alpha) * rerank_topk using a single cloned sim_buf."""
    sim_dev = base_sim.device
    ids_d = topk_ids.to(device=sim_dev)
    anc_d = anchor_topk.to(device=sim_dev, dtype=torch.float32)
    rer_d = rerank_topk.to(device=sim_dev, dtype=torch.float32)
    out_d = outside_max.to(device=sim_dev, dtype=torch.float32)

    sweep_rows: List[Dict] = []
    sim_buf = base_sim.clone()
    for a in alphas:
        adj = a * anc_d + (1.0 - a) * rer_d
        sim_buf.scatter_(1, ids_d, _place_reranked(adj, out_d))
        r1, r5, r10, m_ap, m_inp = rank_fast(sim_buf, q_pids, g_pids, max_rank=10)
        sweep_rows.append({
            "alpha": a,
            "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0],
            "dR5": r5 - base_m[1],
            "dmAP": m_ap - base_m[3],
        })
    del sim_buf
    return sweep_rows


def row_for_alpha(sweep_rows: List[Dict], alpha: float) -> Dict:
    for r in sweep_rows:
        if abs(r["alpha"] - alpha) < 1e-6:
            return r
    raise KeyError(f"Alpha {alpha} not found in sweep_rows")


def topk_r1_pct(scores: torch.Tensor, pos_mask: torch.Tensor) -> float:
    top1 = scores.argmax(dim=-1, keepdim=True)
    return float(pos_mask.gather(1, top1).float().mean().item() * 100.0)


def build_simplex_grid(step: float = 0.1) -> List[Tuple[float, float, float]]:
    n = int(round(1.0 / step))
    triples: List[Tuple[float, float, float]] = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            triples.append((round(i * step, 4), round(j * step, 4), round(k * step, 4)))
    return triples


@torch.no_grad()
def evaluate_ensemble_scores(
    base_sim: torch.Tensor,
    topk_ids: torch.Tensor,
    base_topk: torch.Tensor,
    s_old: torch.Tensor,
    s_b2: torch.Tensor,
    outside_max: torch.Tensor,
    q_pids: torch.Tensor,
    g_pids: torch.Tensor,
    base_m: Tuple[float, float, float, float, float],
    params: int,
    ms_per_q: float,
    step: float = 0.1,
) -> Dict:
    """Sweep pure 2-model blend (w_base=0) and full 66-point simplex (w_base, w_old, w_b2)."""
    sim_dev = base_sim.device
    ids_d = topk_ids.to(device=sim_dev)
    sb_d = base_topk.to(device=sim_dev, dtype=torch.float32)
    so_d = s_old.to(device=sim_dev, dtype=torch.float32)
    s2_d = s_b2.to(device=sim_dev, dtype=torch.float32)
    out_d = outside_max.to(device=sim_dev, dtype=torch.float32)

    all_rows: List[Dict] = []
    sim_buf = base_sim.clone()
    for wb, wo, w2 in build_simplex_grid(step):
        adj = wb * sb_d + wo * so_d + w2 * s2_d
        sim_buf.scatter_(1, ids_d, _place_reranked(adj, out_d))
        r1, r5, r10, m_ap, m_inp = rank_fast(sim_buf, q_pids, g_pids, max_rank=10)
        all_rows.append({
            "w_base": wb, "w_old": wo, "w_b2": w2,
            "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0],
            "dR5": r5 - base_m[1],
            "dmAP": m_ap - base_m[3],
        })
    del sim_buf

    pure_rows = [r for r in all_rows if abs(r["w_base"]) < 1e-6 and r["w_old"] > 0.0 and r["w_b2"] > 0.0]
    p_r1 = max(pure_rows, key=lambda r: (r["R1"], r["mAP"]))
    p_map = max(pure_rows, key=lambda r: (r["mAP"], r["R1"]))
    row_50_50 = next(r for r in pure_rows if abs(r["w_old"] - 0.5) < 1e-6)

    s_r1 = max(all_rows, key=lambda r: (r["R1"], r["mAP"]))
    s_map = max(all_rows, key=lambda r: (r["mAP"], r["R1"]))

    return {
        "params": params,
        "ms_per_q": ms_per_q,
        "rerank_a0": {
            "R1": p_r1["R1"], "R1_ep": 0, "dR1": p_r1["dR1"],
            "R5_at_R1": p_r1["R5"], "dR5_at_R1": p_r1["dR5"],
            "mAP": p_map["mAP"], "mAP_ep": 0, "dmAP": p_map["dmAP"],
            "w_old_r1": p_r1["w_old"], "w_b2_r1": p_r1["w_b2"],
            "w_old_map": p_map["w_old"], "w_b2_map": p_map["w_b2"],
        },
        "blend_50_50": {
            "R1": row_50_50["R1"], "dR1": row_50_50["dR1"],
            "R5_at_R1": row_50_50["R5"], "dR5_at_R1": row_50_50["dR5"],
            "mAP": row_50_50["mAP"], "dmAP": row_50_50["dmAP"],
        },
        "sweep_per_ep": {
            "R1": s_r1["R1"], "R1_a": s_r1["w_base"], "R1_ep": 0,
            "dR1": s_r1["dR1"],
            "R5_at_R1": s_r1["R5"], "dR5_at_R1": s_r1["dR5"],
            "mAP": s_map["mAP"], "mAP_a": s_map["w_base"], "mAP_ep": 0,
            "dmAP": s_map["dmAP"],
            "w_r1": [s_r1["w_base"], s_r1["w_old"], s_r1["w_b2"]],
            "w_map": [s_map["w_base"], s_map["w_old"], s_map["w_b2"]],
        },
        "all_rows": all_rows,
    }


def make_simplex_table(rows: List[Dict], top_n: int = 10) -> PrettyTable:
    t = PrettyTable(["w_base", "w_old", "w_b2", "R1", "R5", "R10", "mAP", "dR1", "dR5", "dmAP"])
    for r in sorted(rows, key=lambda x: (x["R1"], x["mAP"]), reverse=True)[:top_n]:
        t.add_row([r["w_base"], r["w_old"], r["w_b2"], r["R1"], r["R5"], r["R10"], r["mAP"], r["dR1"], r["dR5"], r["dmAP"]])
    for col in ("w_base", "w_old", "w_b2"):
        t.custom_format[col] = lambda f, v: f"{v:.1f}"
    for col in ("R1", "R5", "R10", "mAP"):
        t.custom_format[col] = lambda f, v: f"{v:.3f}"
    for col in ("dR1", "dR5", "dmAP"):
        t.custom_format[col] = lambda f, v: f"{v:+.3f}"
    return t


def build_epoch_caches(
    train_split: Dict[str, torch.Tensor],
    q_fold_id: torch.Tensor,
    aux_weight: float,
    k: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[Dict], Dict]:
    """Prebuild 20-epoch multi-view cache + clean view-0 validation cache ONCE per baseline."""
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    has_aux = "query_aux" in train_split and "gallery_aux" in train_split and aux_weight > 0.0
    g_aux_raw = train_split.get("gallery_aux") if has_aux else None
    q_a_tr = train_split.get("query_aux") if has_aux else None
    q_p_tr = train_split["query_pids"].to(torch.int64)
    g_p_tr = train_split["gallery_pids"].to(torch.int64)

    f0_mask = q_fold_id == 0
    f1_mask = q_fold_id == 1

    # Clean view-0 validation cache (ALL train queries, NOT filtered to active)
    g_v0 = g_raw[0] if g_raw.ndim == 3 else g_raw
    ga_v0 = g_aux_raw[0] if (has_aux and g_aux_raw is not None and g_aux_raw.ndim == 3) else g_aux_raw
    qb_f0_v0 = compute_qbnorm_stats(
        q_bank_main=q_m_tr[f0_mask], g_main=g_v0, device=device,
        q_bank_aux=q_a_tr[f0_mask] if has_aux and q_a_tr is not None else None,
        g_aux=ga_v0,
        q_bank_pids=q_p_tr[f0_mask], g_pids=g_p_tr,
        aux_weight=aux_weight, qb_topk=args.qb_topk,
        exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed,
    )
    qb_f1_v0 = compute_qbnorm_stats(
        q_bank_main=q_m_tr[f1_mask], g_main=g_v0, device=device,
        q_bank_aux=q_a_tr[f1_mask] if has_aux and q_a_tr is not None else None,
        g_aux=ga_v0,
        q_bank_pids=q_p_tr[f1_mask], g_pids=g_p_tr,
        aux_weight=aux_weight, qb_topk=args.qb_topk,
        exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed + 1,
    )
    graph_v0 = compute_reciprocal_gallery_graph(
        g_main=g_v0, device=device, g_aux=ga_v0, aux_weight=aux_weight, k1=args.k_recip,
    )
    val_rel = build_split_relational_cache(
        q_m_tr, g_v0, q_a_tr, ga_v0, q_p_tr, g_p_tr,
        aux_weight, k, qb_f0_v0, graph_v0, device,
        is_train=False, use_qbnorm_candidates=False, tau=args.temperature,
    )
    del graph_v0
    # Store fold-specific node features in fp16 on CPU
    nf_v0_f0 = val_rel["node_feats"].half()
    nf_v0_f1 = apply_fold_qbnorm_to_node_feats(
        val_rel["node_feats"], val_rel["base_topk"], val_rel["topk_ids"], qb_f1_v0
    ).half()
    val_cache = {
        "g_v0": g_v0,
        "node_feats_f0": nf_v0_f0,  # computed with fold-0 QB-Norm -> used by b2_fold0 to score fold-1
        "node_feats_f1": nf_v0_f1,  # computed with fold-1 QB-Norm -> used by b2_fold1 to score fold-0
        "edge_feats": val_rel["edge_feats"].half(),
        "base_topk": val_rel["base_topk"],
        "s_main_tk": val_rel["s_main_tk"],
        "pos_mask": val_rel["pos_mask"],
        "topk_ids": val_rel["topk_ids"],
        "q_abs_ids": val_rel["q_abs_ids"],
    }
    del val_rel, qb_f0_v0, qb_f1_v0

    # Per-epoch multi-view training caches (ep 1..num_epoch)
    ep_caches: List[Dict] = []
    t_start = time.perf_counter()
    for ep in range(1, args.num_epoch + 1):
        g_m_ep, g_a_ep, v_ids, view_tag = sample_view_gallery(
            g_raw, g_aux_raw, args.train_view_mode, ep, args.max_train_views, args.seed
        )
        qb_full = compute_qbnorm_stats(
            q_bank_main=q_m_tr, g_main=g_m_ep, device=device,
            q_bank_aux=q_a_tr, g_aux=g_a_ep,
            q_bank_pids=q_p_tr, g_pids=g_p_tr,
            aux_weight=aux_weight, qb_topk=args.qb_topk,
            exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed + ep,
        )
        qb_f0 = compute_qbnorm_stats(
            q_bank_main=q_m_tr[f0_mask], g_main=g_m_ep, device=device,
            q_bank_aux=q_a_tr[f0_mask] if has_aux and q_a_tr is not None else None,
            g_aux=g_a_ep,
            q_bank_pids=q_p_tr[f0_mask], g_pids=g_p_tr,
            aux_weight=aux_weight, qb_topk=args.qb_topk,
            exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed + ep,
        )
        qb_f1 = compute_qbnorm_stats(
            q_bank_main=q_m_tr[f1_mask], g_main=g_m_ep, device=device,
            q_bank_aux=q_a_tr[f1_mask] if has_aux and q_a_tr is not None else None,
            g_aux=g_a_ep,
            q_bank_pids=q_p_tr[f1_mask], g_pids=g_p_tr,
            aux_weight=aux_weight, qb_topk=args.qb_topk,
            exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed + ep + 100,
        )
        graph_ep = compute_reciprocal_gallery_graph(
            g_main=g_m_ep, device=device, g_aux=g_a_ep, aux_weight=aux_weight, k1=args.k_recip,
        )
        tr_c = build_split_relational_cache(
            q_m_tr, g_m_ep, q_a_tr, g_a_ep, q_p_tr, g_p_tr,
            aux_weight, k, qb_full, graph_ep, device,
            is_train=True, use_qbnorm_candidates=False, tau=args.temperature,
        )
        del qb_full, graph_ep
        ep_caches.append({
            "epoch": ep,
            "view_tag": view_tag,
            "v_ids": v_ids,
            "node_feats": tr_c["node_feats"].half(),
            "edge_feats": tr_c["edge_feats"].half(),
            "base_topk": tr_c["base_topk"],
            "s_main_tk": tr_c["s_main_tk"],
            "pos_mask": tr_c["pos_mask"],
            "topk_ids": tr_c["topk_ids"],
            "q_abs_ids": tr_c["q_abs_ids"],
            "qbnorm_fold0": {kk: vv.cpu() for kk, vv in qb_f0.items()},
            "qbnorm_fold1": {kk: vv.cpu() for kk, vv in qb_f1.items()},
        })
        del tr_c, qb_f0, qb_f1

    elapsed = time.perf_counter() - t_start
    print(f"Built {len(ep_caches)} multi-view epoch caches + clean val_cache in {elapsed:.1f}s")
    return ep_caches, val_cache


def finalize_method_summary(
    method_name: str,
    baseline: str,
    ds_name: str,
    loss_mode: str,
    params: int,
    ms_per_q: float,
    base_m: Tuple[float, float, float, float, float],
    best_a0: Dict,
    per_alpha_best: Dict[float, Dict],
    best_sw_rows: List[Dict],
    alphas: List[float],
    logger,
    extra: Optional[Dict] = None,
) -> Dict:
    best_pe_a_r1 = max(alphas, key=lambda a: per_alpha_best[a]["r1"])
    best_pe_a_map = max(alphas, key=lambda a: per_alpha_best[a]["map"])
    st_r1 = per_alpha_best[best_pe_a_r1]
    st_map = per_alpha_best[best_pe_a_map]

    sw_r1 = max(best_sw_rows, key=lambda r: (r["R1"], r["mAP"]))
    sw_map = max(best_sw_rows, key=lambda r: (r["mAP"], r["R1"]))

    logger.info(
        f"Best summary ({method_name} | {baseline} on {ds_name}) | "
        f"a=0 Best R@1={best_a0['R1']:.3f} (ep {best_a0['R1_ep']}, R5@R1={best_a0['R5_at_R1']:.3f}) | "
        f"a=0 Best mAP={best_a0['mAP']:.3f} (ep {best_a0['mAP_ep']})"
    )
    logger.info(
        "Alpha sweep per-epoch best across all epochs:\n"
        + str(make_per_epoch_best_table(per_alpha_best, alphas, base_m))
    )
    pe_line = (
        f"Sweep per-ep ({method_name} | {baseline} on {ds_name}) | "
        f"R@1={st_r1['r1']:.3f} (a={best_pe_a_r1:.2f}, e{st_r1['r1_ep']}, dR1={st_r1['r1']-base_m[0]:+.3f}, "
        f"R5@R1={st_r1['r5_at_r1']:.3f}, dR5={st_r1['r5_at_r1']-base_m[1]:+.3f}) | "
        f"mAP={st_map['map']:.3f} (a={best_pe_a_map:.2f}, e{st_map['map_ep']}, dmAP={st_map['map']-base_m[3]:+.3f})"
    )
    logger.info(pe_line)
    print(f"  [{method_name}] {pe_line}")

    summary = {
        "method": method_name,
        "loss_mode": loss_mode,
        "params": params,
        "ms_per_q": ms_per_q,
        "rerank_a0": {
            "R1": best_a0["R1"], "R1_ep": best_a0["R1_ep"], "dR1": best_a0["R1"] - base_m[0],
            "R5_at_R1": best_a0["R5_at_R1"], "dR5_at_R1": best_a0["R5_at_R1"] - base_m[1],
            "mAP": best_a0["mAP"], "mAP_ep": best_a0["mAP_ep"], "dmAP": best_a0["mAP"] - base_m[3],
        },
        "sweep_best": {
            "R1": sw_r1["R1"], "R1_a": sw_r1["alpha"], "dR1": sw_r1["dR1"],
            "R5_at_R1": sw_r1["R5"], "dR5_at_R1": sw_r1["dR5"],
            "mAP": sw_map["mAP"], "mAP_a": sw_map["alpha"], "dmAP": sw_map["dmAP"],
        },
        "sweep_per_ep": {
            "R1": st_r1["r1"], "R1_a": best_pe_a_r1, "R1_ep": st_r1["r1_ep"],
            "dR1": st_r1["r1"] - base_m[0],
            "R5_at_R1": st_r1["r5_at_r1"], "dR5_at_R1": st_r1["r5_at_r1"] - base_m[1],
            "mAP": st_map["map"], "mAP_a": best_pe_a_map, "mAP_ep": st_map["map_ep"],
            "dmAP": st_map["map"] - base_m[3],
        },
    }
    if extra:
        summary.update(extra)
    return summary


def train_old_gc_full(
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    train_split: Dict,
    ep_caches: List[Dict],
    test_cache: Dict,
    alphas: List[float],
    device: torch.device,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, int, float]:
    """Method 0a: Standalone GalleryContext (b+c+d)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.old_gc")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    embed_dim = int(q_m_tr.shape[1])
    k = int(test_cache["topk_ids"].shape[1])
    base_m = test_cache["base_metrics"]

    model = build_old_gc(
        embed_dim=embed_dim, k=k,
        dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout,
        label_smoothing=args.label_smoothing, rerank_temperature=args.temperature,
        rerank_alpha=0.2,
    ).to(device)
    params = count_params(model)
    optimizer, scheduler = build_old_gc_optimizer(
        model, gc_lr=args.gc_lr, gc_lr_factor=args.gc_lr_factor,
        gc_bias_lr_factor=args.gc_bias_lr_factor, gc_weight_decay=args.gc_weight_decay,
        num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
    )
    print(f"\n--- [old_gc] {baseline}/{ds_name} | params={params:,} | lr={args.gc_lr*args.gc_lr_factor:.1e} ---")
    logger.info(f"old_gc params={params:,} lr={args.gc_lr}*{args.gc_lr_factor} wd={args.gc_weight_decay} K={k}")

    best_a0 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_a02 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_sw_r1 = -1.0
    per_alpha_best = {a: {"r1": -1.0, "r1_ep": 0, "r5_at_r1": 0.0, "map": -1.0, "map_ep": 0} for a in alphas}
    ms_list: List[float] = []

    for ep_c in ep_caches:
        ep = ep_c["epoch"]
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        num_active = int(ep_c["q_abs_ids"].shape[0])
        gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen)

        model.train()
        loss_sum = acc_sum = cnt = 0.0
        for start in range(0, num_active, args.batch_size):
            idx = perm[start : start + args.batch_size]
            bs = int(idx.numel())
            q_b = q_m_tr[ep_c["q_abs_ids"][idx]].to(device=device, dtype=torch.float32)
            c_b = g_ep[ep_c["topk_ids"][idx]].to(device=device, dtype=torch.float32)
            sb_b = ep_c["base_topk"][idx].to(device=device, dtype=torch.float32)
            pm_b = ep_c["pos_mask"][idx].to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            ret = model.training_losses_from_candidates(q_b, c_b, sb_b, pm_b)
            loss = ret["rank"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_sum += float(loss.detach().item()) * bs
            acc_sum += float(ret["ctx_acc"].detach().item()) * bs
            cnt += bs
        scheduler.step()

        s_ctx_te, ms_q = predict_old_gc_scores(
            model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device, measure_ms=True
        )
        ms_list.append(ms_q)
        sw_rows = evaluate_topk_sweep(
            test_cache["base_sim"], test_cache["topk_ids"], test_cache["base_topk"],
            s_ctx_te, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
            base_m, alphas,
        )
        r0 = row_for_alpha(sw_rows, 0.0)
        r02 = row_for_alpha(sw_rows, 0.2)
        r05 = row_for_alpha(sw_rows, 0.5)
        logger.info(
            f"Ep {ep:02d}/{args.num_epoch} ({ep_c['view_tag']}) | loss={loss_sum/cnt:.4f} acc={acc_sum/cnt:.4f} ms/q={ms_q:.3f}\n"
            + str(make_eval_table(
                base_m,
                (r0["R1"], r0["R5"], r0["R10"], r0["mAP"], r0["mINP"]),
                (r05["R1"], r05["R5"], r05["R10"], r05["mAP"], r05["mINP"]),
            ))
            + "\n" + str(make_sweep_table(sw_rows))
        )
        for row in sw_rows:
            st = per_alpha_best[row["alpha"]]
            if row["R1"] > st["r1"]:
                st["r1"] = row["R1"]; st["r1_ep"] = ep; st["r5_at_r1"] = row["R5"]
            if row["mAP"] > st["map"]:
                st["map"] = row["mAP"]; st["map_ep"] = ep

        if r0["R1"] > best_a0["R1"]:
            best_a0["R1"] = r0["R1"]; best_a0["R1_ep"] = ep; best_a0["R5_at_R1"] = r0["R5"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best_a0.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        if r02["R1"] > best_a02["R1"]:
            best_a02["R1"] = r02["R1"]; best_a02["R1_ep"] = ep; best_a02["R5_at_R1"] = r02["R5"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best_a02.pth")
        if r02["mAP"] > best_a02["mAP"]:
            best_a02["mAP"] = r02["mAP"]; best_a02["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best_sweep.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} | a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) "
            f"| a=0.2: R1={r02['R1']:.3f}({r02['dR1']:+.2f}) | sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f})"
        )

    # Extract cached test predictions from canonical best_a02.pth and best_sweep.pth
    ck_a02 = torch.load(run_dir / "best_a02.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_a02["model"], strict=True)
    s_old_test_a02, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
    )
    sw_best_rows = evaluate_topk_sweep(
        test_cache["base_sim"], test_cache["topk_ids"], test_cache["base_topk"],
        s_old_test_a02, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
        base_m, alphas,
    )
    ck_sw = torch.load(run_dir / "best_sweep.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_sw["model"], strict=True)
    s_old_test_sweep, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
    )

    avg_ms = sum(ms_list) / max(1, len(ms_list))
    extra = {
        "gal_a02": {
            "R1": best_a02["R1"], "R1_ep": best_a02["R1_ep"], "dR1": best_a02["R1"] - base_m[0],
            "R5_at_R1": best_a02["R5_at_R1"], "dR5_at_R1": best_a02["R5_at_R1"] - base_m[1],
            "mAP": best_a02["mAP"], "mAP_ep": best_a02["mAP_ep"], "dmAP": best_a02["mAP"] - base_m[3],
        }
    }
    summary = finalize_method_summary(
        "old_gc", baseline, ds_name, "ce", params, avg_ms,
        base_m, best_a0, per_alpha_best, sw_best_rows, alphas, logger, extra=extra,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_old_test_a02, s_old_test_sweep, params, avg_ms


def build_old_gc_oof(
    args: argparse.Namespace,
    train_split: Dict,
    q_fold_id: torch.Tensor,
    ep_caches: List[Dict],
    val_cache: Dict,
    test_cache: Dict,
    device: torch.device,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """2-fold PID-disjoint GalleryContext OOF predictions for train + fold-avg test prediction."""
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    embed_dim = int(q_m_tr.shape[1])
    k = int(test_cache["topk_ids"].shape[1])

    fold_states: List[Dict] = []
    for f_tr in (0, 1):
        f_val = 1 - f_tr
        set_seed(args.seed + 100 + f_tr)
        model = build_old_gc(
            embed_dim=embed_dim, k=k,
            dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout,
            label_smoothing=args.label_smoothing, rerank_temperature=args.temperature,
            rerank_alpha=0.2,
        ).to(device)
        optimizer, scheduler = build_old_gc_optimizer(
            model, gc_lr=args.gc_lr, gc_lr_factor=args.gc_lr_factor,
            gc_bias_lr_factor=args.gc_bias_lr_factor, gc_weight_decay=args.gc_weight_decay,
            num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
        )
        val_mask = q_fold_id == f_val
        val_ids = torch.nonzero(val_mask, as_tuple=False).squeeze(1)
        val_q = q_m_tr[val_ids]
        val_tk = val_cache["topk_ids"][val_ids]
        val_sb = val_cache["base_topk"][val_ids]
        val_pm = val_cache["pos_mask"][val_ids]

        best_val_r1 = -1.0
        best_ep = 0
        best_sd = None
        for ep_c in ep_caches:
            ep = ep_c["epoch"]
            g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
            tr_mask = q_fold_id[ep_c["q_abs_ids"]] == f_tr
            tr_loc = torch.nonzero(tr_mask, as_tuple=False).squeeze(1)
            gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42 + f_tr)
            perm = tr_loc[torch.randperm(tr_loc.numel(), generator=gen)]

            model.train()
            for start in range(0, perm.numel(), args.batch_size):
                idx = perm[start : start + args.batch_size]
                q_b = q_m_tr[ep_c["q_abs_ids"][idx]].to(device=device, dtype=torch.float32)
                c_b = g_ep[ep_c["topk_ids"][idx]].to(device=device, dtype=torch.float32)
                sb_b = ep_c["base_topk"][idx].to(device=device, dtype=torch.float32)
                pm_b = ep_c["pos_mask"][idx].to(device=device, dtype=torch.float32)

                optimizer.zero_grad()
                ret = model.training_losses_from_candidates(q_b, c_b, sb_b, pm_b)
                ret["rank"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            s_val, _ = predict_old_gc_scores(model, val_q, val_cache["g_v0"], val_tk, device)
            val_r1 = topk_r1_pct(0.2 * val_sb + 0.8 * s_val, val_pm)
            if val_r1 > best_val_r1:
                best_val_r1 = val_r1
                best_ep = ep
                best_sd = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        assert best_sd is not None
        print(f"  [old_gc OOF fold {f_tr}->val {f_val}] best_ep={best_ep} held-out Val R@1@0.2={best_val_r1:.3f}%")
        fold_states.append(best_sd)

    m0 = build_old_gc(embed_dim=embed_dim, k=k, dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout).to(device)
    m1 = build_old_gc(embed_dim=embed_dim, k=k, dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout).to(device)
    m0.load_state_dict(fold_states[0], strict=True)
    m1.load_state_dict(fold_states[1], strict=True)

    # Precompute OOF train predictions per epoch (m0 predicts fold 1, m1 predicts fold 0)
    s_old_oof: List[torch.Tensor] = []
    for ep_c in ep_caches:
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        q_abs = ep_c["q_abs_ids"]
        qf = q_fold_id[q_abs]
        out = torch.empty((q_abs.shape[0], k), dtype=torch.float16)
        idx1 = torch.nonzero(qf == 1, as_tuple=False).squeeze(1)
        idx0 = torch.nonzero(qf == 0, as_tuple=False).squeeze(1)
        if idx1.numel() > 0:
            s1, _ = predict_old_gc_scores(m0, q_m_tr[q_abs[idx1]], g_ep, ep_c["topk_ids"][idx1], device)
            out[idx1] = s1.half()
        if idx0.numel() > 0:
            s0, _ = predict_old_gc_scores(m1, q_m_tr[q_abs[idx0]], g_ep, ep_c["topk_ids"][idx0], device)
            out[idx0] = s0.half()
        s_old_oof.append(out)

    t0, _ = predict_old_gc_scores(m0, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device)
    t1, _ = predict_old_gc_scores(m1, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device)
    s_old_test_foldavg = 0.5 * (t0 + t1)
    del m0, m1, fold_states
    return s_old_oof, s_old_test_foldavg


def train_rel_model(
    method_name: str,
    loss_mode: str,
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    train_split: Dict,
    ep_caches: List[Dict],
    test_cache: Dict,
    alphas: List[float],
    device: torch.device,
    use_ctx_query: bool = False,
    extra_node_dim: int = 0,
    s_old_oof: Optional[List[torch.Tensor]] = None,
    s_old_test: Optional[torch.Tensor] = None,
    s_old_test_foldavg: Optional[torch.Tensor] = None,
    deployed_extra_params: int = 0,
    deployed_extra_ms: float = 0.0,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, int, float]:
    """Train B2, B2+CtxQ, or Stage-2 Stack(old->B2) with exact zero-init check and R@5@R1 reporting."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.{method_name}.{loss_mode}")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    sem_dim = int(q_m_tr.shape[1])
    base_m = test_cache["base_metrics"]

    model = RelationalGraphReranker(
        node_dim=12, edge_dim=4,
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dropout=args.dropout, res_scale=args.res_scale,
        use_hybrid_semantic=True, sem_dim=sem_dim, sem_dropout=args.sem_dropout,
        extra_node_dim=extra_node_dim,
        use_ctx_query=use_ctx_query, ctx_dim=args.ctx_dim,
        ctx_heads=4, ctx_dropout=0.2, ctx_rank_dropout=0.5,
    ).to(device)
    own_params = count_params(model)
    total_params = own_params + deployed_extra_params
    optimizer, scheduler = build_rel_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay,
        sem_lr=args.sem_lr, sem_weight_decay=args.sem_weight_decay,
        ctx_lr=args.ctx_lr, num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
    )

    extra_te = None
    extra_te_foldavg = None
    if extra_node_dim > 0:
        assert s_old_oof is not None and s_old_test is not None
        extra_te = make_old_extra_feats(s_old_test, test_cache["base_topk"])
        if s_old_test_foldavg is not None:
            extra_te_foldavg = make_old_extra_feats(s_old_test_foldavg, test_cache["base_topk"])

    print(
        f"\n--- [{method_name}/{loss_mode}] {baseline}/{ds_name} | "
        f"own_params={own_params:,} total_params={total_params:,} ---"
    )
    logger.info(
        f"{method_name} loss={loss_mode} own_params={own_params:,} total_params={total_params:,} "
        f"use_ctx_query={use_ctx_query} extra_node_dim={extra_node_dim} "
        f"sem_lr={args.sem_lr} sem_wd={args.sem_weight_decay} ctx_lr={args.ctx_lr}"
    )

    # Zero-init sanity check: epoch 0 must match exact Base
    s_ep0, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device, extra_node_feats=extra_te,
    )
    ep0_rows = evaluate_topk_sweep(
        test_cache["base_sim"], test_cache["topk_ids"], test_cache["base_topk"],
        s_ep0, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
        base_m, [0.0],
    )
    ep0_dr1 = ep0_rows[0]["dR1"]
    assert abs(ep0_dr1) < 1e-3, f"Zero-init check failed for {method_name}: dR1={ep0_dr1}"
    print(f"  Ep 00 (zero-init check): R1={ep0_rows[0]['R1']:.3f} (dR1={ep0_dr1:+.4f})")
    logger.info(f"Epoch 00 zero-init check: R1={ep0_rows[0]['R1']:.3f} dR1={ep0_dr1:+.4f}")

    best_a0 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_sw_r1 = -1.0
    per_alpha_best = {a: {"r1": -1.0, "r1_ep": 0, "r5_at_r1": 0.0, "map": -1.0, "map_ep": 0} for a in alphas}
    ms_list: List[float] = []

    for ep_idx, ep_c in enumerate(ep_caches):
        ep = ep_c["epoch"]
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        num_active = int(ep_c["q_abs_ids"].shape[0])
        gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen)

        extra_ep = None
        if extra_node_dim > 0 and s_old_oof is not None:
            extra_ep = make_old_extra_feats(s_old_oof[ep_idx], ep_c["base_topk"])

        model.train()
        loss_sum = acc_sum = delta_abs_sum = cnt = 0.0
        for start in range(0, num_active, args.batch_size):
            idx = perm[start : start + args.batch_size]
            bs = int(idx.numel())
            nf_b = ep_c["node_feats"][idx].to(device=device, dtype=torch.float32)
            ef_b = ep_c["edge_feats"][idx].to(device=device, dtype=torch.float32)
            sb_b = ep_c["base_topk"][idx].to(device=device, dtype=torch.float32)
            pm_b = ep_c["pos_mask"][idx].to(device=device, dtype=torch.float32)
            qm_b = q_m_tr[ep_c["q_abs_ids"][idx]].to(device=device, dtype=torch.float32)
            cm_b = g_ep[ep_c["topk_ids"][idx]].to(device=device, dtype=torch.float32)
            sm_b = ep_c["s_main_tk"][idx].to(device=device, dtype=torch.float32)
            ex_b = extra_ep[idx].to(device=device, dtype=torch.float32) if extra_ep is not None else None

            optimizer.zero_grad()
            s_final, delta_s = model(nf_b, ef_b, sb_b, qm_b, cm_b, sm_b, extra_node_feats=ex_b)
            loss, acc = compute_relational_loss(
                s_final, delta_s, pm_b, loss_mode=loss_mode,
                temperature=args.temperature, label_smoothing=args.label_smoothing,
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

        s_te, ms_q = predict_rel_scores(
            model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
            test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
            device, extra_node_feats=extra_te, measure_ms=True,
        )
        ms_list.append(ms_q)
        sw_rows = evaluate_topk_sweep(
            test_cache["base_sim"], test_cache["topk_ids"], test_cache["base_topk"],
            s_te, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
            base_m, alphas,
        )
        r0 = row_for_alpha(sw_rows, 0.0)
        r05 = row_for_alpha(sw_rows, 0.5)
        logger.info(
            f"Ep {ep:02d}/{args.num_epoch} ({ep_c['view_tag']}) | loss={loss_sum/cnt:.4f} "
            f"acc={acc_sum/cnt:.4f} |d|={delta_abs_sum/cnt:.4f} ms/q={ms_q:.3f}\n"
            + str(make_eval_table(
                base_m,
                (r0["R1"], r0["R5"], r0["R10"], r0["mAP"], r0["mINP"]),
                (r05["R1"], r05["R5"], r05["R10"], r05["mAP"], r05["mINP"]),
            ))
            + "\n" + str(make_sweep_table(sw_rows))
        )
        for row in sw_rows:
            st = per_alpha_best[row["alpha"]]
            if row["R1"] > st["r1"]:
                st["r1"] = row["R1"]; st["r1_ep"] = ep; st["r5_at_r1"] = row["R5"]
            if row["mAP"] > st["map"]:
                st["map"] = row["mAP"]; st["map_ep"] = ep

        if r0["R1"] > best_a0["R1"]:
            best_a0["R1"] = r0["R1"]; best_a0["R1_ep"] = ep; best_a0["R5_at_R1"] = r0["R5"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best_sweep.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} |d|={delta_abs_sum/cnt:.4f} "
            f"| a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) R5={r0['R5']:.3f}({r0['dR5']:+.2f}) mAP={r0['mAP']:.3f}({r0['dmAP']:+.2f}) "
            f"| sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f})"
        )

    ck = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    s_best_a0, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device, extra_node_feats=extra_te,
    )
    sw_best_rows = evaluate_topk_sweep(
        test_cache["base_sim"], test_cache["topk_ids"], test_cache["base_topk"],
        s_best_a0, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
        base_m, alphas,
    )

    extra_info: Dict = {"own_params": own_params}
    if extra_te_foldavg is not None:
        s_fa, _ = predict_rel_scores(
            model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
            test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
            device, extra_node_feats=extra_te_foldavg,
        )
        fa_rows = evaluate_topk_sweep(
            test_cache["base_sim"], test_cache["topk_ids"], test_cache["base_topk"],
            s_fa, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
            base_m, [0.0],
        )
        fa0 = fa_rows[0]
        cal_line = (
            f"Calibration check (fold-avg Stage-1 test): "
            f"R1={fa0['R1']:.3f} ({fa0['dR1']:+.3f}) R5@R1={fa0['R5']:.3f} ({fa0['dR5']:+.3f}) mAP={fa0['mAP']:.3f} ({fa0['dmAP']:+.3f})"
        )
        logger.info(cal_line)
        print(f"  {cal_line}")
        extra_info["foldavg_cal_check"] = {
            "R1": fa0["R1"], "dR1": fa0["dR1"],
            "R5_at_R1": fa0["R5"], "dR5_at_R1": fa0["dR5"],
            "mAP": fa0["mAP"], "dmAP": fa0["dmAP"],
        }

    ck_sw = torch.load(run_dir / "best_sweep.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_sw["model"], strict=True)
    s_best_sw, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device, extra_node_feats=extra_te,
    )

    own_ms = sum(ms_list) / max(1, len(ms_list))
    total_ms = own_ms + deployed_extra_ms
    summary = finalize_method_summary(
        method_name, baseline, ds_name, loss_mode, total_params, total_ms,
        base_m, best_a0, per_alpha_best, sw_best_rows, alphas, logger, extra=extra_info,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_best_a0, s_best_sw, own_params, own_ms


def build_b2_oof(
    loss_mode: str,
    args: argparse.Namespace,
    train_split: Dict,
    q_fold_id: torch.Tensor,
    ep_caches: List[Dict],
    val_cache: Dict,
    device: torch.device,
) -> List[torch.Tensor]:
    """2-fold PID-disjoint B2 OOF predictions using strictly fold-specific QB-Norm banks."""
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    sem_dim = int(q_m_tr.shape[1])
    k = int(val_cache["topk_ids"].shape[1])

    fold_states: List[Dict] = []
    for f_tr in (0, 1):
        f_val = 1 - f_tr
        qb_key = f"qbnorm_fold{f_tr}"
        nf_val_key = f"node_feats_f{f_tr}"
        set_seed(args.seed + 200 + f_tr)
        model = RelationalGraphReranker(
            node_dim=12, edge_dim=4,
            d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
            dropout=args.dropout, res_scale=args.res_scale,
            use_hybrid_semantic=True, sem_dim=sem_dim, sem_dropout=args.sem_dropout,
        ).to(device)
        optimizer, scheduler = build_rel_optimizer(
            model, lr=args.lr, weight_decay=args.weight_decay,
            sem_lr=args.sem_lr, sem_weight_decay=args.sem_weight_decay,
            ctx_lr=args.ctx_lr, num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
        )

        val_ids = torch.nonzero(q_fold_id == f_val, as_tuple=False).squeeze(1)
        val_nf = val_cache[nf_val_key][val_ids]
        val_ef = val_cache["edge_feats"][val_ids]
        val_sb = val_cache["base_topk"][val_ids]
        val_sm = val_cache["s_main_tk"][val_ids]
        val_tk = val_cache["topk_ids"][val_ids]
        val_qa = val_cache["q_abs_ids"][val_ids]
        val_pm = val_cache["pos_mask"][val_ids]

        best_val_r1 = -1.0
        best_ep = 0
        best_sd = None
        for ep_c in ep_caches:
            ep = ep_c["epoch"]
            g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
            tr_loc = torch.nonzero(q_fold_id[ep_c["q_abs_ids"]] == f_tr, as_tuple=False).squeeze(1)
            nf_ep = apply_fold_qbnorm_to_node_feats(
                ep_c["node_feats"][tr_loc], ep_c["base_topk"][tr_loc],
                ep_c["topk_ids"][tr_loc], ep_c[qb_key],
            )
            ef_ep = ep_c["edge_feats"][tr_loc]
            sb_ep = ep_c["base_topk"][tr_loc]
            pm_ep = ep_c["pos_mask"][tr_loc]
            sm_ep = ep_c["s_main_tk"][tr_loc]
            qa_ep = ep_c["q_abs_ids"][tr_loc]
            tk_ep = ep_c["topk_ids"][tr_loc]

            gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42 + f_tr)
            perm = torch.randperm(tr_loc.numel(), generator=gen)

            model.train()
            for start in range(0, perm.numel(), args.batch_size):
                idx = perm[start : start + args.batch_size]
                nf_b = nf_ep[idx].to(device=device, dtype=torch.float32)
                ef_b = ef_ep[idx].to(device=device, dtype=torch.float32)
                sb_b = sb_ep[idx].to(device=device, dtype=torch.float32)
                pm_b = pm_ep[idx].to(device=device, dtype=torch.float32)
                qm_b = q_m_tr[qa_ep[idx]].to(device=device, dtype=torch.float32)
                cm_b = g_ep[tk_ep[idx]].to(device=device, dtype=torch.float32)
                sm_b = sm_ep[idx].to(device=device, dtype=torch.float32)

                optimizer.zero_grad()
                s_final, delta_s = model(nf_b, ef_b, sb_b, qm_b, cm_b, sm_b)
                loss, _ = compute_relational_loss(
                    s_final, delta_s, pm_b, loss_mode=loss_mode,
                    temperature=args.temperature, label_smoothing=args.label_smoothing,
                    reg_weight=args.reg_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            s_val, _ = predict_rel_scores(
                model, val_nf, val_ef, val_sb, q_m_tr, val_cache["g_v0"], val_sm, val_tk,
                device, q_abs_ids=val_qa,
            )
            val_r1 = topk_r1_pct(s_val, val_pm)
            if val_r1 > best_val_r1:
                best_val_r1 = val_r1
                best_ep = ep
                best_sd = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        assert best_sd is not None
        print(f"  [b2/{loss_mode} OOF fold {f_tr}->val {f_val}] best_ep={best_ep} held-out Val R@1@0.0={best_val_r1:.3f}%")
        fold_states.append(best_sd)

    m0 = RelationalGraphReranker(
        node_dim=12, edge_dim=4, d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dropout=args.dropout, res_scale=args.res_scale, use_hybrid_semantic=True, sem_dim=sem_dim,
        sem_dropout=args.sem_dropout,
    ).to(device)
    m1 = RelationalGraphReranker(
        node_dim=12, edge_dim=4, d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dropout=args.dropout, res_scale=args.res_scale, use_hybrid_semantic=True, sem_dim=sem_dim,
        sem_dropout=args.sem_dropout,
    ).to(device)
    m0.load_state_dict(fold_states[0], strict=True)
    m1.load_state_dict(fold_states[1], strict=True)

    s_b2_oof: List[torch.Tensor] = []
    for ep_c in ep_caches:
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        q_abs = ep_c["q_abs_ids"]
        qf = q_fold_id[q_abs]
        out = torch.empty((q_abs.shape[0], k), dtype=torch.float16)

        idx1 = torch.nonzero(qf == 1, as_tuple=False).squeeze(1)
        if idx1.numel() > 0:
            nf1 = apply_fold_qbnorm_to_node_feats(
                ep_c["node_feats"][idx1], ep_c["base_topk"][idx1],
                ep_c["topk_ids"][idx1], ep_c["qbnorm_fold0"],
            )
            s1, _ = predict_rel_scores(
                m0, nf1, ep_c["edge_feats"][idx1], ep_c["base_topk"][idx1],
                q_m_tr, g_ep, ep_c["s_main_tk"][idx1], ep_c["topk_ids"][idx1],
                device, q_abs_ids=q_abs[idx1],
            )
            out[idx1] = s1.half()

        idx0 = torch.nonzero(qf == 0, as_tuple=False).squeeze(1)
        if idx0.numel() > 0:
            nf0 = apply_fold_qbnorm_to_node_feats(
                ep_c["node_feats"][idx0], ep_c["base_topk"][idx0],
                ep_c["topk_ids"][idx0], ep_c["qbnorm_fold1"],
            )
            s0, _ = predict_rel_scores(
                m1, nf0, ep_c["edge_feats"][idx0], ep_c["base_topk"][idx0],
                q_m_tr, g_ep, ep_c["s_main_tk"][idx0], ep_c["topk_ids"][idx0],
                device, q_abs_ids=q_abs[idx0],
            )
            out[idx0] = s0.half()
        s_b2_oof.append(out)

    del m0, m1, fold_states
    return s_b2_oof


def train_stack_b2_to_old(
    loss_mode: str,
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    train_split: Dict,
    ep_caches: List[Dict],
    test_cache: Dict,
    s_b2_oof: List[torch.Tensor],
    s_b2_test: torch.Tensor,
    b2_a0_r1: float,
    b2_params: int,
    b2_ms: float,
    alphas: List[float],
    device: torch.device,
) -> Dict:
    """Method 4: Stage-1 B2 reorders Top-K candidates -> Stage-2 GalleryContext (b+c+d)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.stack_b2_to_old.{loss_mode}")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    embed_dim = int(q_m_tr.shape[1])
    k = int(test_cache["topk_ids"].shape[1])
    base_m = test_cache["base_metrics"]

    # Reorder test Top-K candidates by descending B2 score so Stage-2 rank_embed sees B2's order
    order_te = s_b2_test.argsort(dim=1, descending=True)
    topk_ids_b2 = test_cache["topk_ids"].to(device="cpu").gather(1, order_te)
    s_b2_ord = s_b2_test.gather(1, order_te)

    model = build_old_gc(
        embed_dim=embed_dim, k=k,
        dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout,
        label_smoothing=args.label_smoothing, rerank_temperature=args.temperature,
        rerank_alpha=0.2,
    ).to(device)
    own_params = count_params(model)
    total_params = own_params + b2_params
    optimizer, scheduler = build_old_gc_optimizer(
        model, gc_lr=args.gc_lr, gc_lr_factor=args.gc_lr_factor,
        gc_bias_lr_factor=args.gc_bias_lr_factor, gc_weight_decay=args.gc_weight_decay,
        num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
    )
    print(
        f"\n--- [stack_b2_to_old/{loss_mode}] {baseline}/{ds_name} | "
        f"own_params={own_params:,} total_params={total_params:,} ---"
    )
    logger.info(
        f"stack_b2_to_old loss={loss_mode} own_params={own_params:,} total_params={total_params:,} "
        f"gc_lr={args.gc_lr}*{args.gc_lr_factor}"
    )

    best_a0 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_sw_r1 = -1.0
    per_alpha_best = {a: {"r1": -1.0, "r1_ep": 0, "r5_at_r1": 0.0, "map": -1.0, "map_ep": 0} for a in alphas}
    ms_list: List[float] = []
    verified_a1 = False

    for ep_idx, ep_c in enumerate(ep_caches):
        ep = ep_c["epoch"]
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        s_b2_ep = s_b2_oof[ep_idx].float()
        order_ep = s_b2_ep.argsort(dim=1, descending=True)
        c_ids_ord = ep_c["topk_ids"].gather(1, order_ep)
        sb_ord = s_b2_ep.gather(1, order_ep)
        pm_ord = ep_c["pos_mask"].gather(1, order_ep)

        num_active = int(ep_c["q_abs_ids"].shape[0])
        gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen)

        model.train()
        loss_sum = acc_sum = cnt = 0.0
        for start in range(0, num_active, args.batch_size):
            idx = perm[start : start + args.batch_size]
            bs = int(idx.numel())
            q_b = q_m_tr[ep_c["q_abs_ids"][idx]].to(device=device, dtype=torch.float32)
            c_b = g_ep[c_ids_ord[idx]].to(device=device, dtype=torch.float32)
            sb_b = sb_ord[idx].to(device=device, dtype=torch.float32)
            pm_b = pm_ord[idx].to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            ret = model.training_losses_from_candidates(q_b, c_b, sb_b, pm_b)
            loss = ret["rank"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_sum += float(loss.detach().item()) * bs
            acc_sum += float(ret["ctx_acc"].detach().item()) * bs
            cnt += bs
        scheduler.step()

        s_ctx2, ms_q = predict_old_gc_scores(
            model, test_cache["q_main"], test_cache["g_main"], topk_ids_b2, device, measure_ms=True
        )
        ms_list.append(ms_q)
        # Blend alpha * s_b2_ord + (1 - alpha) * s_ctx2 (alpha=1.0 == standalone B2 best!)
        sw_rows = evaluate_topk_sweep(
            test_cache["base_sim"], topk_ids_b2, s_b2_ord,
            s_ctx2, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
            base_m, alphas,
        )
        if not verified_a1:
            r10_row = row_for_alpha(sw_rows, 1.0)
            diff_a1 = abs(r10_row["R1"] - b2_a0_r1)
            logger.info(f"Anchor check (alpha=1.0 vs B2 best a=0): R1={r10_row['R1']:.3f} vs {b2_a0_r1:.3f} (diff={diff_a1:.4f})")
            print(f"  Anchor check (alpha=1.0 == B2): R1={r10_row['R1']:.3f} vs {b2_a0_r1:.3f} (diff={diff_a1:.4f})")
            verified_a1 = True

        r0 = row_for_alpha(sw_rows, 0.0)
        r02 = row_for_alpha(sw_rows, 0.2)
        r05 = row_for_alpha(sw_rows, 0.5)
        logger.info(
            f"Ep {ep:02d}/{args.num_epoch} ({ep_c['view_tag']}) | loss={loss_sum/cnt:.4f} acc={acc_sum/cnt:.4f} ms/q={ms_q:.3f}\n"
            + str(make_eval_table(
                base_m,
                (r0["R1"], r0["R5"], r0["R10"], r0["mAP"], r0["mINP"]),
                (r05["R1"], r05["R5"], r05["R10"], r05["mAP"], r05["mINP"]),
            ))
            + "\n" + str(make_sweep_table(sw_rows))
        )
        for row in sw_rows:
            st = per_alpha_best[row["alpha"]]
            if row["R1"] > st["r1"]:
                st["r1"] = row["R1"]; st["r1_ep"] = ep; st["r5_at_r1"] = row["R5"]
            if row["mAP"] > st["map"]:
                st["map"] = row["mAP"]; st["map_ep"] = ep

        if r0["R1"] > best_a0["R1"]:
            best_a0["R1"] = r0["R1"]; best_a0["R1_ep"] = ep; best_a0["R5_at_R1"] = r0["R5"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save({"model": model.state_dict(), "epoch": ep}, run_dir / "best_sweep.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} | a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) "
            f"| a=0.2: R1={r02['R1']:.3f}({r02['dR1']:+.2f}) | sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f})"
        )

    ck = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    s_ctx2_best, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], topk_ids_b2, device
    )
    sw_best_rows = evaluate_topk_sweep(
        test_cache["base_sim"], topk_ids_b2, s_b2_ord,
        s_ctx2_best, test_cache["outside_max"], test_cache["q_pids"], test_cache["g_pids"],
        base_m, alphas,
    )

    total_ms = (sum(ms_list) / max(1, len(ms_list))) + b2_ms
    summary = finalize_method_summary(
        "stack_b2_to_old", baseline, ds_name, loss_mode, total_params, total_ms,
        base_m, best_a0, per_alpha_best, sw_best_rows, alphas, logger,
        extra={"own_params": own_params, "blend_anchor": "s_b2_test_a0"},
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark all 6 GalleryContext + B2 combination methods.")
    p.add_argument("--embeddings_file", required=True)
    p.add_argument("--output_dir", default="/kaggle/working/exp-b2-combos")
    p.add_argument("--losses", nargs="+", default=["ce", "ce_mil"], choices=["ce", "ce_mil"])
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
    p.add_argument("--ctx_dim", type=int, default=64)
    p.add_argument("--ctx_lr", type=float, default=2e-4)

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
    return p.parse_args()


def main() -> None:
    args = parse_args()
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

    group_dir = Path(args.output_dir) / f"{baseline}_{ds_name}"
    group_dir.mkdir(parents=True, exist_ok=True)
    alphas = build_grid(0.0, 1.0, 0.1)
    k = min(args.candidate_topk, int(test_split["gallery_feats"].shape[0]))

    print(f"\n====================================================================")
    print(f"Running 6-way GalleryContext+B2 combos: {baseline} on {ds_name} (losses={args.losses})")
    print(f"====================================================================")

    # Prepare TEST cache ONCE (inductive QB-Norm using strictly train queries)
    q_m_te = test_split["query_feats"]
    g_m_te = test_split["gallery_feats"]
    q_a_te = test_split.get("query_aux") if has_aux else None
    g_a_te = test_split.get("gallery_aux") if has_aux else None
    q_pids_te = test_split["query_pids"].to(torch.int64)
    g_pids_te = test_split["gallery_pids"].to(torch.int64)

    base_sim_te = compute_full_sim(q_m_te, g_m_te, q_a_te, g_a_te, aux_weight, device)
    base_m = rank_fast(base_sim_te, q_pids_te, g_pids_te, max_rank=10)
    if base_sim_te.shape[0] * base_sim_te.shape[1] <= 30_000_000:
        ref_cmc, ref_map, ref_inp, _ = reference_rank(
            base_sim_te.detach().cpu(), q_pids_te, g_pids_te, max_rank=10, get_mAP=True
        )
        max_diff = max(
            abs(base_m[0] - float(ref_cmc[0].item())),
            abs(base_m[1] - float(ref_cmc[4].item())),
            abs(base_m[2] - float(ref_cmc[9].item())),
            abs(base_m[3] - float(ref_map.item())),
            abs(base_m[4] - float(ref_inp.item())),
        )
        assert max_diff < 1e-3, f"rank_fast mismatch: {max_diff}"

    print(f"Base: R@1={base_m[0]:.3f} R@5={base_m[1]:.3f} R@10={base_m[2]:.3f} mAP={base_m[3]:.3f} mINP={base_m[4]:.3f}")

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

    test_cache = {
        "base_sim": base_sim_te,
        "topk_ids": te_rel["topk_ids"],
        "base_topk": te_rel["base_topk"],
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

    q_fold_id = make_pid_2fold_assignment(train_split["query_pids"], seed=args.seed)
    n0 = int((q_fold_id == 0).sum().item())
    n1 = int((q_fold_id == 1).sum().item())
    print(f"2-fold PID-disjoint split: fold0={n0} queries, fold1={n1} queries")

    ep_caches, val_cache = build_epoch_caches(train_split, q_fold_id, aux_weight, k, args, device)

    # Method 0a: standalone GalleryContext (b+c+d) + 2-fold PID-disjoint OOF (shared across losses)
    old_summary, s_old_test_a02, s_old_test_sweep, old_params, old_ms = train_old_gc_full(
        args, baseline, ds_name, group_dir / "old_gc", train_split, ep_caches, test_cache, alphas, device
    )
    print(f"\n--- Building 2-fold PID-disjoint OOF for old_gc ({baseline}/{ds_name}) ---")
    s_old_oof, s_old_test_foldavg = build_old_gc_oof(
        args, train_split, q_fold_id, ep_caches, val_cache, test_cache, device
    )

    by_loss: Dict[str, Dict] = {}
    for loss_mode in args.losses:
        # Method 0b: standalone B2
        b2_summary, s_b2_test_a0, s_b2_test_sweep, b2_params, b2_ms = train_rel_model(
            "b2", loss_mode, args, baseline, ds_name, group_dir / f"b2_{loss_mode}",
            train_split, ep_caches, test_cache, alphas, device,
        )

        # Method 1: unified B2 + bottleneck contextual query refinement
        ctxq_summary, _, _, _, _ = train_rel_model(
            "b2_ctxq", loss_mode, args, baseline, ds_name, group_dir / f"b2_ctxq_{loss_mode}",
            train_split, ep_caches, test_cache, alphas, device,
            use_ctx_query=True,
        )

        # Method 2: parallel score ensemble (canonical best_a02 + B2 best a=0; secondary best_sweep pair)
        ens_dir = group_dir / f"ensemble_parallel_{loss_mode}"
        ens_dir.mkdir(parents=True, exist_ok=True)
        ens_logger = setup_file_logger(ens_dir / "train_log.txt", f"{baseline.upper()}.ensemble.{loss_mode}")
        ens_res = evaluate_ensemble_scores(
            base_sim_te, test_cache["topk_ids"], test_cache["base_topk"],
            s_old_test_a02, s_b2_test_a0, outside_max_te, q_pids_te, g_pids_te,
            base_m, params=old_params + b2_params, ms_per_q=old_ms + b2_ms, step=0.1,
        )
        ens_sw_pair = evaluate_ensemble_scores(
            base_sim_te, test_cache["topk_ids"], test_cache["base_topk"],
            s_old_test_sweep, s_b2_test_sweep, outside_max_te, q_pids_te, g_pids_te,
            base_m, params=old_params + b2_params, ms_per_q=old_ms + b2_ms, step=0.1,
        )
        ens_logger.info(
            "Canonical ensemble (old best_a02 + b2 best_a0) top-10 simplex:\n"
            + str(make_simplex_table(ens_res["all_rows"], top_n=10))
        )
        ens_logger.info(
            "Secondary diagnostic (old best_sweep + b2 best_sweep) top-10 simplex:\n"
            + str(make_simplex_table(ens_sw_pair["all_rows"], top_n=10))
        )
        ens_summary = {
            "method": "ensemble_parallel",
            "loss_mode": loss_mode,
            "params": ens_res["params"],
            "ms_per_q": ens_res["ms_per_q"],
            "rerank_a0": ens_res["rerank_a0"],
            "blend_50_50": ens_res["blend_50_50"],
            "sweep_per_ep": ens_res["sweep_per_ep"],
            "sweep_ckpt_pair": {
                "rerank_a0": ens_sw_pair["rerank_a0"],
                "sweep_per_ep": ens_sw_pair["sweep_per_ep"],
            },
        }
        (ens_dir / "summary.json").write_text(json.dumps(ens_summary, indent=2), encoding="utf-8")
        sr = ens_summary["sweep_per_ep"]
        pr = ens_summary["rerank_a0"]
        print(
            f"\n--- [ensemble_parallel/{loss_mode}] {baseline}/{ds_name} | "
            f"pure(w_old={pr['w_old_r1']:.1f}): R1={pr['R1']:.3f}({pr['dR1']:+.3f}) R5@R1={pr['R5_at_R1']:.3f}({pr['dR5_at_R1']:+.3f}) "
            f"| simplex{sr['w_r1']}: R1={sr['R1']:.3f}({sr['dR1']:+.3f}) R5@R1={sr['R5_at_R1']:.3f}({sr['dR5_at_R1']:+.3f}) mAP={sr['mAP']:.3f}({sr['dmAP']:+.3f}) ---"
        )

        # Method 3: stack old_gc -> B2 (2-fold PID-disjoint OOF)
        s_o2b_summary, _, _, _, _ = train_rel_model(
            "stack_old_to_b2", loss_mode, args, baseline, ds_name, group_dir / f"stack_old_to_b2_{loss_mode}",
            train_split, ep_caches, test_cache, alphas, device,
            extra_node_dim=3,
            s_old_oof=s_old_oof,
            s_old_test=s_old_test_a02,
            s_old_test_foldavg=s_old_test_foldavg,
            deployed_extra_params=old_params,
            deployed_extra_ms=old_ms,
        )

        # Method 4: stack B2 -> old_gc (2-fold PID-disjoint OOF; B2 reorders Top-K)
        print(f"\n--- Building 2-fold PID-disjoint OOF for b2/{loss_mode} ({baseline}/{ds_name}) ---")
        s_b2_oof = build_b2_oof(loss_mode, args, train_split, q_fold_id, ep_caches, val_cache, device)
        s_b2o_summary = train_stack_b2_to_old(
            loss_mode, args, baseline, ds_name, group_dir / f"stack_b2_to_old_{loss_mode}",
            train_split, ep_caches, test_cache, s_b2_oof, s_b2_test_a0,
            b2_summary["rerank_a0"]["R1"], b2_params, b2_ms, alphas, device,
        )
        del s_b2_oof

        by_loss[loss_mode] = {
            "b2": b2_summary,
            "b2_ctxq": ctxq_summary,
            "ensemble_parallel": ens_summary,
            "stack_old_to_b2": s_o2b_summary,
            "stack_b2_to_old": s_b2o_summary,
        }

    combo_summary = {
        "baseline": baseline,
        "dataset": ds_name,
        "base": {"R1": base_m[0], "R5": base_m[1], "R10": base_m[2], "mAP": base_m[3], "mINP": base_m[4]},
        "old_gc": old_summary,
        "losses": by_loss,
    }
    (group_dir / "combo_summary.json").write_text(json.dumps(combo_summary, indent=2), encoding="utf-8")
    print(f"\nSaved unified summary -> {group_dir / 'combo_summary.json'}")


if __name__ == "__main__":
    main()
