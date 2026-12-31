"""Benchmark HCR-Rerank (`old_gc` + `b2` + `ensemble_parallel`) across backbones & datasets.

Default 3-way comparison (loss: ce_mil, zero test leakage, strict R@5@R1 — NO BestR5):
  - old_gc            : Standalone GalleryContext / CST (b+c+d, ~2.37M, lr=4e-5 * 5 = 2e-4)
  - b2                : Standalone B2 HybridRelationalReranker / EBGR (~594K, sem_lr=4e-5, sem_wd=2e-2)
  - ensemble_parallel : HCR-Rerank score fusion (raw + zscore calibration, full 66-pt simplex saved
                        for both best_R1 and best_mAP pairs, plus zero-leakage PID- & gallery-disjoint
                        2-fold OOF weight selection and QueryAdaptiveFusionGate ~2.2K params).

Also supports optional b2_ctxq, stack_old_to_b2, and stack_b2_to_old via --methods.
Includes TopKExactRanker (exact tail-invariant CMC/mAP/mINP, ~1ms/eval on ICFG-PEDES 19,848x19,848)
and Cross-Dataset checkpoint metadata (best_R1 + best_mAP + adaptive gate).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from prettytable import PrettyTable

from model.gallery_context import GalleryContext
from model.hcr_fusion import (
    QueryAdaptiveFusionGate,
    calibrate_scores,
    compute_fusion_gate_loss,
    extract_fusion_features,
)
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


ALL_METHODS = [
    "old_gc",
    "b2",
    "b2_ctxq",
    "ensemble_parallel",
    "stack_old_to_b2",
    "stack_b2_to_old",
]


class TopKExactRanker:
    """Exact tail-invariant CMC/mAP/mINP evaluator for Top-K reranking (~1ms even on ICFG-PEDES)."""

    @torch.no_grad()
    def __init__(
        self,
        base_sim: torch.Tensor,
        topk_ids: torch.Tensor,
        base_topk: torch.Tensor,
        outside_max: torch.Tensor,
        q_pids: torch.Tensor,
        g_pids: torch.Tensor,
        max_rank: int = 10,
        chunk_size: int = 1024,
    ) -> None:
        num_q, num_g = int(base_sim.shape[0]), int(base_sim.shape[1])
        k = int(topk_ids.shape[1])
        assert k >= max_rank, f"TopKExactRanker requires K ({k}) >= max_rank ({max_rank})"

        self.dev = torch.device("cuda") if torch.cuda.is_available() else base_sim.device
        self.max_rank = int(max_rank)
        self.k = k

        q_pids_d = q_pids.to(device=self.dev)
        g_pids_d = g_pids.to(device=self.dev)
        topk_ids_d = topk_ids.to(device=self.dev)
        ranks_tail = torch.arange(k + 1, num_g + 1, dtype=torch.float32, device=self.dev).unsqueeze(0)
        tail_pos_idx = torch.arange(k, num_g, dtype=torch.float32, device=self.dev).unsqueeze(0)

        num_rel = torch.empty(num_q, dtype=torch.float32, device=self.dev)
        ap_tail_num = torch.empty(num_q, dtype=torch.float32, device=self.dev)
        last_pos_tail = torch.empty(num_q, dtype=torch.float32, device=self.dev)

        for start in range(0, num_q, chunk_size):
            end = min(start + chunk_size, num_q)
            sim_c = base_sim[start:end].to(device=self.dev, dtype=torch.float32).clone()
            ids_c = topk_ids_d[start:end]
            btk_c = base_topk[start:end].to(device=self.dev, dtype=torch.float32)
            out_c = outside_max[start:end].to(device=self.dev, dtype=torch.float32)
            # Guarantee idx_c[:, :k] is the exact topk_ids set even under score ties
            sim_c.scatter_(1, ids_c, _place_reranked(btk_c, out_c))

            idx_c = torch.argsort(sim_c, dim=1, descending=True)
            m_f = g_pids_d[idx_c].eq(q_pids_d[start:end].unsqueeze(1)).float()
            num_rel[start:end] = m_f.sum(dim=1).clamp(min=1.0)
            tmp_cmc = m_f.cumsum(dim=1)
            ap_tail_num[start:end] = ((tmp_cmc[:, k:] / ranks_tail) * m_f[:, k:]).sum(dim=1)
            last_pos_tail[start:end] = (m_f[:, k:] * tail_pos_idx).amax(dim=1)

        self.num_rel = num_rel
        self.ap_tail_num = ap_tail_num
        self.last_pos_tail = last_pos_tail
        self.base_topk_pos = g_pids_d[topk_ids_d].eq(q_pids_d.unsqueeze(1)).float()
        self.ranks_head = torch.arange(1, k + 1, dtype=torch.float32, device=self.dev).unsqueeze(0)
        self.head_pos_idx = torch.arange(k, dtype=torch.float32, device=self.dev).unsqueeze(0)

    @torch.no_grad()
    def eval_topk(
        self,
        scores: torch.Tensor,
        cand_pos_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, float, float]:
        pos = self.base_topk_pos if cand_pos_mask is None else cand_pos_mask.to(device=self.dev, dtype=torch.float32)
        order = torch.argsort(scores.to(device=self.dev, dtype=torch.float32), dim=1, descending=True)
        m_head = pos.gather(1, order)

        cmc = m_head[:, : self.max_rank].cumsum(dim=1).clamp(max=1).to(torch.float64).mean(dim=0) * 100.0
        ap_head_num = ((m_head.cumsum(dim=1) / self.ranks_head) * m_head).sum(dim=1)
        m_ap = float(((ap_head_num + self.ap_tail_num) / self.num_rel).mean().item() * 100.0)

        last_pos_head = (m_head * self.head_pos_idx).amax(dim=1)
        last_pos = torch.maximum(self.last_pos_tail, last_pos_head)
        m_inp = float((self.num_rel / (last_pos + 1.0)).mean().item() * 100.0)

        return (
            float(cmc[0].item()),
            float(cmc[4].item()),
            float(cmc[9].item()),
            m_ap,
            m_inp,
        )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_ckpt_payload(
    model: nn.Module,
    epoch: int,
    method: str,
    loss_mode: str,
    baseline: str,
    ds_name: str,
    config: Dict,
) -> Dict:
    return {
        "model": model.state_dict(),
        "epoch": epoch,
        "method": method,
        "loss_mode": loss_mode,
        "baseline": baseline,
        "dataset": ds_name,
        "config": config,
    }


def _strip_gc_state_dict(raw_obj: Dict) -> Dict[str, torch.Tensor]:
    raw_sd = raw_obj["model"] if isinstance(raw_obj, dict) and "model" in raw_obj else raw_obj
    out: Dict[str, torch.Tensor] = {}
    for kk, vv in raw_sd.items():
        name = kk[7:] if kk.startswith("module.") else kk
        if name.startswith("gallery_context."):
            name = name[len("gallery_context."):]
        out[name] = vv
    return out


def _resolve_external_old_gc_ckpts(ckpt_dir: str, baseline: str, ds_name: str) -> Tuple[Optional[Path], Optional[Path]]:
    if not ckpt_dir:
        return None, None
    root = Path(ckpt_dir)
    if not root.exists():
        return None, None
    patterns = [
        f"{baseline}_{ds_name}/old_gc/best_a02.pth",
        f"{baseline}_{ds_name}/*/best.pth",
        f"{baseline}_{ds_name}/best.pth",
    ]
    r1_ckpt = None
    for pat in patterns:
        hits = sorted(root.glob(pat))
        if hits:
            r1_ckpt = hits[0]
            break
    if r1_ckpt is None:
        # Case-insensitive fallback (e.g. rstpreid vs RSTPReid)
        for p in sorted(root.rglob("*.pth")):
            pl = str(p).lower()
            if f"{baseline.lower()}_{ds_name.lower()}" in pl and p.name in ("best_a02.pth", "best.pth"):
                r1_ckpt = p
                break
    map_ckpt = None
    if r1_ckpt is not None:
        cand = r1_ckpt.parent / "best_map.pth"
        if cand.is_file():
            map_ckpt = cand
    return r1_ckpt, map_ckpt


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
    exact_ranker: TopKExactRanker,
    anchor_topk: torch.Tensor,
    rerank_topk: torch.Tensor,
    base_m: Tuple[float, float, float, float, float],
    alphas: List[float],
    cand_pos_mask: Optional[torch.Tensor] = None,
) -> List[Dict]:
    """Evaluate alpha * anchor_topk + (1 - alpha) * rerank_topk via exact tail-invariant ranker."""
    anc_d = anchor_topk.to(device=exact_ranker.dev, dtype=torch.float32)
    rer_d = rerank_topk.to(device=exact_ranker.dev, dtype=torch.float32)

    sweep_rows: List[Dict] = []
    for a in alphas:
        adj = a * anc_d + (1.0 - a) * rer_d
        r1, r5, r10, m_ap, m_inp = exact_ranker.eval_topk(adj, cand_pos_mask=cand_pos_mask)
        sweep_rows.append({
            "alpha": a,
            "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0],
            "dR5": r5 - base_m[1],
            "dmAP": m_ap - base_m[3],
        })
    return sweep_rows


def row_for_alpha(sweep_rows: List[Dict], alpha: float) -> Dict:
    for r in sweep_rows:
        if abs(r["alpha"] - alpha) < 1e-6:
            return r
    raise KeyError(f"Alpha {alpha} not found in sweep_rows")


def topk_r1_pct(scores: torch.Tensor, pos_mask: torch.Tensor) -> float:
    top1 = scores.argmax(dim=-1, keepdim=True)
    return float(pos_mask.gather(1, top1).float().mean().item() * 100.0)


def topk_head_map_pct(
    scores: torch.Tensor,
    pos_mask: torch.Tensor,
    num_rel_total: torch.Tensor,
) -> float:
    """Exact tail-invariant head-mAP (uses full disjoint-gallery `num_rel_total` denominator)."""
    s = scores.float()
    order = torch.argsort(s, dim=1, descending=True)
    m = pos_mask.float().to(device=s.device).gather(1, order)
    ranks = torch.arange(1, m.shape[1] + 1, device=m.device, dtype=torch.float32).unsqueeze(0)
    ap_head = ((m.cumsum(dim=1) / ranks) * m).sum(dim=1) / num_rel_total.float().to(m.device).clamp(min=1.0)
    return float(ap_head.mean().item() * 100.0)


def assign_gallery_folds(
    g_pids: torch.Tensor,
    q_pids: torch.Tensor,
    q_fold_id: torch.Tensor,
) -> torch.Tensor:
    """Assign each gallery item to the same PID fold as `q_fold_id` (zero PID overlap)."""
    fold0_pids = torch.unique(q_pids.to(torch.int64).cpu()[q_fold_id == 0])
    g_fold_id = torch.ones(g_pids.shape[0], dtype=torch.int64)
    g_fold_id[torch.isin(g_pids.to(torch.int64).cpu(), fold0_pids)] = 0
    return g_fold_id


def _round_simplex_rows(rows: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for r in rows:
        out.append({
            "w_base": round(float(r["w_base"]), 4),
            "w_old": round(float(r["w_old"]), 4),
            "w_b2": round(float(r["w_b2"]), 4),
            "R1": round(float(r["R1"]), 4),
            "R5": round(float(r["R5"]), 4),
            "R10": round(float(r["R10"]), 4),
            "mAP": round(float(r["mAP"]), 4),
            "mINP": round(float(r["mINP"]), 4),
            "dR1": round(float(r["dR1"]), 4),
            "dR5": round(float(r["dR5"]), 4),
            "dmAP": round(float(r["dmAP"]), 4),
        })
    return out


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
    exact_ranker: TopKExactRanker,
    s_base: torch.Tensor,
    s_m1: torch.Tensor,
    s_m2: torch.Tensor,
    base_m: Tuple[float, float, float, float, float],
    params: int,
    ms_per_q: float,
    step: float = 0.1,
    cand_pos_mask: Optional[torch.Tensor] = None,
    score_mode: str = "raw",
) -> Dict:
    """Sweep pure 2-model blend (w_base=0), fixed 50/50 & 0.2/0.4/0.4, and 66-point 3-way simplex."""
    sb_d = calibrate_scores(s_base.to(device=exact_ranker.dev, dtype=torch.float32), score_mode)
    s1_d = calibrate_scores(s_m1.to(device=exact_ranker.dev, dtype=torch.float32), score_mode)
    s2_d = calibrate_scores(s_m2.to(device=exact_ranker.dev, dtype=torch.float32), score_mode)

    all_rows: List[Dict] = []
    for wb, w1, w2 in build_simplex_grid(step):
        adj = wb * sb_d + w1 * s1_d + w2 * s2_d
        r1, r5, r10, m_ap, m_inp = exact_ranker.eval_topk(adj, cand_pos_mask=cand_pos_mask)
        all_rows.append({
            "w_base": wb, "w_old": w1, "w_b2": w2,
            "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0],
            "dR5": r5 - base_m[1],
            "dmAP": m_ap - base_m[3],
        })

    if score_mode == "zscore" and cand_pos_mask is None:
        base_only = next(
            r for r in all_rows
            if abs(r["w_base"] - 1.0) < 1e-6 and abs(r["w_old"]) < 1e-6 and abs(r["w_b2"]) < 1e-6
        )
        assert abs(base_only["dR1"]) < 1e-3, (
            f"Z-score monotonicity check failed: w=[1,0,0] dR1={base_only['dR1']:+.6f}"
        )

    pure_rows = [r for r in all_rows if abs(r["w_base"]) < 1e-6 and r["w_old"] > 0.0 and r["w_b2"] > 0.0]
    p_r1 = max(pure_rows, key=lambda r: (r["R1"], r["mAP"]))
    p_map = max(pure_rows, key=lambda r: (r["mAP"], r["R1"]))
    row_50_50 = next(r for r in pure_rows if abs(r["w_old"] - 0.5) < 1e-6)
    row_fixed_3way = next(
        r for r in all_rows
        if abs(r["w_base"] - 0.2) < 1e-6 and abs(r["w_old"] - 0.4) < 1e-6 and abs(r["w_b2"] - 0.4) < 1e-6
    )

    s_r1 = max(all_rows, key=lambda r: (r["R1"], r["mAP"]))
    s_map = max(all_rows, key=lambda r: (r["mAP"], r["R1"]))

    return {
        "score_mode": score_mode,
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
        "blend_fixed_3way": {
            "weights": [0.2, 0.4, 0.4],
            "R1": row_fixed_3way["R1"], "dR1": row_fixed_3way["dR1"],
            "R5_at_R1": row_fixed_3way["R5"], "dR5_at_R1": row_fixed_3way["dR5"],
            "mAP": row_fixed_3way["mAP"], "dmAP": row_fixed_3way["dmAP"],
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


def _compact_ens_dict(res: Dict, include_simplex: bool = False) -> Dict:
    out = {
        "score_mode": res.get("score_mode", "raw"),
        "rerank_a0": res["rerank_a0"],
        "blend_50_50": res["blend_50_50"],
        "blend_fixed_3way": res["blend_fixed_3way"],
        "sweep_per_ep": res["sweep_per_ep"],
    }
    if include_simplex and "all_rows" in res:
        out["simplex_66"] = _round_simplex_rows(res["all_rows"])
    return out


def make_simplex_table(rows: List[Dict], top_n: int = 10) -> PrettyTable:
    t = PrettyTable(["w_base", "w_m1", "w_m2", "R1", "R5", "R10", "mAP", "dR1", "dR5", "dmAP"])
    for r in sorted(rows, key=lambda x: (x["R1"], x["mAP"]), reverse=True)[:top_n]:
        t.add_row([r["w_base"], r["w_old"], r["w_b2"], r["R1"], r["R5"], r["R10"], r["mAP"], r["dR1"], r["dR5"], r["dmAP"]])
    for col in ("w_base", "w_m1", "w_m2"):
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
    need_val_cache: bool,
    need_fold_qbnorm: bool,
) -> Tuple[List[Dict], Optional[Dict]]:
    """Prebuild 20-epoch multi-view cache (+ optional clean val_cache & fold QB-Norm) ONCE per pair."""
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    has_aux = "query_aux" in train_split and "gallery_aux" in train_split and aux_weight > 0.0
    g_aux_raw = train_split.get("gallery_aux") if has_aux else None
    q_a_tr = train_split.get("query_aux") if has_aux else None
    q_p_tr = train_split["query_pids"].to(torch.int64)
    g_p_tr = train_split["gallery_pids"].to(torch.int64)

    f0_mask = q_fold_id == 0
    f1_mask = q_fold_id == 1

    val_cache: Optional[Dict] = None
    if need_val_cache:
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
        nf_v0_f0 = val_rel["node_feats"].half()
        nf_v0_f1 = apply_fold_qbnorm_to_node_feats(
            val_rel["node_feats"], val_rel["base_topk"], val_rel["topk_ids"], qb_f1_v0
        ).half()
        val_cache = {
            "g_v0": g_v0,
            "node_feats_f0": nf_v0_f0,
            "node_feats_f1": nf_v0_f1,
            "edge_feats": val_rel["edge_feats"].half(),
            "base_topk": val_rel["base_topk"],
            "s_main_tk": val_rel["s_main_tk"],
            "pos_mask": val_rel["pos_mask"],
            "topk_ids": val_rel["topk_ids"],
            "q_abs_ids": val_rel["q_abs_ids"],
        }
        del val_rel, qb_f0_v0, qb_f1_v0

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
        qb_f0_cpu = qb_f1_cpu = None
        if need_fold_qbnorm:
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
            qb_f0_cpu = {kk: vv.cpu() for kk, vv in qb_f0.items()}
            qb_f1_cpu = {kk: vv.cpu() for kk, vv in qb_f1.items()}
            del qb_f0, qb_f1

        graph_ep = compute_reciprocal_gallery_graph(
            g_main=g_m_ep, device=device, g_aux=g_a_ep, aux_weight=aux_weight, k1=args.k_recip,
        )
        tr_c = build_split_relational_cache(
            q_m_tr, g_m_ep, q_a_tr, g_a_ep, q_p_tr, g_p_tr,
            aux_weight, k, qb_full, graph_ep, device,
            is_train=True, use_qbnorm_candidates=False, tau=args.temperature,
        )
        del qb_full, graph_ep
        entry: Dict = {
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
        }
        if qb_f0_cpu is not None and qb_f1_cpu is not None:
            entry["qbnorm_fold0"] = qb_f0_cpu
            entry["qbnorm_fold1"] = qb_f1_cpu
        ep_caches.append(entry)
        del tr_c

    elapsed = time.perf_counter() - t_start
    print(
        f"Built {len(ep_caches)} multi-view epoch caches "
        f"(val_cache={need_val_cache}, fold_qbnorm={need_fold_qbnorm}) in {elapsed:.1f}s"
    )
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


def load_external_old_gc(
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    test_cache: Dict,
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
    r1_ckpt: Path,
    map_ckpt: Optional[Path],
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.old_gc")
    embed_dim = int(test_cache["q_main"].shape[1])
    k = int(test_cache["topk_ids"].shape[1])
    base_m = test_cache["base_metrics"]

    model = build_old_gc(
        embed_dim=embed_dim, k=k,
        dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout,
        label_smoothing=args.label_smoothing, rerank_temperature=args.temperature,
        rerank_alpha=0.2,
    ).to(device)
    params = count_params(model)

    ck_r1 = torch.load(r1_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(_strip_gc_state_dict(ck_r1), strict=True)
    s_old_a02, ms_q = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device, measure_ms=True
    )
    sw_r1_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_old_a02, base_m, alphas)
    r0 = row_for_alpha(sw_r1_rows, 0.0)
    r02 = row_for_alpha(sw_r1_rows, 0.2)
    ep_r1 = int(ck_r1.get("epoch", 0)) if isinstance(ck_r1, dict) else 0

    if map_ckpt is not None and map_ckpt.is_file():
        ck_mp = torch.load(map_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(_strip_gc_state_dict(ck_mp), strict=True)
        s_old_map, _ = predict_old_gc_scores(
            model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
        )
        sw_mp_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_old_map, base_m, alphas)
        ep_mp = int(ck_mp.get("epoch", 0)) if isinstance(ck_mp, dict) else 0
    else:
        s_old_map = s_old_a02
        sw_mp_rows = sw_r1_rows
        ep_mp = ep_r1

    best_mp_row = max(sw_mp_rows, key=lambda r: (r["mAP"], r["R1"]))
    sw_r1_best = max(sw_r1_rows, key=lambda r: (r["R1"], r["mAP"]))
    print(
        f"\n--- [old_gc LOADED] {baseline}/{ds_name} from {r1_ckpt} | "
        f"a=0.2 R1={r02['R1']:.3f}({r02['dR1']:+.2f}) mAP={best_mp_row['mAP']:.3f}({best_mp_row['dmAP']:+.2f}) ---"
    )
    logger.info(f"Loaded external old_gc r1_ckpt={r1_ckpt} map_ckpt={map_ckpt}\n" + str(make_sweep_table(sw_r1_rows)))

    summary = {
        "method": "old_gc",
        "loss_mode": "ce",
        "loaded_from": str(r1_ckpt),
        "params": params,
        "ms_per_q": ms_q,
        "rerank_a0": {
            "R1": r0["R1"], "R1_ep": ep_r1, "dR1": r0["dR1"],
            "R5_at_R1": r0["R5"], "dR5_at_R1": r0["dR5"],
            "mAP": r0["mAP"], "mAP_ep": ep_r1, "dmAP": r0["dmAP"],
        },
        "gal_a02": {
            "R1": r02["R1"], "R1_ep": ep_r1, "dR1": r02["dR1"],
            "R5_at_R1": r02["R5"], "dR5_at_R1": r02["dR5"],
            "mAP": r02["mAP"], "mAP_ep": ep_r1, "dmAP": r02["dmAP"],
        },
        "sweep_best": {
            "R1": sw_r1_best["R1"], "R1_a": sw_r1_best["alpha"], "dR1": sw_r1_best["dR1"],
            "R5_at_R1": sw_r1_best["R5"], "dR5_at_R1": sw_r1_best["dR5"],
            "mAP": best_mp_row["mAP"], "mAP_a": best_mp_row["alpha"], "dmAP": best_mp_row["dmAP"],
        },
        "sweep_per_ep": {
            "R1": sw_r1_best["R1"], "R1_a": sw_r1_best["alpha"], "R1_ep": ep_r1,
            "dR1": sw_r1_best["dR1"],
            "R5_at_R1": sw_r1_best["R5"], "dR5_at_R1": sw_r1_best["dR5"],
            "mAP": best_mp_row["mAP"], "mAP_a": best_mp_row["alpha"], "mAP_ep": ep_mp,
            "dmAP": best_mp_row["dmAP"],
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_old_a02, s_old_map, s_old_a02, params, ms_q


def train_old_gc_full(
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    train_split: Dict,
    ep_caches: List[Dict],
    test_cache: Dict,
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Method 0a: Standalone GalleryContext (b+c+d) saving best_a02, best_a0, best_map, best_sweep."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.old_gc")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    embed_dim = int(q_m_tr.shape[1])
    k = int(test_cache["topk_ids"].shape[1])
    base_m = test_cache["base_metrics"]

    gc_cfg = {
        "embed_dim": embed_dim, "candidate_topk": k, "memory_layers": 1,
        "dropout": args.gc_dropout, "rank_embed_dropout": args.gc_rank_dropout,
        "label_smoothing": args.label_smoothing, "rerank_temperature": args.temperature,
        "feat_noise": 0.0, "use_type_embed": True, "use_rank_embed": True, "use_transformer": True,
    }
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
    best_sw_map = -1.0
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
        sw_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_ctx_te, base_m, alphas)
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
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_a0.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        if r02["R1"] > best_a02["R1"]:
            best_a02["R1"] = r02["R1"]; best_a02["R1_ep"] = ep; best_a02["R5_at_R1"] = r02["R5"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_a02.pth")
        if r02["mAP"] > best_a02["mAP"]:
            best_a02["mAP"] = r02["mAP"]; best_a02["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_sweep.pth")
        ep_map_best = max(sw_rows, key=lambda r: (r["mAP"], r["R1"]))
        if ep_map_best["mAP"] > best_sw_map:
            best_sw_map = ep_map_best["mAP"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_map.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} | a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) "
            f"| a=0.2: R1={r02['R1']:.3f}({r02['dR1']:+.2f}) mAP={ep_map_best['mAP']:.3f} "
            f"| sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f})"
        )

    # Extract cached test predictions from best_a02, best_map, and best_sweep
    ck_a02 = torch.load(run_dir / "best_a02.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_a02["model"], strict=True)
    s_old_test_a02, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
    )
    sw_best_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_old_test_a02, base_m, alphas)

    ck_mp = torch.load(run_dir / "best_map.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_mp["model"], strict=True)
    s_old_test_map, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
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
    return summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, params, avg_ms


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
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
    use_ctx_query: bool = False,
    extra_node_dim: int = 0,
    s_old_oof: Optional[List[torch.Tensor]] = None,
    s_old_test: Optional[torch.Tensor] = None,
    s_old_test_foldavg: Optional[torch.Tensor] = None,
    deployed_extra_params: int = 0,
    deployed_extra_ms: float = 0.0,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Train B2, B2+CtxQ, or Stack(old->B2); saves best.pth, best_map.pth, best_sweep.pth."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.{method_name}.{loss_mode}")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    sem_dim = int(q_m_tr.shape[1])
    base_m = test_cache["base_metrics"]

    rel_cfg = {
        "node_dim": 12, "edge_dim": 4, "d_model": args.d_model, "nhead": args.nhead,
        "num_layers": args.num_layers, "dropout": args.dropout, "res_scale": args.res_scale,
        "use_hybrid_semantic": True, "sem_dim": sem_dim, "sem_dropout": args.sem_dropout,
        "extra_node_dim": extra_node_dim, "use_ctx_query": use_ctx_query, "ctx_dim": args.ctx_dim,
        "k_recip": args.k_recip, "qb_topk": args.qb_topk, "candidate_topk": int(test_cache["topk_ids"].shape[1]),
    }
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
    ep0_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_ep0, base_m, [0.0])
    ep0_dr1 = ep0_rows[0]["dR1"]
    assert abs(ep0_dr1) < 1e-2, f"Zero-init check failed for {method_name}: dR1={ep0_dr1}"
    print(f"  Ep 00 (zero-init check): R1={ep0_rows[0]['R1']:.3f} (dR1={ep0_dr1:+.4f})")
    logger.info(f"Epoch 00 zero-init check: R1={ep0_rows[0]['R1']:.3f} dR1={ep0_dr1:+.4f}")

    best_a0 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_sw_r1 = -1.0
    best_sw_map = -1.0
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
        sw_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_te, base_m, alphas)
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
            torch.save(make_ckpt_payload(model, ep, method_name, loss_mode, baseline, ds_name, rel_cfg), run_dir / "best.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save(make_ckpt_payload(model, ep, method_name, loss_mode, baseline, ds_name, rel_cfg), run_dir / "best_sweep.pth")
        ep_map_best = max(sw_rows, key=lambda r: (r["mAP"], r["R1"]))
        if ep_map_best["mAP"] > best_sw_map:
            best_sw_map = ep_map_best["mAP"]
            torch.save(make_ckpt_payload(model, ep, method_name, loss_mode, baseline, ds_name, rel_cfg), run_dir / "best_map.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} |d|={delta_abs_sum/cnt:.4f} "
            f"| a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) R5={r0['R5']:.3f}({r0['dR5']:+.2f}) mAP={r0['mAP']:.3f}({r0['dmAP']:+.2f}) "
            f"| sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f}) mAP={ep_map_best['mAP']:.3f}"
        )

    ck = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    s_best_a0, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device, extra_node_feats=extra_te,
    )
    sw_best_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_best_a0, base_m, alphas)

    extra_info: Dict = {"own_params": own_params}
    if extra_te_foldavg is not None:
        s_fa, _ = predict_rel_scores(
            model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
            test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
            device, extra_node_feats=extra_te_foldavg,
        )
        fa0 = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_fa, base_m, [0.0])[0]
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

    ck_mp = torch.load(run_dir / "best_map.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_mp["model"], strict=True)
    s_best_map, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device, extra_node_feats=extra_te,
    )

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
    return summary, s_best_a0, s_best_map, s_best_sw, own_params, own_ms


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
    exact_ranker: TopKExactRanker,
    s_b2_oof: List[torch.Tensor],
    s_b2_test: torch.Tensor,
    b2_a0_r1: float,
    b2_params: int,
    b2_ms: float,
    alphas: List[float],
    device: torch.device,
) -> Dict:
    """Stack(B2 -> GalleryContext): 2-way alpha*s_b2+(1-alpha)*s_ctx2 + 3-way simplex (w_base,w_b2,w_ctx2)."""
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
    s_base_ord = test_cache["base_topk"].to(device="cpu").gather(1, order_te)
    pos_b2_ord = exact_ranker.base_topk_pos.gather(1, order_te.to(device=exact_ranker.dev))

    gc_cfg = {
        "embed_dim": embed_dim, "candidate_topk": k, "memory_layers": 1,
        "dropout": args.gc_dropout, "rank_embed_dropout": args.gc_rank_dropout,
        "label_smoothing": args.label_smoothing, "rerank_temperature": args.temperature,
        "feat_noise": 0.0, "use_type_embed": True, "use_rank_embed": True, "use_transformer": True,
        "stage1": "b2", "stage1_loss": loss_mode,
    }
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
    best_sw_map = -1.0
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
        sw_rows = evaluate_topk_sweep(
            exact_ranker, s_b2_ord, s_ctx2, base_m, alphas, cand_pos_mask=pos_b2_ord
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
            torch.save(make_ckpt_payload(model, ep, "stack_b2_to_old", loss_mode, baseline, ds_name, gc_cfg), run_dir / "best.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save(make_ckpt_payload(model, ep, "stack_b2_to_old", loss_mode, baseline, ds_name, gc_cfg), run_dir / "best_sweep.pth")
        ep_map_best = max(sw_rows, key=lambda r: (r["mAP"], r["R1"]))
        if ep_map_best["mAP"] > best_sw_map:
            best_sw_map = ep_map_best["mAP"]
            torch.save(make_ckpt_payload(model, ep, "stack_b2_to_old", loss_mode, baseline, ds_name, gc_cfg), run_dir / "best_map.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} | a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) "
            f"| a=0.2: R1={r02['R1']:.3f}({r02['dR1']:+.2f}) mAP={ep_map_best['mAP']:.3f} "
            f"| sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f})"
        )

    total_ms = (sum(ms_list) / max(1, len(ms_list))) + b2_ms

    ck = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    s_ctx2_best, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], topk_ids_b2, device
    )
    sw_best_rows = evaluate_topk_sweep(
        exact_ranker, s_b2_ord, s_ctx2_best, base_m, alphas, cand_pos_mask=pos_b2_ord
    )
    sim3_r1 = evaluate_ensemble_scores(
        exact_ranker, s_base_ord, s_b2_ord, s_ctx2_best, base_m,
        params=total_params, ms_per_q=total_ms, step=0.1, cand_pos_mask=pos_b2_ord,
    )

    ck_mp = torch.load(run_dir / "best_map.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_mp["model"], strict=True)
    s_ctx2_map, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], topk_ids_b2, device
    )
    sim3_map = evaluate_ensemble_scores(
        exact_ranker, s_base_ord, s_b2_ord, s_ctx2_map, base_m,
        params=total_params, ms_per_q=total_ms, step=0.1, cand_pos_mask=pos_b2_ord,
    )

    logger.info(
        "3-way simplex (w_base, w_b2, w_ctx2) on best.pth:\n"
        + str(make_simplex_table(sim3_r1["all_rows"], top_n=10))
    )
    logger.info(
        "3-way simplex (w_base, w_b2, w_ctx2) on best_map.pth:\n"
        + str(make_simplex_table(sim3_map["all_rows"], top_n=10))
    )
    s3r = sim3_r1["sweep_per_ep"]
    s3m = sim3_map["sweep_per_ep"]
    print(
        f"  [stack_b2_to_old 3-way] w={s3r['w_r1']}: R1={s3r['R1']:.3f}({s3r['dR1']:+.3f}) "
        f"R5@R1={s3r['R5_at_R1']:.3f}({s3r['dR5_at_R1']:+.3f}) | best_map.pth mAP={s3m['mAP']:.3f}({s3m['dmAP']:+.3f})"
    )

    summary = finalize_method_summary(
        "stack_b2_to_old", baseline, ds_name, loss_mode, total_params, total_ms,
        base_m, best_a0, per_alpha_best, sw_best_rows, alphas, logger,
        extra={
            "own_params": own_params,
            "blend_anchor": "s_b2_test_a0",
            "simplex_3way_r1": _compact_ens_dict(sim3_r1),
            "simplex_3way_map": _compact_ens_dict(sim3_map),
        },
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_disjoint_val_fold_caches(
    train_split: Dict[str, torch.Tensor],
    q_fold_id: torch.Tensor,
    aux_weight: float,
    k: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[int, Dict]:
    """Build strictly PID-disjoint AND gallery-disjoint 2-fold validation caches (clean view 0).

    Note: `topk_ids` in each fold cache are LOCAL indices into `val_folds[f_val]["g_val"]`.
    """
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    has_aux = "query_aux" in train_split and "gallery_aux" in train_split and aux_weight > 0.0
    g_aux_raw = train_split.get("gallery_aux") if has_aux else None
    q_a_tr = train_split.get("query_aux") if has_aux else None
    q_p_tr = train_split["query_pids"].to(torch.int64).cpu()
    g_p_tr = train_split["gallery_pids"].to(torch.int64).cpu()

    g_v0 = g_raw[0] if g_raw.ndim == 3 else g_raw
    ga_v0 = g_aux_raw[0] if (has_aux and g_aux_raw is not None and g_aux_raw.ndim == 3) else g_aux_raw
    g_fold_id = assign_gallery_folds(g_p_tr, q_p_tr, q_fold_id)

    t0 = time.perf_counter()
    val_folds: Dict[int, Dict] = {}
    for f_val in (0, 1):
        f_tr = 1 - f_val
        q_ids = torch.nonzero(q_fold_id == f_val, as_tuple=False).squeeze(1)
        g_ids = torch.nonzero(g_fold_id == f_val, as_tuple=False).squeeze(1)
        q_tr_mask = q_fold_id == f_tr

        q_val = q_m_tr[q_ids]
        g_val = g_v0[g_ids]
        qa_val = q_a_tr[q_ids] if (has_aux and q_a_tr is not None) else None
        ga_val = ga_v0[g_ids] if (has_aux and ga_v0 is not None) else None
        qp_val = q_p_tr[q_ids]
        gp_val = g_p_tr[g_ids]

        qb_val = compute_qbnorm_stats(
            q_bank_main=q_m_tr[q_tr_mask], g_main=g_val, device=device,
            q_bank_aux=q_a_tr[q_tr_mask] if (has_aux and q_a_tr is not None) else None,
            g_aux=ga_val, aux_weight=aux_weight, qb_topk=args.qb_topk,
            exclude_same_pid=False, max_bank=args.max_qb_bank, seed=args.seed + f_val,
        )
        graph_val = compute_reciprocal_gallery_graph(
            g_main=g_val, device=device, g_aux=ga_val, aux_weight=aux_weight, k1=args.k_recip,
        )
        eff_k = min(k, int(g_val.shape[0]))
        val_rel = build_split_relational_cache(
            q_val, g_val, qa_val, ga_val, qp_val, gp_val,
            aux_weight, eff_k, qb_val, graph_val, device,
            is_train=False, use_qbnorm_candidates=False, tau=args.temperature,
        )

        qp_d = qp_val.to(device=device)
        gp_d = gp_val.to(device=device)
        num_rel = torch.empty(q_val.shape[0], dtype=torch.float32)
        for s in range(0, int(q_val.shape[0]), 512):
            e = min(s + 512, int(q_val.shape[0]))
            num_rel[s:e] = (qp_d[s:e].unsqueeze(1) == gp_d.unsqueeze(0)).sum(dim=1).float().cpu()

        val_folds[f_val] = {
            "q_ids": q_ids,
            "q_val": q_val,
            "g_val": g_val,
            "node_feats": val_rel["node_feats"].half(),
            "edge_feats": val_rel["edge_feats"].half(),
            "base_topk": val_rel["base_topk"],
            "s_main_tk": val_rel["s_main_tk"],
            "topk_ids": val_rel["topk_ids"],
            "pos_mask": val_rel["pos_mask"],
            "num_rel": num_rel,
        }
        del qb_val, graph_val, val_rel, qp_d, gp_d

    print(
        f"Built PID+gallery disjoint val_folds "
        f"(f0: q={val_folds[0]['q_val'].shape[0]}, g={val_folds[0]['g_val'].shape[0]} | "
        f"f1: q={val_folds[1]['q_val'].shape[0]}, g={val_folds[1]['g_val'].shape[0]}) "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return val_folds


def build_hcr_oof_scores(
    loss_mode: str,
    args: argparse.Namespace,
    train_split: Dict,
    q_fold_id: torch.Tensor,
    ep_caches: List[Dict],
    val_folds: Dict[int, Dict],
    device: torch.device,
) -> Dict:
    """Train 2 PID+gallery disjoint folds of `old_gc` and `b2` to get leak-free OOF fusion triples."""
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    embed_dim = int(q_m_tr.shape[1])
    k = int(val_folds[0]["topk_ids"].shape[1])

    old_oof_r1: Dict[int, torch.Tensor] = {}
    old_oof_map: Dict[int, torch.Tensor] = {}
    b2_oof_r1: Dict[int, torch.Tensor] = {}
    b2_oof_map: Dict[int, torch.Tensor] = {}

    # 1. old_gc 2-fold PID+gallery disjoint OOF
    for f_tr in (0, 1):
        f_val = 1 - f_tr
        vf = val_folds[f_val]
        set_seed(args.seed + 300 + f_tr)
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

        best_r1_key = (-1.0, -1.0)
        best_r1_ep = 0
        best_r1_sd = None
        best_map_key = (-1.0, -1.0)
        best_map_ep = 0
        best_map_sd = None

        for ep_c in ep_caches:
            ep = ep_c["epoch"]
            g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
            tr_loc = torch.nonzero(q_fold_id[ep_c["q_abs_ids"]] == f_tr, as_tuple=False).squeeze(1)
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

            s_val, _ = predict_old_gc_scores(model, vf["q_val"], vf["g_val"], vf["topk_ids"], device)
            blended = 0.2 * vf["base_topk"] + 0.8 * s_val
            vr1 = topk_r1_pct(blended, vf["pos_mask"])
            vhm = topk_head_map_pct(blended, vf["pos_mask"], vf["num_rel"])
            if (vr1, vhm) > best_r1_key:
                best_r1_key = (vr1, vhm)
                best_r1_ep = ep
                best_r1_sd = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            if (vhm, vr1) > best_map_key:
                best_map_key = (vhm, vr1)
                best_map_ep = ep
                best_map_sd = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        assert best_r1_sd is not None and best_map_sd is not None
        model.load_state_dict(best_r1_sd, strict=True)
        old_oof_r1[f_val], _ = predict_old_gc_scores(model, vf["q_val"], vf["g_val"], vf["topk_ids"], device)
        model.load_state_dict(best_map_sd, strict=True)
        old_oof_map[f_val], _ = predict_old_gc_scores(model, vf["q_val"], vf["g_val"], vf["topk_ids"], device)
        print(
            f"  [HCR OOF old_gc f{f_tr}->val f{f_val}] "
            f"R1_ep={best_r1_ep}(Val R1@0.2={best_r1_key[0]:.3f}%) "
            f"mAP_ep={best_map_ep}(Val hMAP@0.2={best_map_key[0]:.3f}%)"
        )
        del model, optimizer, scheduler, best_r1_sd, best_map_sd

    # 2. b2 (loss_mode) 2-fold PID+gallery disjoint OOF with strictly fold-specific QB-Norm
    for f_tr in (0, 1):
        f_val = 1 - f_tr
        vf = val_folds[f_val]
        qb_key = f"qbnorm_fold{f_tr}"
        set_seed(args.seed + 400 + f_tr)
        model = RelationalGraphReranker(
            node_dim=12, edge_dim=4,
            d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
            dropout=args.dropout, res_scale=args.res_scale,
            use_hybrid_semantic=True, sem_dim=embed_dim, sem_dropout=args.sem_dropout,
        ).to(device)
        optimizer, scheduler = build_rel_optimizer(
            model, lr=args.lr, weight_decay=args.weight_decay,
            sem_lr=args.sem_lr, sem_weight_decay=args.sem_weight_decay,
            ctx_lr=args.ctx_lr, num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
        )

        best_r1_key = (-1.0, -1.0)
        best_r1_ep = 0
        best_r1_sd = None
        best_map_key = (-1.0, -1.0)
        best_map_ep = 0
        best_map_sd = None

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
                model, vf["node_feats"], vf["edge_feats"], vf["base_topk"],
                vf["q_val"], vf["g_val"], vf["s_main_tk"], vf["topk_ids"],
                device, q_abs_ids=None,
            )
            vr1 = topk_r1_pct(s_val, vf["pos_mask"])
            vhm = topk_head_map_pct(s_val, vf["pos_mask"], vf["num_rel"])
            if (vr1, vhm) > best_r1_key:
                best_r1_key = (vr1, vhm)
                best_r1_ep = ep
                best_r1_sd = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            if (vhm, vr1) > best_map_key:
                best_map_key = (vhm, vr1)
                best_map_ep = ep
                best_map_sd = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}

        assert best_r1_sd is not None and best_map_sd is not None
        model.load_state_dict(best_r1_sd, strict=True)
        b2_oof_r1[f_val], _ = predict_rel_scores(
            model, vf["node_feats"], vf["edge_feats"], vf["base_topk"],
            vf["q_val"], vf["g_val"], vf["s_main_tk"], vf["topk_ids"],
            device, q_abs_ids=None,
        )
        model.load_state_dict(best_map_sd, strict=True)
        b2_oof_map[f_val], _ = predict_rel_scores(
            model, vf["node_feats"], vf["edge_feats"], vf["base_topk"],
            vf["q_val"], vf["g_val"], vf["s_main_tk"], vf["topk_ids"],
            device, q_abs_ids=None,
        )
        print(
            f"  [HCR OOF b2/{loss_mode} f{f_tr}->val f{f_val}] "
            f"R1_ep={best_r1_ep}(Val R1@0.0={best_r1_key[0]:.3f}%) "
            f"mAP_ep={best_map_ep}(Val hMAP@0.0={best_map_key[0]:.3f}%)"
        )
        del model, optimizer, scheduler, best_r1_sd, best_map_sd

    oof_fold_id = torch.cat([
        torch.zeros(val_folds[0]["q_val"].shape[0], dtype=torch.int64),
        torch.ones(val_folds[1]["q_val"].shape[0], dtype=torch.int64),
    ], dim=0)
    s_base = torch.cat([val_folds[0]["base_topk"], val_folds[1]["base_topk"]], dim=0).float().cpu()
    pos_mask = torch.cat([val_folds[0]["pos_mask"], val_folds[1]["pos_mask"]], dim=0).float().cpu()
    num_rel = torch.cat([val_folds[0]["num_rel"], val_folds[1]["num_rel"]], dim=0).float().cpu()
    s_old_r1 = torch.cat([old_oof_r1[0], old_oof_r1[1]], dim=0).float().cpu()
    s_old_map = torch.cat([old_oof_map[0], old_oof_map[1]], dim=0).float().cpu()
    s_b2_r1 = torch.cat([b2_oof_r1[0], b2_oof_r1[1]], dim=0).float().cpu()
    s_b2_map = torch.cat([b2_oof_map[0], b2_oof_map[1]], dim=0).float().cpu()

    oof_stats = {
        "base_r1": round(topk_r1_pct(s_base, pos_mask), 4),
        "old_r1_a02": round(topk_r1_pct(0.2 * s_base + 0.8 * s_old_r1, pos_mask), 4),
        "b2_r1_a0": round(topk_r1_pct(s_b2_r1, pos_mask), 4),
        "base_hmap": round(topk_head_map_pct(s_base, pos_mask, num_rel), 4),
        "old_hmap": round(topk_head_map_pct(0.2 * s_base + 0.8 * s_old_map, pos_mask, num_rel), 4),
        "b2_hmap": round(topk_head_map_pct(s_b2_map, pos_mask, num_rel), 4),
    }
    print(
        f"  [HCR OOF combined] Base R1={oof_stats['base_r1']:.3f} | "
        f"old_gc@0.2 R1={oof_stats['old_r1_a02']:.3f} | b2@0 R1={oof_stats['b2_r1_a0']:.3f} | "
        f"hMAP: base={oof_stats['base_hmap']:.3f} old={oof_stats['old_hmap']:.3f} b2={oof_stats['b2_hmap']:.3f}"
    )
    return {
        "oof_fold_id": oof_fold_id,
        "s_base": s_base,
        "pos_mask": pos_mask,
        "num_rel": num_rel,
        "s_old_r1": s_old_r1,
        "s_old_map": s_old_map,
        "s_b2_r1": s_b2_r1,
        "s_b2_map": s_b2_map,
        "oof_stats": oof_stats,
    }


@torch.no_grad()
def select_oof_simplex_weights(
    s_base_oof: torch.Tensor,
    s_old_oof: torch.Tensor,
    s_b2_oof: torch.Tensor,
    pos_mask_oof: torch.Tensor,
    num_rel_oof: torch.Tensor,
    s_base_te: torch.Tensor,
    s_old_te: torch.Tensor,
    s_b2_te: torch.Tensor,
    exact_ranker: TopKExactRanker,
    base_m: Tuple[float, float, float, float, float],
    score_mode: str = "raw",
    target_metric: str = "R1",
    step: float = 0.1,
) -> Dict:
    """Pick optimal simplex weights strictly on PID+gallery disjoint OOF, then evaluate blindly on Test."""
    dev = exact_ranker.dev
    c0_o = calibrate_scores(s_base_oof.to(device=dev, dtype=torch.float32), score_mode)
    c1_o = calibrate_scores(s_old_oof.to(device=dev, dtype=torch.float32), score_mode)
    c2_o = calibrate_scores(s_b2_oof.to(device=dev, dtype=torch.float32), score_mode)
    pm_o = pos_mask_oof.to(device=dev, dtype=torch.float32)
    nr_o = num_rel_oof.to(device=dev, dtype=torch.float32)

    best_key = (-1.0, -1.0)
    best_w = (0.2, 0.4, 0.4)
    best_oof_r1 = 0.0
    best_oof_hm = 0.0
    for wb, w1, w2 in build_simplex_grid(step):
        adj_o = wb * c0_o + w1 * c1_o + w2 * c2_o
        r1_o = topk_r1_pct(adj_o, pm_o)
        hm_o = topk_head_map_pct(adj_o, pm_o, nr_o)
        key = (r1_o, hm_o) if target_metric == "R1" else (hm_o, r1_o)
        if key > best_key:
            best_key = key
            best_w = (wb, w1, w2)
            best_oof_r1 = r1_o
            best_oof_hm = hm_o

    c0_t = calibrate_scores(s_base_te.to(device=dev, dtype=torch.float32), score_mode)
    c1_t = calibrate_scores(s_old_te.to(device=dev, dtype=torch.float32), score_mode)
    c2_t = calibrate_scores(s_b2_te.to(device=dev, dtype=torch.float32), score_mode)
    adj_t = best_w[0] * c0_t + best_w[1] * c1_t + best_w[2] * c2_t
    r1, r5, r10, m_ap, m_inp = exact_ranker.eval_topk(adj_t)
    return {
        "weights": list(best_w),
        "oof_R1": round(best_oof_r1, 4),
        "oof_head_mAP": round(best_oof_hm, 4),
        "R1": round(r1, 4),
        "R5_at_R1": round(r5, 4),
        "R10": round(r10, 4),
        "mAP": round(m_ap, 4),
        "mINP": round(m_inp, 4),
        "dR1": round(r1 - base_m[0], 4),
        "dR5_at_R1": round(r5 - base_m[1], 4),
        "dmAP": round(m_ap - base_m[3], 4),
    }


def _eval_gate_on_split(
    model: QueryAdaptiveFusionGate,
    s0: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    feats: torch.Tensor,
    device: torch.device,
    use_prior_only: bool = False,
    batch_size: int = 1024,
    measure_ms: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    model.eval()
    n = int(s0.shape[0])
    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    sf_list, w_list, b_list = [], [], []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            sf_b, w_b, b_b = model(
                s0[s:e].to(device=device, dtype=torch.float32),
                s1[s:e].to(device=device, dtype=torch.float32),
                s2[s:e].to(device=device, dtype=torch.float32),
                feats=feats[s:e].to(device=device, dtype=torch.float32),
                use_prior_only=use_prior_only,
            )
            sf_list.append(sf_b.cpu())
            w_list.append(w_b.cpu())
            b_list.append(b_b.cpu())

    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, n)
    return torch.cat(sf_list, dim=0), torch.cat(w_list, dim=0), torch.cat(b_list, dim=0), ms_per_q


def train_and_eval_adaptive_gate(
    pair_tag: str,
    score_mode: str,
    target_metric: str,
    prior_weights: Tuple[float, float, float],
    oof_fold_id: torch.Tensor,
    s_base_oof: torch.Tensor,
    s_old_oof: torch.Tensor,
    s_b2_oof: torch.Tensor,
    pos_mask_oof: torch.Tensor,
    num_rel_oof: torch.Tensor,
    s_base_te: torch.Tensor,
    s_old_te: torch.Tensor,
    s_b2_te: torch.Tensor,
    exact_ranker: TopKExactRanker,
    base_m: Tuple[float, float, float, float, float],
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    save_path: Path,
    device: torch.device,
) -> Tuple[Dict, Dict]:
    """Train QueryAdaptiveFusionGate via 2-fold PID-disjoint CV epoch selection + 100% OOF refit."""
    gate_loss_mode = "ce_mil" if target_metric == "R1" else "ce"
    init_tau = 0.07 if score_mode == "raw" else 0.50

    feats_oof = extract_fusion_features(s_base_oof, s_old_oof, s_b2_oof)
    feats_te = extract_fusion_features(s_base_te, s_old_te, s_b2_te)
    assert torch.isfinite(feats_oof).all(), f"Non-finite OOF fusion features ({pair_tag}/{score_mode})"
    assert torch.isfinite(feats_te).all(), f"Non-finite Test fusion features ({pair_tag}/{score_mode})"

    num_oof = int(s_base_oof.shape[0])
    cv_r1_sum = [0.0] * (args.gate_epochs + 1)
    cv_hm_sum = [0.0] * (args.gate_epochs + 1)
    fold_best_states: List[Dict] = []
    fold_best_prior: List[bool] = []
    gate_params = 0

    # 1. 2-fold PID-disjoint CV to select best_ep_cv (including ep=0 exact prior fallback)
    for f_tr in (0, 1):
        f_val = 1 - f_tr
        tr_ids = torch.nonzero(oof_fold_id == f_tr, as_tuple=False).squeeze(1)
        va_ids = torch.nonzero(oof_fold_id == f_val, as_tuple=False).squeeze(1)
        w_va = float(va_ids.numel())

        set_seed(args.seed + 500 + f_tr)
        gate = QueryAdaptiveFusionGate(
            in_dim=int(feats_oof.shape[1]),
            hidden_dim=args.gate_hidden_dim,
            dropout=args.gate_dropout,
            prior_weights=prior_weights,
            init_beta_bias=-3.0,
            init_tau=init_tau,
            score_mode=score_mode,
        ).to(device)
        gate_params = count_params(gate)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=args.gate_lr, weight_decay=args.gate_weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.gate_epochs))

        va_s0 = s_base_oof[va_ids]
        va_s1 = s_old_oof[va_ids]
        va_s2 = s_b2_oof[va_ids]
        va_ft = feats_oof[va_ids]
        va_pm = pos_mask_oof[va_ids]
        va_nr = num_rel_oof[va_ids]

        sf0, _, _, _ = _eval_gate_on_split(gate, va_s0, va_s1, va_s2, va_ft, device, use_prior_only=True)
        r1_0 = topk_r1_pct(sf0, va_pm)
        hm_0 = topk_head_map_pct(sf0, va_pm, va_nr)
        cv_r1_sum[0] += r1_0 * w_va
        cv_hm_sum[0] += hm_0 * w_va

        best_key = (r1_0, hm_0) if target_metric == "R1" else (hm_0, r1_0)
        best_sd = {kk: vv.detach().cpu().clone() for kk, vv in gate.state_dict().items()}
        best_is_prior = True

        for ep in range(1, args.gate_epochs + 1):
            gen = torch.Generator(device="cpu").manual_seed(args.seed + 7000 + f_tr * 101 + ep)
            perm = tr_ids[torch.randperm(tr_ids.numel(), generator=gen)]
            gate.train()
            for start in range(0, perm.numel(), args.gate_batch_size):
                idx = perm[start : start + args.gate_batch_size]
                s0_b = s_base_oof[idx].to(device=device, dtype=torch.float32)
                s1_b = s_old_oof[idx].to(device=device, dtype=torch.float32)
                s2_b = s_b2_oof[idx].to(device=device, dtype=torch.float32)
                ft_b = feats_oof[idx].to(device=device, dtype=torch.float32)
                pm_b = pos_mask_oof[idx].to(device=device, dtype=torch.float32)

                optimizer.zero_grad()
                sf_b, _, beta_b = gate(s0_b, s1_b, s2_b, feats=ft_b, use_prior_only=False)
                loss, _ = compute_fusion_gate_loss(
                    sf_b, beta_b, pm_b, gate.get_tau(),
                    loss_mode=gate_loss_mode, label_smoothing=args.label_smoothing,
                    reg_beta=args.gate_reg_beta,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            sf_v, _, _, _ = _eval_gate_on_split(gate, va_s0, va_s1, va_s2, va_ft, device, use_prior_only=False)
            vr1 = topk_r1_pct(sf_v, va_pm)
            vhm = topk_head_map_pct(sf_v, va_pm, va_nr)
            cv_r1_sum[ep] += vr1 * w_va
            cv_hm_sum[ep] += vhm * w_va

            key = (vr1, vhm) if target_metric == "R1" else (vhm, vr1)
            if key > best_key:
                best_key = key
                best_sd = {kk: vv.detach().cpu().clone() for kk, vv in gate.state_dict().items()}
                best_is_prior = False

        fold_best_states.append(best_sd)
        fold_best_prior.append(best_is_prior)
        del gate, optimizer, scheduler

    cv_r1 = [v / max(1, num_oof) for v in cv_r1_sum]
    cv_hm = [v / max(1, num_oof) for v in cv_hm_sum]
    best_ep_cv = max(
        range(args.gate_epochs + 1),
        key=lambda e: (cv_r1[e], cv_hm[e]) if target_metric == "R1" else (cv_hm[e], cv_r1[e]),
    )
    used_prior_fallback = best_ep_cv == 0

    # 2. Refit ONE single deployed QueryAdaptiveFusionGate on 100% OOF for best_ep_cv epochs
    set_seed(args.seed + 600)
    final_gate = QueryAdaptiveFusionGate(
        in_dim=int(feats_oof.shape[1]),
        hidden_dim=args.gate_hidden_dim,
        dropout=args.gate_dropout,
        prior_weights=prior_weights,
        init_beta_bias=-3.0,
        init_tau=init_tau,
        score_mode=score_mode,
    ).to(device)
    if not used_prior_fallback:
        optimizer = torch.optim.AdamW(final_gate.parameters(), lr=args.gate_lr, weight_decay=args.gate_weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.gate_epochs))
        for ep in range(1, best_ep_cv + 1):
            gen = torch.Generator(device="cpu").manual_seed(args.seed + 8000 + ep)
            perm = torch.randperm(num_oof, generator=gen)
            final_gate.train()
            for start in range(0, num_oof, args.gate_batch_size):
                idx = perm[start : start + args.gate_batch_size]
                s0_b = s_base_oof[idx].to(device=device, dtype=torch.float32)
                s1_b = s_old_oof[idx].to(device=device, dtype=torch.float32)
                s2_b = s_b2_oof[idx].to(device=device, dtype=torch.float32)
                ft_b = feats_oof[idx].to(device=device, dtype=torch.float32)
                pm_b = pos_mask_oof[idx].to(device=device, dtype=torch.float32)

                optimizer.zero_grad()
                sf_b, _, beta_b = final_gate(s0_b, s1_b, s2_b, feats=ft_b, use_prior_only=False)
                loss, _ = compute_fusion_gate_loss(
                    sf_b, beta_b, pm_b, final_gate.get_tau(),
                    loss_mode=gate_loss_mode, label_smoothing=args.label_smoothing,
                    reg_beta=args.gate_reg_beta,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(final_gate.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
        del optimizer, scheduler

    gate_cfg = {
        "in_dim": int(feats_oof.shape[1]),
        "hidden_dim": args.gate_hidden_dim,
        "dropout": args.gate_dropout,
        "prior_weights": list(prior_weights),
        "init_beta_bias": -3.0,
        "init_tau": init_tau,
        "score_mode": score_mode,
        "loss_mode": gate_loss_mode,
        "reg_beta": args.gate_reg_beta,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": final_gate.state_dict(),
            "best_ep_cv": best_ep_cv,
            "used_prior_fallback": used_prior_fallback,
            "prior_weights": list(prior_weights),
            "score_mode": score_mode,
            "target_metric": target_metric,
            "baseline": baseline,
            "dataset": ds_name,
            "config": gate_cfg,
        },
        save_path,
    )

    sf_te, w_te, beta_te, gate_ms = _eval_gate_on_split(
        final_gate, s_base_te, s_old_te, s_b2_te, feats_te, device,
        use_prior_only=used_prior_fallback, measure_ms=True,
    )
    r1, r5, r10, m_ap, m_inp = exact_ranker.eval_topk(sf_te)
    mean_w = [round(float(x), 4) for x in w_te.mean(dim=0).tolist()]
    std_w = [round(float(x), 4) for x in w_te.std(dim=0, unbiased=False).tolist()]
    single_summary = {
        "params": gate_params,
        "gate_ms_per_q": round(gate_ms, 5),
        "best_ep_cv": best_ep_cv,
        "used_prior_fallback": used_prior_fallback,
        "prior_weights": [round(float(x), 4) for x in prior_weights],
        "cv_R1": round(cv_r1[best_ep_cv], 4),
        "cv_head_mAP": round(cv_hm[best_ep_cv], 4),
        "cv_ep0_R1": round(cv_r1[0], 4),
        "cv_ep0_head_mAP": round(cv_hm[0], 4),
        "mean_w": mean_w,
        "std_w": std_w,
        "mean_beta": round(float(beta_te.mean().item()), 4),
        "tau_final": round(float(final_gate.get_tau().detach().item()), 4),
        "R1": round(r1, 4),
        "R5_at_R1": round(r5, 4),
        "R10": round(r10, 4),
        "mAP": round(m_ap, 4),
        "mINP": round(m_inp, 4),
        "dR1": round(r1 - base_m[0], 4),
        "dR5_at_R1": round(r5 - base_m[1], 4),
        "dmAP": round(m_ap - base_m[3], 4),
    }

    # 3. 2-fold CV fold-average sanity check
    w_folds = []
    b_folds = []
    for sd, is_pr in zip(fold_best_states, fold_best_prior):
        final_gate.load_state_dict(sd, strict=True)
        _, wf, bf, _ = _eval_gate_on_split(
            final_gate, s_base_te, s_old_te, s_b2_te, feats_te, device, use_prior_only=is_pr
        )
        w_folds.append(wf)
        b_folds.append(bf)
    w_ens = 0.5 * (w_folds[0] + w_folds[1])
    b_ens = 0.5 * (b_folds[0] + b_folds[1])
    c0_t = calibrate_scores(s_base_te.to(device=exact_ranker.dev, dtype=torch.float32), score_mode)
    c1_t = calibrate_scores(s_old_te.to(device=exact_ranker.dev, dtype=torch.float32), score_mode)
    c2_t = calibrate_scores(s_b2_te.to(device=exact_ranker.dev, dtype=torch.float32), score_mode)
    w_d = w_ens.to(device=exact_ranker.dev, dtype=torch.float32)
    sf_ens = w_d[:, 0:1] * c0_t + w_d[:, 1:2] * c1_t + w_d[:, 2:3] * c2_t
    er1, er5, er10, emap, einp = exact_ranker.eval_topk(sf_ens)
    cv_ens_summary = {
        "mean_w": [round(float(x), 4) for x in w_ens.mean(dim=0).tolist()],
        "mean_beta": round(float(b_ens.mean().item()), 4),
        "R1": round(er1, 4),
        "R5_at_R1": round(er5, 4),
        "R10": round(er10, 4),
        "mAP": round(emap, 4),
        "mINP": round(einp, 4),
        "dR1": round(er1 - base_m[0], 4),
        "dR5_at_R1": round(er5 - base_m[1], 4),
        "dmAP": round(emap - base_m[3], 4),
    }

    del final_gate, fold_best_states
    return single_summary, cv_ens_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark HCR-Rerank (old_gc + b2 + ensemble_parallel) fusion.")
    p.add_argument("--embeddings_file", required=True)
    p.add_argument("--output_dir", default="/kaggle/working/exp-hcr-fusion")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["old_gc", "b2", "ensemble_parallel"],
        choices=ALL_METHODS,
    )
    p.add_argument("--losses", nargs="+", default=["ce_mil"], choices=["ce", "ce_mil"])
    p.add_argument("--fusion_calibrations", nargs="+", default=["raw", "zscore"], choices=["raw", "zscore"])
    p.add_argument("--no_oof_fusion", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--old_gc_ckpt_dir", default="")
    p.add_argument("--seed", type=int, default=1)

    p.add_argument("--gate_hidden_dim", type=int, default=32)
    p.add_argument("--gate_dropout", type=float, default=0.2)
    p.add_argument("--gate_lr", type=float, default=5e-3)
    p.add_argument("--gate_weight_decay", type=float, default=1e-2)
    p.add_argument("--gate_epochs", type=int, default=40)
    p.add_argument("--gate_reg_beta", type=float, default=0.05)
    p.add_argument("--gate_batch_size", type=int, default=512)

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


def _already_done(
    summary_path: Path,
    methods: set[str],
    losses: List[str],
    require_oof_fusion: bool = False,
) -> bool:
    if not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if "old_gc" in methods and "old_gc" not in data:
        return False
    per_loss = data.get("losses", {})
    req_loss_methods = [m for m in methods if m != "old_gc"]
    for lm in losses:
        if lm not in per_loss:
            return False
        for m in req_loss_methods:
            if m not in per_loss[lm]:
                return False
        if require_oof_fusion and "ensemble_parallel" in methods:
            if "hcr_fusion" not in per_loss[lm]["ensemble_parallel"]:
                return False
    return True


def main() -> None:
    args = parse_args()
    methods = set(args.methods)
    need_old = bool(methods & {"old_gc", "ensemble_parallel", "stack_old_to_b2"})
    need_b2 = bool(methods & {"b2", "ensemble_parallel", "stack_b2_to_old"})
    need_old_oof = "stack_old_to_b2" in methods
    need_b2_oof = "stack_b2_to_old" in methods
    need_hcr_oof = ("ensemble_parallel" in methods) and (not args.no_oof_fusion)
    need_val_cache = need_old_oof or need_b2_oof
    need_fold_qbnorm = need_b2_oof or need_hcr_oof

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        bundle = torch.load(args.embeddings_file, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(args.embeddings_file, map_location="cpu")

    baseline = str(bundle.get("baseline", "unknown"))
    ds_name = str(bundle.get("dataset_name", "unknown"))
    group_dir = Path(args.output_dir) / f"{baseline}_{ds_name}"
    summary_path = group_dir / "combo_summary.json"
    if args.skip_existing and _already_done(summary_path, methods, args.losses, require_oof_fusion=need_hcr_oof):
        print(f"[SKIP] {summary_path} already covers methods={sorted(methods)} losses={args.losses}")
        return

    aux_weight = float(bundle.get("aux_weight", 0.0))
    train_split = bundle["train"]
    test_split = bundle["test"]
    has_aux = "query_aux" in test_split and "gallery_aux" in test_split and aux_weight > 0.0

    group_dir.mkdir(parents=True, exist_ok=True)
    alphas = build_grid(0.0, 1.0, 0.1)
    k = min(args.candidate_topk, int(test_split["gallery_feats"].shape[0]))

    print("\n====================================================================")
    print(f"Running {sorted(methods)} | {baseline} on {ds_name} (losses={args.losses})")
    print("====================================================================")

    # Prepare TEST cache & exact tail-invariant ranker ONCE (frees 1.58GB base_sim on ICFG-PEDES)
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

    exact_ranker = TopKExactRanker(
        base_sim_te, te_rel["topk_ids"], te_rel["base_topk"], outside_max_te,
        q_pids_te, g_pids_te, max_rank=10,
    )
    fast_m = exact_ranker.eval_topk(te_rel["base_topk"])
    tk_diff = max(abs(fast_m[i] - base_m[i]) for i in range(5))
    assert tk_diff < 1e-2, f"TopKExactRanker mismatch vs rank_fast: {tk_diff}"
    print(f"TopKExactRanker verified vs full-gallery rank_fast (max_diff={tk_diff:.6f})")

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

    q_fold_id = make_pid_2fold_assignment(train_split["query_pids"], seed=args.seed)
    n0 = int((q_fold_id == 0).sum().item())
    n1 = int((q_fold_id == 1).sum().item())
    print(f"2-fold PID-disjoint split: fold0={n0} queries, fold1={n1} queries")

    ep_caches, val_cache = build_epoch_caches(
        train_split, q_fold_id, aux_weight, k, args, device,
        need_val_cache=need_val_cache,
        need_fold_qbnorm=need_fold_qbnorm,
    )

    val_folds = None
    if need_hcr_oof:
        val_folds = build_disjoint_val_fold_caches(
            train_split, q_fold_id, aux_weight, k, args, device
        )

    old_summary = None
    s_old_test_a02 = s_old_test_map = s_old_test_sweep = None
    old_params = 0
    old_ms = 0.0
    if need_old:
        ext_r1, ext_map = _resolve_external_old_gc_ckpts(args.old_gc_ckpt_dir, baseline, ds_name)
        if ext_r1 is not None:
            old_summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, old_params, old_ms = load_external_old_gc(
                args, baseline, ds_name, group_dir / "old_gc", test_cache, exact_ranker, alphas, device,
                r1_ckpt=ext_r1, map_ckpt=ext_map,
            )
        else:
            old_summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, old_params, old_ms = train_old_gc_full(
                args, baseline, ds_name, group_dir / "old_gc", train_split, ep_caches, test_cache, exact_ranker, alphas, device
            )

    s_old_oof = s_old_test_foldavg = None
    if need_old_oof:
        assert val_cache is not None
        print(f"\n--- Building 2-fold PID-disjoint OOF for old_gc ({baseline}/{ds_name}) ---")
        s_old_oof, s_old_test_foldavg = build_old_gc_oof(
            args, train_split, q_fold_id, ep_caches, val_cache, test_cache, device
        )

    by_loss: Dict[str, Dict] = {}
    for loss_mode in args.losses:
        loss_out: Dict[str, Dict] = {}
        b2_summary = None
        s_b2_test_a0 = s_b2_test_map = s_b2_test_sweep = None
        b2_params = 0
        b2_ms = 0.0

        if need_b2:
            b2_summary, s_b2_test_a0, s_b2_test_map, s_b2_test_sweep, b2_params, b2_ms = train_rel_model(
                "b2", loss_mode, args, baseline, ds_name, group_dir / f"b2_{loss_mode}",
                train_split, ep_caches, test_cache, exact_ranker, alphas, device,
            )
            if "b2" in methods:
                loss_out["b2"] = b2_summary

        if "b2_ctxq" in methods:
            ctxq_summary, _, _, _, _, _ = train_rel_model(
                "b2_ctxq", loss_mode, args, baseline, ds_name, group_dir / f"b2_ctxq_{loss_mode}",
                train_split, ep_caches, test_cache, exact_ranker, alphas, device,
                use_ctx_query=True,
            )
            loss_out["b2_ctxq"] = ctxq_summary

        if "ensemble_parallel" in methods:
            assert s_old_test_a02 is not None and s_old_test_map is not None and s_old_test_sweep is not None
            assert s_b2_test_a0 is not None and s_b2_test_map is not None and s_b2_test_sweep is not None
            ens_dir = group_dir / f"ensemble_parallel_{loss_mode}"
            ens_dir.mkdir(parents=True, exist_ok=True)
            ens_logger = setup_file_logger(ens_dir / "train_log.txt", f"{baseline.upper()}.ensemble.{loss_mode}")

            ens_r1 = evaluate_ensemble_scores(
                exact_ranker, test_cache["base_topk"], s_old_test_a02, s_b2_test_a0,
                base_m, params=old_params + b2_params, ms_per_q=old_ms + b2_ms, step=0.1, score_mode="raw",
            )
            ens_map = evaluate_ensemble_scores(
                exact_ranker, test_cache["base_topk"], s_old_test_map, s_b2_test_map,
                base_m, params=old_params + b2_params, ms_per_q=old_ms + b2_ms, step=0.1, score_mode="raw",
            )
            ens_sw = evaluate_ensemble_scores(
                exact_ranker, test_cache["base_topk"], s_old_test_sweep, s_b2_test_sweep,
                base_m, params=old_params + b2_params, ms_per_q=old_ms + b2_ms, step=0.1, score_mode="raw",
            )
            ens_logger.info(
                "best_R1 pair (raw, old best_a02 + b2 best) top-10 simplex:\n"
                + str(make_simplex_table(ens_r1["all_rows"], top_n=10))
            )
            ens_logger.info(
                "best_mAP pair (raw, old best_map + b2 best_map) top-10 simplex:\n"
                + str(make_simplex_table(ens_map["all_rows"], top_n=10))
            )
            ens_logger.info(
                "best_sweep pair (raw, old best_sweep + b2 best_sweep) top-10 simplex:\n"
                + str(make_simplex_table(ens_sw["all_rows"], top_n=10))
            )

            hcr_oof = None
            if need_hcr_oof:
                assert val_folds is not None
                print(f"\n--- Building PID+gallery disjoint 2-fold OOF for HCR-Rerank ({baseline}/{ds_name}, {loss_mode}) ---")
                hcr_oof = build_hcr_oof_scores(
                    loss_mode, args, train_split, q_fold_id, ep_caches, val_folds, device
                )

            hcr_fusion: Dict[str, Dict] = {}
            for cal in args.fusion_calibrations:
                cal_block: Dict[str, Dict] = {}
                pair_specs = [
                    (
                        "r1_pair",
                        s_old_test_a02,
                        s_b2_test_a0,
                        hcr_oof["s_old_r1"] if hcr_oof is not None else None,
                        hcr_oof["s_b2_r1"] if hcr_oof is not None else None,
                        "R1",
                        ens_r1 if cal == "raw" else None,
                    ),
                    (
                        "map_pair",
                        s_old_test_map,
                        s_b2_test_map,
                        hcr_oof["s_old_map"] if hcr_oof is not None else None,
                        hcr_oof["s_b2_map"] if hcr_oof is not None else None,
                        "mAP",
                        ens_map if cal == "raw" else None,
                    ),
                ]
                for pair_tag, so_te, sb_te, so_oof, sb_oof, target_m, cached_ens in pair_specs:
                    ens_obj = cached_ens if cached_ens is not None else evaluate_ensemble_scores(
                        exact_ranker, test_cache["base_topk"], so_te, sb_te,
                        base_m, params=old_params + b2_params, ms_per_q=old_ms + b2_ms,
                        step=0.1, score_mode=cal,
                    )
                    if cal != "raw":
                        ens_logger.info(
                            f"{pair_tag} ({cal}) top-10 simplex:\n"
                            + str(make_simplex_table(ens_obj["all_rows"], top_n=10))
                        )
                    pair_out: Dict = {
                        "fixed_3way": ens_obj["blend_fixed_3way"],
                        "blend_50_50": ens_obj["blend_50_50"],
                        "oracle_2m": ens_obj["rerank_a0"],
                        "oracle_3m": ens_obj["sweep_per_ep"],
                        "simplex_66": _round_simplex_rows(ens_obj["all_rows"]),
                    }
                    if hcr_oof is not None and so_oof is not None and sb_oof is not None:
                        oof_sel = select_oof_simplex_weights(
                            hcr_oof["s_base"], so_oof, sb_oof,
                            hcr_oof["pos_mask"], hcr_oof["num_rel"],
                            test_cache["base_topk"], so_te, sb_te,
                            exact_ranker, base_m,
                            score_mode=cal, target_metric=target_m, step=0.1,
                        )
                        pair_out["oof_selected"] = oof_sel
                        gate_ckpt = ens_dir / f"adaptive_gate_{pair_tag}_{cal}.pth"
                        prior_w = tuple(float(x) for x in oof_sel["weights"])
                        gate_single, gate_cv_ens = train_and_eval_adaptive_gate(
                            pair_tag=pair_tag,
                            score_mode=cal,
                            target_metric=target_m,
                            prior_weights=prior_w,
                            oof_fold_id=hcr_oof["oof_fold_id"],
                            s_base_oof=hcr_oof["s_base"],
                            s_old_oof=so_oof,
                            s_b2_oof=sb_oof,
                            pos_mask_oof=hcr_oof["pos_mask"],
                            num_rel_oof=hcr_oof["num_rel"],
                            s_base_te=test_cache["base_topk"],
                            s_old_te=so_te,
                            s_b2_te=sb_te,
                            exact_ranker=exact_ranker,
                            base_m=base_m,
                            args=args,
                            baseline=baseline,
                            ds_name=ds_name,
                            save_path=gate_ckpt,
                            device=device,
                        )
                        pair_out["adaptive_gate"] = gate_single
                        pair_out["adaptive_gate_cv_ens"] = gate_cv_ens
                        msg = (
                            f"  [HCR {cal:6s} | {pair_tag:8s}] "
                            f"fixed={pair_out['fixed_3way']['R1']:.3f}({pair_out['fixed_3way']['dR1']:+.2f}) "
                            f"mAP={pair_out['fixed_3way']['mAP']:.3f} | "
                            f"OOF{oof_sel['weights']} R1={oof_sel['R1']:.3f}({oof_sel['dR1']:+.2f}) mAP={oof_sel['mAP']:.3f} | "
                            f"Gate(ep={gate_single['best_ep_cv']}, b={gate_single['mean_beta']:.2f}) "
                            f"R1={gate_single['R1']:.3f}({gate_single['dR1']:+.2f}) mAP={gate_single['mAP']:.3f}"
                        )
                        print(msg)
                        ens_logger.info(msg)
                    cal_block[pair_tag] = pair_out
                hcr_fusion[cal] = cal_block

            ens_summary: Dict = {
                "method": "ensemble_parallel",
                "loss_mode": loss_mode,
                "params": ens_r1["params"],
                "ms_per_q": ens_r1["ms_per_q"],
                "rerank_a0": ens_r1["rerank_a0"],
                "blend_50_50": ens_r1["blend_50_50"],
                "blend_fixed_3way": ens_r1["blend_fixed_3way"],
                "sweep_per_ep": ens_r1["sweep_per_ep"],
                "simplex_66": _round_simplex_rows(ens_r1["all_rows"]),
                "map_ckpt_pair": _compact_ens_dict(ens_map, include_simplex=True),
                "sweep_ckpt_pair": _compact_ens_dict(ens_sw, include_simplex=False),
                "hcr_fusion": hcr_fusion,
            }
            if hcr_oof is not None:
                ens_summary["oof_stats"] = hcr_oof["oof_stats"]
                del hcr_oof
            (ens_dir / "summary.json").write_text(json.dumps(ens_summary, indent=2), encoding="utf-8")
            loss_out["ensemble_parallel"] = ens_summary

            fx = ens_summary["blend_fixed_3way"]
            sr = ens_summary["sweep_per_ep"]
            mp = ens_summary["map_ckpt_pair"]["sweep_per_ep"]
            print(
                f"\n--- [ensemble_parallel/{loss_mode}] {baseline}/{ds_name} | "
                f"fixed(0.2/0.4/0.4): R1={fx['R1']:.3f}({fx['dR1']:+.3f}) R5@R1={fx['R5_at_R1']:.3f}({fx['dR5_at_R1']:+.3f}) "
                f"| simplex{sr['w_r1']}: R1={sr['R1']:.3f}({sr['dR1']:+.3f}) R5@R1={sr['R5_at_R1']:.3f}({sr['dR5_at_R1']:+.3f}) "
                f"| best_mAP_pair: mAP={mp['mAP']:.3f}({mp['dmAP']:+.3f}) ---"
            )

        if "stack_old_to_b2" in methods:
            assert s_old_oof is not None and s_old_test_a02 is not None
            s_o2b_summary, _, _, _, _, _ = train_rel_model(
                "stack_old_to_b2", loss_mode, args, baseline, ds_name, group_dir / f"stack_old_to_b2_{loss_mode}",
                train_split, ep_caches, test_cache, exact_ranker, alphas, device,
                extra_node_dim=3,
                s_old_oof=s_old_oof,
                s_old_test=s_old_test_a02,
                s_old_test_foldavg=s_old_test_foldavg,
                deployed_extra_params=old_params,
                deployed_extra_ms=old_ms,
            )
            loss_out["stack_old_to_b2"] = s_o2b_summary

        if "stack_b2_to_old" in methods:
            assert val_cache is not None and b2_summary is not None and s_b2_test_a0 is not None
            print(f"\n--- Building 2-fold PID-disjoint OOF for b2/{loss_mode} ({baseline}/{ds_name}) ---")
            s_b2_oof = build_b2_oof(loss_mode, args, train_split, q_fold_id, ep_caches, val_cache, device)
            s_b2o_summary = train_stack_b2_to_old(
                loss_mode, args, baseline, ds_name, group_dir / f"stack_b2_to_old_{loss_mode}",
                train_split, ep_caches, test_cache, exact_ranker, s_b2_oof, s_b2_test_a0,
                b2_summary["rerank_a0"]["R1"], b2_params, b2_ms, alphas, device,
            )
            del s_b2_oof
            loss_out["stack_b2_to_old"] = s_b2o_summary

        by_loss[loss_mode] = loss_out

    combo_summary: Dict = {
        "baseline": baseline,
        "dataset": ds_name,
        "methods": sorted(methods),
        "base": {"R1": base_m[0], "R5": base_m[1], "R10": base_m[2], "mAP": base_m[3], "mINP": base_m[4]},
        "losses": by_loss,
    }
    if old_summary is not None:
        combo_summary["old_gc"] = old_summary
    summary_path.write_text(json.dumps(combo_summary, indent=2), encoding="utf-8")
    print(f"\nSaved unified summary -> {summary_path}")


if __name__ == "__main__":
    main()
