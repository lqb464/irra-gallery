"""Shared utilities for HCR-Rerank and ablation trainers."""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from prettytable import PrettyTable

from model.relational_reranker import build_relational_features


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
    qbnorm: Optional[Dict[str, torch.Tensor]],
    graph: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    is_train: bool,
    use_qbnorm_candidates: bool = False,
    tau: float = 0.07,
    compute_rel_feats: bool = True,
    rel_half: bool = False,
) -> Dict[str, Optional[torch.Tensor] | float]:
    has_aux = q_aux is not None and g_aux is not None and aux_weight > 0.0
    num_q = int(q_main.shape[0])
    bg_topm = None
    if use_qbnorm_candidates:
        assert qbnorm is not None, "qbnorm stats required when use_qbnorm_candidates=True"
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

        sel_scores = (s_b_all - 0.5 * bg_topm.unsqueeze(0)) if (use_qbnorm_candidates and bg_topm is not None) else s_b_all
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

        if compute_rel_feats:
            assert qbnorm is not None and graph is not None, "qbnorm and graph required when compute_rel_feats=True"
            cm_tk = gm_d[c_ids]
            ca_tk = ga_d[c_ids] if (has_aux and ga_d is not None) else None
            nf, ef = build_relational_features(sb_tk, sm_tk, sa_tk, cm_tk, ca_tk, c_ids, qbnorm, graph, tau=tau)
            nf_list.append(nf.cpu().half() if rel_half else nf.cpu())
            ef_list.append(ef.cpu().half() if rel_half else ef.cpu())
        sb_list.append(sb_tk.cpu())
        sm_list.append(sm_tk.cpu())
        pos_list.append(pos.float().cpu())
        idx_list.append(c_ids.cpu())
        qid_list.append(q_abs)

    del gm_d, ga_d
    return {
        "node_feats": torch.cat(nf_list, dim=0) if compute_rel_feats else None,
        "edge_feats": torch.cat(ef_list, dim=0) if compute_rel_feats else None,
        "base_topk": torch.cat(sb_list, dim=0),
        "s_main_tk": torch.cat(sm_list, dim=0),
        "pos_mask": torch.cat(pos_list, dim=0),
        "topk_ids": torch.cat(idx_list, dim=0),
        "q_abs_ids": torch.cat(qid_list, dim=0),
        "base_r1": 100.0 * r1_hits / max(1, num_q),
    }


def _lr_lambda(epoch_idx: int, warmup_epochs: int, num_epoch: int) -> float:
    if epoch_idx < warmup_epochs:
        return float(epoch_idx + 1) / max(1, warmup_epochs)
    progress = float(epoch_idx - warmup_epochs) / max(1, num_epoch - warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
