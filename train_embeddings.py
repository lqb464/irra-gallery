"""Unified Plug-and-Play Enhanced-Simple trainer operating on pre-extracted .pt embeddings."""

from __future__ import annotations

import argparse
import logging
import math
import os
import os.path as op
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from prettytable import PrettyTable
from torch.utils.tensorboard import SummaryWriter

from model.gallery_context import GalleryContext
from solver import build_lr_scheduler, build_optimizer
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.logger import setup_logger
from utils.meter import AverageMeter
from utils.metrics import rank


def set_seed(seed: int = 1) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def meter_scalar(value) -> float:
    if torch.is_tensor(value):
        return value.detach().item()
    return float(value)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Enhanced-Simple reranker on pre-extracted .pt baseline embeddings."
    )
    ######################## general settings ########################
    parser.add_argument("--embeddings_file", required=True, help="Path to exported .pt embedding bundle.")
    parser.add_argument("--name", default="es_embed", help="Experiment name.")
    parser.add_argument("--output_dir", default="logs", help="Output directory.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval_period", type=int, default=1)
    parser.add_argument("--eval-after-epoch", type=int, default=0)
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip training, load --ckpt, and run evaluation / alpha sweep.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="",
        help="Checkpoint .pth file to load for --eval_only.",
    )

    ######################## multi-branch input ########################
    parser.add_argument(
        "--branch_mode",
        default="auto",
        choices=["auto", "concat_proj", "global_only"],
        help="How to feed dual-branch baselines (RDE, ITSELF+grab) into GalleryContext.",
    )
    parser.add_argument(
        "--aux_weight",
        type=float,
        default=None,
        help="Optional override for auxiliary branch weight (default: value stored in .pt).",
    )
    parser.add_argument(
        "--train_view_mode",
        type=str,
        default="per_epoch",
        choices=["per_epoch", "per_image", "clean"],
        help="View selection strategy when train['gallery_feats'] is 3D [M, N_img, D].",
    )
    parser.add_argument(
        "--max_train_views",
        type=int,
        default=0,
        help="If > 0, cap usable views from a 3D multi-view bundle to min(max_train_views, M).",
    )

    ######################## gallery-context architecture ########################
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument(
        "--candidate_topk",
        type=str,
        default="10",
        help="Top-K candidates during training (positive int or 'all').",
    )
    parser.add_argument(
        "--eval_candidate_topk",
        type=str,
        default=None,
        help="Optional override for Top-K during evaluation (positive int or 'all'; defaults to --candidate_topk).",
    )
    parser.add_argument("--neighbor_k", type=int, default=0)
    parser.add_argument("--memory_layers", type=int, default=1)
    parser.add_argument(
        "--rerank_alpha",
        type=str,
        default="0.2",
        help="Blend factor: 'train'/'adaptive' (query-adaptive gate), 'scalar' (single learned logit), or fixed float in [0, 1].",
    )
    parser.add_argument(
        "--alpha_cal_weight",
        type=float,
        default=0.1,
        help="Auxiliary baseline-confidence calibration weight for query-adaptive alpha gate.",
    )
    parser.add_argument(
        "--alpha_sweep",
        action="store_true",
        help="Sweep rerank_alpha from --alpha_min to --alpha_max with step --alpha_step on best checkpoint (or loaded --ckpt).",
    )
    parser.add_argument("--alpha_min", type=float, default=0.0)
    parser.add_argument("--alpha_max", type=float, default=1.0)
    parser.add_argument("--alpha_step", type=float, default=0.1)
    parser.add_argument(
        "--alpha_sweep_each_epoch",
        action="store_true",
        help="Run alpha sweep at every evaluated epoch to track per-alpha best R@1 and mAP across epochs.",
    )
    parser.add_argument("--gallery_loss_weight", type=float, default=1.0)
    parser.add_argument("--rerank_temperature", type=float, default=0.07)
    parser.add_argument("--rerank_dropout", type=float, default=0.3)
    parser.add_argument("--disable_type_embed", action="store_true",
                        help="disable learnable modality type embeddings (component b)")
    parser.add_argument("--disable_rank_embed", action="store_true")
    parser.add_argument("--disable_transformer", action="store_true",
                        help="disable Transformer encoder block (component d); falls back to linear out_proj")
    parser.add_argument("--rank_embed_dropout", type=float, default=0.5)
    parser.add_argument("--rerank_feat_noise", type=float, default=0.01)
    parser.add_argument("--rerank_label_smoothing", type=float, default=0.05)

    ######################## solver & scheduler (defaults: bs=256, 20 epochs) ########################
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Split each effective batch into N micro-batches to reduce peak VRAM at large K.",
    )
    parser.add_argument("--num_epoch", type=int, default=20)
    parser.add_argument("--lr-total-epochs", type=int, default=None)
    parser.add_argument("--optimizer", type=str, default="AdamW", help="[SGD, Adam, AdamW]")
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--lr_factor", type=float, default=5.0)
    parser.add_argument("--bias_lr_factor", type=float, default=2.0)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--weight_decay_bias", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.999)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--warmup_factor", type=float, default=0.1)
    parser.add_argument("--warmup_method", type=str, default="linear")
    parser.add_argument("--milestones", type=int, nargs="+", default=(20, 50))
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--target_lr", type=float, default=0.0)
    parser.add_argument("--power", type=float, default=0.9)

    return parser.parse_args()


def resolve_topk(spec: str | int, gallery_count: int) -> int:
    if isinstance(spec, str):
        text = spec.strip().lower()
        if text == "all":
            return gallery_count
        val = int(text)
    else:
        val = int(spec)
    if val <= 0:
        return gallery_count
    return min(val, gallery_count)


def build_alpha_grid(alpha_min: float, alpha_max: float, alpha_step: float) -> list[float]:
    if not (0.0 <= alpha_min <= alpha_max <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= alpha_min <= alpha_max <= 1.0, got ({alpha_min}, {alpha_max})"
        )
    if alpha_step <= 0.0:
        raise ValueError(f"alpha_step must be positive, got {alpha_step}")
    n_steps = int(math.floor((alpha_max - alpha_min) / alpha_step + 1e-9))
    grid = [round(min(alpha_max, alpha_min + i * alpha_step), 6) for i in range(n_steps + 1)]
    if abs(grid[-1] - alpha_max) > 1e-6:
        grid.append(round(alpha_max, 6))
    return grid


class EmbeddingReranker(nn.Module):
    """Lightweight wrapper exposing `self.gallery_context` for solver/build.py compatibility."""

    def __init__(self, args: argparse.Namespace, input_dim: int, candidate_topk: int) -> None:
        super().__init__()
        self.gallery_context = GalleryContext(
            embed_dim=args.embed_dim,
            candidate_topk=candidate_topk,
            neighbor_k=args.neighbor_k,
            memory_layers=args.memory_layers,
            rerank_alpha=args.rerank_alpha,
            rerank_temperature=args.rerank_temperature,
            dropout=args.rerank_dropout,
            use_rank_embed=not args.disable_rank_embed,
            rank_embed_dropout=args.rank_embed_dropout,
            feat_noise=args.rerank_feat_noise,
            label_smoothing=args.rerank_label_smoothing,
            input_dim=input_dim,
            use_type_embed=not args.disable_type_embed,
            use_transformer=(not args.disable_transformer and args.memory_layers > 0),
            alpha_cal_weight=args.alpha_cal_weight,
        )

    def forward(self, query_feats, cand_feats, base_scores, pos_mask):
        return self.gallery_context.training_losses_from_candidates(
            query_features=query_feats,
            candidate_features=cand_feats,
            base_scores=base_scores,
            pos_mask=pos_mask,
        )

    def rerank_similarity(
        self, q_feats, g_feats, base_similarity, return_ctx=False, eval_topk=None
    ):
        return self.gallery_context.rerank_scores(
            q_feats,
            g_feats,
            base_similarity,
            return_ctx=return_ctx,
            eval_topk=eval_topk,
        )


def _build_split_inputs(
    split_dict: Dict[str, torch.Tensor],
    branch_mode: str,
    aux_weight: float,
    device: torch.device,
    compute_full_sim: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, str]:
    q_main = split_dict["query_feats"]
    g_main = split_dict["gallery_feats"]
    q_pids = split_dict["query_pids"].to(torch.int64)
    g_pids = split_dict["gallery_pids"].to(torch.int64)

    has_aux = "query_aux" in split_dict and "gallery_aux" in split_dict and aux_weight > 0.0
    if branch_mode == "concat_proj" and not has_aux:
        raise ValueError("--branch_mode concat_proj requested, but .pt bundle has no auxiliary branch (or aux_weight <= 0).")

    use_concat = has_aux and branch_mode in ("auto", "concat_proj")
    effective_mode = "concat_proj" if use_concat else "global_only"

    if use_concat:
        q_aux = split_dict["query_aux"]
        g_aux = split_dict["gallery_aux"]
        w1 = math.sqrt(max(0.0, 1.0 - aux_weight))
        w2 = math.sqrt(max(0.0, aux_weight))

        q_in = torch.cat([w1 * q_main.float(), w2 * q_aux.float()], dim=-1)
        q_in = F.normalize(q_in, dim=-1).half()

        g_in = torch.cat([w1 * g_main.float(), w2 * g_aux.float()], dim=-1)
        g_in = F.normalize(g_in, dim=-1).half()
    else:
        q_in = q_main
        g_in = g_main

    base_similarity = None
    if compute_full_sim:
        num_q, num_g = q_main.shape[0], g_main.shape[0]
        use_cpu = (num_q * num_g) > 50_000_000 or device.type == "cpu"
        sim_device = torch.device("cpu") if use_cpu else device
        base_similarity = torch.empty((num_q, num_g), dtype=torch.float32, device=sim_device)

        g_main_dev = g_main.to(device=device, dtype=torch.float32)
        g_aux_dev = (
            split_dict["gallery_aux"].to(device=device, dtype=torch.float32)
            if has_aux
            else None
        )
        for start in range(0, num_q, 1024):
            end = min(start + 1024, num_q)
            sim_chunk = q_main[start:end].to(device=device, dtype=torch.float32) @ g_main_dev.t()
            if has_aux and g_aux_dev is not None:
                sim_aux = (
                    split_dict["query_aux"][start:end].to(device=device, dtype=torch.float32)
                    @ g_aux_dev.t()
                )
                sim_chunk = (1.0 - aux_weight) * sim_chunk + aux_weight * sim_aux
            base_similarity[start:end] = sim_chunk.to(device=sim_device)

    return q_in, g_in, q_pids, g_pids, base_similarity, effective_mode


def _select_train_view_split(
    train_split: Dict[str, torch.Tensor],
    view_mode: str,
    epoch: int,
    max_views: int,
    seed: int,
) -> Tuple[Dict[str, torch.Tensor], int, str]:
    g_feats = train_split["gallery_feats"]
    if g_feats.ndim == 2:
        return train_split, 1, "single"
    if g_feats.ndim != 3:
        raise ValueError(
            f"Expected train['gallery_feats'] to be 2D or 3D, got shape {tuple(g_feats.shape)}"
        )

    total_views, num_imgs = int(g_feats.shape[0]), int(g_feats.shape[1])
    usable_views = min(total_views, max_views) if max_views > 0 else total_views
    has_aux = "gallery_aux" in train_split

    if view_mode == "clean" or usable_views == 1:
        selected_g = g_feats[0]
        selected_aux = train_split["gallery_aux"][0] if has_aux else None
        tag = "clean(view=0)"
    elif view_mode == "per_epoch":
        v = (epoch - 1) % usable_views
        selected_g = g_feats[v]
        selected_aux = train_split["gallery_aux"][v] if has_aux else None
        tag = f"per_epoch(view={v}/{usable_views})"
    elif view_mode == "per_image":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + epoch * 7919)
        v_ids = torch.randint(0, usable_views, (num_imgs,), generator=gen)
        img_ids = torch.arange(num_imgs)
        selected_g = g_feats[v_ids, img_ids]
        selected_aux = train_split["gallery_aux"][v_ids, img_ids] if has_aux else None
        tag = f"per_image(M={usable_views})"
    else:
        raise ValueError(f"Unsupported --train_view_mode: {view_mode}")

    selected: Dict[str, torch.Tensor] = {
        "gallery_feats": selected_g,
        "gallery_pids": train_split["gallery_pids"],
        "query_feats": train_split["query_feats"],
        "query_pids": train_split["query_pids"],
    }
    if "query_aux" in train_split and selected_aux is not None:
        selected["query_aux"] = train_split["query_aux"]
        selected["gallery_aux"] = selected_aux
    return selected, usable_views, tag


@torch.no_grad()
def prepare_train_cache(
    train_split: Dict[str, torch.Tensor],
    branch_mode: str,
    aux_weight: float,
    candidate_topk: int,
    device: torch.device,
    logger: logging.Logger,
    log_prefix: str = "Pre-extracted",
) -> Dict[str, torch.Tensor]:
    q_in, g_in, q_pids, g_pids, _, effective_mode = _build_split_inputs(
        train_split, branch_mode, aux_weight, device, compute_full_sim=False
    )

    q_main = train_split["query_feats"]
    g_main = train_split["gallery_feats"]
    has_aux = "query_aux" in train_split and "gallery_aux" in train_split and aux_weight > 0.0

    num_imgs = g_main.shape[0]
    num_queries = q_main.shape[0]
    k = min(candidate_topk, num_imgs)

    g_main_dev = g_main.to(device=device, dtype=torch.float32)
    g_aux_dev = (
        train_split["gallery_aux"].to(device=device, dtype=torch.float32)
        if has_aux
        else None
    )
    g_pids_dev = g_pids.to(device=device)
    q_pids_dev = q_pids.to(device=device)

    active_q_chunks, idx_chunks, base_chunks, pos_chunks = [], [], [], []
    r1_hits = r5_hits = rk_hits = 0

    for start in range(0, num_queries, 512):
        end = min(start + 512, num_queries)
        sim = q_main[start:end].to(device=device, dtype=torch.float32) @ g_main_dev.t()
        if has_aux and g_aux_dev is not None:
            sim_aux = (
                train_split["query_aux"][start:end].to(device=device, dtype=torch.float32)
                @ g_aux_dev.t()
            )
            sim = (1.0 - aux_weight) * sim + aux_weight * sim_aux

        vals, idx = sim.topk(k, dim=1, largest=True, sorted=True)
        pos = g_pids_dev[idx] == q_pids_dev[start:end].unsqueeze(1)

        r1_hits += int(pos[:, :1].any(dim=1).sum().item())
        r5_hits += int(pos[:, : min(5, k)].any(dim=1).sum().item())
        rk_hits += int(pos.any(dim=1).sum().item())

        pos_counts = pos.sum(dim=1)
        active = (pos_counts > 0) & (pos_counts < k)
        if active.any():
            active_idx = torch.nonzero(active, as_tuple=False).squeeze(1).cpu()
            active_q_chunks.append(q_in[start:end][active_idx])
            idx_chunks.append(idx[active].cpu())
            base_chunks.append(vals[active].float().cpu())
            pos_chunks.append(pos[active].float().cpu())

    del g_main_dev, g_aux_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not active_q_chunks:
        raise RuntimeError(
            "No active training queries found with both positive and negative candidates in top-K."
        )

    active_q = torch.cat(active_q_chunks, dim=0)
    topk_indices = torch.cat(idx_chunks, dim=0)
    topk_base = torch.cat(base_chunks, dim=0)
    topk_pos = torch.cat(pos_chunks, dim=0)

    r1 = 100.0 * r1_hits / max(1, num_queries)
    rk = 100.0 * rk_hits / max(1, num_queries)
    msg = (
        f"{log_prefix} {num_imgs} train images, {active_q.shape[0]}/{num_queries} active queries "
        f"(K={k}, mode={effective_mode}, feat_dim={g_in.shape[1]}) | train base R@1={r1:.2f}%"
    )
    if k >= 5:
        r5 = 100.0 * r5_hits / max(1, num_queries)
        msg += f" R@5={r5:.2f}%"
    msg += f" R@{k}={rk:.2f}%"
    logger.info(msg)

    # Keep large high-dimensional gallery tensors in fp16 / CPU if oversized to avoid VRAM OOM on T4
    keep_on_gpu = device.type == "cuda" and (g_in.numel() <= 60_000_000)
    feat_device = device if keep_on_gpu else torch.device("cpu")

    return {
        "gallery_feats": g_in.to(device=feat_device),
        "query_feats": active_q.to(device=feat_device),
        "topk_indices": topk_indices.to(device=feat_device),
        "topk_base": topk_base.to(device=device),
        "topk_pos": topk_pos.to(device=device),
    }


class EmbeddingEvaluator:
    def __init__(
        self,
        test_split: Dict[str, torch.Tensor],
        branch_mode: str,
        aux_weight: float,
        device: torch.device,
        eval_topk: int | None = None,
        logger_name: str = "RERANKER.eval",
    ) -> None:
        self.logger = logging.getLogger(logger_name)
        self.device = device
        self.eval_topk = eval_topk
        self.last_rerank_ms_per_q = 0.0
        q_in, g_in, q_pids, g_pids, base_sim, _ = _build_split_inputs(
            test_split, branch_mode, aux_weight, device, compute_full_sim=True
        )
        # Keep test feature tensors in fp16 on GPU if compact enough, else CPU
        keep_feats_gpu = device.type == "cuda" and (g_in.numel() + q_in.numel() <= 60_000_000)
        feat_dev = device if keep_feats_gpu else torch.device("cpu")
        self.q_feats = q_in.to(device=feat_dev)
        self.g_feats = g_in.to(device=feat_dev)
        self.q_pids = q_pids
        self.g_pids = g_pids
        self.base_similarity = base_sim
        self._cached_base_row = None

    def eval(self, model: EmbeddingReranker) -> Dict[str, Tuple[float, float]]:
        model.eval()
        table = PrettyTable(["task", "R1", "R5", "R10", "mAP", "mINP"])
        results: Dict[str, Tuple[float, float]] = {}

        def add_row(label: str, scores: torch.Tensor) -> Tuple[float, float]:
            cmc, mean_ap, mean_inp, _ = rank(
                similarity=scores,
                q_pids=self.q_pids,
                g_pids=self.g_pids,
                max_rank=10,
                get_mAP=True,
            )
            r1 = float(cmc[0].item())
            r5 = float(cmc[4].item())
            r10 = float(cmc[9].item())
            m_ap = float(mean_ap.item())
            m_inp = float(mean_inp.item())
            table.add_row([label, r1, r5, r10, m_ap, m_inp])
            return r1, m_ap

        if self._cached_base_row is None:
            cmc, mean_ap, mean_inp, _ = rank(
                similarity=self.base_similarity,
                q_pids=self.q_pids,
                g_pids=self.g_pids,
                max_rank=10,
                get_mAP=True,
            )
            self._cached_base_row = (
                float(cmc[0].item()),
                float(cmc[4].item()),
                float(cmc[9].item()),
                float(mean_ap.item()),
                float(mean_inp.item()),
            )
        b_r1, b_r5, b_r10, b_map, b_minp = self._cached_base_row
        table.add_row(["t2i-base", b_r1, b_r5, b_r10, b_map, b_minp])
        results["t2i-base"] = (b_r1, b_map)

        alpha_mode = model.gallery_context.alpha_mode
        alpha_val = float(model.gallery_context.rerank_alpha.detach().cpu())
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if alpha_mode == "adaptive" or alpha_val > 0.0:
            gal_scores, ctx_scores = model.rerank_similarity(
                self.q_feats,
                self.g_feats,
                self.base_similarity,
                return_ctx=True,
                eval_topk=self.eval_topk,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.last_rerank_ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, len(self.q_pids))
            gal_label = "t2i-gallery"
            results["t2i-gallery"] = add_row(gal_label, gal_scores)
            del gal_scores
            results["t2i-ctx"] = add_row("t2i-ctx", ctx_scores)
            del ctx_scores
        else:
            gal_scores = model.rerank_similarity(
                self.q_feats,
                self.g_feats,
                self.base_similarity,
                return_ctx=False,
                eval_topk=self.eval_topk,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.last_rerank_ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, len(self.q_pids))
            results["t2i-gallery"] = add_row("t2i-gallery", gal_scores)
            del gal_scores

        for col in ("R1", "R5", "R10", "mAP", "mINP"):
            table.custom_format[col] = lambda f, v: f"{v:.3f}"
        self.logger.info("\n" + str(table))
        return results

    def _ensure_base_row(self) -> Tuple[float, float, float, float, float]:
        if self._cached_base_row is None:
            cmc, mean_ap, mean_inp, _ = rank(
                similarity=self.base_similarity,
                q_pids=self.q_pids,
                g_pids=self.g_pids,
                max_rank=10,
                get_mAP=True,
            )
            self._cached_base_row = (
                float(cmc[0].item()),
                float(cmc[4].item()),
                float(cmc[9].item()),
                float(mean_ap.item()),
                float(mean_inp.item()),
            )
        return self._cached_base_row

    def eval_alpha_sweep(
        self, model: EmbeddingReranker, alphas: list[float], log_table: bool = True
    ) -> list[dict]:
        model.eval()
        b_r1, _, _, b_map, _ = self._ensure_base_row()
        precomputed = model.gallery_context.precompute_topk_ctx(
            self.q_feats,
            self.g_feats,
            self.base_similarity,
            eval_topk=self.eval_topk,
        )

        rows: list[dict] = []
        table = PrettyTable(["alpha", "R1", "R5", "R10", "mAP", "mINP", "dR1", "dmAP"])
        for a in alphas:
            scores = model.gallery_context.apply_alpha_to_precomputed(
                self.base_similarity, precomputed, a
            )
            cmc, mean_ap, mean_inp, _ = rank(
                similarity=scores,
                q_pids=self.q_pids,
                g_pids=self.g_pids,
                max_rank=10,
                get_mAP=True,
            )
            del scores
            r1 = float(cmc[0].item())
            r5 = float(cmc[4].item())
            r10 = float(cmc[9].item())
            m_ap = float(mean_ap.item())
            m_inp = float(mean_inp.item())
            row = {
                "alpha": a,
                "R1": r1,
                "R5": r5,
                "R10": r10,
                "mAP": m_ap,
                "mINP": m_inp,
                "dR1": r1 - b_r1,
                "dmAP": m_ap - b_map,
            }
            rows.append(row)
            table.add_row([a, r1, r5, r10, m_ap, m_inp, row["dR1"], row["dmAP"]])

        if log_table:
            table.custom_format["alpha"] = lambda f, v: f"{v:.2f}"
            for col in ("R1", "R5", "R10", "mAP", "mINP"):
                table.custom_format[col] = lambda f, v: f"{v:.3f}"
            for col in ("dR1", "dmAP"):
                table.custom_format[col] = lambda f, v: f"{v:+.3f}"
            self.logger.info("\n" + str(table))

        return rows


def main() -> None:
    args = get_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        bundle = torch.load(args.embeddings_file, map_location="cpu", weights_only=False)
    except TypeError:
        bundle = torch.load(args.embeddings_file, map_location="cpu")

    baseline = bundle.get("baseline", "unknown")
    dataset_name = bundle.get("dataset_name", "unknown")
    source_dataset = bundle.get("source_dataset", dataset_name)
    ds_tag = dataset_name if source_dataset == dataset_name else f"{source_dataset}_to_{dataset_name}"
    stored_aux_weight = float(bundle.get("aux_weight", 0.0))
    aux_weight = stored_aux_weight if args.aux_weight is None else float(args.aux_weight)

    cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    args.output_dir = op.join(args.output_dir, f"{baseline}_{ds_tag}", f"{cur_time}_{args.name}")
    log_prefix = str(baseline).upper()
    train_logger_name = f"{log_prefix}.train"
    eval_logger_name = f"{log_prefix}.eval"
    logger = setup_logger(log_prefix, save_dir=args.output_dir, if_train=True, distributed_rank=0)

    class EpochConsoleFilter(logging.Filter):
        def filter(self, record):
            message = record.getMessage()
            if record.name == train_logger_name:
                return (
                    message.startswith("Epoch ")
                    or message.startswith("Pre-extracted ")
                    or message.startswith("GalleryContext ")
                    or message.startswith("Best summary ")
                    or message.startswith("Alpha sweep ")
                )
            if record.name == eval_logger_name:
                return (
                    ("task" in message or "alpha" in message)
                    and "R1" in message
                    and "mAP" in message
                )
            return False

    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            handler.addFilter(EpochConsoleFilter())

    save_train_configs(args.output_dir, args)

    train_logger = logging.getLogger(train_logger_name)
    has_train_split = bundle.get("train") is not None
    num_test_imgs = int(bundle["test"]["gallery_feats"].shape[0])
    if not args.eval_only and not has_train_split:
        raise ValueError(
            "Embedding bundle was exported with --test_only (no train split). Run with --eval_only."
        )
    num_train_imgs = (
        int(bundle["train"]["gallery_feats"].shape[-2]) if has_train_split else num_test_imgs
    )
    alphas = (
        build_alpha_grid(args.alpha_min, args.alpha_max, args.alpha_step)
        if (args.alpha_sweep or args.alpha_sweep_each_epoch)
        else []
    )

    if args.eval_only:
        if not args.ckpt or not op.isfile(args.ckpt):
            raise FileNotFoundError(f"--eval_only requires a valid --ckpt file, got: {args.ckpt!r}")
        try:
            ckpt_obj = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt_obj = torch.load(args.ckpt, map_location="cpu")
        raw_sd = ckpt_obj["model"] if isinstance(ckpt_obj, dict) and "model" in ckpt_obj else ckpt_obj
        state_dict = {
            (k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()
        }

        eval_branch_mode = args.branch_mode
        if "gallery_context.in_proj.weight" not in state_dict and eval_branch_mode == "auto":
            eval_branch_mode = "global_only"

        if "gallery_context.rank_embed.weight" in state_dict:
            model_topk = int(state_dict["gallery_context.rank_embed.weight"].shape[0]) - 1
        else:
            model_topk = resolve_topk(args.candidate_topk, num_test_imgs)

        eval_topk = (
            resolve_topk(args.eval_candidate_topk, num_test_imgs)
            if args.eval_candidate_topk is not None
            else min(model_topk, num_test_imgs)
        )

        evaluator = EmbeddingEvaluator(
            bundle["test"],
            eval_branch_mode,
            aux_weight,
            device,
            eval_topk=eval_topk,
            logger_name=eval_logger_name,
        )

        ckpt_args = argparse.Namespace(**vars(args))
        ckpt_args.disable_type_embed = "gallery_context.type_embed.weight" not in state_dict
        ckpt_args.disable_rank_embed = "gallery_context.rank_embed.weight" not in state_dict
        ckpt_args.disable_transformer = not any(
            k.startswith("gallery_context.memory_encoder.") for k in state_dict
        )
        if any(k.startswith("gallery_context.alpha_gate.") for k in state_dict):
            ckpt_args.rerank_alpha = "adaptive"
        elif "gallery_context.rerank_alpha_logit" in state_dict:
            ckpt_args.rerank_alpha = "scalar"

        input_dim = int(evaluator.g_feats.shape[1])
        model = EmbeddingReranker(ckpt_args, input_dim=input_dim, candidate_topk=model_topk).to(device)
        model.load_state_dict(state_dict, strict=True)
        train_logger.info(
            f"Alpha sweep eval-only loaded {args.ckpt} | baseline={baseline} dataset={ds_tag} "
            f"model_K={model_topk} eval_K={eval_topk}"
        )
        evaluator.eval(model)
        if args.alpha_sweep:
            sweep_rows = evaluator.eval_alpha_sweep(model, alphas, log_table=True)
            best_r1_row = max(sweep_rows, key=lambda r: r["R1"])
            best_map_row = max(sweep_rows, key=lambda r: r["mAP"])
            train_logger.info(
                f"Alpha sweep best ({baseline} on {ds_tag}) | "
                f"best R@1={best_r1_row['R1']:.3f} (alpha={best_r1_row['alpha']:.2f}, dR1={best_r1_row['dR1']:+.3f}) | "
                f"best mAP={best_map_row['mAP']:.3f} (alpha={best_map_row['alpha']:.2f}, dmAP={best_map_row['dmAP']:+.3f})"
            )
        return

    train_topk = resolve_topk(args.candidate_topk, num_train_imgs)
    eval_topk = (
        resolve_topk(args.eval_candidate_topk, num_test_imgs)
        if args.eval_candidate_topk is not None
        else min(train_topk, num_test_imgs)
    )

    if train_topk > 1000 and not args.disable_transformer and args.memory_layers > 0:
        approx_gb_1q = 8 * 4 * ((train_topk + 1) ** 2) / 1e9
        train_logger.warning(
            f"Large train_K={train_topk} with Transformer enabled requires O(L^2) self-attention "
            f"(~{approx_gb_1q:.2f} GB per query attention tensor alone) and may OOM on a 16GB GPU. "
            f"Consider smaller --candidate_topk (e.g., 100) with --eval_candidate_topk all, or --disable_transformer."
        )

    train_split_raw = bundle["train"]
    is_3d = train_split_raw["gallery_feats"].ndim == 3
    available_views = int(train_split_raw["gallery_feats"].shape[0]) if is_3d else 1
    initial_split, usable_views, init_view_tag = _select_train_view_split(
        train_split_raw, args.train_view_mode, epoch=1, max_views=args.max_train_views, seed=args.seed
    )
    dynamic_views = is_3d and usable_views > 1 and args.train_view_mode in ("per_epoch", "per_image")
    view_info = f"{usable_views}({args.train_view_mode if dynamic_views else 'static'})"

    train_cache = prepare_train_cache(
        initial_split,
        args.branch_mode,
        aux_weight,
        train_topk,
        device,
        train_logger,
        log_prefix="Pre-extracted",
    )
    del initial_split
    if is_3d:
        train_logger.info(
            f"Multi-view train cache detected: available_views={available_views}, "
            f"usable_views={usable_views}, mode={args.train_view_mode}, dynamic={dynamic_views}, "
            f"ep1_tag={init_view_tag}"
        )
    evaluator = EmbeddingEvaluator(
        bundle["test"],
        args.branch_mode,
        aux_weight,
        device,
        eval_topk=eval_topk,
        logger_name=eval_logger_name,
    )

    input_dim = int(train_cache["gallery_feats"].shape[1])
    model = EmbeddingReranker(args, input_dim=input_dim, candidate_topk=train_topk).to(device)
    total_params = sum(p.numel() for p in model.gallery_context.parameters() if p.requires_grad)
    in_proj_params = (
        sum(p.numel() for p in model.gallery_context.in_proj.parameters())
        if model.gallery_context.in_proj is not None
        else 0
    )
    active_parts = []
    if args.rerank_feat_noise > 0.0:
        active_parts.append("a")
    if not args.disable_type_embed:
        active_parts.append("b")
    if not args.disable_rank_embed:
        active_parts.append("c")
    if not args.disable_transformer and args.memory_layers > 0:
        active_parts.append("d")
    comp_tag = "+".join(active_parts) if active_parts else "none"

    train_logger.info(
        f"GalleryContext params={total_params:,} (in_proj={in_proj_params:,}, "
        f"input_dim={input_dim}, embed_dim={args.embed_dim}, components={comp_tag}, "
        f"train_K={train_topk}, eval_K={eval_topk}, views={view_info}, grad_accum={args.grad_accum_steps}) | "
        f"baseline={baseline} dataset={ds_tag} aux_weight={aux_weight:.2f}"
    )

    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)
    checkpointer = Checkpointer(
        model, optimizer, scheduler, args.output_dir, save_to_disk=True, logger=train_logger
    )

    gallery_feats = train_cache["gallery_feats"]
    query_feats = train_cache["query_feats"]
    topk_indices = train_cache["topk_indices"]
    topk_base = train_cache["topk_base"]
    topk_pos = train_cache["topk_pos"]
    num_active = query_feats.shape[0]
    gallery_params = [p for p in model.parameters() if p.requires_grad]

    meters = {
        "gallery_rank_loss": AverageMeter(),
        "gallery_ctx_acc": AverageMeter(),
        "gallery_candidate_count": AverageMeter(),
    }
    tb_writer = SummaryWriter(log_dir=args.output_dir)

    best_gal_r1 = -1.0
    best_gal_r1_ep = 0
    best_gal_map = -1.0
    best_gal_map_ep = 0
    best_ctx_r1 = -1.0
    best_ctx_map = -1.0
    best_sweep_ep_r1 = -1.0
    best_sweep_ep_r1_alpha = 0.0
    best_sweep_ep_r1_ep = 0
    per_alpha_best = (
        {a: {"r1": -1.0, "r1_ep": 0, "map": -1.0, "map_ep": 0} for a in alphas}
        if args.alpha_sweep_each_epoch
        else {}
    )

    for epoch in range(1, args.num_epoch + 1):
        if dynamic_views and epoch > 1:
            del train_cache, gallery_feats, query_feats, topk_indices, topk_base, topk_pos
            ep_split, _, view_tag = _select_train_view_split(
                train_split_raw,
                args.train_view_mode,
                epoch=epoch,
                max_views=args.max_train_views,
                seed=args.seed,
            )
            train_cache = prepare_train_cache(
                ep_split,
                args.branch_mode,
                aux_weight,
                train_topk,
                device,
                train_logger,
                log_prefix=f"Refreshed ep {epoch} ({view_tag})",
            )
            del ep_split
            gallery_feats = train_cache["gallery_feats"]
            query_feats = train_cache["query_feats"]
            topk_indices = train_cache["topk_indices"]
            topk_base = train_cache["topk_base"]
            topk_pos = train_cache["topk_pos"]
            num_active = query_feats.shape[0]

        for meter in meters.values():
            meter.reset()
        model.train()

        gen = torch.Generator(device="cpu")
        gen.manual_seed(epoch * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen).to(device=query_feats.device)

        accum = max(1, int(args.grad_accum_steps))
        for start in range(0, perm.numel(), args.batch_size):
            idx = perm[start : start + args.batch_size]
            bs_eff = idx.numel()
            optimizer.zero_grad()

            micro_batches = (
                [idx]
                if (accum == 1 or bs_eff <= 1)
                else [mb for mb in torch.tensor_split(idx, accum) if mb.numel() > 0]
            )
            for mb_idx in micro_batches:
                q_batch = query_feats[mb_idx].to(device=device, dtype=torch.float32)
                c_idx = topk_indices[mb_idx].to(device=gallery_feats.device)
                c_batch = gallery_feats[c_idx].to(device=device, dtype=torch.float32)
                base_batch = topk_base[mb_idx].to(device=device)
                pos_batch = topk_pos[mb_idx].to(device=device)

                ret = model(q_batch, c_batch, base_batch, pos_batch)
                total_loss = ret["rank"] * args.gallery_loss_weight

                mb_bs = mb_idx.numel()
                meters["gallery_rank_loss"].update(meter_scalar(total_loss), mb_bs)
                meters["gallery_ctx_acc"].update(meter_scalar(ret["ctx_acc"]), mb_bs)
                meters["gallery_candidate_count"].update(
                    meter_scalar(ret["candidate_count"]), mb_bs
                )

                scaled_loss = total_loss * (mb_bs / bs_eff)
                scaled_loss.backward()

            torch.nn.utils.clip_grad_norm_(gallery_params, max_norm=1.0)
            optimizer.step()

        tb_writer.add_scalar("lr", scheduler.get_lr()[0], epoch)
        for k, v in meters.items():
            if v.count > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()

        if epoch >= args.eval_after_epoch and epoch % args.eval_period == 0:
            eval_res = evaluator.eval(model)
            gal_r1, gal_map = eval_res["t2i-gallery"]
            if gal_r1 > best_gal_r1:
                best_gal_r1 = gal_r1
                best_gal_r1_ep = epoch
                checkpointer.save("best", num_epoch=args.num_epoch, epoch=epoch)
            if gal_map > best_gal_map:
                best_gal_map = gal_map
                best_gal_map_ep = epoch
            if "t2i-ctx" in eval_res:
                ctx_r1, ctx_map = eval_res["t2i-ctx"]
                best_ctx_r1 = max(best_ctx_r1, ctx_r1)
                best_ctx_map = max(best_ctx_map, ctx_map)
            if args.alpha_sweep_each_epoch:
                ep_rows = evaluator.eval_alpha_sweep(model, alphas, log_table=False)
                for row in ep_rows:
                    st = per_alpha_best[row["alpha"]]
                    if row["R1"] > st["r1"]:
                        st["r1"] = row["R1"]
                        st["r1_ep"] = epoch
                    if row["mAP"] > st["map"]:
                        st["map"] = row["mAP"]
                        st["map_ep"] = epoch
                ep_best_r1_row = max(ep_rows, key=lambda r: r["R1"])
                if ep_best_r1_row["R1"] > best_sweep_ep_r1:
                    best_sweep_ep_r1 = ep_best_r1_row["R1"]
                    best_sweep_ep_r1_alpha = ep_best_r1_row["alpha"]
                    best_sweep_ep_r1_ep = epoch
                    checkpointer.save("best_sweep", num_epoch=args.num_epoch, epoch=epoch)

        learned_alpha = meter_scalar(model.gallery_context.rerank_alpha)
        alpha_std = model.gallery_context.rerank_alpha_std
        tb_writer.add_scalar("rerank_alpha", learned_alpha, epoch)
        if model.gallery_context.alpha_mode == "adaptive":
            tb_writer.add_scalar("rerank_alpha_std", alpha_std, epoch)
            alpha_tag = f"rerank_alpha={learned_alpha:.4f}±{alpha_std:.4f}"
        else:
            alpha_tag = f"rerank_alpha={learned_alpha:.4f}"

        parts = [
            f"Epoch {epoch}/{args.num_epoch}",
            f"gallery_rank_loss={meters['gallery_rank_loss'].avg:.4f}",
            f"gallery_ctx_acc={meters['gallery_ctx_acc'].avg:.4f}",
            f"gallery_candidate_count={meters['gallery_candidate_count'].avg:.4f}",
            alpha_tag,
        ]
        if epoch >= args.eval_after_epoch and epoch % args.eval_period == 0:
            parts.append(f"rerank_ms/q={evaluator.last_rerank_ms_per_q:.3f}")
        train_logger.info(" | ".join(parts))

    summary = (
        f"Best summary ({baseline} on {ds_tag}) | "
        f"gal Best R@1={best_gal_r1:.3f} (ep {best_gal_r1_ep}) | "
        f"gal Best mAP={best_gal_map:.3f} (ep {best_gal_map_ep})"
    )
    if best_ctx_r1 >= 0.0:
        summary += f" | ctx Best R@1={best_ctx_r1:.3f} | ctx Best mAP={best_ctx_map:.3f}"
    train_logger.info(summary)

    if args.alpha_sweep_each_epoch and per_alpha_best:
        b_r1, _, _, b_map, _ = evaluator._ensure_base_row()
        ep_table = PrettyTable(["alpha", "BestR1", "ep_R1", "dR1", "BestmAP", "ep_mAP", "dmAP"])
        for a in alphas:
            st = per_alpha_best[a]
            ep_table.add_row(
                [a, st["r1"], st["r1_ep"], st["r1"] - b_r1, st["map"], st["map_ep"], st["map"] - b_map]
            )
        ep_table.custom_format["alpha"] = lambda f, v: f"{v:.2f}"
        for col in ("BestR1", "BestmAP"):
            ep_table.custom_format[col] = lambda f, v: f"{v:.3f}"
        for col in ("dR1", "dmAP"):
            ep_table.custom_format[col] = lambda f, v: f"{v:+.3f}"
        train_logger.info("Alpha sweep per-epoch best across all epochs:")
        evaluator.logger.info("\n" + str(ep_table))
        best_pe_a_r1 = max(alphas, key=lambda a: per_alpha_best[a]["r1"])
        best_pe_a_map = max(alphas, key=lambda a: per_alpha_best[a]["map"])
        st_r1 = per_alpha_best[best_pe_a_r1]
        st_map = per_alpha_best[best_pe_a_map]
        train_logger.info(
            f"Alpha sweep per-epoch best ({baseline} on {ds_tag}) | "
            f"best R@1={st_r1['r1']:.3f} (alpha={best_pe_a_r1:.2f}, ep={st_r1['r1_ep']}, dR1={st_r1['r1'] - b_r1:+.3f}) | "
            f"best mAP={st_map['map']:.3f} (alpha={best_pe_a_map:.2f}, ep={st_map['map_ep']}, dmAP={st_map['map'] - b_map:+.3f})"
        )

    if args.alpha_sweep:
        best_ckpt = op.join(args.output_dir, "best.pth")
        if op.isfile(best_ckpt):
            try:
                ckpt_obj = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt_obj = torch.load(best_ckpt, map_location="cpu")
            raw_sd = ckpt_obj["model"] if isinstance(ckpt_obj, dict) and "model" in ckpt_obj else ckpt_obj
            model.load_state_dict(raw_sd, strict=True)
        train_logger.info(f"Alpha sweep on best.pth (ep {best_gal_r1_ep}):")
        sweep_rows = evaluator.eval_alpha_sweep(model, alphas, log_table=True)
        best_r1_row = max(sweep_rows, key=lambda r: r["R1"])
        best_map_row = max(sweep_rows, key=lambda r: r["mAP"])
        train_logger.info(
            f"Alpha sweep best ({baseline} on {ds_tag}) | "
            f"best R@1={best_r1_row['R1']:.3f} (alpha={best_r1_row['alpha']:.2f}, dR1={best_r1_row['dR1']:+.3f}) | "
            f"best mAP={best_map_row['mAP']:.3f} (alpha={best_map_row['alpha']:.2f}, dmAP={best_map_row['dmAP']:+.3f})"
        )


if __name__ == "__main__":
    main()
