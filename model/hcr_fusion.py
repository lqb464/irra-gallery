"""Score calibration, query-level consensus features, and adaptive fusion gate for HCR-Rerank.

Provides:
  - `calibrate_scores`: per-query `"raw"` or `"zscore"` score normalization.
  - `extract_fusion_features`: 30 domain-invariant, permutation-invariant query-level features
    measuring branch confidence, pairwise agreement, and 3-way consensus.
  - `QueryAdaptiveFusionGate`: compact (~2.2K params) residual fusion gate blending a fixed
    simplex prior `prior_w` with query-adaptive simplex weights `u(q)` via `beta(q)`.
  - `compute_fusion_gate_loss`: listwise CE / CE+MIL loss plus beta shrinkage regularization.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def calibrate_scores(scores: torch.Tensor, mode: str = "raw") -> torch.Tensor:
    """Calibrate per-query candidate score vectors `[B, K]`."""
    s = scores.float()
    if mode == "raw":
        return s
    if mode == "zscore":
        mu = s.mean(dim=-1, keepdim=True)
        sd = s.std(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-6)
        return (s - mu) / sd
    raise ValueError(f"Unsupported calibration mode: {mode}")


def _normalized_entropy(probs: torch.Tensor, k: int) -> torch.Tensor:
    denom = math.log(max(2, k))
    ent = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1)
    return ent / denom


def _js_divergence(p_a: torch.Tensor, p_b: torch.Tensor) -> torch.Tensor:
    m_ab = (0.5 * (p_a + p_b)).clamp(min=1e-8)
    kl_a = (p_a * (p_a.clamp(min=1e-8).log() - m_ab.log())).sum(dim=-1)
    kl_b = (p_b * (p_b.clamp(min=1e-8).log() - m_ab.log())).sum(dim=-1)
    return 0.5 * (kl_a + kl_b)


def extract_fusion_features(
    s_base: torch.Tensor,
    s_old: torch.Tensor,
    s_b2: torch.Tensor,
) -> torch.Tensor:
    """Compute 30 domain-invariant, permutation-invariant query-level fusion features `[B, 30]`.

    Feature layout:
      - Per branch (base, old, b2) × 5 = 15:
          z_top1, z_gap12, norm_ent, raw_gap12, raw_std
      - Pairwise (base-old, base-b2, old-b2) × 4 = 12:
          pearson, top1_agree, z_l2_diff, js_div
      - 3-way consensus = 3:
          unanimous_top1, rerank_override_agree, base_top1_mean_rerank_pos
    """
    raws = [s_base.float(), s_old.float(), s_b2.float()]
    k = int(raws[0].shape[1])
    zs = [calibrate_scores(s, "zscore") for s in raws]
    ps = [F.softmax(z, dim=-1) for z in zs]
    top1_ids = [s.argmax(dim=-1) for s in raws]

    feats = []

    # Per-branch features (5 * 3 = 15)
    for r, z, p in zip(raws, zs, ps):
        if k >= 2:
            z_top2 = z.topk(2, dim=-1, largest=True, sorted=True).values
            z_top1 = z_top2[:, 0]
            z_gap12 = z_top2[:, 0] - z_top2[:, 1]
            r_top2 = r.topk(2, dim=-1, largest=True, sorted=True).values
            r_gap12 = r_top2[:, 0] - r_top2[:, 1]
        else:
            z_top1 = z[:, 0]
            z_gap12 = torch.zeros_like(z_top1)
            r_gap12 = torch.zeros_like(z_top1)
        norm_ent = _normalized_entropy(p, k)
        raw_std = r.std(dim=-1, unbiased=False)
        feats.extend([z_top1, z_gap12, norm_ent, r_gap12, raw_std])

    # Pairwise features (4 * 3 = 12)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        pearson = (zs[i] * zs[j]).mean(dim=-1)
        top1_agree = (top1_ids[i] == top1_ids[j]).float()
        z_l2_diff = ((zs[i] - zs[j]) ** 2).mean(dim=-1).clamp(min=1e-12).sqrt()
        js_div = _js_divergence(ps[i], ps[j])
        feats.extend([pearson, top1_agree, z_l2_diff, js_div])

    # 3-way consensus features (3)
    t0, t1, t2 = top1_ids
    unanimous_top1 = ((t0 == t1) & (t0 == t2)).float()
    rerank_override_agree = ((t1 == t2) & (t1 != t0)).float()

    t0_col = t0.unsqueeze(1)
    s_old_at_t0 = raws[1].gather(1, t0_col)
    s_b2_at_t0 = raws[2].gather(1, t0_col)
    rank_in_old = (raws[1] > s_old_at_t0).float().sum(dim=-1)
    rank_in_b2 = (raws[2] > s_b2_at_t0).float().sum(dim=-1)
    base_top1_mean_rerank_pos = 0.5 * (rank_in_old + rank_in_b2) / float(max(1, k - 1))
    feats.extend([unanimous_top1, rerank_override_agree, base_top1_mean_rerank_pos])

    return torch.stack(feats, dim=-1)


class QueryAdaptiveFusionGate(nn.Module):
    """Residual query-adaptive simplex fusion gate for `(s_base, s_old, s_b2)`."""

    def __init__(
        self,
        in_dim: int = 30,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        prior_weights: Tuple[float, float, float] = (0.2, 0.4, 0.4),
        init_beta_bias: float = -3.0,
        init_tau: float = 0.07,
        score_mode: str = "raw",
    ) -> None:
        super().__init__()
        if score_mode not in ("raw", "zscore"):
            raise ValueError(f"Unsupported score_mode: {score_mode}")
        self.score_mode = score_mode

        pw = torch.tensor(prior_weights, dtype=torch.float32)
        pw_sum = float(pw.sum().item())
        if pw_sum <= 0.0:
            pw = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
        else:
            pw = pw / pw_sum
        self.register_buffer("prior_w", pw)

        self.in_norm = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.u_head = nn.Linear(hidden_dim, 3)
        nn.init.normal_(self.u_head.weight, std=0.01)
        nn.init.zeros_(self.u_head.bias)

        self.beta_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.constant_(self.beta_head.bias, float(init_beta_bias))

        self.log_tau = nn.Parameter(torch.tensor(math.log(max(1e-4, float(init_tau))), dtype=torch.float32))

    def get_tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(min=0.02, max=5.0)

    def forward(
        self,
        s_base: torch.Tensor,
        s_old: torch.Tensor,
        s_b2: torch.Tensor,
        feats: Optional[torch.Tensor] = None,
        use_prior_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c0 = calibrate_scores(s_base, self.score_mode)
        c1 = calibrate_scores(s_old, self.score_mode)
        c2 = calibrate_scores(s_b2, self.score_mode)
        bsz = int(c0.shape[0])

        prior = self.prior_w.to(device=c0.device, dtype=torch.float32).unsqueeze(0).expand(bsz, 3)
        if use_prior_only:
            w = prior
            beta = torch.zeros((bsz, 1), device=c0.device, dtype=torch.float32)
        else:
            if feats is None:
                f = extract_fusion_features(s_base, s_old, s_b2).to(device=c0.device, dtype=torch.float32)
            else:
                f = feats.to(device=c0.device, dtype=torch.float32)
            h = self.trunk(self.in_norm(f))
            u = F.softmax(self.u_head(h), dim=-1)
            beta = torch.sigmoid(self.beta_head(h))
            w = (1.0 - beta) * prior + beta * u

        s_fused = w[:, 0:1] * c0 + w[:, 1:2] * c1 + w[:, 2:3] * c2
        return s_fused, w, beta


def compute_fusion_gate_loss(
    s_fused: torch.Tensor,
    beta: torch.Tensor,
    pos_mask: torch.Tensor,
    tau: torch.Tensor,
    loss_mode: str = "ce_mil",
    label_smoothing: float = 0.05,
    reg_beta: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute listwise CE (or CE+MIL) loss plus L2 shrinkage on gate deviation `beta`."""
    logits = s_fused.float() / tau
    pos_f = pos_mask.float().to(device=logits.device)
    pos_cnt = pos_f.sum(dim=-1)
    active = (pos_cnt > 0) & (pos_cnt < pos_f.shape[1])

    if not active.any():
        zero = s_fused.sum() * 0.0
        return zero, s_fused.new_tensor(0.0, dtype=torch.float32)

    act_logits = logits[active]
    act_pos = pos_f[active]
    target = act_pos / act_pos.sum(dim=-1, keepdim=True)
    if label_smoothing > 0.0:
        k = act_logits.shape[1]
        target = (1.0 - label_smoothing) * target + label_smoothing / k
    ce_loss = -(target * F.log_softmax(act_logits, dim=-1)).sum(dim=-1).mean()

    if loss_mode == "ce":
        rank_loss = ce_loss
    elif loss_mode == "ce_mil":
        pos_logits = act_logits.masked_fill(act_pos < 0.5, float("-inf"))
        mil_loss = (torch.logsumexp(act_logits, dim=-1) - torch.logsumexp(pos_logits, dim=-1)).mean()
        rank_loss = 0.5 * ce_loss + 0.5 * mil_loss
    else:
        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

    reg_loss = (beta.float() ** 2).mean()
    total_loss = rank_loss + reg_beta * reg_loss

    top1_idx = act_logits.argmax(dim=-1, keepdim=True)
    acc = (act_pos.gather(1, top1_idx).squeeze(-1) > 0.5).float().mean()
    return total_loss, acc
