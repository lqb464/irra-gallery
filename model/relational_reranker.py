"""Principled, domain-invariant Relational Graph Reranker with QB-Norm & k-Reciprocal Affinity.

Key design goals (addressing the 4 root bottlenecks of global coordinate Transformers):
  1. Residual scoring initialized at exact identity: s_final = s_base + res_scale * tanh(delta_s),
     with delta_head zero-initialized so epoch 0 matches s_base exactly (no -2%..-3% drop on RDE/ITSELF).
  2. Domain-invariant node/edge features (no raw 512-d ID memorization): sees s_base, s_main, s_aux
     (tse/grab with 0 parameter blowup), QB-Norm hubness signals, and gallery k-Reciprocal affinity.
  3. Compact Edge-Biased Transformer (~55K params; ~318K with optional hybrid residual semantic branch)
     resistant to overfitting and blind clique hijacking that caused R@5 degradation.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def compute_qbnorm_stats(
    q_bank_main: torch.Tensor,
    g_main: torch.Tensor,
    device: torch.device,
    q_bank_aux: Optional[torch.Tensor] = None,
    g_aux: Optional[torch.Tensor] = None,
    q_bank_pids: Optional[torch.Tensor] = None,
    g_pids: Optional[torch.Tensor] = None,
    aux_weight: float = 0.0,
    qb_topk: int = 50,
    tau_qb: float = 0.05,
    exclude_same_pid: bool = False,
    max_bank: int = 8192,
    seed: int = 1,
    g_chunk: int = 512,
) -> Dict[str, torch.Tensor]:
    """Compute per-gallery-image hubness statistics against an inductive query bank.

    Uses only the supplied query bank (always train queries at eval time -> zero test leakage).
    When `exclude_same_pid=True` (for training split), masks same-PID captions so train and test
    background distributions match cleanly.
    """
    has_aux = (
        q_bank_aux is not None
        and g_aux is not None
        and aux_weight > 0.0
    )
    num_bank = int(q_bank_main.shape[0])
    num_g = int(g_main.shape[0])

    if num_bank > max_bank:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed * 31337 + 7)
        bank_idx = torch.randperm(num_bank, generator=gen)[:max_bank]
        qb_m = q_bank_main[bank_idx].to(device=device, dtype=torch.float32)
        qb_a = q_bank_aux[bank_idx].to(device=device, dtype=torch.float32) if has_aux else None
        qb_pids = q_bank_pids[bank_idx].to(device=device, dtype=torch.int64) if (exclude_same_pid and q_bank_pids is not None) else None
    else:
        qb_m = q_bank_main.to(device=device, dtype=torch.float32)
        qb_a = q_bank_aux.to(device=device, dtype=torch.float32) if has_aux else None
        qb_pids = q_bank_pids.to(device=device, dtype=torch.int64) if (exclude_same_pid and q_bank_pids is not None) else None

    eff_bank = int(qb_m.shape[0])
    m = min(max(1, qb_topk), max(1, eff_bank - 1))
    use_pid_mask = exclude_same_pid and (qb_pids is not None) and (g_pids is not None)

    bg_topm_mean = torch.empty(num_g, dtype=torch.float32, device=device)
    bg_lse = torch.empty(num_g, dtype=torch.float32, device=device)
    bg_mean = torch.empty(num_g, dtype=torch.float32, device=device)
    bg_std = torch.empty(num_g, dtype=torch.float32, device=device)

    for start in range(0, num_g, g_chunk):
        end = min(start + g_chunk, num_g)
        gm_c = g_main[start:end].to(device=device, dtype=torch.float32)
        sim = gm_c @ qb_m.t()
        if has_aux and qb_a is not None and g_aux is not None:
            ga_c = g_aux[start:end].to(device=device, dtype=torch.float32)
            sim = (1.0 - aux_weight) * sim + aux_weight * (ga_c @ qb_a.t())

        if use_pid_mask and qb_pids is not None and g_pids is not None:
            gp_c = g_pids[start:end].to(device=device, dtype=torch.int64)
            same = gp_c.unsqueeze(1) == qb_pids.unsqueeze(0)
            valid = (~same).float()
            cnt = valid.sum(dim=-1).clamp(min=1.0)
            mu = (sim * valid).sum(dim=-1) / cnt
            var = (((sim - mu.unsqueeze(1)) * valid) ** 2).sum(dim=-1) / cnt
            bg_mean[start:end] = mu
            bg_std[start:end] = var.clamp(min=1e-12).sqrt()

            sim_masked = sim.masked_fill(same, -1e4)
            top_vals = sim_masked.topk(m, dim=-1, largest=True).values
            bg_topm_mean[start:end] = top_vals.mean(dim=-1)
            bg_lse[start:end] = tau_qb * (torch.logsumexp(sim_masked / tau_qb, dim=-1) - cnt.log())
        else:
            bg_mean[start:end] = sim.mean(dim=-1)
            bg_std[start:end] = sim.std(dim=-1, unbiased=False).clamp(min=1e-6)
            top_vals = sim.topk(m, dim=-1, largest=True).values
            bg_topm_mean[start:end] = top_vals.mean(dim=-1)
            bg_lse[start:end] = tau_qb * (torch.logsumexp(sim / tau_qb, dim=-1) - math.log(max(1, eff_bank)))

    del qb_m, qb_a
    return {
        "bg_topm_mean": bg_topm_mean,
        "bg_lse": bg_lse,
        "bg_mean": bg_mean,
        "bg_std": bg_std,
    }


@torch.no_grad()
def compute_reciprocal_gallery_graph(
    g_main: torch.Tensor,
    device: torch.device,
    g_aux: Optional[torch.Tensor] = None,
    aux_weight: float = 0.0,
    k1: int = 20,
    chunk_size: int = 1024,
) -> Dict[str, torch.Tensor]:
    """Build sparse top-k1 reciprocal gallery graph on GPU using combined main+aux affinity."""
    has_aux = g_aux is not None and aux_weight > 0.0
    num_g = int(g_main.shape[0])
    eff_k = min(max(1, k1), num_g)

    # Keep gallery matrices on GPU when reasonable for speed
    gm_all = g_main.to(device=device, dtype=torch.float16 if num_g > 20000 else torch.float32)
    ga_all = g_aux.to(device=device, dtype=torch.float16 if num_g > 20000 else torch.float32) if has_aux else None

    nn_idx = torch.empty((num_g, eff_k), dtype=torch.int64, device=device)
    nn_sim = torch.empty((num_g, eff_k), dtype=torch.float32, device=device)

    for start in range(0, num_g, chunk_size):
        end = min(start + chunk_size, num_g)
        sim = gm_all[start:end].float() @ gm_all.float().t()
        if has_aux and ga_all is not None:
            sim = (1.0 - aux_weight) * sim + aux_weight * (ga_all[start:end].float() @ ga_all.float().t())
        vals, idx = sim.topk(eff_k, dim=-1, largest=True, sorted=True)
        nn_sim[start:end] = vals
        nn_idx[start:end] = idx

    del gm_all, ga_all

    # Exact 2-way reciprocity: j in N(i) and i in N(j)
    is_recip = torch.zeros((num_g, eff_k), dtype=torch.bool, device=device)
    r_chunk = 512
    for start in range(0, num_g, r_chunk):
        end = min(start + r_chunk, num_g)
        nbrs = nn_idx[start:end]  # [c, eff_k]
        nbr_nbrs = nn_idx[nbrs]  # [c, eff_k, eff_k]
        self_ids = torch.arange(start, end, device=device).view(-1, 1, 1)
        is_recip[start:end] = (nbr_nbrs == self_ids).any(dim=-1)

    recip_density = is_recip.float().mean(dim=-1)
    recip_idx = nn_idx.masked_fill(~is_recip, -1)
    w_recip = torch.exp((nn_sim - 1.0) / 0.15) * is_recip.float()
    w_recip_norm = w_recip / w_recip.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    return {
        "nn_idx": nn_idx,
        "nn_sim": nn_sim,
        "is_recip": is_recip,
        "recip_idx": recip_idx,
        "recip_density": recip_density,
        "w_recip_norm": w_recip_norm,
    }


@torch.no_grad()
def extract_pairwise_reciprocal(
    c_ids: torch.Tensor,
    graph: Dict[str, torch.Tensor],
    batch_chunk: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact pairwise k-Reciprocal Jaccard affinity & direct mutual edge for [B, K] candidates."""
    bsz, k = c_ids.shape
    device = graph["recip_idx"].device
    recip_idx_all = graph["recip_idx"]

    jaccard_out = torch.empty((bsz, k, k), dtype=torch.float32, device=c_ids.device)
    mutual_out = torch.empty((bsz, k, k), dtype=torch.float32, device=c_ids.device)

    for start in range(0, bsz, batch_chunk):
        end = min(start + batch_chunk, bsz)
        ids_c = c_ids[start:end].to(device=device)
        r_idx = recip_idx_all[ids_c]  # [b, K, k1]
        valid = r_idx >= 0
        cnt = valid.sum(dim=-1).float()  # [b, K]

        r_i = r_idx.unsqueeze(2).unsqueeze(-1)  # [b, K, 1, k1, 1]
        r_j = r_idx.unsqueeze(1).unsqueeze(-2)  # [b, 1, K, 1, k1]
        v_i = valid.unsqueeze(2).unsqueeze(-1)
        v_j = valid.unsqueeze(1).unsqueeze(-2)
        inter = ((r_i == r_j) & v_i & v_j).any(dim=-1).sum(dim=-1).float()  # [b, K, K]
        union = (cnt.unsqueeze(2) + cnt.unsqueeze(1) - inter).clamp(min=1.0)
        jacc = inter / union

        mut = ((r_idx.unsqueeze(2) == ids_c.unsqueeze(1).unsqueeze(-1)) & valid.unsqueeze(2)).any(dim=-1).float()

        jaccard_out[start:end] = jacc.to(device=c_ids.device)
        mutual_out[start:end] = mut.to(device=c_ids.device)

    return jaccard_out, mutual_out


def build_relational_features(
    s_base: torch.Tensor,
    s_main: torch.Tensor,
    s_aux: Optional[torch.Tensor],
    c_main: torch.Tensor,
    c_aux: Optional[torch.Tensor],
    c_ids: torch.Tensor,
    qbnorm: Dict[str, torch.Tensor],
    graph: Dict[str, torch.Tensor],
    tau: float = 0.07,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 12 domain-invariant node features [B, K, 12] and 4 edge features [B, K, K, 4]."""
    device = s_base.device
    sb = s_base.float()
    sm = s_main.float()
    sa = s_aux.float() if s_aux is not None else sm
    bsz, k = sb.shape

    sb_rel = sb - sb.amax(dim=-1, keepdim=True)
    sb_z = (sb - sb.mean(dim=-1, keepdim=True)) / sb.std(dim=-1, unbiased=False, keepdim=True).clamp(min=1e-6)
    sb_prob = F.softmax(sb / tau, dim=-1)

    ids_d = c_ids.to(device=qbnorm["bg_topm_mean"].device)
    bg_topm = qbnorm["bg_topm_mean"][ids_d].to(device=device, dtype=torch.float32)
    bg_mu = qbnorm["bg_mean"][ids_d].to(device=device, dtype=torch.float32)
    bg_sd = qbnorm["bg_std"][ids_d].to(device=device, dtype=torch.float32)
    recip_dens = graph["recip_density"][ids_d].to(device=device, dtype=torch.float32)

    s_qb_mean = sb - bg_topm
    s_qb_z = (sb - bg_mu) / bg_sd.clamp(min=1e-6)
    s_qb_rel = s_qb_mean - s_qb_mean.amax(dim=-1, keepdim=True)

    norm_rank = torch.arange(k, dtype=torch.float32, device=device) / max(1, k - 1)
    norm_rank = norm_rank.unsqueeze(0).expand(bsz, k)

    node_feats = torch.stack(
        [
            sb, sm, sa,
            sb_rel, sb_z, sb_prob,
            s_qb_mean, s_qb_z, s_qb_rel,
            bg_topm, recip_dens, norm_rank,
        ],
        dim=-1,
    )  # [B, K, 12]

    cm_norm = F.normalize(c_main.float(), dim=-1)
    a_main = torch.bmm(cm_norm, cm_norm.transpose(1, 2))
    if c_aux is not None:
        ca_norm = F.normalize(c_aux.float(), dim=-1)
        a_aux = torch.bmm(ca_norm, ca_norm.transpose(1, 2))
    else:
        a_aux = a_main

    j_recip, m_recip = extract_pairwise_reciprocal(c_ids.to(device=device), graph)
    edge_feats = torch.stack([a_main, a_aux, j_recip, m_recip], dim=-1)  # [B, K, K, 4]
    return node_feats, edge_feats


class EdgeBiasedTransformerLayer(nn.Module):
    """Pre-LN Multi-Head Self-Attention layer with learned additive edge bias."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        edge_dim: int = 4,
        ffn_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, 16),
            nn.GELU(),
            nn.Linear(16, nhead),
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], e: [B, K, K, E]
        bsz, k, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, k, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, key, val = qkv[0], qkv[1], qkv[2]  # [B, H, K, d_k]

        logits = (q @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.edge_bias(e).permute(0, 3, 1, 2)  # [B, H, K, K]
        attn = self.attn_drop(F.softmax(logits + bias, dim=-1))

        out = (attn @ val).transpose(1, 2).contiguous().view(bsz, k, self.d_model)
        x = x + self.proj_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class RelationalGraphReranker(nn.Module):
    """Lightweight residual relational reranker (~55K params, ~594K hybrid, ~698K hybrid+ctx_query)."""

    def __init__(
        self,
        node_dim: int = 12,
        edge_dim: int = 4,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        res_scale: float = 0.5,
        use_hybrid_semantic: bool = False,
        sem_dim: int = 512,
        sem_dropout: float = 0.3,
        extra_node_dim: int = 0,
        use_ctx_query: bool = False,
        ctx_dim: int = 64,
        ctx_heads: int = 4,
        ctx_dropout: float = 0.2,
        ctx_rank_dropout: float = 0.5,
        max_rank_tokens: int = 65,
    ) -> None:
        super().__init__()
        self.use_hybrid_semantic = bool(use_hybrid_semantic)
        self.use_ctx_query = bool(use_ctx_query)
        self.ctx_dim = int(ctx_dim)
        self.ctx_rank_dropout = float(ctx_rank_dropout)
        self.extra_node_dim = int(extra_node_dim)
        self.res_scale = float(res_scale)
        eff_node_dim = (
            node_dim
            + (2 if self.use_hybrid_semantic else 0)
            + (2 if self.use_ctx_query else 0)
            + self.extra_node_dim
        )

        if self.use_hybrid_semantic or self.use_ctx_query:
            self.sem_drop = nn.Dropout(sem_dropout)
        else:
            self.sem_drop = None

        if self.use_hybrid_semantic:
            self.sem_q_proj = nn.Linear(sem_dim, sem_dim)
            self.sem_c_proj = nn.Linear(sem_dim, sem_dim)
            nn.init.zeros_(self.sem_q_proj.weight)
            nn.init.zeros_(self.sem_q_proj.bias)
            nn.init.zeros_(self.sem_c_proj.weight)
            nn.init.zeros_(self.sem_c_proj.bias)
        else:
            self.sem_q_proj = None
            self.sem_c_proj = None

        if self.use_ctx_query:
            if self.ctx_dim % ctx_heads != 0:
                raise ValueError(f"ctx_dim ({self.ctx_dim}) must be divisible by ctx_heads ({ctx_heads})")
            self.ctx_in_proj = nn.Linear(sem_dim, self.ctx_dim)
            self.ctx_type_embed = nn.Embedding(2, self.ctx_dim)
            nn.init.normal_(self.ctx_type_embed.weight, std=0.005)
            self.ctx_rank_embed = nn.Embedding(max_rank_tokens, self.ctx_dim)
            nn.init.normal_(self.ctx_rank_embed.weight, std=0.005)
            self.ctx_in_norm = nn.LayerNorm(self.ctx_dim)
            self.ctx_in_drop = nn.Dropout(ctx_dropout)
            ctx_layer = nn.TransformerEncoderLayer(
                d_model=self.ctx_dim,
                nhead=ctx_heads,
                dim_feedforward=self.ctx_dim * 2,
                dropout=ctx_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.ctx_encoder = nn.TransformerEncoder(
                ctx_layer,
                num_layers=1,
                norm=nn.LayerNorm(self.ctx_dim),
                enable_nested_tensor=False,
            )
            self.ctx_out_proj = nn.Linear(self.ctx_dim, sem_dim)
            # Strictly zero-init so epoch 0 output == exact identity (s_ctx == s_main)
            nn.init.zeros_(self.ctx_out_proj.weight)
            nn.init.zeros_(self.ctx_out_proj.bias)
        else:
            self.ctx_in_proj = None
            self.ctx_type_embed = None
            self.ctx_rank_embed = None
            self.ctx_in_norm = None
            self.ctx_in_drop = None
            self.ctx_encoder = None
            self.ctx_out_proj = None

        self.node_in = nn.Sequential(
            nn.Linear(eff_node_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.layers = nn.ModuleList(
            [
                EdgeBiasedTransformerLayer(
                    d_model=d_model,
                    nhead=nhead,
                    edge_dim=edge_dim,
                    ffn_dim=d_model * 2,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, 1)
        # Strictly zero-init so epoch 0 output == exact s_base
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        s_base: torch.Tensor,
        q_main: Optional[torch.Tensor] = None,
        c_main: Optional[torch.Tensor] = None,
        s_main: Optional[torch.Tensor] = None,
        extra_node_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = node_feats
        if self.use_hybrid_semantic or self.use_ctx_query:
            assert q_main is not None and c_main is not None and s_main is not None
            qn = F.normalize(q_main.float(), dim=-1)
            cn = F.normalize(c_main.float(), dim=-1)
            qd = self.sem_drop(qn) if (self.training and self.sem_drop is not None) else qn
            cd = self.sem_drop(cn) if (self.training and self.sem_drop is not None) else cn

            if self.use_hybrid_semantic and self.sem_q_proj is not None and self.sem_c_proj is not None:
                q_sem = F.normalize(qn + self.sem_q_proj(qd), dim=-1)
                c_sem = F.normalize(cn + self.sem_c_proj(cd), dim=-1)
                s_sem = (q_sem.unsqueeze(1) * c_sem).sum(dim=-1)
                s_sem_diff = s_sem - s_main.float()
                x_in = torch.cat([x_in, s_sem.unsqueeze(-1), s_sem_diff.unsqueeze(-1)], dim=-1)

            if (
                self.use_ctx_query
                and self.ctx_in_proj is not None
                and self.ctx_type_embed is not None
                and self.ctx_rank_embed is not None
                and self.ctx_in_norm is not None
                and self.ctx_in_drop is not None
                and self.ctx_encoder is not None
                and self.ctx_out_proj is not None
            ):
                seq = torch.cat([qd.unsqueeze(1), cd], dim=1)  # [B, 1+K, sem_dim]
                bsz, seq_len, _ = seq.shape
                h_ctx = self.ctx_in_proj(seq)

                type_ids = torch.ones(seq_len, dtype=torch.long, device=h_ctx.device)
                type_ids[0] = 0
                h_ctx = h_ctx + self.ctx_type_embed(type_ids).unsqueeze(0)

                rank_ids = torch.arange(seq_len, device=h_ctx.device).clamp(
                    max=self.ctx_rank_embed.num_embeddings - 1
                )
                rank_emb = self.ctx_rank_embed(rank_ids).unsqueeze(0)
                if self.training and self.ctx_rank_dropout > 0.0:
                    keep_mask = (
                        torch.rand((bsz, 1, 1), device=h_ctx.device) >= self.ctx_rank_dropout
                    ).to(dtype=rank_emb.dtype)
                    rank_emb = rank_emb * keep_mask
                h_ctx = h_ctx + rank_emb

                h_ctx = self.ctx_encoder(self.ctx_in_drop(self.ctx_in_norm(h_ctx)))
                h_ctx_n = F.normalize(h_ctx, dim=-1)
                h_ctx_d = self.sem_drop(h_ctx_n) if (self.training and self.sem_drop is not None) else h_ctx_n
                ctx_delta = self.ctx_out_proj(h_ctx_d)
                q_ctx = F.normalize(qn + ctx_delta[:, 0], dim=-1)
                c_ctx = F.normalize(cn + ctx_delta[:, 1:], dim=-1)
                s_ctx = (q_ctx.unsqueeze(1) * c_ctx).sum(dim=-1)
                s_ctx_diff = s_ctx - s_main.float()
                x_in = torch.cat([x_in, s_ctx.unsqueeze(-1), s_ctx_diff.unsqueeze(-1)], dim=-1)

        if self.extra_node_dim > 0:
            assert extra_node_feats is not None and extra_node_feats.shape[-1] == self.extra_node_dim
            x_in = torch.cat(
                [x_in, extra_node_feats.to(device=x_in.device, dtype=x_in.dtype)], dim=-1
            )

        h = self.node_in(x_in)
        for layer in self.layers:
            h = layer(h, edge_feats)
        raw_delta = self.delta_head(self.out_norm(h)).squeeze(-1)
        delta_s = self.res_scale * torch.tanh(raw_delta)
        s_final = s_base.float() + delta_s
        return s_final, delta_s


def compute_relational_loss(
    s_final: torch.Tensor,
    delta_s: torch.Tensor,
    pos_mask: torch.Tensor,
    loss_mode: str = "ce",
    temperature: float = 0.07,
    label_smoothing: float = 0.05,
    reg_weight: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute listwise CE (or CE+MIL) plus L2 residual regularization."""
    logits = s_final.float() / temperature
    pos_f = pos_mask.float().to(device=logits.device)
    pos_cnt = pos_f.sum(dim=-1)
    active = (pos_cnt > 0) & (pos_cnt < pos_f.shape[1])

    if not active.any():
        zero = s_final.sum() * 0.0
        return zero, s_final.new_tensor(0.0, dtype=torch.float32)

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

    reg_loss = (delta_s.float() ** 2).mean()
    total_loss = rank_loss + reg_weight * reg_loss

    top1_idx = act_logits.argmax(dim=-1, keepdim=True)
    acc = (act_pos.gather(1, top1_idx).squeeze(-1) > 0.5).float().mean()
    return total_loss, acc
