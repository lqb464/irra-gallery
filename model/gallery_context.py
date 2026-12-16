"""Trainable listwise Transformer Encoder reranker for IRRA.

Given a query embedding (Text EOS) and its top-K candidate image embeddings
(Image CLS) ordered by descending base cosine similarity, this module:
  1. L2-normalizes all embeddings (with optional Gaussian feature noise during
     training to prevent memorizing cached features).
  2. Adds learnable Modality Type Embeddings (0 = Text, 1 = Image) and
     optional Rank Embeddings (0 = Text, 1..K = candidate rank, with whole-
     sequence stochastic dropout during training to avoid Rank=1 shortcut).
  3. Applies LayerNorm + Dropout and runs a lightweight Pre-LN Transformer
     Encoder over the sequence [query, cand_1, ..., cand_K].
  4. Projects and L2-normalizes refined embeddings (q', c_1', ..., c_K') to
     compute contextual cosine scores.
  5. Trains with temperature-scaled listwise Cross-Entropy loss and blends
     base and contextual scores at inference while keeping top-K candidates
     strictly above ranks K+1..N.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class GalleryContext(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        candidate_topk: int = 10,
        neighbor_k: int = 0,
        memory_layers: int = 1,
        rerank_alpha: float | str = "train",
        rerank_temperature: float = 0.07,
        dropout: float = 0.2,
        use_rank_embed: bool = True,
        rank_embed_dropout: float = 0.5,
        feat_noise: float = 0.01,
        label_smoothing: float = 0.0,
        input_dim: int | None = None,
        use_type_embed: bool = True,
        use_transformer: bool = True,
        alpha_cal_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if candidate_topk < 1:
            raise ValueError("candidate_topk must be positive")
        if memory_layers < 0:
            raise ValueError("memory_layers must be non-negative")
        if embed_dim % 8:
            raise ValueError("embed_dim must be divisible by 8")
        if rerank_temperature <= 0:
            raise ValueError("rerank_temperature must be positive")
        if not (0.0 <= rank_embed_dropout <= 1.0):
            raise ValueError("rank_embed_dropout must be in [0, 1]")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1)")
        if feat_noise < 0.0:
            raise ValueError("feat_noise must be non-negative")
        if alpha_cal_weight < 0.0:
            raise ValueError("alpha_cal_weight must be non-negative")

        self.embed_dim = embed_dim
        self.input_dim = embed_dim if input_dim is None else int(input_dim)
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive")

        self.use_type_embed = bool(use_type_embed)
        self.use_rank_embed = bool(use_rank_embed)
        self.use_transformer = bool(use_transformer) and (memory_layers > 0)

        self.candidate_topk = candidate_topk
        self.neighbor_k = neighbor_k
        self.rerank_temperature = rerank_temperature
        self.rank_embed_dropout = rank_embed_dropout
        self.feat_noise = feat_noise
        self.label_smoothing = label_smoothing
        self.alpha_cal_weight = float(alpha_cal_weight)

        if self.input_dim != self.embed_dim:
            self.in_proj = nn.Linear(self.input_dim, self.embed_dim)
            nn.init.zeros_(self.in_proj.bias)
            if self.input_dim > self.embed_dim:
                nn.init.normal_(self.in_proj.weight, std=0.01)
                self.in_proj.weight.data[:, : self.embed_dim].copy_(
                    torch.eye(self.embed_dim)
                )
            else:
                nn.init.xavier_uniform_(self.in_proj.weight)
        else:
            self.in_proj = None

        alpha_spec = rerank_alpha.strip().lower() if isinstance(rerank_alpha, str) else None
        if alpha_spec in ("train", "adaptive"):
            self.alpha_mode = "adaptive"
            self.rerank_alpha_logit = None
            self.register_buffer("_fixed_rerank_alpha", None)
            self.register_buffer(
                "_last_adaptive_alpha_mean",
                torch.tensor(0.5, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_last_adaptive_alpha_std",
                torch.tensor(0.0, dtype=torch.float32),
                persistent=False,
            )
            # Lightweight domain-invariant uncertainty gate predicting α(q) ∈ (0, 1)
            self.alpha_gate = nn.Sequential(
                nn.LayerNorm(6),
                nn.Linear(6, 32),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.alpha_gate[-1].weight)
            nn.init.zeros_(self.alpha_gate[-1].bias)
        elif alpha_spec == "scalar":
            self.alpha_mode = "scalar"
            # Legacy single global scalar logit initialized at 0.0 -> sigmoid(0.0) = 0.5
            self.rerank_alpha_logit = nn.Parameter(torch.tensor(0.0))
            self.register_buffer("_fixed_rerank_alpha", None)
            self.alpha_gate = None
        else:
            alpha_val = float(rerank_alpha)
            if not (0.0 <= alpha_val <= 1.0):
                raise ValueError(
                    "rerank_alpha must be 'train', 'adaptive', 'scalar', or a float in [0, 1]"
                )
            self.alpha_mode = "fixed"
            self.rerank_alpha_logit = None
            self.alpha_gate = None
            self.register_buffer(
                "_fixed_rerank_alpha", torch.tensor(alpha_val, dtype=torch.float32)
            )

        if self.use_type_embed:
            self.type_embed = nn.Embedding(2, embed_dim)
            nn.init.normal_(self.type_embed.weight, std=0.005)
        else:
            self.type_embed = None

        if self.use_rank_embed:
            max_rank_tokens = 1 + candidate_topk * (1 + max(0, neighbor_k))
            self.rank_embed = nn.Embedding(max_rank_tokens, embed_dim)
            nn.init.normal_(self.rank_embed.weight, std=0.005)
        else:
            self.rank_embed = None

        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(dropout)

        if self.use_transformer:
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                dim_feedforward=embed_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.memory_encoder = nn.TransformerEncoder(
                layer,
                num_layers=memory_layers,
                norm=nn.LayerNorm(embed_dim),
                enable_nested_tensor=False,
            )
        else:
            self.memory_encoder = None

        # Dedicated projection space initialized near identity
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @property
    def rerank_alpha(self) -> Tensor:
        if self._fixed_rerank_alpha is not None:
            return self._fixed_rerank_alpha
        if self.alpha_mode == "adaptive":
            return self._last_adaptive_alpha_mean
        return self.rerank_alpha_logit.sigmoid()

    @property
    def rerank_alpha_std(self) -> float:
        if self.alpha_mode == "adaptive":
            return float(self._last_adaptive_alpha_std.detach().item())
        return 0.0

    def _extract_alpha_features(self, base: Tensor, ctx: Tensor) -> Tensor:
        """Compute 6 domain-invariant query uncertainty features from detached [B, K] scores."""
        gate_param = self.alpha_gate[0].weight
        b = base.detach().float()
        c = ctx.detach().float()
        k = b.shape[1]
        tau = self.rerank_temperature

        b_sorted = b.sort(dim=-1, descending=True).values
        c_sorted = c.sort(dim=-1, descending=True).values

        if k >= 2:
            base_margin = (b_sorted[:, 0] - b_sorted[:, 1]) / tau
            ctx_margin = (c_sorted[:, 0] - c_sorted[:, 1]) / tau
            base_z_top1 = (b_sorted[:, 0] - b.mean(dim=-1)) / b.std(dim=-1, unbiased=False).clamp(min=1e-6)
        else:
            zeros = torch.zeros(b.shape[0], dtype=torch.float32, device=b.device)
            base_margin = zeros
            ctx_margin = zeros
            base_z_top1 = zeros

        b_probs = F.softmax(b / tau, dim=-1)
        c_probs = F.softmax(c / tau, dim=-1)
        denom = math.log(max(2, k))
        base_entropy = -(b_probs * torch.log(b_probs.clamp(min=1e-8))).sum(dim=-1) / denom
        ctx_entropy = -(c_probs * torch.log(c_probs.clamp(min=1e-8))).sum(dim=-1) / denom
        rank_agreement = F.cosine_similarity(b_probs, c_probs, dim=-1)

        feats = torch.stack(
            [base_margin, base_z_top1, base_entropy, ctx_entropy, ctx_margin, rank_agreement],
            dim=-1,
        )
        return feats.to(device=gate_param.device, dtype=gate_param.dtype)

    def predict_alpha(self, base: Tensor, ctx: Tensor) -> tuple[Tensor, Tensor | None]:
        """Return blending weight alpha ([B, 1] or scalar) and optional logits."""
        if self.alpha_mode == "adaptive" and self.alpha_gate is not None:
            feats = self._extract_alpha_features(base, ctx)
            logits = self.alpha_gate(feats)
            alpha = torch.sigmoid(logits)
            with torch.no_grad():
                af = alpha.detach().float()
                self._last_adaptive_alpha_mean.copy_(af.mean().to(self._last_adaptive_alpha_mean.device))
                self._last_adaptive_alpha_std.copy_(
                    af.std(unbiased=False).to(self._last_adaptive_alpha_std.device)
                )
            return alpha.to(device=base.device, dtype=base.dtype), logits
        if self.alpha_mode == "scalar" and self.rerank_alpha_logit is not None:
            return self.rerank_alpha_logit.sigmoid().to(device=base.device, dtype=base.dtype), self.rerank_alpha_logit
        assert self._fixed_rerank_alpha is not None
        return self._fixed_rerank_alpha.to(device=base.device, dtype=base.dtype), None

    def _blend(self, base: Tensor, ctx: Tensor) -> Tensor:
        alpha, _ = self.predict_alpha(base, ctx)
        return alpha * base + (1.0 - alpha) * ctx

    @staticmethod
    def _normalize(x: Tensor) -> Tensor:
        return F.normalize(x.float(), dim=-1)

    def _get_candidate_ids(
        self,
        query_scores: Tensor,
        gallery_norm: Tensor,
        gallery_count: int,
    ) -> Tensor:
        """Return indices of top-K seeds optionally expanded with image neighbours."""
        seed_count = min(self.candidate_topk, gallery_count)
        seeds = query_scores.detach().topk(seed_count, largest=True, sorted=True).indices

        if self.neighbor_k > 0:
            neighbor_count = min(self.neighbor_k + 1, gallery_count)
            neighbor_sim = gallery_norm[seeds] @ gallery_norm.t()
            neighbors = neighbor_sim.detach().topk(
                neighbor_count, dim=-1
            ).indices.reshape(-1)
            cand_ids = torch.unique(torch.cat([seeds, neighbors], dim=0))
            order = query_scores[cand_ids].detach().argsort(descending=True)
            return cand_ids[order]

        return seeds

    def _contextual_scores_batch(
        self, queries: Tensor, candidates: Tensor
    ) -> Tensor:
        """Return contextual cosine scores [B, K] for queries [B, D] and candidates [B, K, D]."""
        target_device = self.out_proj.weight.device
        dtype = self.out_proj.weight.dtype

        q_norm = self._normalize(queries).to(device=target_device, dtype=dtype)
        c_norm = self._normalize(candidates).to(device=target_device, dtype=dtype)

        if self.training and self.feat_noise > 0.0:
            q_norm = self._normalize(
                q_norm + torch.randn_like(q_norm) * self.feat_noise
            ).to(dtype=dtype)
            c_norm = self._normalize(
                c_norm + torch.randn_like(c_norm) * self.feat_noise
            ).to(dtype=dtype)

        if self.in_proj is not None:
            q_norm = self._normalize(self.in_proj(q_norm)).to(dtype=dtype)
            c_norm = self._normalize(self.in_proj(c_norm)).to(dtype=dtype)

        seq = torch.cat([q_norm.unsqueeze(1), c_norm], dim=1)  # [B, 1+K, D]
        batch_size, seq_len, _ = seq.shape

        if self.type_embed is not None:
            type_ids = torch.ones(seq_len, dtype=torch.long, device=target_device)
            type_ids[0] = 0
            seq = seq + self.type_embed(type_ids).to(dtype=dtype).unsqueeze(0)

        if self.rank_embed is not None:
            rank_ids = torch.arange(seq_len, device=target_device).clamp(
                max=self.rank_embed.num_embeddings - 1
            )
            rank_emb = self.rank_embed(rank_ids).to(dtype=dtype).unsqueeze(0)
            if self.training and self.rank_embed_dropout > 0.0:
                keep_mask = (
                    torch.rand((batch_size, 1, 1), device=target_device)
                    >= self.rank_embed_dropout
                ).to(dtype=dtype)
                rank_emb = rank_emb * keep_mask
            seq = seq + rank_emb

        seq = self.input_dropout(self.input_norm(seq))
        contextual = self.memory_encoder(seq) if self.memory_encoder is not None else seq

        q_prime = self._normalize(self.out_proj(contextual[:, 0]))
        c_prime = self._normalize(self.out_proj(contextual[:, 1:]))
        ctx_scores = (q_prime.unsqueeze(1) * c_prime).sum(dim=-1).float()
        return ctx_scores

    def _listwise_ce_loss(
        self, scores: Tensor, pos_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute temperature-scaled listwise cross-entropy loss and active top-1 accuracy."""
        logits = scores.float() / self.rerank_temperature
        pos_mask_f = pos_mask.float().to(device=logits.device)
        pos_count = pos_mask_f.sum(dim=-1)
        active = (pos_count > 0) & (pos_count < scores.shape[1])

        if not active.any():
            zero = scores.sum() * 0.0
            return zero, scores.new_tensor(0.0, dtype=torch.float32)

        active_logits = logits[active]
        active_pos = pos_mask_f[active]
        target_dist = active_pos / active_pos.sum(dim=-1, keepdim=True)

        if self.label_smoothing > 0.0:
            num_cands = active_logits.shape[1]
            target_dist = (
                (1.0 - self.label_smoothing) * target_dist
                + self.label_smoothing / num_cands
            )

        loss = -(target_dist * F.log_softmax(active_logits, dim=-1)).sum(dim=-1).mean()
        top1_idx = active_logits.argmax(dim=-1, keepdim=True)
        ctx_top1 = (active_pos.gather(1, top1_idx).squeeze(-1) > 0.5).float().mean()
        return loss, ctx_top1

    def _compute_loss_from_scores(
        self, base_scores: Tensor, ctx_scores: Tensor, pos_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        base_aligned = base_scores.to(device=ctx_scores.device, dtype=ctx_scores.dtype)
        ctx_loss, ctx_acc = self._listwise_ce_loss(ctx_scores, pos_mask)
        if self.alpha_mode == "adaptive" and self.alpha_gate is not None:
            alpha_q, alpha_logit = self.predict_alpha(base_aligned, ctx_scores)
            assert alpha_logit is not None
            # Detach ctx_scores so gate training never distorts the Transformer representation.
            adj_scores = alpha_q * base_aligned + (1.0 - alpha_q) * ctx_scores.detach()
            adj_loss, _ = self._listwise_ce_loss(adj_scores, pos_mask)

            pos_mask_f = pos_mask.float().to(device=alpha_logit.device)
            pos_count = pos_mask_f.sum(dim=-1)
            active = (pos_count > 0) & (pos_count < base_aligned.shape[1])
            if active.any():
                top1_base_idx = base_aligned.argmax(dim=-1, keepdim=True).to(device=alpha_logit.device)
                base_top1_ok = pos_mask_f.gather(1, top1_base_idx)
                cal_loss = F.binary_cross_entropy_with_logits(alpha_logit[active], base_top1_ok[active])
            else:
                cal_loss = alpha_logit.sum() * 0.0

            return ctx_loss + 0.5 * adj_loss + self.alpha_cal_weight * cal_loss, ctx_acc
        if self.alpha_mode == "scalar" and self.rerank_alpha_logit is not None:
            adj_scores = self._blend(base_aligned, ctx_scores)
            adj_loss, _ = self._listwise_ce_loss(adj_scores, pos_mask)
            return 0.5 * ctx_loss + 0.5 * adj_loss, ctx_acc
        return ctx_loss, ctx_acc

    def training_losses_from_candidates(
        self,
        query_features: Tensor,
        candidate_features: Tensor,
        base_scores: Tensor,
        pos_mask: Tensor,
    ) -> Dict[str, Tensor]:
        """Train directly on pre-extracted or batched top-K candidates."""
        ctx_scores = self._contextual_scores_batch(query_features, candidate_features)
        loss, ctx_acc = self._compute_loss_from_scores(base_scores, ctx_scores, pos_mask)
        return {
            "rank": loss,
            "candidate_count": torch.tensor(
                float(candidate_features.shape[1]), device=query_features.device
            ),
            "ctx_acc": ctx_acc.to(device=query_features.device),
        }

    def training_losses(
        self,
        text_features: Tensor,
        image_features: Tensor,
        pids: Tensor,
        image_ids: Tensor | None,
    ) -> Dict[str, Tensor]:
        """Train on a mini-batch; use PIDs only as loss targets."""
        if image_ids is None:
            image_ids = torch.arange(image_features.shape[0], device=image_features.device)

        # Deduplicate gallery (one vector per unique image_id)
        _, inverse = torch.unique(image_ids, sorted=True, return_inverse=True)
        first_indices = []
        for uid in range(int(inverse.max().item()) + 1):
            first_indices.append(torch.nonzero(inverse == uid, as_tuple=False)[0, 0])
        first_idx = torch.stack(first_indices)
        gallery_features = image_features[first_idx]
        gallery_pids = pids[first_idx]
        gallery_count = gallery_features.shape[0]

        text_norm = self._normalize(text_features)
        gallery_norm = self._normalize(gallery_features)
        base_scores = text_norm @ gallery_norm.t()  # [num_text, gallery_count]

        if self.neighbor_k == 0:
            k = min(self.candidate_topk, gallery_count)
            cand_ids = base_scores.detach().topk(k, dim=1, largest=True, sorted=True).indices
            base_topk = base_scores.gather(1, cand_ids)
            cand_feats = gallery_features[cand_ids]
            pos_mask = (gallery_pids[cand_ids] == pids.unsqueeze(1)).float()
            return self.training_losses_from_candidates(
                text_features, cand_feats, base_topk, pos_mask
            )

        ranking_losses: List[Tensor] = []
        active_accs: List[Tensor] = []
        candidate_counts: List[Tensor] = []

        for row in range(text_features.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_scores[row], gallery_norm, gallery_count
            )
            cand_feats = gallery_features[cand_ids].unsqueeze(0)
            base = base_scores[row, cand_ids].unsqueeze(0)
            pos_mask = (gallery_pids[cand_ids] == pids[row]).float().unsqueeze(0)

            ctx = self._contextual_scores_batch(text_features[row : row + 1], cand_feats)
            loss, acc = self._compute_loss_from_scores(base, ctx, pos_mask)
            ranking_losses.append(loss.to(device=pids.device))
            pos_sum = pos_mask.sum()
            if 0 < pos_sum < cand_ids.numel():
                active_accs.append(acc.to(device=pids.device))
            candidate_counts.append(
                torch.tensor(float(cand_ids.numel()), device=pids.device)
            )

        mean_acc = (
            torch.stack(active_accs).mean()
            if active_accs
            else torch.tensor(0.0, device=pids.device)
        )
        return {
            "rank": torch.stack(ranking_losses).mean(),
            "candidate_count": torch.stack(candidate_counts).mean(),
            "ctx_acc": mean_acc,
        }

    @staticmethod
    def _place_reranked_scores(
        reranked: Tensor, outside_max: Tensor | None
    ) -> Tensor:
        """Shift top-K scores so they stay strictly above non-reranked ranks K+1..N."""
        if outside_max is None:
            return reranked
        return reranked - reranked.min(dim=-1, keepdim=True).values + outside_max + 1e-4

    @torch.no_grad()
    def rerank_scores(
        self,
        text_features: Tensor,
        gallery_features: Tensor,
        base_similarity: Tensor,
        return_ctx: bool = False,
        chunk_size: int = 256,
        eval_topk: int | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return blended similarity matrix (and optional pure contextual matrix) for the full gallery."""
        final_similarity = base_similarity.float().clone()
        ctx_similarity = base_similarity.float().clone() if return_ctx else None

        gallery_count = gallery_features.shape[0]
        if gallery_count == 0 or text_features.shape[0] == 0:
            return (final_similarity, ctx_similarity) if return_ctx else final_similarity

        if self.neighbor_k == 0:
            target_device = self.out_proj.weight.device
            topk_cfg = self.candidate_topk if eval_topk is None else int(eval_topk)
            k = gallery_count if topk_cfg <= 0 else min(topk_cfg, gallery_count)
            if self.use_transformer:
                max_attn_elems = 16_000_000
                eff_chunk = max(1, min(chunk_size, max_attn_elems // ((k + 1) * (k + 1))))
            else:
                eff_chunk = chunk_size
            num_queries = text_features.shape[0]
            alpha_chunks: List[Tensor] = []
            for start in range(0, num_queries, eff_chunk):
                end = min(start + eff_chunk, num_queries)
                sim_chunk = base_similarity[start:end].to(
                    device=target_device, non_blocking=True
                )
                if k < gallery_count:
                    topk_vals, topk_idx = sim_chunk.topk(
                        k + 1, dim=1, largest=True, sorted=True
                    )
                    ids_chunk = topk_idx[:, :k]
                    base_topk = topk_vals[:, :k].float()
                    out_chunk = topk_vals[:, k : k + 1].float()
                else:
                    base_topk, ids_chunk = sim_chunk.topk(
                        k, dim=1, largest=True, sorted=True
                    )
                    base_topk = base_topk.float()
                    out_chunk = None

                q_chunk = text_features[start:end]
                c_chunk = gallery_features[ids_chunk.to(device=gallery_features.device)]

                ctx_chunk = self._contextual_scores_batch(q_chunk, c_chunk).to(
                    device=target_device, dtype=torch.float32
                )
                if self.alpha_mode == "adaptive":
                    a_chunk, _ = self.predict_alpha(base_topk, ctx_chunk)
                    alpha_chunks.append(a_chunk.detach().float().cpu())
                    adj_chunk = a_chunk * base_topk + (1.0 - a_chunk) * ctx_chunk
                else:
                    adj_chunk = self._blend(base_topk, ctx_chunk)

                ids_out = ids_chunk.to(device=final_similarity.device)
                placed_adj = self._place_reranked_scores(adj_chunk, out_chunk).to(
                    device=final_similarity.device, dtype=final_similarity.dtype
                )
                final_similarity[start:end].scatter_(1, ids_out, placed_adj)
                if ctx_similarity is not None:
                    placed_ctx = self._place_reranked_scores(ctx_chunk, out_chunk).to(
                        device=ctx_similarity.device, dtype=ctx_similarity.dtype
                    )
                    ctx_similarity[start:end].scatter_(1, ids_out, placed_ctx)

            if self.alpha_mode == "adaptive" and alpha_chunks:
                all_a = torch.cat(alpha_chunks, dim=0)
                self._last_adaptive_alpha_mean.copy_(all_a.mean().to(self._last_adaptive_alpha_mean.device))
                self._last_adaptive_alpha_std.copy_(
                    all_a.std(unbiased=False).to(self._last_adaptive_alpha_std.device)
                )

            return (final_similarity, ctx_similarity) if return_ctx else final_similarity

        gallery_norm = self._normalize(gallery_features)
        alpha_rows: List[Tensor] = []
        for row in range(text_features.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_similarity[row], gallery_norm, gallery_count
            )
            cand_feats = gallery_features[cand_ids].unsqueeze(0)
            base = base_similarity[row, cand_ids].float().unsqueeze(0)

            ctx = self._contextual_scores_batch(
                text_features[row : row + 1], cand_feats
            ).to(device=final_similarity.device, dtype=final_similarity.dtype)

            if cand_ids.numel() < gallery_count:
                outside_mask = torch.ones(
                    gallery_count, dtype=torch.bool, device=base_similarity.device
                )
                outside_mask[cand_ids] = False
                outside_max = base_similarity[row, outside_mask].max().float().reshape(1, 1)
            else:
                outside_max = None

            if self.alpha_mode == "adaptive":
                a_row, _ = self.predict_alpha(base, ctx)
                alpha_rows.append(a_row.detach().float().cpu())
                adj = a_row * base + (1.0 - a_row) * ctx
            else:
                adj = self._blend(base, ctx)
            final_similarity[row, cand_ids] = self._place_reranked_scores(
                adj, outside_max
            ).squeeze(0)
            if ctx_similarity is not None:
                ctx_similarity[row, cand_ids] = self._place_reranked_scores(
                    ctx, outside_max
                ).squeeze(0)

        if self.alpha_mode == "adaptive" and alpha_rows:
            all_a = torch.cat(alpha_rows, dim=0)
            self._last_adaptive_alpha_mean.copy_(all_a.mean().to(self._last_adaptive_alpha_mean.device))
            self._last_adaptive_alpha_std.copy_(
                all_a.std(unbiased=False).to(self._last_adaptive_alpha_std.device)
            )

        return (final_similarity, ctx_similarity) if return_ctx else final_similarity

    @torch.no_grad()
    def precompute_topk_ctx(
        self,
        text_features: Tensor,
        gallery_features: Tensor,
        base_similarity: Tensor,
        chunk_size: int = 256,
        eval_topk: int | None = None,
    ) -> Dict[str, Tensor | None]:
        """Compute top-K indices, base scores, contextual scores, and boundary max once for fast alpha sweeps."""
        if self.neighbor_k != 0:
            raise NotImplementedError("precompute_topk_ctx only supports neighbor_k == 0")

        gallery_count = gallery_features.shape[0]
        num_queries = text_features.shape[0]
        target_device = self.out_proj.weight.device
        topk_cfg = self.candidate_topk if eval_topk is None else int(eval_topk)
        k = gallery_count if topk_cfg <= 0 else min(topk_cfg, gallery_count)

        if self.use_transformer:
            max_attn_elems = 16_000_000
            eff_chunk = max(1, min(chunk_size, max_attn_elems // ((k + 1) * (k + 1))))
        else:
            eff_chunk = chunk_size

        ids_chunks: List[Tensor] = []
        base_chunks: List[Tensor] = []
        ctx_chunks: List[Tensor] = []
        out_chunks: List[Tensor] = []

        for start in range(0, num_queries, eff_chunk):
            end = min(start + eff_chunk, num_queries)
            sim_chunk = base_similarity[start:end].to(
                device=target_device, non_blocking=True
            )
            if k < gallery_count:
                topk_vals, topk_idx = sim_chunk.topk(
                    k + 1, dim=1, largest=True, sorted=True
                )
                ids_chunk = topk_idx[:, :k]
                base_topk = topk_vals[:, :k].float()
                out_chunk = topk_vals[:, k : k + 1].float()
                out_chunks.append(out_chunk.cpu())
            else:
                base_topk, ids_chunk = sim_chunk.topk(
                    k, dim=1, largest=True, sorted=True
                )
                base_topk = base_topk.float()

            q_chunk = text_features[start:end]
            c_chunk = gallery_features[ids_chunk.to(device=gallery_features.device)]
            ctx_chunk = self._contextual_scores_batch(q_chunk, c_chunk).to(
                device=target_device, dtype=torch.float32
            )

            ids_chunks.append(ids_chunk.cpu())
            base_chunks.append(base_topk.cpu())
            ctx_chunks.append(ctx_chunk.cpu())

        return {
            "ids": torch.cat(ids_chunks, dim=0) if ids_chunks else torch.empty((0, k), dtype=torch.long),
            "base_topk": torch.cat(base_chunks, dim=0) if base_chunks else torch.empty((0, k), dtype=torch.float32),
            "ctx_topk": torch.cat(ctx_chunks, dim=0) if ctx_chunks else torch.empty((0, k), dtype=torch.float32),
            "outside_max": torch.cat(out_chunks, dim=0) if out_chunks else None,
        }

    @torch.no_grad()
    def apply_alpha_to_precomputed(
        self,
        base_similarity: Tensor,
        precomputed: Dict[str, Tensor | None],
        alpha: float,
    ) -> Tensor:
        """Apply a given alpha blend weight to precomputed top-K contextual scores."""
        final_similarity = base_similarity.float().clone()
        ids = precomputed["ids"]
        if ids is None or ids.numel() == 0:
            return final_similarity

        alpha_f = float(alpha)
        base_topk = precomputed["base_topk"]
        ctx_topk = precomputed["ctx_topk"]
        outside_max = precomputed["outside_max"]
        assert base_topk is not None and ctx_topk is not None

        adj = alpha_f * base_topk + (1.0 - alpha_f) * ctx_topk
        placed = self._place_reranked_scores(adj, outside_max)

        dev = final_similarity.device
        final_similarity.scatter_(
            1,
            ids.to(device=dev),
            placed.to(device=dev, dtype=final_similarity.dtype),
        )
        return final_similarity
