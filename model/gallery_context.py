"""Trainable fine-grained listwise Transformer reranker for IRRA.

After the CLIP backbone produces token/patch embeddings, this module:
  1. Selects top-K candidate images for each text query (optionally expands
     with image-nearest-neighbours) ordered by descending base cosine similarity.
  2. L2-normalizes all token/patch embeddings (with optional Gaussian feature
     noise during training to prevent memorizing cached features).
  3. Adds learnable Modality/Role Embeddings (0 = text token, 1 = image [CLS],
     2 = image patch) and optional Rank Embeddings (0 = text, 1..K = candidate
     rank, with whole-sequence stochastic dropout during training to avoid
     Rank=1 shortcut learning).
  4. Applies LayerNorm + Dropout and runs a lightweight Pre-LN Transformer
     Encoder (memory_encoder) over [text_tokens, cand_1_tokens, ..., cand_K_tokens]
     with either:
     - 'structured' mask (Strategy B): text <-> all candidate tokens,
       candidate_i tokens <-> candidate_i tokens, and candidate [CLS] <-> [CLS],
       while masking patch-to-patch and patch-to-other-CLS across different images.
     - 'full' mask (Strategy A): full self-attention across all valid tokens.
  5. Computes both:
     - Global score: contextual cosine similarity between refined EOT and [CLS].
     - Local score (ITSELF-style): symmetric top-r salient token-patch MaxSim
       using local_proj.
  6. Trains with temperature-scaled listwise Cross-Entropy loss on both the
     combined contextual/blended scores and local scores, and shifts top-K
     reranked scores above ranks K+1..N at inference.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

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
        mask_mode: str = "structured",
        local_score_weight: float = 0.3,
        local_patch_ratio: float = 0.25,
        local_token_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        if candidate_topk < 1 or memory_layers < 1:
            raise ValueError("candidate_topk and memory_layers must be positive")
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
        if mask_mode not in ("structured", "full"):
            raise ValueError(f"mask_mode must be 'structured' or 'full', got {mask_mode!r}")
        if not (0.0 <= local_score_weight <= 1.0):
            raise ValueError("local_score_weight must be in [0, 1]")
        if not (0.0 < local_patch_ratio <= 1.0):
            raise ValueError("local_patch_ratio must be in (0, 1]")
        if not (0.0 < local_token_ratio <= 1.0):
            raise ValueError("local_token_ratio must be in (0, 1]")

        self.candidate_topk = candidate_topk
        self.neighbor_k = neighbor_k
        self.rerank_temperature = rerank_temperature
        self.rank_embed_dropout = rank_embed_dropout
        self.feat_noise = feat_noise
        self.label_smoothing = label_smoothing
        self.mask_mode = mask_mode
        self.local_score_weight = float(local_score_weight)
        self.local_patch_ratio = float(local_patch_ratio)
        self.local_token_ratio = float(local_token_ratio)

        if isinstance(rerank_alpha, str) and rerank_alpha.strip().lower() == "train":
            # Logit initialized at 0.0 -> sigmoid(0.0) = 0.5, learned during training.
            self.rerank_alpha_logit = nn.Parameter(torch.tensor(0.0))
            self.register_buffer("_fixed_rerank_alpha", None)
        else:
            alpha_val = float(rerank_alpha)
            if not (0.0 <= alpha_val <= 1.0):
                raise ValueError("rerank_alpha must be 'train' or a float in [0, 1]")
            self.rerank_alpha_logit = None
            self.register_buffer(
                "_fixed_rerank_alpha", torch.tensor(alpha_val, dtype=torch.float32)
            )

        # Modality/role embeddings: 0 = text token, 1 = image [CLS], 2 = image patch.
        self.type_embed = nn.Embedding(3, embed_dim)
        nn.init.normal_(self.type_embed.weight, std=0.005)

        if use_rank_embed:
            max_rank_tokens = 1 + candidate_topk * (1 + max(0, neighbor_k))
            self.rank_embed = nn.Embedding(max_rank_tokens, embed_dim)
            nn.init.normal_(self.rank_embed.weight, std=0.005)
        else:
            self.rank_embed = None

        self.input_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(dropout)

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

        # Dedicated projection space initialized near identity
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Dedicated projection for fine-grained token-patch local alignment
        self.local_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.local_proj.weight)
        nn.init.zeros_(self.local_proj.bias)

    @property
    def rerank_alpha(self) -> Tensor:
        if self._fixed_rerank_alpha is not None:
            return self._fixed_rerank_alpha
        return self.rerank_alpha_logit.sigmoid()

    def _blend(self, base: Tensor, ctx: Tensor) -> Tensor:
        alpha = self.rerank_alpha.to(device=base.device, dtype=base.dtype)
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

    @staticmethod
    def _build_structured_mask(
        num_text: int,
        num_cands: int,
        tokens_per_img: int,
        device: torch.device,
    ) -> Tensor:
        """Build Strategy-B attention mask (True = masked, False = allowed).

        Allows:
          - text <-> all tokens (text and every candidate's CLS/patches)
          - candidate_i (CLS + patches) <-> candidate_i (CLS + patches)
          - candidate_i [CLS] <-> candidate_j [CLS]
        Masks patch-to-patch and patch-to-other-CLS across distinct candidates.
        """
        total_len = num_text + num_cands * tokens_per_img
        mask = torch.ones((total_len, total_len), dtype=torch.bool, device=device)

        # Text attends to everything and everything attends to text.
        mask[:num_text, :] = False
        mask[:, :num_text] = False

        # Intra-candidate attention (CLS + patches within the same image).
        for idx in range(num_cands):
            start = num_text + idx * tokens_per_img
            end = start + tokens_per_img
            mask[start:end, start:end] = False

        # Inter-candidate [CLS] <-> [CLS] communication.
        cls_indices = num_text + torch.arange(num_cands, device=device) * tokens_per_img
        mask[cls_indices.unsqueeze(1), cls_indices.unsqueeze(0)] = False

        return mask

    def _combine_ctx(self, ctx_global: Tensor, ctx_local: Tensor) -> Tensor:
        w = self.local_score_weight
        if w <= 0.0:
            return ctx_global
        return (1.0 - w) * ctx_global + w * ctx_local

    def _contextual_scores_batch(
        self,
        query_tokens: Tensor,
        query_eot_indices: Tensor,
        cand_tokens: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Return (ctx_global, ctx_local) [B, K] for batched token-patch inputs.

        Args:
            query_tokens:      [B, L_q_pad, D] text token sequences.
            query_eot_indices: [B] EOT token index per query.
            cand_tokens:       [B, K, 1 + P, D] candidate image tokens ([CLS] at 0).
        """
        target_device = self.out_proj.weight.device
        dtype = self.out_proj.weight.dtype
        batch_size = query_tokens.shape[0]
        if batch_size == 0:
            empty = query_tokens.new_empty(
                (0, cand_tokens.shape[1]), device=target_device, dtype=torch.float32
            )
            return empty, empty

        eot_idx = query_eot_indices.to(device=target_device, dtype=torch.long)
        max_q_len = int(eot_idx.max().item()) + 1
        q_tok = query_tokens[:, :max_q_len, :]

        q_norm = self._normalize(q_tok).to(device=target_device, dtype=dtype)
        c_norm = self._normalize(cand_tokens).to(device=target_device, dtype=dtype)

        if self.training and self.feat_noise > 0.0:
            q_norm = self._normalize(
                q_norm + torch.randn_like(q_norm) * self.feat_noise
            ).to(dtype=dtype)
            c_norm = self._normalize(
                c_norm + torch.randn_like(c_norm) * self.feat_noise
            ).to(dtype=dtype)

        num_text = q_norm.shape[1]
        _, num_cands, tokens_per_img, dim = c_norm.shape

        type_w = self.type_embed.weight.to(dtype=dtype)
        q_seq = q_norm + type_w[0]
        c_cls = c_norm[:, :, :1, :] + type_w[1]
        c_patches = c_norm[:, :, 1:, :] + type_w[2]
        c_seq = torch.cat([c_cls, c_patches], dim=2)  # [B, K, 1+P, D]

        if self.rank_embed is not None:
            q_rank_emb = self.rank_embed.weight[0].to(dtype=dtype).view(1, 1, dim)
            cand_rank_ids = torch.arange(
                1, num_cands + 1, device=target_device
            ).clamp(max=self.rank_embed.num_embeddings - 1)
            c_rank_emb = (
                self.rank_embed(cand_rank_ids)
                .to(dtype=dtype)
                .view(1, num_cands, 1, dim)
            )
            if self.training and self.rank_embed_dropout > 0.0:
                keep_mask = (
                    torch.rand((batch_size, 1, 1), device=target_device)
                    >= self.rank_embed_dropout
                ).to(dtype=dtype)
                q_rank_emb = q_rank_emb * keep_mask
                c_rank_emb = c_rank_emb * keep_mask.unsqueeze(-1)
            q_seq = q_seq + q_rank_emb
            c_seq = c_seq + c_rank_emb

        c_flat = c_seq.reshape(batch_size, num_cands * tokens_per_img, dim)
        seq = torch.cat([q_seq, c_flat], dim=1)  # [B, L_q + K*(1+P), D]
        seq = self.input_dropout(self.input_norm(seq))

        src_mask = (
            self._build_structured_mask(num_text, num_cands, tokens_per_img, target_device)
            if self.mask_mode == "structured"
            else None
        )

        text_pos = torch.arange(num_text, device=target_device).unsqueeze(0)
        text_pad_mask = text_pos > eot_idx.unsqueeze(1)
        if text_pad_mask.any():
            cand_pad_mask = torch.zeros(
                (batch_size, num_cands * tokens_per_img),
                dtype=torch.bool,
                device=target_device,
            )
            src_key_padding_mask = torch.cat([text_pad_mask, cand_pad_mask], dim=1)
        else:
            src_key_padding_mask = None

        contextual = self.memory_encoder(
            seq, mask=src_mask, src_key_padding_mask=src_key_padding_mask
        )

        batch_idx = torch.arange(batch_size, device=target_device)
        q_eot_out = contextual[batch_idx, eot_idx]  # [B, D]
        cls_indices = (
            num_text
            + torch.arange(num_cands, device=target_device) * tokens_per_img
        )
        c_cls_out = contextual[:, cls_indices, :]  # [B, K, D]

        q_prime = self._normalize(self.out_proj(q_eot_out))
        c_prime = self._normalize(self.out_proj(c_cls_out))
        ctx_global = (q_prime.unsqueeze(1) * c_prime).sum(dim=-1).float()

        # ITSELF-style local alignment: symmetric top-r salient token-patch MaxSim
        q_loc_all = self._normalize(self.local_proj(contextual[:, :num_text, :]))
        c_blocks = contextual[:, num_text:, :].reshape(
            batch_size, num_cands, tokens_per_img, dim
        )
        c_patches_out = c_blocks[:, :, 1:, :] if tokens_per_img > 1 else c_blocks
        c_loc_all = self._normalize(self.local_proj(c_patches_out))  # [B, K, P, D]

        sim_all = torch.einsum("bld,bkpd->bklp", q_loc_all, c_loc_all)  # [B, K, L_q, P]
        num_patches = c_loc_all.shape[2]
        k_p = max(1, min(num_patches, int(math.ceil(num_patches * self.local_patch_ratio))))

        local_rows: List[Tensor] = []
        for b in range(batch_size):
            q_len = int(eot_idx[b].item()) + 1
            sim_b = (
                sim_all[b, :, 1 : q_len - 1, :]
                if q_len > 2
                else sim_all[b, :, :q_len, :]
            )
            num_words = sim_b.shape[1]
            k_t = max(1, min(num_words, int(math.ceil(num_words * self.local_token_ratio))))

            t2i_score = sim_b.max(dim=-1).values.topk(k_t, dim=-1).values.mean(dim=-1)
            i2t_score = sim_b.max(dim=-2).values.topk(k_p, dim=-1).values.mean(dim=-1)
            local_rows.append(0.5 * (t2i_score + i2t_score))

        ctx_local = torch.stack(local_rows, dim=0).float()
        return ctx_global, ctx_local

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
        if self.rerank_alpha_logit is not None:
            adj_scores = self._blend(base_aligned, ctx_scores)
            adj_loss, _ = self._listwise_ce_loss(adj_scores, pos_mask)
            return 0.5 * ctx_loss + 0.5 * adj_loss, ctx_acc
        return ctx_loss, ctx_acc

    def training_losses_from_candidates(
        self,
        query_tokens: Tensor,
        query_eot_indices: Tensor,
        candidate_tokens: Tensor,
        base_scores: Tensor,
        pos_mask: Tensor,
    ) -> Dict[str, Tensor]:
        """Train directly on pre-extracted or batched top-K token-patch candidates."""
        ctx_global, ctx_local = self._contextual_scores_batch(
            query_tokens, query_eot_indices, candidate_tokens
        )
        ctx_scores = self._combine_ctx(ctx_global, ctx_local)
        rank_loss, ctx_acc = self._compute_loss_from_scores(
            base_scores, ctx_scores, pos_mask
        )
        local_loss, _ = self._listwise_ce_loss(ctx_local, pos_mask)
        return {
            "rank": rank_loss,
            "local": local_loss,
            "candidate_count": torch.tensor(
                float(candidate_tokens.shape[1]), device=rank_loss.device
            ),
            "ctx_acc": ctx_acc.to(device=rank_loss.device),
        }

    def training_losses(
        self,
        text_tokens: Tensor,
        text_eot_indices: Tensor,
        image_tokens: Tensor,
        pids: Tensor,
        image_ids: Tensor | None,
        chunk_size: int = 4,
    ) -> Dict[str, Tensor]:
        """Train on a mini-batch; use PIDs only as loss targets."""
        if image_ids is None:
            image_ids = torch.arange(image_tokens.shape[0], device=image_tokens.device)

        # Deduplicate gallery (one token sequence per unique image_id)
        _, inverse = torch.unique(image_ids, sorted=True, return_inverse=True)
        first_indices = []
        for uid in range(int(inverse.max().item()) + 1):
            first_indices.append(torch.nonzero(inverse == uid, as_tuple=False)[0, 0])
        first_idx = torch.stack(first_indices)
        gallery_tokens = image_tokens[first_idx]
        gallery_pids = pids[first_idx]
        gallery_count = gallery_tokens.shape[0]

        batch_idx = torch.arange(text_tokens.shape[0], device=text_tokens.device)
        text_features = text_tokens[batch_idx, text_eot_indices]
        gallery_features = gallery_tokens[:, 0, :]

        text_norm = self._normalize(text_features)
        gallery_norm = self._normalize(gallery_features)
        base_scores = text_norm @ gallery_norm.t()  # [num_text, gallery_count]

        if self.neighbor_k == 0:
            k = min(self.candidate_topk, gallery_count)
            cand_ids = base_scores.detach().topk(k, dim=1, largest=True, sorted=True).indices
            base_topk = base_scores.gather(1, cand_ids)
            pos_mask = (gallery_pids[cand_ids] == pids.unsqueeze(1)).float()

            num_queries = text_tokens.shape[0]
            ctx_global_chunks: List[Tensor] = []
            ctx_local_chunks: List[Tensor] = []
            for start in range(0, num_queries, chunk_size):
                end = min(start + chunk_size, num_queries)
                cg, cl = self._contextual_scores_batch(
                    text_tokens[start:end],
                    text_eot_indices[start:end],
                    gallery_tokens[cand_ids[start:end]],
                )
                ctx_global_chunks.append(cg)
                ctx_local_chunks.append(cl)

            ctx_global = torch.cat(ctx_global_chunks, dim=0)
            ctx_local = torch.cat(ctx_local_chunks, dim=0)
            ctx_scores = self._combine_ctx(ctx_global, ctx_local)
            rank_loss, ctx_acc = self._compute_loss_from_scores(
                base_topk, ctx_scores, pos_mask
            )
            local_loss, _ = self._listwise_ce_loss(ctx_local, pos_mask)
            return {
                "rank": rank_loss,
                "local": local_loss,
                "candidate_count": torch.tensor(float(k), device=rank_loss.device),
                "ctx_acc": ctx_acc.to(device=rank_loss.device),
            }

        ranking_losses: List[Tensor] = []
        local_losses: List[Tensor] = []
        active_accs: List[Tensor] = []
        candidate_counts: List[Tensor] = []

        for row in range(text_tokens.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_scores[row], gallery_norm, gallery_count
            )
            cand_tok = gallery_tokens[cand_ids].unsqueeze(0)
            base = base_scores[row, cand_ids].unsqueeze(0)
            pos_mask = (gallery_pids[cand_ids] == pids[row]).float().unsqueeze(0)

            ctx_global, ctx_local = self._contextual_scores_batch(
                text_tokens[row : row + 1],
                text_eot_indices[row : row + 1],
                cand_tok,
            )
            ctx = self._combine_ctx(ctx_global, ctx_local)
            loss, acc = self._compute_loss_from_scores(base, ctx, pos_mask)
            local_loss, _ = self._listwise_ce_loss(ctx_local, pos_mask)

            ranking_losses.append(loss.to(device=pids.device))
            local_losses.append(local_loss.to(device=pids.device))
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
            "local": torch.stack(local_losses).mean(),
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
        text_tokens: Tensor,
        text_eot_indices: Tensor,
        gallery_tokens: Tensor,
        base_similarity: Tensor,
        return_ctx: bool = False,
        chunk_size: int = 8,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return blended similarity matrix (and optional pure contextual matrix) for the full gallery."""
        final_similarity = base_similarity.float().clone()
        ctx_similarity = base_similarity.float().clone() if return_ctx else None

        gallery_count = gallery_tokens.shape[0]
        if gallery_count == 0 or text_tokens.shape[0] == 0:
            return (final_similarity, ctx_similarity) if return_ctx else final_similarity

        if self.neighbor_k == 0:
            target_device = self.out_proj.weight.device
            k = min(self.candidate_topk, gallery_count)
            num_queries = text_tokens.shape[0]
            for start in range(0, num_queries, chunk_size):
                end = min(start + chunk_size, num_queries)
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

                q_chunk = text_tokens[start:end]
                eot_chunk = text_eot_indices[start:end]
                c_chunk = gallery_tokens[ids_chunk.to(device=gallery_tokens.device)]

                ctx_global, ctx_local = self._contextual_scores_batch(
                    q_chunk, eot_chunk, c_chunk
                )
                ctx_chunk = self._combine_ctx(ctx_global, ctx_local).to(
                    device=target_device, dtype=torch.float32
                )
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

            return (final_similarity, ctx_similarity) if return_ctx else final_similarity

        gallery_norm = self._normalize(gallery_tokens[:, 0, :]).to(
            device=base_similarity.device
        )

        for row in range(text_tokens.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_similarity[row], gallery_norm, gallery_count
            )
            cand_tok = gallery_tokens[cand_ids.to(gallery_tokens.device)].unsqueeze(0)
            base = base_similarity[row, cand_ids].float().unsqueeze(0)

            ctx_global, ctx_local = self._contextual_scores_batch(
                text_tokens[row : row + 1],
                text_eot_indices[row : row + 1],
                cand_tok,
            )
            ctx = self._combine_ctx(ctx_global, ctx_local).to(
                device=final_similarity.device, dtype=final_similarity.dtype
            )

            if cand_ids.numel() < gallery_count:
                outside_mask = torch.ones(
                    gallery_count, dtype=torch.bool, device=base_similarity.device
                )
                outside_mask[cand_ids] = False
                outside_max = (
                    base_similarity[row, outside_mask].max().float().reshape(1, 1)
                )
            else:
                outside_max = None

            adj = self._blend(base, ctx)
            final_similarity[row, cand_ids] = self._place_reranked_scores(
                adj, outside_max
            ).squeeze(0)
            if ctx_similarity is not None:
                ctx_similarity[row, cand_ids] = self._place_reranked_scores(
                    ctx, outside_max
                ).squeeze(0)

        return (final_similarity, ctx_similarity) if return_ctx else final_similarity
