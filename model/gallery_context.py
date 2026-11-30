"""Trainable gallery-context branch for IRRA.

After the CLIP backbone produces CLS/EOS embeddings, this module:
  1. Selects top-K candidate images for each text query (optionally expands
     with image-nearest-neighbours).
  2. Runs a lightweight Transformer (memory_encoder) on the concatenated
     sequence [query, cand_1, ..., cand_K] so tokens can attend to each other.
  3. Computes contextual cosine scores between the refined query vector q' and
     each refined candidate vector ci'.
  4. Blends base and contextual scores with a learned alpha in (0, 1):
         adj_score = alpha * base_score + (1 - alpha) * ctx_score
  5. Trains with a pairwise softplus margin loss on the blended scores.
"""

import math
from typing import Dict, List

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class GalleryContext(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        candidate_topk: int = 8,
        neighbor_k: int = 4,
        memory_layers: int = 1,
        rerank_alpha: float | str = "train",
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        if candidate_topk < 1 or memory_layers < 1:
            raise ValueError("candidate_topk and memory_layers must be positive")
        if embed_dim % 8:
            raise ValueError("embed_dim must be divisible by 8")

        self.candidate_topk = candidate_topk
        self.neighbor_k = neighbor_k
        self.margin = margin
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

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.memory_encoder = nn.TransformerEncoder(layer, num_layers=memory_layers)

        # Small projection to give the encoder dedicated output space
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @property
    def rerank_alpha(self) -> Tensor:
        if self._fixed_rerank_alpha is not None:
            return self._fixed_rerank_alpha
        return self.rerank_alpha_logit.sigmoid()

    def _blend(self, base: Tensor, ctx: Tensor) -> Tensor:
        alpha = self.rerank_alpha.to(dtype=base.dtype)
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
        seeds = query_scores.detach().topk(seed_count).indices

        if self.neighbor_k > 0:
            neighbor_count = min(self.neighbor_k + 1, gallery_count)
            neighbor_sim = gallery_norm[seeds] @ gallery_norm.t()
            neighbors = neighbor_sim.detach().topk(
                neighbor_count, dim=-1
            ).indices.reshape(-1)
            return torch.unique(torch.cat([seeds, neighbors], dim=0))

        return seeds

    def _contextual_scores(
        self, query: Tensor, candidates: Tensor
    ) -> Tensor:
        """Return contextual cosine scores between refined q' and each ci'."""
        dtype = self.out_proj.weight.dtype
        query = query.reshape(1, -1).to(dtype=dtype)
        candidates = candidates.to(dtype=dtype)
        count = candidates.shape[0]

        # [1, 1+count, D] → memory_encoder → [1+count, D]
        sequence = torch.cat([query.unsqueeze(1), candidates.unsqueeze(0)], dim=1)
        contextual = self.memory_encoder(sequence).squeeze(0)   # [1+count, D]

        q_prime = self.out_proj(contextual[0])                  # [D]
        c_prime = self.out_proj(contextual[1:])                  # [count, D]

        # Contextual cosine similarity
        ctx_scores = (
            self._normalize(q_prime.unsqueeze(0)) @
            self._normalize(c_prime).t()
        ).squeeze(0).float()                                     # [count]

        return ctx_scores

    def training_losses(
        self,
        text_features: Tensor,
        image_features: Tensor,
        pids: Tensor,
        image_ids: Tensor,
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
        base_scores = text_norm @ gallery_norm.t()      # [num_text, gallery_count]

        ranking_losses: List[Tensor] = []
        candidate_counts: List[Tensor] = []

        for row in range(text_features.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_scores[row], gallery_norm, gallery_count
            )
            cand_feats = gallery_features[cand_ids]
            base = base_scores[row, cand_ids]
            targets = (gallery_pids[cand_ids] == pids[row]).float()

            ctx = self._contextual_scores(text_features[row], cand_feats)
            adj = self._blend(base, ctx)

            pos = adj[targets > 0.5]
            neg = adj[targets <= 0.5]
            if pos.numel() and neg.numel():
                loss = F.softplus(
                    self.margin + neg.unsqueeze(0) - pos.unsqueeze(1)
                ).mean()
            else:
                loss = adj.sum() * 0.0

            ranking_losses.append(loss)
            candidate_counts.append(
                torch.tensor(float(cand_ids.numel()), device=pids.device)
            )

        return {
            "rank": torch.stack(ranking_losses).mean(),
            "candidate_count": torch.stack(candidate_counts).mean(),
        }

    @torch.no_grad()
    def rerank_scores(
        self,
        text_features: Tensor,
        gallery_features: Tensor,
        base_similarity: Tensor,
    ) -> Tensor:
        """Return blended similarity matrix for the full gallery."""
        final_similarity = base_similarity.clone()
        gallery_count = gallery_features.shape[0]
        if gallery_count == 0:
            return final_similarity

        gallery_norm = self._normalize(gallery_features)

        for row in range(text_features.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_similarity[row], gallery_norm, gallery_count
            )
            cand_feats = gallery_features[cand_ids]
            base = base_similarity[row, cand_ids]

            ctx = self._contextual_scores(text_features[row], cand_feats)
            final_similarity[row, cand_ids] = self._blend(base, ctx)

        return final_similarity
