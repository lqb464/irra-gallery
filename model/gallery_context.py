"""Trainable gallery-context branch for IRRA.

After the CLIP backbone produces token/patch embeddings, this module:
  1. Selects top-K candidate images for each text query (optionally expands
     with image-nearest-neighbours).
  2. Runs a lightweight Transformer (memory_encoder) on the concatenated
     sequence [text_tokens, cand_1_tokens, ..., cand_K_tokens], where each
     candidate image contributes its [CLS] token followed by its patch tokens.
  3. Applies either:
     - 'structured' mask (Strategy B): text tokens <-> all candidate tokens,
       candidate_i tokens <-> candidate_i tokens, and candidate [CLS] <-> [CLS],
       while masking patch-to-patch and patch-to-other-CLS across different images.
     - 'full' mask (Strategy A): full self-attention across all valid tokens.
  4. Computes contextual cosine scores between the refined query EOT vector q'
     and each refined candidate [CLS] vector ci'.
  5. Blends base and contextual scores with a learned alpha in (0, 1):
         adj_score = alpha * base_score + (1 - alpha) * ctx_score
  6. Trains with a pairwise softplus margin loss on the blended scores.
"""

import math
from typing import Dict, List, Tuple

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
        self.margin = margin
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
        self.type_embed = nn.Parameter(torch.empty(3, embed_dim))
        nn.init.normal_(self.type_embed, std=0.02)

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
        seeds = query_scores.detach().topk(seed_count).indices

        if self.neighbor_k > 0:
            neighbor_count = min(self.neighbor_k + 1, gallery_count)
            neighbor_sim = gallery_norm[seeds] @ gallery_norm.t()
            neighbors = neighbor_sim.detach().topk(
                neighbor_count, dim=-1
            ).indices.reshape(-1)
            return torch.unique(torch.cat([seeds, neighbors], dim=0))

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

    def _pairwise_margin_loss(self, scores: Tensor, targets: Tensor) -> Tensor:
        pos = scores[targets > 0.5]
        neg = scores[targets <= 0.5]
        if pos.numel() and neg.numel():
            return F.softplus(
                self.margin + neg.unsqueeze(0) - pos.unsqueeze(1)
            ).mean()
        return scores.sum() * 0.0

    def _contextual_scores(
        self, query_tokens: Tensor, cand_tokens: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Return (ctx_global, ctx_local) scores between query and each candidate.

        Args:
            query_tokens: [L_q, D] valid text tokens (trimmed up to EOT inclusive).
            cand_tokens:  [K, 1 + P, D] candidate image tokens ([CLS] at index 0).
        """
        dtype = self.out_proj.weight.dtype
        device = self.out_proj.weight.device
        query_tokens = query_tokens.to(device=device, dtype=dtype)
        cand_tokens = cand_tokens.to(device=device, dtype=dtype)

        num_text = query_tokens.shape[0]
        num_cands, tokens_per_img, dim = cand_tokens.shape

        q_seq = query_tokens + self.type_embed[0]
        c_cls = cand_tokens[:, :1, :] + self.type_embed[1]
        c_patches = cand_tokens[:, 1:, :] + self.type_embed[2]
        c_seq = torch.cat([c_cls, c_patches], dim=1).reshape(
            num_cands * tokens_per_img, dim
        )

        # [1, L_q + K * (1 + P), D]
        sequence = torch.cat([q_seq, c_seq], dim=0).unsqueeze(0)
        src_mask = (
            self._build_structured_mask(num_text, num_cands, tokens_per_img, device)
            if self.mask_mode == "structured"
            else None
        )
        contextual = self.memory_encoder(sequence, mask=src_mask).squeeze(0)

        cls_indices = num_text + torch.arange(num_cands, device=device) * tokens_per_img
        q_prime = self.out_proj(contextual[num_text - 1])         # [D] (EOT)
        c_prime = self.out_proj(contextual[cls_indices])          # [K, D] (CLS)

        ctx_global = (
            self._normalize(q_prime.unsqueeze(0)) @
            self._normalize(c_prime).t()
        ).squeeze(0).float()

        # ITSELF-style local alignment: symmetric top-r salient token-patch MaxSim
        q_words = contextual[1 : num_text - 1] if num_text > 2 else contextual[:num_text]
        c_blocks = contextual[num_text:].reshape(num_cands, tokens_per_img, dim)
        c_patches_out = c_blocks[:, 1:, :] if tokens_per_img > 1 else c_blocks

        q_loc = self._normalize(self.local_proj(q_words))         # [L_w, D]
        c_loc = self._normalize(self.local_proj(c_patches_out))   # [K, P, D]
        sim = torch.einsum("ld,kpd->klp", q_loc, c_loc)           # [K, L_w, P]

        t2i_per_tok = sim.max(dim=-1).values                      # [K, L_w]
        k_t = max(1, min(q_loc.shape[0], int(math.ceil(q_loc.shape[0] * self.local_token_ratio))))
        t2i_score = t2i_per_tok.topk(k_t, dim=-1).values.mean(dim=-1)

        i2t_per_patch = sim.max(dim=-2).values                    # [K, P]
        k_p = max(1, min(c_loc.shape[1], int(math.ceil(c_loc.shape[1] * self.local_patch_ratio))))
        i2t_score = i2t_per_patch.topk(k_p, dim=-1).values.mean(dim=-1)

        ctx_local = (0.5 * (t2i_score + i2t_score)).float()
        return ctx_global, ctx_local

    def training_losses(
        self,
        text_tokens: Tensor,
        text_eot_indices: Tensor,
        image_tokens: Tensor,
        pids: Tensor,
        image_ids: Tensor,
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
        base_scores = text_norm @ gallery_norm.t()      # [num_text, gallery_count]

        ranking_losses: List[Tensor] = []
        local_losses: List[Tensor] = []
        candidate_counts: List[Tensor] = []

        for row in range(text_tokens.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_scores[row], gallery_norm, gallery_count
            )
            q_len = int(text_eot_indices[row].item()) + 1
            q_tok = text_tokens[row, :q_len]
            cand_tok = gallery_tokens[cand_ids]
            base = base_scores[row, cand_ids]
            targets = (gallery_pids[cand_ids] == pids[row]).float()

            ctx_global, ctx_local = self._contextual_scores(q_tok, cand_tok)
            ctx = self._combine_ctx(ctx_global, ctx_local)
            adj = self._blend(base, ctx)

            ranking_losses.append(self._pairwise_margin_loss(adj, targets))
            local_losses.append(self._pairwise_margin_loss(ctx_local, targets))
            candidate_counts.append(
                torch.tensor(float(cand_ids.numel()), device=pids.device)
            )

        return {
            "rank": torch.stack(ranking_losses).mean(),
            "local": torch.stack(local_losses).mean(),
            "candidate_count": torch.stack(candidate_counts).mean(),
        }

    @torch.no_grad()
    def rerank_scores(
        self,
        text_tokens: Tensor,
        text_eot_indices: Tensor,
        gallery_tokens: Tensor,
        base_similarity: Tensor,
    ) -> Tensor:
        """Return blended similarity matrix for the full gallery."""
        final_similarity = base_similarity.clone()
        gallery_count = gallery_tokens.shape[0]
        if gallery_count == 0:
            return final_similarity

        device = base_similarity.device
        gallery_norm = self._normalize(gallery_tokens[:, 0, :].to(device))

        for row in range(text_tokens.shape[0]):
            cand_ids = self._get_candidate_ids(
                base_similarity[row], gallery_norm, gallery_count
            )
            q_len = int(text_eot_indices[row].item()) + 1
            q_tok = text_tokens[row, :q_len]
            cand_tok = gallery_tokens[cand_ids.to(gallery_tokens.device)]
            base = base_similarity[row, cand_ids]

            ctx_global, ctx_local = self._contextual_scores(q_tok, cand_tok)
            ctx = self._combine_ctx(ctx_global, ctx_local).to(device)
            final_similarity[row, cand_ids] = self._blend(base, ctx)

        return final_similarity
