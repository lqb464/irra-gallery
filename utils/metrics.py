from prettytable import PrettyTable
import torch
import numpy as np
import os
import torch.nn.functional as F
import logging


def rank(similarity, q_pids, g_pids, max_rank=10, get_mAP=True, chunk_size=1024):
    q_pids = q_pids.cpu()
    g_pids = g_pids.cpu()
    num_q, num_g = similarity.shape
    sort_device = torch.device("cuda") if torch.cuda.is_available() else similarity.device

    if not get_mAP:
        indices_chunks = []
        for start in range(0, num_q, chunk_size):
            end = min(start + chunk_size, num_q)
            sim_chunk = similarity[start:end].to(device=sort_device, non_blocking=True)
            _, idx_chunk = torch.topk(
                sim_chunk, k=max_rank, dim=1, largest=True, sorted=True
            )
            indices_chunks.append(idx_chunk.cpu())
        indices = torch.cat(indices_chunks, dim=0)
        pred_labels = g_pids[indices]
        matches = pred_labels.eq(q_pids.view(-1, 1))
        all_cmc = matches[:, :max_rank].cumsum(1)
        all_cmc[all_cmc > 1] = 1
        all_cmc = all_cmc.float().mean(0) * 100
        return all_cmc, indices

    cmc_sum = torch.zeros(max_rank, dtype=torch.float64)
    ap_sum = 0.0
    inp_sum = 0.0
    ranks = torch.arange(1, num_g + 1, dtype=torch.float32).unsqueeze(0)

    for start in range(0, num_q, chunk_size):
        end = min(start + chunk_size, num_q)
        sim_chunk = similarity[start:end].to(device=sort_device, non_blocking=True)
        indices_chunk = torch.argsort(sim_chunk, dim=1, descending=True).cpu()
        del sim_chunk

        pred_labels = g_pids[indices_chunk]
        matches = pred_labels.eq(q_pids[start:end].view(-1, 1))

        cmc_chunk = matches[:, :max_rank].cumsum(1)
        cmc_chunk[cmc_chunk > 1] = 1
        cmc_sum += cmc_chunk.to(torch.float64).sum(0)

        num_rel = matches.sum(1).float()
        tmp_cmc = matches.cumsum(1).float()

        inp_chunk = [
            tmp_cmc[i][match_row.nonzero()[-1]] / (match_row.nonzero()[-1].float() + 1.0)
            for i, match_row in enumerate(matches)
        ]
        inp_sum += float(torch.cat(inp_chunk).sum().item())

        ap_chunk = ((tmp_cmc / ranks) * matches.float()).sum(1) / num_rel
        ap_sum += float(ap_chunk.sum().item())

    all_cmc = (cmc_sum / num_q).float() * 100
    mAP = torch.tensor(ap_sum / num_q * 100, dtype=torch.float32)
    mINP = torch.tensor(inp_sum / num_q * 100, dtype=torch.float32)

    return all_cmc, mAP, mINP, None


class Evaluator():
    def __init__(self, img_loader, txt_loader):
        self.img_loader = img_loader # gallery
        self.txt_loader = txt_loader # query
        self.logger = logging.getLogger("IRRA.eval")
        self._cached_embeddings = None
        self._cached_base_metrics = None

    def _compute_embedding(self, model, return_tokens=False):
        model = model.eval()
        device = next(model.parameters()).device

        qids, gids, qfeats, gfeats = [], [], [], []
        q_tokens, q_eot, g_tokens = [], [], []
        # text
        for pid, caption in self.txt_loader:
            caption = caption.to(device)
            with torch.no_grad():
                if return_tokens:
                    text_tok = model.encode_text_tokens(caption)
                    eot_idx = caption.argmax(dim=-1)
                    text_feat = text_tok[
                        torch.arange(text_tok.shape[0], device=device), eot_idx
                    ].float()
                    q_tokens.append(text_tok.detach().cpu().half())
                    q_eot.append(eot_idx.detach().cpu())
                else:
                    text_feat = model.encode_text(caption)
            qids.append(pid.view(-1)) # flatten 
            qfeats.append(text_feat)
        qids = torch.cat(qids, 0)
        qfeats = torch.cat(qfeats, 0)

        # image
        for pid, img in self.img_loader:
            img = img.to(device)
            with torch.no_grad():
                if return_tokens:
                    img_tok = model.encode_image_tokens(img)
                    img_feat = img_tok[:, 0, :].float()
                    g_tokens.append(img_tok.detach().cpu().half())
                else:
                    img_feat = model.encode_image(img)
            gids.append(pid.view(-1)) # flatten 
            gfeats.append(img_feat)
        gids = torch.cat(gids, 0)
        gfeats = torch.cat(gfeats, 0)

        if return_tokens:
            return (
                qfeats,
                gfeats,
                qids,
                gids,
                torch.cat(q_tokens, 0),
                torch.cat(q_eot, 0),
                torch.cat(g_tokens, 0),
            )
        return qfeats, gfeats, qids, gids
    
    def eval(self, model, i2t_metric=False, use_cache=False):
        model = model.eval()
        need_tokens = getattr(model, "gallery_context_enabled", False)

        if use_cache and self._cached_embeddings is not None:
            qfeats, gfeats, qids, gids, q_tokens, q_eot, g_tokens, similarity = (
                self._cached_embeddings
            )
            if need_tokens and q_tokens is None:
                self._cached_embeddings = None
        if not (use_cache and self._cached_embeddings is not None):
            if need_tokens:
                qfeats, gfeats, qids, gids, q_tokens, q_eot, g_tokens = (
                    self._compute_embedding(model, return_tokens=True)
                )
            else:
                qfeats, gfeats, qids, gids = self._compute_embedding(model)
                q_tokens, q_eot, g_tokens = None, None, None

            qfeats = F.normalize(qfeats, p=2, dim=1) # text features
            gfeats = F.normalize(gfeats, p=2, dim=1) # image features

            num_q, num_g = qfeats.shape[0], gfeats.shape[0]
            if num_q * num_g > 50_000_000:
                similarity = torch.empty((num_q, num_g), dtype=torch.float32)
                for start in range(0, num_q, 1024):
                    end = min(start + 1024, num_q)
                    similarity[start:end] = (qfeats[start:end] @ gfeats.t()).float().cpu()
            else:
                similarity = qfeats @ gfeats.t()
            if use_cache:
                self._cached_embeddings = (
                    qfeats,
                    gfeats,
                    qids,
                    gids,
                    q_tokens,
                    q_eot,
                    g_tokens,
                    similarity,
                )
                self._cached_base_metrics = None

        table = PrettyTable(["task", "R1", "R5", "R10", "mAP", "mINP"])

        def add_metrics(name, scores, query_ids, gallery_ids):
            cmc, mean_ap, mean_inp, _ = rank(
                similarity=scores,
                q_pids=query_ids,
                g_pids=gallery_ids,
                max_rank=10,
                get_mAP=True,
            )
            cmc = cmc.detach().cpu().numpy()
            mean_ap = float(mean_ap.detach().cpu())
            mean_inp = float(mean_inp.detach().cpu())
            table.add_row([name, cmc[0], cmc[4], cmc[9], mean_ap, mean_inp])
            return cmc[0]

        if use_cache and self._cached_base_metrics is not None:
            base_cmc, base_map, base_minp = self._cached_base_metrics
            table.add_row(["t2i-base", base_cmc[0], base_cmc[4], base_cmc[9], base_map, base_minp])
            top1 = base_cmc[0]
        else:
            cmc, mean_ap, mean_inp, _ = rank(
                similarity=similarity,
                q_pids=qids,
                g_pids=gids,
                max_rank=10,
                get_mAP=True,
            )
            base_cmc = cmc.detach().cpu().numpy()
            base_map = float(mean_ap.detach().cpu())
            base_minp = float(mean_inp.detach().cpu())
            table.add_row(["t2i-base", base_cmc[0], base_cmc[4], base_cmc[9], base_map, base_minp])
            top1 = base_cmc[0]
            if use_cache:
                self._cached_base_metrics = (base_cmc, base_map, base_minp)

        if need_tokens:
            alpha_val = float(model.gallery_context.rerank_alpha.detach().cpu())
            if alpha_val > 0.0:
                gallery_scores, ctx_scores = model.rerank_similarity(
                    q_tokens, q_eot, g_tokens, similarity, return_ctx=True
                )
                top1 = add_metrics("t2i-gallery", gallery_scores, qids, gids)
                del gallery_scores
                add_metrics("t2i-ctx", ctx_scores, qids, gids)
                del ctx_scores
            else:
                gallery_scores = model.rerank_similarity(
                    q_tokens, q_eot, g_tokens, similarity
                )
                top1 = add_metrics("t2i-gallery", gallery_scores, qids, gids)
                del gallery_scores

        if i2t_metric:
            add_metrics("i2t-base", similarity.t(), gids, qids)
        # table.float_format = '.4'
        table.custom_format["R1"] = lambda f, v: f"{v:.3f}"
        table.custom_format["R5"] = lambda f, v: f"{v:.3f}"
        table.custom_format["R10"] = lambda f, v: f"{v:.3f}"
        table.custom_format["mAP"] = lambda f, v: f"{v:.3f}"
        table.custom_format["mINP"] = lambda f, v: f"{v:.3f}"
        self.logger.info('\n' + str(table))
        
        return top1
