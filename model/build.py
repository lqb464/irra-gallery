from model import objectives
from .clip_model import Transformer, QuickGELU, LayerNorm, build_CLIP_from_openai_pretrained, convert_weights
from .gallery_context import GalleryContext
import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict


class IRRA(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self._set_task()

        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(args.pretrain_choice, args.img_size, args.stride_size)
        self.embed_dim = base_cfg['embed_dim']

        self.logit_scale = torch.ones([]) * (1 / args.temperature) 

        self.gallery_context_enabled = not getattr(args, 'disable_gallery_context', False)
        if self.gallery_context_enabled:
            self.gallery_context = GalleryContext(
                embed_dim=self.embed_dim,
                candidate_topk=args.candidate_topk,
                neighbor_k=getattr(args, 'neighbor_k', 0),
                memory_layers=args.memory_layers,
                rerank_alpha=getattr(args, 'rerank_alpha', 'train'),
                rerank_temperature=getattr(args, 'rerank_temperature', 0.07),
                dropout=getattr(args, 'rerank_dropout', 0.2),
                use_rank_embed=not getattr(args, 'disable_rank_embed', False),
                rank_embed_dropout=getattr(args, 'rank_embed_dropout', 0.5),
                feat_noise=getattr(args, 'rerank_feat_noise', 0.01),
                label_smoothing=getattr(args, 'rerank_label_smoothing', 0.0),
                use_type_embed=not getattr(args, 'disable_type_embed', False),
                use_transformer=(
                    not getattr(args, 'disable_transformer', False)
                    and args.memory_layers > 0
                ),
                alpha_cal_weight=getattr(args, 'alpha_cal_weight', 0.1),
            )

        if 'id' in args.loss_names:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes)
            nn.init.normal_(self.classifier.weight.data, std=0.001)
            nn.init.constant_(self.classifier.bias.data, val=0.0)

        if 'mlm' in args.loss_names:
            self.cross_attn = nn.MultiheadAttention(self.embed_dim,
                                                    self.embed_dim // 64,
                                                    batch_first=True)
            self.cross_modal_transformer = Transformer(width=self.embed_dim,
                                                       layers=args.cmt_depth,
                                                       heads=self.embed_dim //
                                                       64)
            scale = self.cross_modal_transformer.width**-0.5
            
            self.ln_pre_t = LayerNorm(self.embed_dim)
            self.ln_pre_i = LayerNorm(self.embed_dim)
            self.ln_post = LayerNorm(self.embed_dim)

            proj_std = scale * ((2 * self.cross_modal_transformer.layers)**-0.5)
            attn_std = scale
            fc_std = (2 * self.cross_modal_transformer.width)**-0.5
            for block in self.cross_modal_transformer.resblocks:
                nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
                nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
                nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
                nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

            # init cross attn
            nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
            nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)

            self.mlm_head = nn.Sequential(
                OrderedDict([('dense', nn.Linear(self.embed_dim, self.embed_dim)),
                            ('gelu', QuickGELU()),
                            ('ln', LayerNorm(self.embed_dim)),
                            ('fc', nn.Linear(self.embed_dim, args.vocab_size))]))
            # init mlm head
            nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
            nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')]
    
    
    def cross_former(self, q, k, v):
        x = self.cross_attn(
                self.ln_pre_t(q),
                self.ln_pre_i(k),
                self.ln_pre_i(v),
                need_weights=False)[0]
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.cross_modal_transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x)
        return x

    def encode_image(self, image):
        x = self.base_model.encode_image(image)
        return x[:, 0, :].float()
        # return x.float() # for CLIP ResNet visual model

    def encode_text(self, text):
        x = self.base_model.encode_text(text)
        return x[torch.arange(x.shape[0]), text.argmax(dim=-1)].float()

    def rerank_similarity(self, text_features, image_features, base_similarity=None, return_ctx=False):
        if not self.gallery_context_enabled:
            return (base_similarity, base_similarity) if return_ctx else base_similarity
        if base_similarity is None:
            base_similarity = (
                nn.functional.normalize(text_features.float(), dim=-1)
                @ nn.functional.normalize(image_features.float(), dim=-1).t()
            )
        return self.gallery_context.rerank_scores(
            text_features, image_features, base_similarity, return_ctx=return_ctx
        )

    def forward(self, batch):
        if 'rerank_q' in batch:
            gallery_losses = self.gallery_context.training_losses_from_candidates(
                query_features=batch['rerank_q'],
                candidate_features=batch['rerank_c'],
                base_scores=batch['rerank_base'],
                pos_mask=batch['rerank_pos'],
            )
            return {
                'temperature': 1 / self.logit_scale,
                'gallery_rank_loss': gallery_losses['rank'] * self.args.gallery_loss_weight,
                'gallery_candidate_count': gallery_losses['candidate_count'],
                'gallery_ctx_acc': gallery_losses['ctx_acc'],
            }

        ret = dict()

        images = batch['images']
        caption_ids = batch['caption_ids']
        image_feats, text_feats = self.base_model(images, caption_ids)
        i_feats = image_feats[:, 0, :].float()
        # i_feats = image_feats.float() # for CLIP ResNet visual model
        t_feats = text_feats[torch.arange(text_feats.shape[0]), caption_ids.argmax(dim=-1)].float()

        logit_scale = self.logit_scale
        ret.update({'temperature': 1 / logit_scale})

        if 'itc' in self.current_task:
            ret.update({'itc_loss':objectives.compute_itc(i_feats, t_feats, logit_scale)})
        
        if 'sdm' in self.current_task:
            ret.update({'sdm_loss':objectives.compute_sdm(i_feats, t_feats, batch['pids'], logit_scale)})

        if 'cmpm' in self.current_task:
            ret.update({'cmpm_loss':objectives.compute_cmpm(i_feats, t_feats, batch['pids'])})
        
        if 'id' in self.current_task:
            image_logits = self.classifier(i_feats.half()).float()
            text_logits = self.classifier(t_feats.half()).float()
            ret.update({'id_loss':objectives.compute_id(image_logits, text_logits, batch['pids'])*self.args.id_loss_weight})

            image_pred = torch.argmax(image_logits, dim=1)
            text_pred = torch.argmax(text_logits, dim=1)

            image_precision = (image_pred == batch['pids']).float().mean()
            text_precision = (text_pred == batch['pids']).float().mean()
            ret.update({'img_acc': image_precision})
            ret.update({'txt_acc': text_precision})
        
        if 'mlm' in self.current_task:
            mlm_ids = batch['mlm_ids']

            mlm_feats = self.base_model.encode_text(mlm_ids)

            x = self.cross_former(mlm_feats, image_feats, image_feats)
            mlm_labels = batch['mlm_labels'].reshape(-1)
            x = x.reshape(-1, x.shape[-1])
            masked = mlm_labels != 0

            x = self.mlm_head(x[masked])
            scores = x.float().reshape(-1, self.args.vocab_size)
            mlm_labels = mlm_labels[masked]
            ret.update({'mlm_loss': objectives.compute_mlm(scores, mlm_labels)*self.args.mlm_loss_weight})

            pred = scores.max(1)[1]
            acc = (pred == mlm_labels).float().mean()
            ret.update({'mlm_acc': acc})

        if self.gallery_context_enabled:
            gallery_losses = self.gallery_context.training_losses(
                text_features=t_feats,
                image_features=i_feats,
                pids=batch['pids'],
                image_ids=batch.get('image_ids'),
            )
            ret.update({
                'gallery_rank_loss': gallery_losses['rank'] * self.args.gallery_loss_weight,
                'gallery_candidate_count': gallery_losses['candidate_count'],
                'gallery_ctx_acc': gallery_losses['ctx_acc'],
            })

        return ret


def build_model(args, num_classes=11003):
    model = IRRA(args, num_classes)
    # covert model to fp16
    convert_weights(model)
    if model.gallery_context_enabled:
        model.gallery_context.float()
    if getattr(args, 'freeze_irra', False):
        for name, param in model.named_parameters():
            if not name.startswith('gallery_context.'):
                param.requires_grad = False
    return model
