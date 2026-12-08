import argparse


def get_args():
    parser = argparse.ArgumentParser(description="IRRA Args")
    ######################## general settings ########################
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--name", default="baseline", help="experiment name to save")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--log_period", default=100)
    parser.add_argument("--eval_period", default=1, type=int)
    parser.add_argument("--eval-after-epoch", type=int, default=0)
    parser.add_argument("--val_dataset", default="test") # use val set when evaluate, if test use test set
    parser.add_argument("--resume", default=False, action='store_true')
    parser.add_argument("--resume_ckpt_file", default="", help='resume from ...')
    parser.add_argument("--pretrained_ckpt", default="", help='load model weights only without optimizer/scheduler/epoch')

    ######################## model general settings ########################
    parser.add_argument("--pretrain_choice", default='ViT-B/16') # whether use pretrained model
    parser.add_argument("--temperature", type=float, default=0.02, help="initial temperature value, if 0, don't use temperature")
    parser.add_argument("--img_aug", default=False, action='store_true')

    ## cross modal transfomer setting
    parser.add_argument("--cmt_depth", type=int, default=4, help="cross modal transformer self attn layers")
    parser.add_argument("--masked_token_rate", type=float, default=0.8, help="masked token rate for mlm task")
    parser.add_argument("--masked_token_unchanged_rate", type=float, default=0.1, help="masked token unchanged rate")
    parser.add_argument("--lr_factor", type=float, default=5.0, help="lr factor for random init self implement module")
    parser.add_argument("--MLM", default=False, action='store_true', help="whether to use Mask Language Modeling dataset")

    ######################## gallery-context experiment ########################
    parser.add_argument("--freeze_irra", action="store_true",
                        help="freeze all original IRRA parameters and only train gallery_context")
    parser.add_argument("--disable_gallery_context", action="store_true",
                        help="disable the added gallery-context branch and its losses")
    parser.add_argument("--candidate_topk", type=int, default=10)
    parser.add_argument("--neighbor_k", type=int, default=0,
                        help="number of image neighbours to expand each seed (0 = disabled)")
    parser.add_argument("--memory_layers", type=int, default=1)
    parser.add_argument("--rerank_alpha", type=str, default="train",
                        help="blend factor: 'train' (learnable, init 0.5) or fixed float in [0, 1]")
    parser.add_argument("--gallery_loss_weight", type=float, default=1.0)
    parser.add_argument("--gallery_margin", type=float, default=0.2)
    parser.add_argument("--rerank_temperature", type=float, default=0.07,
                        help="temperature for listwise cross-entropy reranking loss")
    parser.add_argument("--rerank_dropout", type=float, default=0.2,
                        help="dropout rate in the reranker transformer encoder")
    parser.add_argument("--disable_rank_embed", action="store_true",
                        help="disable learnable rank embeddings")
    parser.add_argument("--rank_embed_dropout", type=float, default=0.5,
                        help="probability of dropping rank embeddings per query during training to avoid Rank=1 shortcut learning")
    parser.add_argument("--rerank_feat_noise", type=float, default=0.01,
                        help="Gaussian noise std added to L2-normalized features during training to prevent memorizing cached embeddings")
    parser.add_argument("--rerank_label_smoothing", type=float, default=0.0,
                        help="label smoothing for listwise cross-entropy loss")
    parser.add_argument("--online_rerank_train", action="store_true",
                        help="force online mini-batch training instead of pre-extracted full-gallery Top-K when --freeze_irra is set")
    parser.add_argument("--rerank_micro_batch_size", type=int, default=4,
                        help="micro-batch size for gradient accumulation in frozen token-patch reranker training")
    parser.add_argument("--gallery_mask_mode", type=str, default="structured",
                        choices=["structured", "full"],
                        help="attention mask for memory_encoder: 'structured' (strategy B) or 'full' (strategy A)")
    parser.add_argument("--gallery_local_loss_weight", type=float, default=0.5,
                        help="weight for ITSELF-style local token-patch alignment loss (0 = disabled)")
    parser.add_argument("--gallery_local_score_weight", type=float, default=0.3,
                        help="blend weight of local score into contextual rerank score in [0, 1]")
    parser.add_argument("--gallery_local_patch_ratio", type=float, default=0.25,
                        help="fraction of top salient image patches used for local alignment")
    parser.add_argument("--gallery_local_token_ratio", type=float, default=0.5,
                        help="fraction of top salient text tokens used for local alignment")

    ######################## loss settings ########################
    parser.add_argument("--loss_names", default='sdm+id+mlm', help="which loss to use ['mlm', 'cmpm', 'id', 'itc', 'sdm']")
    parser.add_argument("--mlm_loss_weight", type=float, default=1.0, help="mlm loss weight")
    parser.add_argument("--id_loss_weight", type=float, default=1.0, help="id loss weight")
    
    ######################## vison trainsformer settings ########################
    parser.add_argument("--img_size", type=tuple, default=(384, 128))
    parser.add_argument("--stride_size", type=int, default=16)

    ######################## text transformer settings ########################
    parser.add_argument("--text_length", type=int, default=77)
    parser.add_argument("--vocab_size", type=int, default=49408)

    ######################## solver ########################
    parser.add_argument("--optimizer", type=str, default="Adam", help="[SGD, Adam, Adamw]")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--bias_lr_factor", type=float, default=2.)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=4e-5)
    parser.add_argument("--weight_decay_bias", type=float, default=0.)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.999)
    
    ######################## scheduler ########################
    parser.add_argument("--num_epoch", type=int, default=60)
    parser.add_argument("--lr-total-epochs", type=int, default=None,
                        help="total epoch horizon used by the learning-rate scheduler")
    parser.add_argument("--milestones", type=int, nargs='+', default=(20, 50))
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--warmup_factor", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--warmup_method", type=str, default="linear")
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--target_lr", type=float, default=0)
    parser.add_argument("--power", type=float, default=0.9)

    ######################## dataset ########################
    parser.add_argument("--dataset_name", default="CUHK-PEDES", help="[CUHK-PEDES, ICFG-PEDES, RSTPReid]")
    parser.add_argument("--sampler", default="random", help="choose sampler from [idtentity, random]")
    parser.add_argument("--num_instance", type=int, default=4)
    parser.add_argument("--root_dir", default="./data")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--test", dest='training', default=True, action='store_false')

    args = parser.parse_args()

    return args
