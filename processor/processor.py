import logging
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets.bases import ImageDataset, TextDataset
from datasets.build import build_transforms
from utils.meter import AverageMeter
from utils.metrics import Evaluator
from utils.comm import get_rank, get_world_size, synchronize
from torch.utils.tensorboard import SummaryWriter


def meter_scalar(value):
    if torch.is_tensor(value):
        return value.detach().item()
    return value


def gradient_group_norm(loss, parameters):
    """Measure a loss's gradient norm without accumulating parameter .grad values."""
    parameters = [parameter for parameter in parameters if parameter.requires_grad]
    if not parameters or not loss.requires_grad:
        return 0.0

    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    squared_norm = 0.0
    for gradient in gradients:
        if gradient is not None:
            squared_norm += gradient.detach().float().pow(2).sum().item()
    return squared_norm ** 0.5


def _extract_frozen_rerank_cache(args, raw_model, train_loader, device, logger):
    """Pre-extract deterministic CLIP embeddings and full-train-gallery top-K candidates."""
    eval_transform = build_transforms(img_size=args.img_size, is_train=False)

    seen_img_ids = set()
    gallery_pids_list, gallery_paths = [], []
    query_pids_list, captions = [], []
    for pid, image_id, img_path, caption in train_loader.dataset.dataset:
        if image_id not in seen_img_ids:
            seen_img_ids.add(image_id)
            gallery_pids_list.append(pid)
            gallery_paths.append(img_path)
        query_pids_list.append(pid)
        captions.append(caption)

    img_set = ImageDataset(gallery_pids_list, gallery_paths, eval_transform)
    txt_set = TextDataset(query_pids_list, captions, text_length=args.text_length)
    img_loader = DataLoader(
        img_set,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    txt_loader = DataLoader(
        txt_set,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    raw_model.eval()
    g_feats_list, g_pids_tensors = [], []
    with torch.no_grad():
        for pid, img in img_loader:
            g_feats_list.append(raw_model.encode_image(img.to(device)))
            g_pids_tensors.append(pid.view(-1))
    gallery_feats = F.normalize(torch.cat(g_feats_list, dim=0).float(), dim=-1)
    g_pids = torch.cat(g_pids_tensors, dim=0).to(device)

    q_feats_list, q_pids_tensors = [], []
    with torch.no_grad():
        for pid, caption in txt_loader:
            q_feats_list.append(raw_model.encode_text(caption.to(device)))
            q_pids_tensors.append(pid.view(-1))
    query_feats = F.normalize(torch.cat(q_feats_list, dim=0).float(), dim=-1)
    q_pids = torch.cat(q_pids_tensors, dim=0).to(device)

    num_imgs = gallery_feats.shape[0]
    num_queries = query_feats.shape[0]
    k = min(raw_model.gallery_context.candidate_topk, num_imgs)

    active_query_chunks = []
    topk_indices_chunks = []
    topk_base_chunks = []
    topk_pos_chunks = []
    r1_hits = 0
    r5_hits = 0
    rk_hits = 0

    with torch.no_grad():
        for start in range(0, num_queries, 512):
            end = min(start + 512, num_queries)
            sim = query_feats[start:end] @ gallery_feats.t()
            vals, idx = sim.topk(k, dim=1, largest=True, sorted=True)
            pos = g_pids[idx] == q_pids[start:end].unsqueeze(1)

            r1_hits += int(pos[:, :1].any(dim=1).sum().item())
            r5_hits += int(pos[:, : min(5, k)].any(dim=1).sum().item())
            rk_hits += int(pos.any(dim=1).sum().item())

            pos_counts = pos.sum(dim=1)
            active = (pos_counts > 0) & (pos_counts < k)
            if active.any():
                active_query_chunks.append(query_feats[start:end][active])
                topk_indices_chunks.append(idx[active])
                topk_base_chunks.append(vals[active].float())
                topk_pos_chunks.append(pos[active].float())

    if active_query_chunks:
        active_query_feats = torch.cat(active_query_chunks, dim=0)
        topk_indices = torch.cat(topk_indices_chunks, dim=0)
        topk_base = torch.cat(topk_base_chunks, dim=0)
        topk_pos = torch.cat(topk_pos_chunks, dim=0)
    else:
        feat_dim = query_feats.shape[1]
        active_query_feats = query_feats.new_empty((0, feat_dim))
        topk_indices = torch.empty((0, k), dtype=torch.long, device=device)
        topk_base = query_feats.new_empty((0, k))
        topk_pos = query_feats.new_empty((0, k))

    num_active = active_query_feats.shape[0]
    if get_rank() == 0:
        r1 = 100.0 * r1_hits / max(1, num_queries)
        rk = 100.0 * rk_hits / max(1, num_queries)
        msg = (
            f"Pre-extracted {num_imgs} train images, {num_active}/{num_queries} active queries "
            f"(K={k}) | train base R@1={r1:.2f}%"
        )
        if k >= 5:
            r5 = 100.0 * r5_hits / max(1, num_queries)
            msg += f" R@5={r5:.2f}%"
        msg += f" R@{k}={rk:.2f}%"
        logger.info(msg)

    return {
        "gallery_feats": gallery_feats,
        "query_feats": active_query_feats,
        "topk_indices": topk_indices,
        "topk_base": topk_base,
        "topk_pos": topk_pos,
    }


def _do_train_frozen_reranker(
    start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer
):
    raw_model = model.module if hasattr(model, "module") else model
    device = next(raw_model.parameters()).device
    logger = logging.getLogger("IRRA.train")

    cache = _extract_frozen_rerank_cache(args, raw_model, train_loader, device, logger)
    gallery_feats = cache["gallery_feats"]
    query_feats = cache["query_feats"]
    topk_indices = cache["topk_indices"]
    topk_base = cache["topk_base"]
    topk_pos = cache["topk_pos"]
    num_active = query_feats.shape[0]
    if num_active == 0:
        raise RuntimeError(
            "No active training queries found with both positive and negative candidates in top-K."
        )

    gallery_params = [
        p
        for name, p in raw_model.named_parameters()
        if name.startswith("gallery_context.") and p.requires_grad
    ]
    meters = {
        "gallery_rank_loss": AverageMeter(),
        "gallery_ctx_acc": AverageMeter(),
        "gallery_candidate_count": AverageMeter(),
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)
    best_top1 = 0.0
    arguments = {"num_epoch": args.num_epoch, "iteration": 0}

    for epoch in range(start_epoch, args.num_epoch + 1):
        for meter in meters.values():
            meter.reset()

        raw_model.eval()
        raw_model.gallery_context.train()

        gen = torch.Generator(device="cpu")
        gen.manual_seed(epoch * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen).to(device)
        if args.distributed:
            perm = perm[get_rank() :: get_world_size()]

        ret = None
        for start in range(0, perm.numel(), args.batch_size):
            idx = perm[start : start + args.batch_size]
            batch = {
                "rerank_q": query_feats[idx],
                "rerank_c": gallery_feats[topk_indices[idx]],
                "rerank_base": topk_base[idx],
                "rerank_pos": topk_pos[idx],
            }
            ret = model(batch)
            total_loss = ret["gallery_rank_loss"]

            bs = idx.numel()
            meters["gallery_rank_loss"].update(meter_scalar(total_loss), bs)
            meters["gallery_ctx_acc"].update(meter_scalar(ret["gallery_ctx_acc"]), bs)
            meters["gallery_candidate_count"].update(
                meter_scalar(ret["gallery_candidate_count"]), bs
            )

            optimizer.zero_grad()
            total_loss.backward()
            if gallery_params:
                torch.nn.utils.clip_grad_norm_(gallery_params, max_norm=1.0)
            optimizer.step()
            synchronize()

        tb_writer.add_scalar("lr", scheduler.get_lr()[0], epoch)
        if ret is not None and "temperature" in ret:
            tb_writer.add_scalar("temperature", meter_scalar(ret["temperature"]), epoch)
        learned_alpha = meter_scalar(raw_model.gallery_context.rerank_alpha)
        tb_writer.add_scalar("rerank_alpha", learned_alpha, epoch)
        for k, v in meters.items():
            if v.count > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()
        if epoch >= args.eval_after_epoch and epoch % args.eval_period == 0:
            if get_rank() == 0:
                eval_model = model.module.eval() if args.distributed else model.eval()
                top1 = evaluator.eval(eval_model, use_cache=True)
                torch.cuda.empty_cache()
                if best_top1 < top1:
                    best_top1 = top1
                    arguments["epoch"] = epoch
                    checkpointer.save("best", **arguments)

        if get_rank() == 0:
            parts = [
                f"Epoch {epoch}/{args.num_epoch}",
                f"gallery_rank_loss={meters['gallery_rank_loss'].avg:.4f}",
                f"gallery_ctx_acc={meters['gallery_ctx_acc'].avg:.4f}",
                f"gallery_candidate_count={meters['gallery_candidate_count'].avg:.4f}",
                f"rerank_alpha={learned_alpha:.4f}",
            ]
            logger.info(" | ".join(parts))


def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer):

    raw_model = model.module if hasattr(model, "module") else model
    if (
        getattr(args, "freeze_irra", False)
        and getattr(raw_model, "gallery_context_enabled", False)
        and not getattr(args, "online_rerank_train", False)
        and raw_model.gallery_context.neighbor_k == 0
        and hasattr(train_loader.dataset, "dataset")
    ):
        _do_train_frozen_reranker(
            start_epoch, args, model, train_loader, evaluator,
            optimizer, scheduler, checkpointer,
        )
        return

    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda"
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0

    logger = logging.getLogger("IRRA.train")

    gradient_logger = logging.getLogger("IRRA.gallery_gradients")
    if get_rank() == 0 and not gradient_logger.handlers:
        gradient_logger.setLevel(logging.INFO)
        gradient_handler = logging.FileHandler(
            os.path.join(args.output_dir, "gallery_gradients.log"), mode="a"
        )
        gradient_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        gradient_logger.addHandler(gradient_handler)
        gradient_logger.propagate = False

    meters = {
        "loss": AverageMeter(),
        "sdm_loss": AverageMeter(),
        "itc_loss": AverageMeter(),
        "id_loss": AverageMeter(),
        "mlm_loss": AverageMeter(),
        "gallery_rank_loss": AverageMeter(),
        "gallery_confidence_loss": AverageMeter(),
        "gallery_candidate_count": AverageMeter(),
        "gallery_ctx_acc": AverageMeter(),
        "gallery_delta_mean": AverageMeter(),
        "gallery_delta_std": AverageMeter(),
        "gallery_delta_min": AverageMeter(),
        "gallery_delta_max": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
        "mlm_acc": AverageMeter()
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)

    best_top1 = 0.0

    # train
    for epoch in range(start_epoch, num_epoch + 1):
        for meter in meters.values():
            meter.reset()
        model.train()

        for n_iter, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            ret = model(batch)
            total_loss = sum([v for k, v in ret.items() if "loss" in k])

            batch_size = batch['images'].shape[0]
            meters['loss'].update(meter_scalar(total_loss), batch_size)
            meters['sdm_loss'].update(meter_scalar(ret.get('sdm_loss', 0)), batch_size)
            meters['itc_loss'].update(meter_scalar(ret.get('itc_loss', 0)), batch_size)
            meters['id_loss'].update(meter_scalar(ret.get('id_loss', 0)), batch_size)
            meters['mlm_loss'].update(meter_scalar(ret.get('mlm_loss', 0)), batch_size)
            for key in (
                'gallery_rank_loss', 'gallery_confidence_loss',
                'gallery_candidate_count', 'gallery_ctx_acc',
                'gallery_delta_mean', 'gallery_delta_std',
                'gallery_delta_min', 'gallery_delta_max',
            ):
                if key in ret:
                    meters[key].update(meter_scalar(ret[key]), batch_size)

            grad_log_period = max(1, getattr(args, "gallery_grad_log_period", log_period))
            if (
                get_rank() == 0
                and "gallery_rank_loss" in ret
                and (n_iter + 1) % grad_log_period == 0
            ):
                raw_model = model.module if hasattr(model, "module") else model
                named_parameters = list(raw_model.named_parameters())
                gallery_parameters = [
                    parameter for name, parameter in named_parameters
                    if name.startswith("gallery_context.")
                ]
                shared_parameters = [
                    parameter for name, parameter in named_parameters
                    if name.startswith("base_model.")
                ]
                base_loss = sum(
                    value for name, value in ret.items()
                    if "loss" in name and not name.startswith("gallery_")
                )
                losses_to_measure = [("base_loss", base_loss)] + [
                    (name, ret[name])
                    for name in ("gallery_rank_loss", "gallery_confidence_loss")
                    if name in ret
                ]
                for loss_name, loss in losses_to_measure:
                    gallery_norm = gradient_group_norm(loss, gallery_parameters)
                    shared_norm = gradient_group_norm(loss, shared_parameters)
                    gradient_logger.info(
                        "epoch=%d iteration=%d loss=%s value=%.8g "
                        "gallery_grad_norm=%.8g shared_encoder_grad_norm=%.8g",
                        epoch, n_iter + 1, loss_name, meter_scalar(loss),
                        gallery_norm, shared_norm,
                    )

            meters['img_acc'].update(meter_scalar(ret.get('img_acc', 0)), batch_size)
            meters['txt_acc'].update(meter_scalar(ret.get('txt_acc', 0)), batch_size)
            meters['mlm_acc'].update(meter_scalar(ret.get('mlm_acc', 0)), 1)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            synchronize()

        tb_writer.add_scalar('lr', scheduler.get_lr()[0], epoch)
        tb_writer.add_scalar('temperature', meter_scalar(ret['temperature']), epoch)
        raw_model = model.module if hasattr(model, "module") else model
        learned_alpha = None
        if getattr(raw_model, "gallery_context_enabled", False):
            learned_alpha = meter_scalar(raw_model.gallery_context.rerank_alpha)
            tb_writer.add_scalar('rerank_alpha', learned_alpha, epoch)
        for k, v in meters.items():
            if v.count > 0 and (v.avg > 0 or k.startswith("gallery_delta_")):
                tb_writer.add_scalar(k, v.avg, epoch)


        scheduler.step()
        if epoch >= args.eval_after_epoch and epoch % eval_period == 0:
            if get_rank() == 0:
                if args.distributed:
                    top1 = evaluator.eval(model.module.eval())
                else:
                    top1 = evaluator.eval(model.eval())

                torch.cuda.empty_cache()
                if best_top1 < top1:
                    best_top1 = top1
                    arguments["epoch"] = epoch
                    checkpointer.save("best", **arguments)

        if get_rank() == 0:
            parts = [f"Epoch {epoch}/{num_epoch}"]
            for key, meter in meters.items():
                if meter.count and (meter.avg > 0 or key.startswith("gallery_delta_")):
                    parts.append(f"{key}={meter.avg:.4f}")
            if learned_alpha is not None:
                parts.append(f"rerank_alpha={learned_alpha:.4f}")
            logger.info(" | ".join(parts))


def do_inference(model, test_img_loader, test_txt_loader):

    logger = logging.getLogger("IRRA.test")
    logger.info("Enter inferencing")

    evaluator = Evaluator(test_img_loader, test_txt_loader)
    top1 = evaluator.eval(model.eval())
