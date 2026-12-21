"""Export frozen train & test/val embeddings from any TBPS baseline into a unified .pt bundle.

Supported baselines:
  - irra       : 1 branch (512-d CLS/EOS)
  - clip       : 1 branch (512-d CLS/EOS, CLIP+ITC checkpoint)
  - dm-adapter : 1 branch (512-d MoE-adapted CLS/EOS)
  - rde        : 2 branches (512-d BGE + 1024-d TSE, base_sim = 0.5*BGE + 0.5*TSE)
  - itself     : 1 or 2 branches (512-d global + optional 4096-d GRAB)
"""

from __future__ import annotations

import argparse
import os
import os.path as op
import random
import re
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from prettytable import PrettyTable
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.bases import ImageDataset, TextDataset  # noqa: E402
from datasets.build import build_transforms  # noqa: E402
from datasets.cuhkpedes import CUHKPEDES  # noqa: E402
from datasets.icfgpedes import ICFGPEDES  # noqa: E402
from datasets.rstpreid import RSTPReid  # noqa: E402
from utils.metrics import rank  # noqa: E402


DATASET_FACTORY = {
    "CUHK-PEDES": CUHKPEDES,
    "ICFG-PEDES": ICFGPEDES,
    "RSTPReid": RSTPReid,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export L2-normalized train/test embeddings for Enhanced-Simple reranking."
    )
    parser.add_argument(
        "--baseline",
        required=True,
        choices=["irra", "clip", "dm-adapter", "rde", "itself"],
        help="Baseline architecture name.",
    )
    parser.add_argument(
        "--dataset_name",
        required=True,
        choices=["CUHK-PEDES", "ICFG-PEDES", "RSTPReid"],
    )
    parser.add_argument("--root_dir", required=True, help="Root directory containing datasets.")
    parser.add_argument(
        "--ckpt",
        required=True,
        help="Local checkpoint file/dir or HuggingFace model URL (e.g. https://huggingface.co/GenAI4ELab/itself-rstp).",
    )
    parser.add_argument("--out", required=True, help="Output .pt file path.")
    parser.add_argument(
        "--tbps_repo",
        default="",
        help="Path to cloned HoangVo-Prog/tbps-reranker repo (required for dm-adapter, rde, itself).",
    )
    parser.add_argument(
        "--config_file",
        default="",
        help="Optional configs.yaml path (auto-detected next to checkpoint if omitted).",
    )
    parser.add_argument("--val_dataset", default="test", choices=["test", "val"])
    parser.add_argument(
        "--test_only",
        action="store_true",
        help="Only extract test/val split and skip train split (for zero-shot cross-domain Mode 4A).",
    )
    parser.add_argument(
        "--source_dataset",
        type=str,
        default="",
        help="Optional source dataset name where --ckpt was trained (metadata for cross-domain tracking).",
    )
    parser.add_argument("--pretrain_choice", default="ViT-B/16")
    parser.add_argument("--img_size", type=int, nargs=2, default=[384, 128])
    parser.add_argument("--stride_size", type=int, default=16)
    parser.add_argument("--text_length", type=int, default=77)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--num_train_views",
        type=int,
        default=1,
        help="Number of gallery image views to extract for the train split (1 keeps legacy 2D [N_img, D]).",
    )
    parser.add_argument(
        "--train_view_aug",
        type=str,
        default="irra",
        choices=["irra", "no_erase", "flip"],
        help="Augmentation preset for augmented train views.",
    )
    parser.add_argument(
        "--no_clean_view",
        action="store_true",
        help="Apply augmentation to view 0 as well instead of keeping view 0 clean.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Base random seed for deterministic per-view augmentation.",
    )

    # Baseline-specific optional overrides
    parser.add_argument("--select_ratio", type=float, default=None, help="Override select_ratio for RDE/ITSELF.")
    parser.add_argument("--num_experts", type=int, default=None, help="Override num_experts for DM-Adapter.")
    parser.add_argument("--topk", type=int, default=None, help="Override MoE topk for DM-Adapter.")
    parser.add_argument("--reduction", type=int, default=None, help="Override adapter reduction for DM-Adapter.")
    parser.add_argument("--only_global", action="store_true", help="Force ITSELF global-only branch.")
    parser.add_argument("--use_grab", action="store_true", help="Force ITSELF global+grab branches.")
    parser.add_argument(
        "--itself_grab_weight",
        type=float,
        default=0.5,
        help="Weight on GRAB similarity when ITSELF uses both branches: (1-w)*global + w*grab.",
    )
    return parser.parse_args()


def _parse_hf_spec(ckpt_arg: str) -> Tuple[str, str, str] | None:
    text = ckpt_arg.strip()
    m_url = re.match(
        r"^https?://huggingface\.co/([^/]+/[^/]+?)(?:/(?:resolve|blob)/([^/]+)/(.+?))?/?$",
        text,
    )
    if m_url:
        repo_id = m_url.group(1)
        revision = m_url.group(2) or "main"
        filename = m_url.group(3) or "best.pth"
        return repo_id, filename, revision

    m_hf = re.match(r"^hf://([^/]+/[^/]+?)(?:/(.+?))?/?$", text)
    if m_hf:
        repo_id = m_hf.group(1)
        filename = m_hf.group(2) or "best.pth"
        return repo_id, filename, "main"

    return None


def _download_from_hf(repo_id: str, filename: str, revision: str = "main") -> str:
    print(f"Downloading checkpoint from HuggingFace: {repo_id}/{filename} (rev={revision})")
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    except ImportError:
        cache_path = Path.home() / ".cache" / "irra_hf_ckpts" / repo_id / revision / filename
        if cache_path.is_file() and cache_path.stat().st_size > 0:
            return str(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
        urllib.request.urlretrieve(url, cache_path)
        return str(cache_path)


def resolve_ckpt_path(ckpt_arg: str) -> str:
    hf_spec = _parse_hf_spec(ckpt_arg)
    if hf_spec is not None:
        repo_id, filename, revision = hf_spec
        return _download_from_hf(repo_id, filename, revision)

    if op.isfile(ckpt_arg):
        return ckpt_arg
    if op.isdir(ckpt_arg):
        for candidate in ("best.pth", "last.pth"):
            p = op.join(ckpt_arg, candidate)
            if op.isfile(p):
                return p
        pths = sorted(Path(ckpt_arg).glob("*.pth"))
        if pths:
            return str(pths[0])
    raise FileNotFoundError(f"Could not find checkpoint file at: {ckpt_arg}")


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    if not config_path or not op.isfile(config_path):
        return {}
    with open(config_path, "r") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    return dict(data) if isinstance(data, dict) else {}


def load_state_dict_from_ckpt(ckpt_path: str) -> Dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format in {ckpt_path}: {type(ckpt)}")

    cleaned = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v):
            new_k = k[7:] if k.startswith("module.") else k
            cleaned[new_k] = v
    return cleaned


def load_matching_weights(model: torch.nn.Module, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int, int]:
    model_sd = model.state_dict()
    to_load = {}
    shape_mismatch = 0
    for k, v in state_dict.items():
        if k in model_sd:
            if tuple(model_sd[k].shape) == tuple(v.shape):
                to_load[k] = v
            else:
                shape_mismatch += 1
    model_sd.update(to_load)
    model.load_state_dict(model_sd)

    base_loaded = sum(1 for k in to_load if k.startswith("base_model."))
    if base_loaded < 50:
        raise RuntimeError(
            f"Loaded only {base_loaded} 'base_model.*' keys (total matched={len(to_load)}, "
            f"shape_mismatch={shape_mismatch}). Check --baseline and checkpoint compatibility."
        )
    return len(to_load), len(model_sd) - len(to_load), shape_mismatch


def resolve_baseline_dir(tbps_repo: str, baseline: str) -> str:
    if not tbps_repo:
        raise ValueError(f"--tbps_repo is required for baseline '{baseline}'")
    rel_map = {
        "dm-adapter": ["dm-adapter"],
        "rde": ["rde/2024-CVPR-RDE", "2024-CVPR-RDE", "rde"],
        "itself": ["itself"],
    }
    base = Path(tbps_repo)
    if (base / "model" / "build.py").is_file():
        return str(base)
    for rel in rel_map[baseline]:
        cand = base / rel
        if (cand / "model" / "build.py").is_file():
            return str(cand)
    raise FileNotFoundError(
        f"Could not find model/build.py for '{baseline}' under --tbps_repo={tbps_repo}"
    )


def import_baseline_build_model(baseline_dir: str):
    for mod_name in list(sys.modules.keys()):
        if mod_name == "model" or mod_name.startswith("model."):
            del sys.modules[mod_name]
    sys.path.insert(0, baseline_dir)
    try:
        from model.build import build_model  # type: ignore
        return build_model
    finally:
        if baseline_dir in sys.path:
            sys.path.remove(baseline_dir)


def infer_dm_adapter_cfg(state_dict: Dict[str, torch.Tensor], cfg: Dict[str, Any], args: argparse.Namespace) -> Tuple[int, int, int]:
    num_experts = args.num_experts or cfg.get("num_experts")
    topk = args.topk or cfg.get("topk") or 2
    reduction = args.reduction or cfg.get("reduction")

    expert_indices = []
    hidden_dim = None
    in_dim = None
    for k, v in state_dict.items():
        m = re.search(r"feed_forward\.experts\.(\d+)\.down\.weight$", k)
        if m:
            expert_indices.append(int(m.group(1)))
            if hidden_dim is None and v.ndim == 2:
                hidden_dim, in_dim = int(v.shape[0]), int(v.shape[1])

    if num_experts is None:
        num_experts = (max(expert_indices) + 1) if expert_indices else 6
    if reduction is None:
        reduction = (in_dim // hidden_dim) if (hidden_dim and in_dim and hidden_dim > 0) else 8
    return int(num_experts), int(topk), int(reduction)


def build_baseline_model(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    state_dict: Dict[str, torch.Tensor],
    num_classes: int,
) -> Tuple[torch.nn.Module, list[str], float]:
    img_size = tuple(cfg.get("img_size", args.img_size))
    stride_size = int(cfg.get("stride_size", args.stride_size))
    pretrain_choice = str(cfg.get("pretrain_choice", args.pretrain_choice))
    temperature = float(cfg.get("temperature", 0.02))

    if args.baseline in ("irra", "clip"):
        from model.build import build_model  # irra-gallery's own model.build

        model_args = SimpleNamespace(
            loss_names="itc",
            pretrain_choice=pretrain_choice,
            img_size=img_size,
            stride_size=stride_size,
            temperature=temperature,
            disable_gallery_context=True,
            vocab_size=int(cfg.get("vocab_size", 49408)),
            cmt_depth=int(cfg.get("cmt_depth", 4)),
            id_loss_weight=1.0,
            mlm_loss_weight=1.0,
        )
        model = build_model(model_args, num_classes=num_classes)
        return model, ["global"], 0.0

    baseline_dir = resolve_baseline_dir(args.tbps_repo, args.baseline)
    build_model = import_baseline_build_model(baseline_dir)

    if args.baseline == "dm-adapter":
        num_experts, topk, reduction = infer_dm_adapter_cfg(state_dict, cfg, args)
        model_args = SimpleNamespace(
            loss_names="sdm+aux",
            pretrain_choice=pretrain_choice,
            img_size=img_size,
            stride_size=stride_size,
            temperature=temperature,
            num_experts=num_experts,
            topk=topk,
            reduction=reduction,
            vocab_size=int(cfg.get("vocab_size", 49408)),
            cmt_depth=int(cfg.get("cmt_depth", 4)),
            id_loss_weight=1.0,
            mlm_loss_weight=1.0,
        )
        print(f"[dm-adapter] num_experts={num_experts}, topk={topk}, reduction={reduction}")
        model = build_model(model_args, num_classes=num_classes)
        return model, ["global"], 0.0

    if args.baseline == "rde":
        select_ratio = float(
            args.select_ratio if args.select_ratio is not None else cfg.get("select_ratio", 0.3)
        )
        model_args = SimpleNamespace(
            loss_names="TAL",
            pretrain_choice=pretrain_choice,
            img_size=img_size,
            stride_size=stride_size,
            temperature=temperature,
            select_ratio=select_ratio,
        )
        print(f"[rde] select_ratio={select_ratio}")
        model = build_model(model_args, num_classes=num_classes)
        return model, ["bge", "tse"], 0.5

    if args.baseline == "itself":
        if args.only_global and args.use_grab:
            raise ValueError("Cannot pass both --only_global and --use_grab")
        has_grab_weights = any("visul_emb_layer" in k for k in state_dict)
        if args.only_global:
            only_global = True
        elif args.use_grab:
            only_global = False
        elif "only_global" in cfg:
            only_global = bool(cfg["only_global"])
        else:
            only_global = not has_grab_weights

        select_ratio = float(
            args.select_ratio if args.select_ratio is not None else cfg.get("select_ratio", 0.4)
        )
        loss_names = "tal+cid" if not only_global else "tal"
        model_args = SimpleNamespace(
            loss_names=loss_names,
            pretrain_choice=pretrain_choice,
            img_size=img_size,
            stride_size=stride_size,
            temperature=temperature,
            select_ratio=select_ratio,
            only_global=only_global,
        )
        print(f"[itself] only_global={only_global}, select_ratio={select_ratio}")
        model = build_model(model_args, num_classes=num_classes)
        if only_global:
            return model, ["global"], 0.0
        return model, ["global", "grab"], float(args.itself_grab_weight)

    raise ValueError(f"Unsupported baseline: {args.baseline}")


def _encode_image_main(model: torch.nn.Module, baseline: str, img: torch.Tensor) -> torch.Tensor:
    if baseline == "dm-adapter":
        return model.encode_image(img, l_aux=0)
    return model.encode_image(img)


def _encode_text_main(model: torch.nn.Module, baseline: str, caption: torch.Tensor) -> torch.Tensor:
    if baseline == "dm-adapter":
        return model.encode_text(caption, l_aux=0)
    return model.encode_text(caption)


def build_train_view_transform(img_size: Tuple[int, int], preset: str) -> Callable:
    height, width = img_size
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]

    if preset == "irra":
        return build_transforms(img_size=img_size, aug=True, is_train=True)
    if preset == "no_erase":
        return T.Compose(
            [
                T.Resize((height, width)),
                T.RandomHorizontalFlip(0.5),
                T.Pad(10),
                T.RandomCrop((height, width)),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )
    if preset == "flip":
        return build_transforms(img_size=img_size, aug=False, is_train=True)
    raise ValueError(f"Unsupported --train_view_aug preset: {preset}")


def _make_worker_init_fn(view_seed: int) -> Callable[[int], None]:
    def _init_fn(worker_id: int) -> None:
        ws = view_seed + worker_id
        random.seed(ws)
        np.random.seed(ws % (2**32))
        torch.manual_seed(ws)

    return _init_fn


@torch.no_grad()
def _extract_image_embeddings(
    model: torch.nn.Module,
    baseline: str,
    img_loader: DataLoader,
    device: torch.device,
    has_aux: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    model.eval()
    g_pids, g_main, g_aux = [], [], []
    for pid, img in img_loader:
        img = img.to(device, non_blocking=True)
        feat_main = F.normalize(_encode_image_main(model, baseline, img).float(), dim=-1)
        g_main.append(feat_main.half().cpu())
        g_pids.append(pid.view(-1).to(torch.int64).cpu())
        if has_aux:
            if baseline == "rde":
                feat_aux = model.encode_image_tse(img)
            elif baseline == "itself":
                feat_aux = model.encode_image_grab(img)
            else:
                raise ValueError(f"Unexpected aux branch for {baseline}")
            g_aux.append(F.normalize(feat_aux.float(), dim=-1).half().cpu())

    cat_main = torch.cat(g_main, dim=0)
    cat_pids = torch.cat(g_pids, dim=0)
    cat_aux = torch.cat(g_aux, dim=0) if has_aux else None
    return cat_main, cat_pids, cat_aux


@torch.no_grad()
def _extract_text_embeddings(
    model: torch.nn.Module,
    baseline: str,
    txt_loader: DataLoader,
    device: torch.device,
    has_aux: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    model.eval()
    q_pids, q_main, q_aux = [], [], []
    for pid, caption in txt_loader:
        caption = caption.to(device, non_blocking=True)
        feat_main = F.normalize(_encode_text_main(model, baseline, caption).float(), dim=-1)
        q_main.append(feat_main.half().cpu())
        q_pids.append(pid.view(-1).to(torch.int64).cpu())
        if has_aux:
            if baseline == "rde":
                feat_aux = model.encode_text_tse(caption)
            elif baseline == "itself":
                feat_aux = model.encode_text_grab(caption)
            else:
                raise ValueError(f"Unexpected aux branch for {baseline}")
            q_aux.append(F.normalize(feat_aux.float(), dim=-1).half().cpu())

    cat_main = torch.cat(q_main, dim=0)
    cat_pids = torch.cat(q_pids, dim=0)
    cat_aux = torch.cat(q_aux, dim=0) if has_aux else None
    return cat_main, cat_pids, cat_aux


@torch.no_grad()
def extract_split_embeddings(
    model: torch.nn.Module,
    baseline: str,
    img_loader: DataLoader,
    txt_loader: DataLoader,
    device: torch.device,
    has_aux: bool,
) -> Dict[str, torch.Tensor]:
    g_main, g_pids, g_aux = _extract_image_embeddings(
        model, baseline, img_loader, device, has_aux
    )
    q_main, q_pids, q_aux = _extract_text_embeddings(
        model, baseline, txt_loader, device, has_aux
    )
    split_data: Dict[str, torch.Tensor] = {
        "gallery_feats": g_main,
        "gallery_pids": g_pids,
        "query_feats": q_main,
        "query_pids": q_pids,
    }
    if has_aux and g_aux is not None and q_aux is not None:
        split_data["gallery_aux"] = g_aux
        split_data["query_aux"] = q_aux
    return split_data


@torch.no_grad()
def extract_multiview_train_embeddings(
    model: torch.nn.Module,
    baseline: str,
    train_g_pids: list[int],
    train_g_paths: list[str],
    eval_transform: Callable,
    aug_transform: Callable,
    train_txt_loader: DataLoader,
    device: torch.device,
    has_aux: bool,
    num_views: int,
    include_clean_view: bool,
    aug_preset: str,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Dict[str, torch.Tensor]:
    q_main, q_pids, q_aux = _extract_text_embeddings(
        model, baseline, train_txt_loader, device, has_aux
    )

    g_views_main, g_views_aux = [], []
    g_pids_ref: torch.Tensor | None = None
    for v in range(num_views):
        is_clean = v == 0 and include_clean_view
        view_transform = eval_transform if is_clean else aug_transform
        view_label = "clean" if is_clean else f"aug={aug_preset}"
        view_seed = seed + v * 10000

        random.seed(view_seed)
        np.random.seed(view_seed % (2**32))
        torch.manual_seed(view_seed)
        gen = torch.Generator()
        gen.manual_seed(view_seed)

        view_loader = DataLoader(
            ImageDataset(train_g_pids, train_g_paths, view_transform),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=_make_worker_init_fn(view_seed),
            generator=gen,
        )
        g_main, g_pids, g_aux = _extract_image_embeddings(
            model, baseline, view_loader, device, has_aux
        )
        if g_pids_ref is None:
            g_pids_ref = g_pids
        g_views_main.append(g_main)
        if has_aux and g_aux is not None:
            g_views_aux.append(g_aux)
        print(
            f"  [view {v + 1}/{num_views}] ({view_label}, seed={view_seed}) "
            f"extracted {tuple(g_main.shape)}"
        )

    assert g_pids_ref is not None
    train_data: Dict[str, torch.Tensor] = {
        "gallery_feats": torch.stack(g_views_main, dim=0),
        "gallery_pids": g_pids_ref,
        "query_feats": q_main,
        "query_pids": q_pids,
    }
    if has_aux and g_views_aux and q_aux is not None:
        train_data["gallery_aux"] = torch.stack(g_views_aux, dim=0)
        train_data["query_aux"] = q_aux
    return train_data


def compute_chunked_similarity(
    q_feats: torch.Tensor,
    g_feats: torch.Tensor,
    device: torch.device,
    q_aux: torch.Tensor | None = None,
    g_aux: torch.Tensor | None = None,
    aux_weight: float = 0.0,
    chunk_size: int = 1024,
) -> torch.Tensor:
    num_q, num_g = q_feats.shape[0], g_feats.shape[0]
    use_cpu = (num_q * num_g) > 50_000_000 or device.type == "cpu"
    out_device = torch.device("cpu") if use_cpu else device
    similarity = torch.empty((num_q, num_g), dtype=torch.float32, device=out_device)

    g_main_dev = g_feats.to(device=device, dtype=torch.float32)
    g_aux_dev = g_aux.to(device=device, dtype=torch.float32) if (g_aux is not None and aux_weight > 0.0) else None

    for start in range(0, num_q, chunk_size):
        end = min(start + chunk_size, num_q)
        q_chunk = q_feats[start:end].to(device=device, dtype=torch.float32)
        sim_chunk = q_chunk @ g_main_dev.t()
        if q_aux is not None and g_aux_dev is not None and aux_weight > 0.0:
            q_aux_chunk = q_aux[start:end].to(device=device, dtype=torch.float32)
            sim_aux = q_aux_chunk @ g_aux_dev.t()
            sim_chunk = (1.0 - aux_weight) * sim_chunk + aux_weight * sim_aux
        similarity[start:end] = sim_chunk.to(device=out_device)

    return similarity


def evaluate_exported_split(
    split_data: Dict[str, torch.Tensor],
    branch_names: list[str],
    aux_weight: float,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    q_main = split_data["query_feats"]
    g_main = split_data["gallery_feats"]
    q_pids = split_data["query_pids"]
    g_pids = split_data["gallery_pids"]
    has_aux = "query_aux" in split_data and "gallery_aux" in split_data

    table = PrettyTable(["branch", "R1", "R5", "R10", "mAP", "mINP"])
    metrics_summary: Dict[str, Dict[str, float]] = {}

    def eval_one(label: str, sim: torch.Tensor) -> None:
        cmc, m_ap, m_inp, _ = rank(sim, q_pids, g_pids, max_rank=10, get_mAP=True)
        row = {
            "R1": float(cmc[0].item()),
            "R5": float(cmc[4].item()),
            "R10": float(cmc[9].item()),
            "mAP": float(m_ap.item()),
            "mINP": float(m_inp.item()),
        }
        metrics_summary[label] = row
        table.add_row([label, row["R1"], row["R5"], row["R10"], row["mAP"], row["mINP"]])

    sim_main = compute_chunked_similarity(q_main, g_main, device)
    eval_one(branch_names[0], sim_main)
    del sim_main

    if has_aux:
        q_aux = split_data["query_aux"]
        g_aux = split_data["gallery_aux"]
        sim_aux = compute_chunked_similarity(q_aux, g_aux, device)
        eval_one(branch_names[1], sim_aux)
        del sim_aux

        sim_comb = compute_chunked_similarity(
            q_main, g_main, device, q_aux=q_aux, g_aux=g_aux, aux_weight=aux_weight
        )
        eval_one(f"{branch_names[0]}+{branch_names[1]}(w={aux_weight:.2f})", sim_comb)
        del sim_comb

    for col in ("R1", "R5", "R10", "mAP", "mINP"):
        table.custom_format[col] = lambda f, v: f"{v:.3f}"
    print("\n" + str(table))
    return metrics_summary


def main() -> None:
    args = parse_args()
    if args.num_train_views < 1:
        raise ValueError(f"--num_train_views must be >= 1, got {args.num_train_views}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_ckpt_path(args.ckpt)
    cfg_path = args.config_file or op.join(op.dirname(ckpt_path), "configs.yaml")
    cfg = load_yaml_config(cfg_path)
    if cfg:
        print(f"Loaded config defaults from {cfg_path}")

    dataset = DATASET_FACTORY[args.dataset_name](root=args.root_dir, verbose=True)
    num_classes = len(dataset.train_id_container)

    state_dict = load_state_dict_from_ckpt(ckpt_path)
    model, branch_names, aux_weight = build_baseline_model(args, cfg, state_dict, num_classes)
    matched, missing, mismatch = load_matching_weights(model, state_dict)
    print(
        f"Loaded weights from {ckpt_path}: matched={matched}, "
        f"model_unmatched={missing}, shape_mismatch={mismatch}"
    )
    model.to(device)
    model.eval()

    img_size = tuple(cfg.get("img_size", args.img_size))
    text_length = int(cfg.get("text_length", args.text_length))
    eval_transform = build_transforms(img_size=img_size, is_train=False)

    # Train split: deduplicated gallery images + all train captions
    seen_img_ids = set()
    train_g_pids, train_g_paths = [], []
    train_q_pids, train_q_caps = [], []
    for pid, image_id, img_path, caption in dataset.train:
        if image_id not in seen_img_ids:
            seen_img_ids.add(image_id)
            train_g_pids.append(pid)
            train_g_paths.append(img_path)
        train_q_pids.append(pid)
        train_q_caps.append(caption)

    train_txt_loader = DataLoader(
        TextDataset(train_q_pids, train_q_caps, text_length=text_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    test_ds = dataset.val if args.val_dataset == "val" else dataset.test
    test_img_loader = DataLoader(
        ImageDataset(test_ds["image_pids"], test_ds["img_paths"], eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_txt_loader = DataLoader(
        TextDataset(test_ds["caption_pids"], test_ds["captions"], text_length=text_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    has_aux = len(branch_names) > 1
    include_clean_view = not args.no_clean_view
    if args.test_only:
        print("Skipping train split (--test_only)")
        train_data = None
    elif args.num_train_views == 1:
        single_transform = (
            eval_transform
            if include_clean_view
            else build_train_view_transform(img_size, args.train_view_aug)
        )
        single_img_loader = DataLoader(
            ImageDataset(train_g_pids, train_g_paths, single_transform),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        print(
            f"Extracting train embeddings ({len(train_g_paths)} images, {len(train_q_caps)} queries, "
            f"views=1, {'clean' if include_clean_view else f'aug={args.train_view_aug}'})..."
        )
        train_data = extract_split_embeddings(
            model, args.baseline, single_img_loader, train_txt_loader, device, has_aux
        )
    else:
        aug_transform = build_train_view_transform(img_size, args.train_view_aug)
        print(
            f"Extracting multi-view train embeddings ({len(train_g_paths)} images, "
            f"{len(train_q_caps)} queries, views={args.num_train_views}, "
            f"aug={args.train_view_aug}, clean_view0={include_clean_view})..."
        )
        train_data = extract_multiview_train_embeddings(
            model=model,
            baseline=args.baseline,
            train_g_pids=train_g_pids,
            train_g_paths=train_g_paths,
            eval_transform=eval_transform,
            aug_transform=aug_transform,
            train_txt_loader=train_txt_loader,
            device=device,
            has_aux=has_aux,
            num_views=args.num_train_views,
            include_clean_view=include_clean_view,
            aug_preset=args.train_view_aug,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    print(
        f"Extracting {args.val_dataset} embeddings "
        f"({len(test_ds['img_paths'])} images, {len(test_ds['captions'])} queries)..."
    )
    test_data = extract_split_embeddings(
        model, args.baseline, test_img_loader, test_txt_loader, device, has_aux
    )

    source_dataset = args.source_dataset or args.dataset_name
    ds_label = (
        args.dataset_name
        if source_dataset == args.dataset_name
        else f"{source_dataset} -> {args.dataset_name}"
    )
    print(f"Sanity-check retrieval metrics on {args.val_dataset} ({args.baseline}, {ds_label}):")
    test_metrics = evaluate_exported_split(test_data, branch_names, aux_weight, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": 1,
        "baseline": args.baseline,
        "source_dataset": source_dataset,
        "dataset_name": args.dataset_name,
        "val_dataset": args.val_dataset,
        "ckpt_path": args.ckpt if _parse_hf_spec(args.ckpt) else op.abspath(ckpt_path),
        "branch_names": branch_names,
        "aux_weight": aux_weight,
        "num_train_views": args.num_train_views,
        "train_view_aug": args.train_view_aug,
        "clean_view0": include_clean_view,
        "train": train_data,
        "test": test_data,
        "test_base_metrics": test_metrics,
    }
    torch.save(bundle, out_path)
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved embedding bundle to {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
