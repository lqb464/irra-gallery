"""Unified CLI entry point for the HCR-Rerank (~2.97M) plug-and-play framework.

Modes:
    hcr (default)  Train & evaluate HCR-Rerank (CST + EBGR + raw 66-pt simplex sweep).
    ablation       Run 16-config (2^4) component ablation (a=Type, b=Rank, c=Trans, d=EBGR).
    cst            Train or evaluate standalone CST (GalleryContext) for LR sweep,
                   Top-K sensitivity, and Cross-Dataset 4A/4B/4C benchmarks.

Examples:
    python train.py hcr --embeddings_file path/to/irra_rstpreid.pt
    python train.py --embeddings_file path/to/irra_rstpreid.pt
    python train.py ablation --embeddings_file path/to/irra_rstpreid.pt
    python train.py cst --embeddings_file path/to/irra_rstpreid.pt --eval_only --ckpt best.pth
"""

from __future__ import annotations

import sys
from typing import List, Optional

USAGE = """\
usage: train.py <mode> [args...]

Unified plug-and-play reranker trainer for HCR-Rerank (~2.97M params: CST + EBGR).

modes:
  hcr        (default) Train & evaluate HCR-Rerank with raw 66-point simplex sweep
  ablation   Run unified 16-config (2^4) component ablation (a=Type, b=Rank, c=Trans, d=EBGR)
  cst        Train or evaluate standalone CST (GalleryContext) branch (--eval_only supported)

examples:
  python train.py hcr --embeddings_file embeddings/irra_rstpreid.pt
  python train.py --embeddings_file embeddings/irra_rstpreid.pt
  python train.py ablation --embeddings_file embeddings/irra_rstpreid.pt
  python train.py cst --embeddings_file embeddings/irra_rstpreid.pt
  python train.py <mode> --help
"""


def main(argv: Optional[List[str]] = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("-h", "--help"):
        print(USAGE, end="")
        return

    mode = args[0]
    if mode == "hcr":
        from engine.hcr_trainer import run_hcr

        run_hcr(args[1:], prog="train.py hcr")
    elif mode == "ablation":
        from engine.ablation_trainer import run_ablation

        run_ablation(args[1:], prog="train.py ablation")
    elif mode == "cst":
        from engine.cst_trainer import run_cst

        run_cst(args[1:], prog="train.py cst")
    elif mode.startswith("-"):
        from engine.hcr_trainer import run_hcr

        run_hcr(args, prog="train.py")
    else:
        print(
            f"Unknown mode '{mode}'. Choose from: hcr, ablation, cst (or run 'python train.py --help').",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
