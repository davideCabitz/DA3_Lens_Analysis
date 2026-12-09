"""Train enhancement #8's adapter (LoRA + ray embedding) on the released DA3 (docs/RAY_LORA.md §4). Kaggle only.

  CUDA_VISIBLE_DEVICES=0 python scripts/ray_lora_train.py --config configs/train/ray_lora_t4.yaml --arm real
  CUDA_VISIBLE_DEVICES=1 python scripts/ray_lora_train.py --config configs/train/ray_lora_t4.yaml --arm virtual
  torchrun --nproc_per_node 2 scripts/ray_lora_train.py --config ... --arm real          (DDP)

Output <out_dir>/<experiment>_<arm>_s<seed>/: last.pt (trainable parts + optimizer, every ckpt_every_min), adapter.pt
(adapter only), log.jsonl, status.json ("done" or "budget"). Rerunning resumes from last.pt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from da3.enhancements.ray_lora.trainer import train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--arm", required=True, choices=["real", "virtual"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steps", type=int, default=None, help="override train.steps (both arms must use the same)")
    ap.add_argument("--budget-h", type=float, default=None)
    ap.add_argument("--groups-per-step", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.groups_per_step:
        cfg["train"]["groups_per_step"] = args.groups_per_step
    if args.workers is not None:
        cfg["train"]["workers"] = args.workers
    out = Path(args.out_dir or cfg["out_dir"]) / f"{cfg['experiment']}_{args.arm}_s{cfg['seed']}"
    print(f"[ray_lora] {args.arm}: {train(cfg, args.arm, out, resume=not args.no_resume, steps=args.steps, budget_h=args.budget_h)}")


if __name__ == "__main__":
    main()
