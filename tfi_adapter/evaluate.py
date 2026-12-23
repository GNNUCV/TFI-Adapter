"""Evaluate one stored adapter on its full test fold or predefined test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .audio import frontend
from .batches import batches, evaluate
from .datasets import splits
from .release import check
from .runtime import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--order-file", type=Path, help="Sampling order for CL-MASR TSVs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--fold", type=int, help="Optional check against checkpoint fold")
    args = p.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device(args.device)
    model, spec = load_model(args.base, args.weights, device)
    task = spec["task"]
    fold = spec["test_fold"]
    check(args.fold is None or args.fold == fold, "Checkpoint and requested test fold differ")
    if task == "us8k":
        print("US8K: these test examples were also used to select the checkpoint.")
    _, _, test = splits(args.data, task, fold, order_file=args.order_file)
    processor, tok = frontend(args.base, task)
    loader = batches(test, task, processor, tok, cache=False)
    result = evaluate(model, loader, tok, bf16=device.type == "cuda" and not args.fp32)
    print(
        json.dumps(
            dict(
                task=task,
                method=spec["method"],
                placement=spec["placement"],
                seed=spec["seed"],
                test_fold=fold,
                **result,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
