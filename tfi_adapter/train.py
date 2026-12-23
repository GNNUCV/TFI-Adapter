"""Fit one method on one seed and one split of a supported dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import METHODS
from .audio import frontend
from .batches import batches, evaluate
from .datasets import splits
from .release import LANGS, LAYOUTS, TASKS, check
from .runtime import build_model, configure, read_adapter, save_run

EPOCHS = {"esc50": 50, "us8k": 30, "gsc35": 75, "fsc": 75}


def optimizer_for(model, task, steps):
    params = [p for p in model.parameters() if p.requires_grad]
    ast = task in TASKS
    optimizer = torch.optim.AdamW(
        params,
        lr=0.005 if ast else 0.001,
        betas=(0.9, 0.98),
        eps=1e-6,
        weight_decay=0.1 if ast else 0.01,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps * EPOCHS[task]) if ast else None
    )
    return optimizer, scheduler


def train_epoch(model, loader, optimizer, scheduler, *, device, bf16):
    model.train()
    loss_sum = 0.0
    for step, (x, n, *targets) in enumerate(loader, 1):
        x, n = x.to(device), n.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            if scheduler is not None:
                loss = F.cross_entropy(model(x, n), targets[0].to(device))
            else:
                loss = model(x, n, targets[0].to(device), targets[1].to(device))
        check(bool(loss.isfinite()), f"Non-finite loss at step {step}")
        loss.backward()
        if step == 1:
            missing = [k for k, v in model.named_parameters() if v.requires_grad and v.grad is None]
            check(not missing, f"Disconnected parameters: {missing}")
        if scheduler is None:
            torch.nn.utils.clip_grad_norm_(
                optimizer.param_groups[0]["params"], 1.0, error_if_nonfinite=True
            )
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += float(loss.detach())
        if step % 100 == 0:
            print(f"  step {step}/{len(loader)} mean_loss={loss_sum/step:.5f}", flush=True)
    return loss_sum / len(loader)


def write_record(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def fit(args):
    spec = configure(args.task, args.method, args.placement, args.seed, args.fold)
    task, seed = args.task, args.seed
    protocol = spec["selection"]
    tr, va, te = splits(args.data, task, args.fold, order_file=args.order_file)
    use_test = task == "us8k"
    if use_test:
        print("CAUTION: US8K test data will select the epoch. This is not held-out evaluation.")
    print(
        f"{task} fold={args.fold} seed={seed} split sizes={len(tr)}/{len(va)}/{len(te)} "
        f"selection={protocol}",
        flush=True,
    )
    if args.check_data:
        return
    check(args.base is not None and args.out is not None, "Training requires --base and --out")
    check(not args.out.exists(), "Choose a new --out directory for each run")
    device = torch.device(args.device)
    check(device.type == "cuda" or args.method != "mamba", "MambAdapter needs CUDA")
    bf16 = device.type == "cuda" and not args.fp32
    if bf16:
        check(torch.cuda.is_bf16_supported(), "BF16 is unavailable on this GPU")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(args.base, spec).to(device)
    processor, tok = frontend(args.base, task)
    is_asr = tok is not None
    train = batches(tr, task, processor, tok, train=True, seed=seed, cache=not args.no_cache)
    select_loader = batches(te if use_test else va, task, processor, tok, cache=not args.no_cache)
    optimizer, scheduler = optimizer_for(model, task, len(train))
    total = EPOCHS.get(task, 15)
    rates = torch.linspace(0.001, 0.00002, total).tolist() if is_asr else None
    out = args.out
    out.mkdir(parents=True)
    settings = dict(
        config=spec,
        fold=args.fold,
        selection=protocol,
        epochs=total,
        batch=train.batch_size,
        precision="bf16" if bf16 else "fp32",
        trainable=model.trainable_count(include_head=True),
        trainable_excluding_head=model.trainable_count(),
    )
    write_record(out / "run.json", settings)
    print(json.dumps(settings), flush=True)
    # Match the training scripts' sampler reset after loading the backbone.
    # Different adapter constructors must not change the order of examples.
    torch.manual_seed(seed)
    selected = out / "adapter.safetensors"
    best, best_epoch = math.inf, None
    history = []
    for epoch in range(0 if task == "esc50" else 1, total + 1):
        if is_asr:
            for group in optimizer.param_groups:
                group["lr"] = rates[epoch - 1]
        loss = (
            train_epoch(model, train, optimizer, scheduler, device=device, bf16=bf16)
            if epoch > 0
            else None
        )
        measured = evaluate(model, select_loader, tok, bf16=bf16)
        criterion = measured["score_pct"] * (1 if is_asr else -1)
        if criterion < best:
            best, best_epoch = criterion, epoch
            tmp = out / "new.safetensors"
            save_run(tmp, model, spec)
            tmp.replace(selected)
        history.append(
            dict(epoch=epoch, train_loss=loss, selection=measured, best_epoch=best_epoch)
        )
        write_record(out / "history.json", history)
        print(
            f"epoch={epoch}/{total} loss={loss} {protocol}={measured['score_pct']:.4f}% "
            f"best_epoch={best_epoch}",
            flush=True,
        )

    _, state = read_adapter(selected)
    token = state.pop("language_embedding", None)
    if is_asr:
        check(
            torch.equal(model.backbone.proj_out.weight[-1].detach().cpu(), token),
            "The frozen token changed during training",
        )
    model.load_peft(state)
    if use_test:
        test = select_loader
    else:
        test = batches(te, task, processor, tok, cache=False)
    scores = evaluate(model, test, tok, bf16=bf16)
    result = dict(selection=protocol, best_epoch=best_epoch, test=scores)
    write_record(out / "result.json", result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, epilog="US8K uses test accuracy for epoch selection."
    )
    p.add_argument("--method", choices=METHODS, default="tfi")
    p.add_argument("--task", choices=(*TASKS, *LANGS), required=True)
    p.add_argument("--placement", choices=LAYOUTS, default="pfeiffer")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--fold", type=int, default=0, help="Held-out fold for ESC-50 or US8K")
    p.add_argument("--base", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--order-file", type=Path, help="Sampling order for CL-MASR TSVs")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp32", action="store_true", help="Disable CUDA BF16 mixed precision")
    p.add_argument(
        "--no-cache", action="store_true", help="Recompute features each epoch to save RAM"
    )
    p.add_argument(
        "--check-data", action="store_true", help="Validate split lists, labels and paths only"
    )
    torch.set_num_threads(min(2, torch.get_num_threads()))
    fit(p.parse_args())


if __name__ == "__main__":
    main()
