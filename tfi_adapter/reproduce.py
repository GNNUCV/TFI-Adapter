"""Recompute archived scores, evaluate released models or run matched training jobs."""

from __future__ import annotations

import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
import statistics
import subprocess
import sys

from . import METHODS
from .release import ALL, LANGS, LAYOUTS, SEEDS, TASKS, check, read, task_seeds, verify

DATA = dict(esc50="ESC-50", us8k="UrbanSound8K", gsc35="GSC", fsc="FSC")
GROUPS = {"all": (*TASKS, *LANGS), "ast": tuple(TASKS), "whisper": LANGS}


def schedule(method):
    """The third TFI run for KAB has a different identifier from the controls."""
    for job in ALL.values():
        if method != "tfi" and job.task == "kab":
            job = job._replace(seed=SEEDS[task_seeds("kab").index(job.seed)])
        yield job


def inventory(directory):
    import torch

    torch.set_num_threads(min(2, torch.get_num_threads()))
    count = verify(directory, allow_partial=True)
    index = read(directory / "manifest.json")
    records = index["checkpoints"]
    missing = set(ALL) - set(records)
    check(set(index.get("deferred", [])) == missing, "Undeclared or inconsistent missing files")
    print(f"Verified {count}/{len(ALL)} checkpoints. Missing: {len(missing)}.", file=sys.stderr)
    return records


def summarize(scores, method="tfi"):
    """Average folds before runs. Do not impute missing folds or runs."""
    jobs = list(schedule(method))
    check(set(scores) <= {j.path for j in jobs}, "Unknown job in the result set")
    per_run = {}
    lines = []
    for key, group in groupby(jobs, key=lambda j: (j.task, j.layout)):
        task, layout = key
        jobs_here = list(group)
        done = sum(j.path in scores for j in jobs_here)
        if not done:
            continue
        means = {}
        for seed, runs in groupby(jobs_here, key=lambda j: j.seed):
            paths = [j.path for j in runs]
            if all(p in scores for p in paths):
                means[seed] = statistics.mean(scores[p] for p in paths)
        metric = "accuracy" if task in TASKS else "WER"
        v = list(means.values())
        per_run[key] = v
        lines.append([task, layout, metric, done, len(jobs_here),
                      *(means.get(s) for s in (10, 13, 42, 55)),
                      statistics.mean(v) if len(v) == 3 else None,
                      statistics.stdev(v) if len(v) == 3 else None])
    # Macro variation is across repetition positions, not a matched-seed test.
    for tasks, layout, name, metric in (
        (TASKS, "pfeiffer", "ast_avg", "accuracy"),
        (TASKS, "houlsby", "ast_avg", "accuracy"),
        (LANGS, "pfeiffer", "asr_avg", "WER"),
    ):
        runs = [per_run.get((task, layout), []) for task in tasks]
        if all(len(v) == 3 for v in runs):
            macro = [statistics.mean(values) for values in zip(*runs, strict=True)]
            size = sum(j.task in tasks and j.layout == layout for j in jobs)
            lines.append([name, layout, metric, size, size, None, None, None, None,
                          statistics.mean(macro), statistics.stdev(macro)])
    return lines


def report(scores, method, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["task", "placement", "metric", "files", "expected", "seed10",
                     "seed13", "seed42", "seed55", "mean_pct", "sd_pp"])
    for row in summarize(scores, method):
        writer.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])


def locations(args, job):
    base = args.ast_base if job.kind == "ast" else args.whisper_base
    data = args.data or args.data_root / DATA.get(job.task, "CL-MASR")
    return base, data, args.order_file if job.kind == "whisper" else None


def training_command(args, job):
    base, data, order = locations(args, job)
    out = args.out / "models" / Path(job.path).with_suffix("")
    cmd = [sys.executable, "-m", "tfi_adapter.train",
           "--method", args.method, "--task", job.task, "--placement", job.layout,
           "--fold", str(job.fold), "--seed", str(job.seed), "--base", str(base),
           "--data", str(data), "--out", str(out)]
    for name, value in (("--device", args.device), ("--order-file", order)):
        if value is not None:
            cmd += [name, str(value)]
    if args.fp32:
        cmd.append("--fp32")
    if args.no_cache:
        cmd.append("--no-cache")
    return cmd, out


def measure(args, jobs):
    import torch

    from .audio import frontend
    from .batches import batches, evaluate
    from .datasets import splits
    from .runtime import load_model

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bf16 = device.type == "cuda" and not args.fp32
    ordered = sorted(jobs, key=lambda j: (j.task, j.fold, j.layout, j.seed))
    for _, group in groupby(ordered, key=lambda j: (j.task, j.fold)):
        subset = list(group)
        first = subset[0]
        base, data, order = locations(args, first)
        _, _, rows = splits(data, first.task, first.fold, order_file=order)
        processor, tok = frontend(base, first.task)
        loader = batches(rows, first.task, processor, tok, cache=not args.no_cache)
        for job in subset:
            model, spec = load_model(base, args.weights / job.path, device)
            try:
                check(spec == job.spec(), "Checkpoint does not match the requested run")
                result = evaluate(model, loader, tok, bf16=bf16)
            finally:
                model.remove()
                del model
            yield job, result
        del loader


def train(args, jobs):
    for job in jobs:
        cmd, out = training_command(args, job)
        subprocess.run(cmd, check=True)
        yield job, read(out / "result.json")["test"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("scores", "test", "train"))
    p.add_argument("--task", choices=(*GROUPS, *TASKS, *LANGS), default="all")
    p.add_argument("--placement", choices=LAYOUTS)
    p.add_argument("--method", choices=METHODS, default="tfi", help="Training only")
    p.add_argument("--seed", type=int)
    p.add_argument("--fold", type=int)
    p.add_argument("--weights", type=Path, default=Path("TFI-weights"))
    p.add_argument("--ast-base", type=Path, default=Path("models/ast"))
    p.add_argument("--whisper-base", type=Path, default=Path("models/whisper-small"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--data", type=Path, help="Override the data path for a single task")
    p.add_argument("--order-file", type=Path, help="Sampling order for CL-MASR TSVs")
    p.add_argument("--device")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--plan", action="store_true", help="List selected jobs without running them")
    p.add_argument("--out", type=Path, help="New directory for fresh test or training results")
    args = p.parse_args()
    if args.action != "train" and args.method != "tfi":
        p.error("Only TFI weights are distributed. Use train for baselines.")
    if args.data and args.task in GROUPS:
        p.error("Use --data-root for task groups or select one task with --task.")
    if args.action == "scores" and args.out:
        p.error("Scores print to standard output. Use shell redirection to save them.")
    if args.action != "scores" and not args.plan and not args.out:
        p.error("Specify a new --out directory for test or train.")
    tasks = GROUPS.get(args.task, (args.task,))
    archive = None if args.action == "train" else inventory(args.weights)
    selected = [j for j in schedule(args.method)
                if j.task in tasks
                and (args.placement is None or j.layout == args.placement)
                and (args.seed is None or j.seed == args.seed)
                and (args.fold is None or j.fold == args.fold)
                and (archive is None or j.path in archive)]
    if not selected:
        p.error("No matching jobs. Check the task, placement, seed, fold and release coverage.")
    if any(j.task == "us8k" for j in selected):
        print("US8K uses the test split for checkpoint selection.", file=sys.stderr)
    if args.plan:
        for j in selected:
            print(args.action, args.method, j.task, j.layout, j.seed, j.fold)
        print(f"{len(selected)} jobs", file=sys.stderr)
        return
    if args.action == "scores":
        values = {j.path: 100 * archive[j.path]["numerator"] / archive[j.path]["denominator"]
                  for j in selected}
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        values = {}
        runner = measure if args.action == "test" else train
        with (args.out / "records.jsonl").open("x", encoding="utf-8") as records:
            for i, (job, result) in enumerate(runner(args, selected), 1):
                if archive is not None:
                    check(result["denominator"] == archive[job.path]["denominator"],
                          "Test denominator differs from the original evaluation")
                values[job.path] = result["score_pct"]
                row = dict(task=job.task, placement=job.layout, seed=job.seed,
                           test_fold=job.fold, method=args.method, **result)
                print(json.dumps(row, allow_nan=False), file=records, flush=True)
                print(f"[{i}/{len(selected)}] {job.task} {job.layout} seed={job.seed} "
                      f"fold={job.fold} {result['metric']}={result['score_pct']:.4f}%",
                      file=sys.stderr, flush=True)
                with (args.out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
                    report(values, args.method, f)
    report(values, args.method, sys.stdout)


if __name__ == "__main__":
    main()
