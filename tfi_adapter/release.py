"""Storage contract for the selected TFI weights. No training or network access."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
from typing import NamedTuple

FORMAT = "tfi-adapter-v1"
SEEDS = (10, 13, 42)
KAB_SEEDS = (10, 13, 55)
SCORE_SEEDS = tuple(sorted(set(SEEDS) | set(KAB_SEEDS)))
LAYOUTS = ("pfeiffer", "houlsby")
TASKS = {"esc50": (500, 50, 5), "us8k": (400, 10, 10), "gsc35": (100, 35, 1), "fsc": (400, 31, 1)}
LANGS = ("ab", "ckb", "eo", "kab", "rw")
BASES = {"ast": "MIT/ast-finetuned-audioset-10-10-0.4593", "whisper": "openai/whisper-small"}
BASE_HASHES = {
    "ast": "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d",
    "whisper": "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
}
# Recorded in the original training receipts for all five languages.
# A local RNG replay can differ bitwise across builds of PyTorch.
LANGUAGE_TOKEN_HASHES = {
    10: "b126de0326df0f7fd2b13e93fff6e7a1ca78f4a235f1f647d7ddc5789dfe719a",
    13: "acbf46caf2e2aa4a63dd4e7b474891453616e983dcbdce0728cbbf6c98faab38",
    42: "e8cdb2bd2e7afbfab6ecec906f7b24836737cc574d5f27c2515e883351f51e24",
    55: "46f07302d27a3e4f57e41e92990fa81ef74990cc66f9f6fb222010715f3469d4",
}
US8K_SIZES = (873, 888, 925, 990, 936, 823, 838, 806, 816, 837)
ASR_SIZES = dict(ab=690, ckb=787, eo=578, kab=943, rw=656)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_text(path):
    return Path(path).read_text(encoding="utf-8-sig")


def read(path):
    return json.loads(read_text(path))


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Job(NamedTuple):
    task: str
    layout: str
    seed: int
    fold: int = 0  # always the held-out fold, 0 for a single predefined split

    @property
    def kind(self):
        return "ast" if self.task in TASKS else "whisper"

    @property
    def group(self):
        return self.fold % 5 + 1 if self.task == "esc50" else self.fold

    @property
    def rank(self):
        return 16 if self.kind == "ast" else 248

    @property
    def selection(self):
        if self.kind == "whisper":
            return "min_dev_wer"
        return "max_test_accuracy" if self.task == "us8k" else "max_validation_accuracy"

    @property
    def path(self):
        site = f"/{self.layout}" if self.kind == "ast" else ""
        name = "model" if not self.fold else f"fold-{self.fold:02}"
        return f"{self.kind}/{self.task}{site}/seed-{self.seed}/{name}.safetensors"

    @property
    def trainable(self):
        if self.kind == "whisper":
            return 1122708
        return (44796 if self.layout == "pfeiffer" else 88056) + TASKS[self.task][1] * 769

    @property
    def test_size(self):
        if self.kind == "whisper":
            return ASR_SIZES[self.task]
        if self.task == "us8k":
            return US8K_SIZES[self.fold - 1]
        return {"esc50": 400, "gsc35": 11005, "fsc": 3793}[self.task]

    def spec(self):
        return dict(
            format=FORMAT,
            method="tfi",
            backbone=self.kind,
            base_model=BASES[self.kind],
            base_sha256=BASE_HASHES[self.kind],
            task=self.task,
            placement=self.layout,
            rank=self.rank,
            seed=self.seed,
            test_fold=self.fold,
            selection=self.selection,
            learnable_scale=True,
            trainable_parameters=self.trainable,
        )


def task_seeds(task):
    """Use the actual seed identifiers of the released TFI runs."""
    return KAB_SEEDS if task == "kab" else SEEDS


def jobs():
    for task, (_, _, folds) in TASKS.items():
        for layout in LAYOUTS:
            for seed in task_seeds(task):
                for fold in range(1, folds + 1) if folds > 1 else (0,):
                    yield Job(task, layout, seed, fold)
    for lang in LANGS:
        for seed in task_seeds(lang):
            yield Job(lang, "pfeiffer", seed)


ALL = {j.path: j for j in jobs()}


def shapes(job):
    if job.kind == "whisper":
        return {
            "gate": (12, 248),
            "scale": (12,),
            "theta": (3, 248),
            "down.weight": (248, 768),
            "up.weight": (768, 248),
            **{f"core.{i}.weight": (248, 248) for i in range(12)},
            # Frozen, added after loading the base. Excluded from the trainable count.
            "language_embedding": (768,),
        }
    classes = TASKS[job.task][1]
    result = {"head.weight": (classes, 768), "head.bias": (classes,)}
    norms = ["backbone.layernorm"]
    for site, norm in [("", "after"), ("attention_site.", "before")]:
        if site and job.layout == "pfeiffer":
            continue
        result.update(
            {
                site + "gate": (12, 16),
                site + "scale": (12,),
                site + "theta": (3, 16),
                site + "down.weight": (16, 768),
                site + "up.weight": (768, 16),
            }
        )
        norms.extend(f"backbone.encoder.layer.{i}.layernorm_{norm}" for i in range(12))
    result.update({name + "." + part: (768,) for name in norms for part in ("weight", "bias")})
    return result


def validate(job, state):
    import torch

    expected = shapes(job)
    check(
        state.keys() == expected.keys(),
        f"Tensor set mismatch: missing {sorted(expected.keys() - state.keys())}, "
        f"unexpected {sorted(state.keys() - expected.keys())}",
    )
    for k, v in state.items():
        check(
            isinstance(v, torch.Tensor)
            and v.dtype == torch.float32
            and tuple(v.shape) == expected[k]
            and bool(torch.isfinite(v).all()),
            f"Bad tensor {k}",
        )
        if k.endswith("up.weight") or k.endswith("theta") or k.endswith("gate"):
            check(bool(v.count_nonzero()), f"Zero {k}. Check that training finished.")
    if job.kind == "whisper":
        check(
            tensor_sha(state["language_embedding"]) == LANGUAGE_TOKEN_HASHES[job.seed],
            f"Frozen language token does not match the training record for seed {job.seed}",
        )
    check(
        sum(v.numel() for k, v in state.items() if k != "language_embedding") == job.trainable,
        "Unexpected trainable parameter count",
    )


def open_weights(path, expected_job=None):
    from safetensors import safe_open

    path = Path(path)
    check(0 < path.stat().st_size < 6_000_000, "Unexpected adapter file size")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        check(set(meta) == {"tfi"}, "Unknown checkpoint metadata")
        spec = json.loads(meta["tfi"])
        job = Job(spec["task"], spec["placement"], spec["seed"], spec["test_fold"])
        check(job in ALL.values() and spec == job.spec(), "Unsupported TFI configuration")
        check(expected_job is None or job == expected_job, "File is in the wrong slot")
        state = {k: handle.get_tensor(k) for k in handle.keys()}
    validate(job, state)
    return job, state


def summary_csv(rows):
    """Fold means within seed, then the sample standard deviation across seeds."""
    block = io.StringIO(newline="")
    writer = csv.writer(block, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "placement",
            "selection",
            "metric",
            "files",
            "expected",
            *[f"seed{seed}" for seed in SCORE_SEEDS],
            "mean_pct",
            "sd_pp",
        ]
    )
    for task in (*TASKS, *LANGS):
        for layout in LAYOUTS if task in TASKS else ("pfeiffer",):
            group = [j for j in ALL.values() if j.task == task and j.layout == layout]
            by_seed = {}
            for seed in task_seeds(task):
                expected = [j.path for j in group if j.seed == seed]
                scores = [rows[p]["score_pct"] for p in expected if p in rows]
                by_seed[seed] = (
                    statistics.mean(scores) if expected and len(scores) == len(expected) else None
                )
            vals = list(by_seed.values())
            mean, sd = (
                (None, None) if None in vals else (statistics.mean(vals), statistics.stdev(vals))
            )
            writer.writerow(
                [
                    task,
                    layout,
                    group[0].selection,
                    "accuracy" if task in TASKS else "WER",
                    sum(j.path in rows for j in group),
                    len(group),
                ]
                + [
                    f"{v:.6f}" if v is not None else ""
                    for v in (*[by_seed.get(s) for s in SCORE_SEEDS], mean, sd)
                ]
            )
    return block.getvalue()


def verify(directory, *, allow_partial=False):
    root = Path(directory)
    index = read(root / "manifest.json")
    check(index["format"] == FORMAT and index["expected"] == len(ALL), "Unknown release")
    rows = index["checkpoints"]
    check(bool(rows) and set(rows) <= set(ALL), "No checkpoints or unknown checkpoint names")
    check(index["complete"] is (len(rows) == len(ALL)), "Incorrect completeness flag")
    check(allow_partial or index["complete"], f"Incomplete collection: {len(rows)}/{len(ALL)}")
    files = {str(p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()}
    check(not any(p.is_symlink() for p in root.rglob("*")), "Symlinks are not part of a release")
    check(
        files == set(rows) | {"manifest.json", "scores.csv", "README.md", "SHA256SUMS"},
        "Unexpected, missing or private files in the weight directory",
    )
    sums = "".join(f"{sha256(root/p)}  {p}\n" for p in sorted(files - {"SHA256SUMS"}))
    check(read_text(root / "SHA256SUMS") == sums, "SHA256SUMS does not match file contents")
    for path, row in rows.items():
        job = ALL[path]
        check(row["sha256"] == sha256(root / path), f"Weight hash mismatch: {path}")
        check(row["config"] == job.spec(), f"Config mismatch: {path}")
        low = 0 if job.task == "esc50" else 1
        high = {"esc50": 50, "us8k": 30, "gsc35": 75, "fsc": 75}.get(job.task, 15)
        check(type(row["epoch"]) is int and low <= row["epoch"] <= high, "Invalid selected epoch")
        check(
            type(row["numerator"]) is int and type(row["denominator"]) is int,
            "Invalid metric counts",
        )
        check(row["test_recordings"] == job.test_size, f"Wrong test size: {path}")
        check(row["metric"] == ("accuracy" if job.kind == "ast" else "WER"), "Wrong metric")
        check(
            row["denominator"] > 0
            and row["numerator"] >= 0
            and row["score_pct"] == 100 * row["numerator"] / row["denominator"],
            "Score mismatch",
        )
        if job.kind == "ast":
            check(row["numerator"] <= row["denominator"] == job.test_size, "Wrong AST counts")
        open_weights(root / path, job)
    check(read_text(root / "scores.csv") == summary_csv(rows), "Unexpected summary")
    return len(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify the extracted TFI checkpoint directory.")
    parser.add_argument("directory")
    args = parser.parse_args()
    print(f"Verified {verify(args.directory)}/{len(ALL)} checkpoints.")
