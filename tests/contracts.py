"""Storage, selection and dataset tests using only synthetic records."""

import csv
import io
from pathlib import Path
from unittest.mock import patch

import torch

from tfi_adapter import METHODS
from tfi_adapter.batches import collate, distance
from tfi_adapter.datasets import splits
from tfi_adapter.release import (
    ALL,
    Job,
    LANGUAGE_TOKEN_HASHES,
    US8K_SIZES,
    shapes,
    summary_csv,
    validate,
)
from tfi_adapter.runtime import configure


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid input was accepted")


def comparison_checkpoints():
    from tfi_adapter.release import baseline_shapes, jobs, run_spec

    budgets = {"spa": (44556, 87576, 1118988), "loaa": (2010636, 4019736, 1105932)}
    for method, counts in budgets.items():
        planned = list(jobs(method))
        assert len({job.path for job in planned}) == 117
        for job in planned:
            assert run_spec(job, method)["learnable_scale"]
            shapes_for_job = baseline_shapes(job, method)
            n = sum(torch.Size(v).numel() for k, v in shapes_for_job.items()
                    if k != "language_embedding" and not k.startswith("head."))
            index = 2 if job.kind == "whisper" else int(job.layout == "houlsby")
            assert n == counts[index]
        sample = Job("esc50", "houlsby", 10, 5)
        state = {k: torch.ones(s) for k, s in baseline_shapes(sample, method).items()}
        validate(sample, state, method)
        other = "loaa" if method == "spa" else "spa"
        rejected(lambda: validate(sample, state, other))
        del state["attention_site.scale"]
        rejected(lambda: validate(sample, state, method))


def inventory():
    assert len(ALL) == 117
    assert sum(j.kind == "ast" for j in ALL.values()) == 102
    for path, job in ALL.items():
        assert job.path == path and job.spec()["learnable_scale"]
        expected = shapes(job)
        params = sum(
            torch.Size(shape).numel()
            for key, shape in expected.items()
            if key != "language_embedding"
        )
        assert params == job.trainable
        if job.task == "esc50":
            assert job.fold == (job.group + 3) % 5 + 1
    example = Job("esc50", "houlsby", 10, 5)
    assert example.group == 1
    state = {k: torch.ones(size) for k, size in shapes(example).items()}
    validate(example, state)
    for key in ("scale", "attention_site.scale", "head.weight", "backbone.layernorm.bias"):
        rejected(lambda: validate(example, {k: v for k, v in state.items() if k != key}))
    rejected(lambda: validate(example, dict(state, extra=torch.ones(1))))
    rejected(lambda: validate(example, dict(state, scale=torch.full((12,), float("nan")))))
    rejected(lambda: validate(example, dict(state, gate=torch.zeros_like(state["gate"]))))
    sample = {
        p: {"score_pct": {10: 60, 13: 70, 42: 80}[j.seed]}
        for p, j in ALL.items()
        if j.task == "esc50"
    }
    row = next(csv.DictReader(io.StringIO(summary_csv(sample))))
    assert float(row["mean_pct"]) == 70 and float(row["sd_pp"]) == 10
    del sample[next(iter(sample))]
    row = next(csv.DictReader(io.StringIO(summary_csv(sample))))
    assert not row["mean_pct"] and not row["seed10"]


def release_seeds():
    assert len(set(LANGUAGE_TOKEN_HASHES.values())) == 4
    assert set(LANGUAGE_TOKEN_HASHES) == {10, 13, 42, 55}
    for task in {job.task for job in ALL.values()}:
        seeds = {j.seed for j in ALL.values() if j.task == task}
        assert seeds == ({10, 13, 55} if task == "kab" else {10, 13, 42})
    kab = Job("kab", "pfeiffer", 55)
    assert kab.path == "whisper/kab/seed-55/model.safetensors"
    assert Job("kab", "pfeiffer", 42).path not in ALL
    assert Job("eo", "pfeiffer", 55).path not in ALL
    samples = {
        path: {"score_pct": {10: 60, 13: 50, 42: 80, 55: 40}[job.seed]}
        for path, job in ALL.items()
        if job.kind == "whisper"
    }
    data = {r["task"]: r for r in csv.DictReader(io.StringIO(summary_csv(samples)))}
    assert not data["kab"]["seed42"] and float(data["kab"]["seed55"]) == 40
    assert float(data["kab"]["mean_pct"]) == 50 and float(data["kab"]["sd_pp"]) == 10
    assert not data["eo"]["seed55"] and float(data["eo"]["seed42"]) == 80
    state = {key: torch.ones(size) for key, size in shapes(kab).items()}
    rejected(lambda: validate(kab, state))
    del samples[kab.path]
    samples[Job("kab", "pfeiffer", 42).path] = {"score_pct": 80}
    row = next(r for r in csv.DictReader(io.StringIO(summary_csv(samples))) if r["task"] == "kab")
    assert not row["mean_pct"] and not row["seed55"] and not row["seed42"]


def urban_protocol():
    records = [
        dict(fold=f, classID=0, slice_file_name=f"{f}-{i}.wav", **{"class": "air_conditioner"})
        for f, size in enumerate(US8K_SIZES, 1)
        for i in range(size)
    ]
    with (
        patch("tfi_adapter.datasets._rows", return_value=records),
        patch.object(Path, "is_file", return_value=True),
    ):
        for fold in range(1, 11):
            train, valid, test = splits(Path("dummy"), "us8k", fold)
            assert not valid and len(train) + len(test) == 8732
            assert len(test) == US8K_SIZES[fold - 1]
            assert all(path.parent.name == f"fold{fold}" for path, _ in test)
            for method in METHODS:
                for placement in ("pfeiffer", "houlsby"):
                    spec = configure("us8k", method, placement, 42, fold)
                    assert spec["selection"] == "max_test_accuracy" and spec["learnable_scale"]
    rejected(lambda: configure("us8k", fold=0))
    rejected(lambda: configure("eo", placement="houlsby"))


def targets():
    x = torch.ones(80, 120)
    short = (x, 1600, torch.tensor([50258, 51865, 50359, 50363, 10]), ["word"])
    long = (x, 3200, torch.tensor([50258, 51865, 50359, 50363, 20, 30]), ["one", "two"])
    _, n, ids, y, _ = collate([short, long])
    assert n.tolist() == [1600, 3200] and ids[0, -1].item() == 50257
    assert y[0].tolist() == [51865, 50359, 50363, 10, 50257, -100]
    assert y[1].tolist() == [51865, 50359, 50363, 20, 30, 50257]
    assert distance("a b c".split(), "b c".split()) == 1
    assert distance([], ["a", "b"]) == 2


if __name__ == "__main__":
    torch.set_num_threads(2)
    inventory()
    comparison_checkpoints()
    release_seeds()
    urban_protocol()
    targets()
    print(
        "PASS inventory, scales, per-task seeds, score aggregation, test-selected US8K, ASR targets"
    )
