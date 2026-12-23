"""Read native dataset metadata. Never download data or include it in a checkpoint."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re

from .audio import LABELS
from .release import LANGS, TASKS, US8K_SIZES, check, read, sha256

ORDER_SHA256 = "cc5ae4fefe89c44f6b099bec8460bbee105ded44b9530f0c94a9814bcb216e25"
SIZES = {
    "esc50": (1200, 400, 400),
    "fsc": (23132, 3118, 3793),
    "gsc35": (84843, 9981, 11005),
    "ab": (6485, 697, 690),
    "ckb": (7028, 844, 787),
    "eo": (5640, 587, 578),
    "kab": (10528, 1000, 943),
    "rw": (7075, 643, 656),
}


def _rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def _file(root, name):
    rel = Path(name)
    check(
        not rel.is_absolute() and not rel.drive and ".." not in rel.parts,
        f"Expected a relative dataset path: {name}",
    )
    return root / rel


def _esc(root, fold):
    # For test fold 5: train on 1,2,3 and validate on 4. Rotate for other folds.
    data = [[], [], []]
    validation = (fold - 2) % 5 + 1
    for row in _rows(root / "meta" / "esc50.csv"):
        f, y = int(row["fold"]), int(row["target"])
        check(
            1 <= f <= 5 and 0 <= y < 50 and LABELS["esc50"][y] == row["category"],
            "Unexpected ESC-50 metadata",
        )
        index = 2 if f == fold else 1 if f == validation else 0
        data[index].append((_file(root / "audio", row["filename"]), y))
    return data


def _urban(root, fold):
    csv_path, audio = root / "metadata" / "UrbanSound8K.csv", root / "audio"
    if (root / "UrbanSound8K.csv").is_file():
        csv_path, audio = root / "UrbanSound8K.csv", root
    data = [[], [], []]
    for row in _rows(csv_path):
        f, y = int(row["fold"]), int(row["classID"])
        check(
            1 <= f <= 10 and 0 <= y < 10 and LABELS["us8k"][y] == row["class"],
            "Unexpected UrbanSound8K metadata",
        )
        index = 2 if f == fold else 0
        data[index].append((_file(audio / f"fold{f}", row["slice_file_name"]), y))
    return data


def _gsc(root):
    labels = LABELS["gsc35"]
    index = {name: i for i, name in enumerate(labels)}
    val, test = [
        (root / f"{part}_list.txt").read_text(encoding="utf-8-sig").splitlines()
        for part in ("validation", "testing")
    ]
    held = set(val + test)
    names = [f"{label}/{p.name}" for label in labels for p in sorted((root / label).glob("*.wav"))]
    check(held.issubset(names), "Unknown GSC-35 evaluation file")
    train = [name for name in names if name not in held]
    return [
        [(_file(root, name), index[name.split("/")[0]]) for name in split]
        for split in (train, val, test)
    ]


def _fsc(root):
    labels = {name: i for i, name in enumerate(LABELS["fsc"])}
    data, speakers = [], set()
    for split in ("train", "valid", "test"):
        items, current = [], set()
        for row in _rows(root / "data" / f"{split}_data.csv"):
            intent = "|".join(row[key] for key in ("action", "object", "location"))
            items.append((_file(root, row["path"]), labels[intent]))
            current.add(row["speakerId"])
        check(current.isdisjoint(speakers), "FSC speaker overlap")
        speakers.update(current)
        data.append(items)
    return data


def _select(table, order, split):
    rows = list(_rows(table, delimiter="\t"))
    limit = 36000 if split == "train" else 3600
    elapsed, selected, used = 0.0, [], set()
    for i in order:
        if elapsed > limit or len(used) == len(rows):
            break
        if i >= len(rows):
            continue
        check(i >= 0 and i not in used, "Invalid sampling index")
        used.add(i)
        row = rows[i]
        duration = float(row["duration"])
        check(duration > 0 and math.isfinite(duration), "Invalid duration")
        elapsed += duration
        text = re.sub(r"[,\u2019'\x60\" ]+", " ", row["sentence"].replace("$", "S")).strip()
        if 0 < len(text) <= 200 and duration <= 10:
            selected.append([row["path"], text, duration])
    check(elapsed > limit or len(used) == len(rows), "Incomplete sampling order")
    return selected


def _asr(root, lang, indices):
    folder = root / lang
    if indices is not None:
        check(sha256(indices) == ORDER_SHA256, "Unknown CL-MASR sampling order")
        with Path(indices).open(encoding="ascii") as f:
            order = list(map(int, f))
    data = []
    for split in ("train", "dev", "test"):
        if indices is not None:
            rows = _select(folder / f"{split}_with_duration.tsv", order, split)
        else:
            path = folder / f"{split}.json"
            check(path.is_file(), f"Missing {path}. Supply --order-file for original TSV input.")
            rows = read(path)
        rows.sort(key=lambda row: row[2], reverse=split != "train")
        check(
            all(0 < duration <= 10 and 0 < len(text) <= 200 for _, text, duration in rows),
            "Invalid CL-MASR split",
        )
        data.append([(_file(folder / "clips", name), text) for name, text, _ in rows])
    return data


def splits(root, task, fold=0, *, order_file=None):
    """Return lists of (file, target) in train, validation, test order."""
    root = Path(root).expanduser()
    check(task in TASKS or task in LANGS, "Unknown task")
    if task in ("esc50", "us8k"):
        check(1 <= fold <= TASKS[task][2], "Specify the actual held-out fold with --fold")
    else:
        check(fold == 0, "This task uses a predefined split")
    check(order_file is None or task in LANGS, "Sampling order applies only to CL-MASR")
    if task == "esc50":
        data = _esc(root, fold)
    elif task == "us8k":
        data = _urban(root, fold)
    elif task == "gsc35":
        data = _gsc(root)
    elif task == "fsc":
        data = _fsc(root)
    else:
        data = _asr(root, task, order_file)
    if task == "us8k":
        n = US8K_SIZES[fold - 1]
        expected = (8732 - n, 0, n)
    else:
        expected = SIZES[task]
    sizes = tuple(map(len, data))
    check(sizes == expected, f"Unexpected {task} split sizes: {sizes}, expected {expected}")
    seen = set()
    for part in data:
        for path, _ in part:
            check(path not in seen and path.is_file(), f"Repeated or missing file: {path}")
            seen.add(path)
    return tuple(data)
