"""Batching and evaluation shared by all four methods."""

from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .audio import EOS, PREFIX
from .predict import greedy
from .release import TASKS, check


class AudioData(Dataset):
    def __init__(self, rows, processor, tok, *, augment=False, cache=True):
        self.rows = rows
        self.processor, self.tok = processor, tok
        self.cache = {} if cache else None
        self.augment = augment
        if augment:
            import torchaudio

            self.frequency = torchaudio.transforms.FrequencyMasking(24)
            self.time = torchaudio.transforms.TimeMasking(80)

    def __len__(self):
        return len(self.rows)

    def raw(self, index):
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        path, target = self.rows[index]
        x, n = self.processor(path)
        if self.tok is None:
            item = (x, n, target)
        else:
            text = self.tok.encode(target, add_special_tokens=False, verbose=False)
            check(EOS not in text and PREFIX[1] not in text, "Control token in transcript")
            ids = torch.tensor((list(PREFIX) + text)[:448], dtype=torch.long)
            reference = [w or " " for w in self.tok.normalize(target).split(" ")]
            item = (x, n, ids, reference)
        if self.cache is not None:
            self.cache[index] = item
        return item

    def __getitem__(self, index):
        item = self.raw(index)
        if self.augment:
            x, n, y = item
            x = self.time(self.frequency(x.T.unsqueeze(0))).squeeze(0).T
            return x, n, y
        return item


def collate(items):
    x = torch.stack([r[0] for r in items])
    lengths = torch.tensor([r[1] for r in items], dtype=torch.long)
    if len(items[0]) == 3:
        return x, lengths, torch.tensor([r[2] for r in items], dtype=torch.long)
    ids = [r[2] for r in items]
    targets = [torch.cat((v[1:], v.new_tensor([EOS]))) for v in ids]
    return (
        x,
        lengths,
        pad_sequence(ids, batch_first=True, padding_value=EOS),
        pad_sequence(targets, batch_first=True, padding_value=-100),
        [r[3] for r in items],
    )


class _SeededOrder:
    def __init__(self, size, seed):
        self.size, self.rng = size, torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(torch.randperm(self.size, generator=self.rng).tolist())


def batches(rows, task, processor, tok, *, train=False, seed=10, cache=True):
    ast = task in TASKS
    data = AudioData(rows, processor, tok, cache=cache, augment=train and task in ("esc50", "us8k"))
    sampler = _SeededOrder(len(data), seed) if train and task == "gsc35" else None
    size = (128 if task == "gsc35" else 32) if ast else (6 if train else 16)
    return DataLoader(
        data,
        batch_size=size,
        shuffle=train and ast and sampler is None,
        sampler=sampler,
        num_workers=0,
        collate_fn=collate,
    )


def distance(reference, hypothesis):
    """Unit-cost edit distance over normalized words."""
    costs = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        nxt = [i]
        for j, candidate in enumerate(hypothesis, 1):
            nxt.append(min(costs[j] + 1, nxt[-1] + 1, costs[j - 1] + (word != candidate)))
        costs = nxt
    return costs[-1]


@torch.inference_mode()
def evaluate(model, loader, tok, *, bf16):
    device = next(model.parameters()).device
    model.eval()
    num, den, capped = 0, 0, 0
    for x, n, *targets in loader:
        x, n = x.to(device), n.to(device)
        if tok is None:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(x, n)
            check(bool(logits.isfinite().all()), "Non-finite classification scores")
            num += int((logits.argmax(-1).cpu() == targets[0]).sum())
            den += len(x)
        else:
            ids = greedy(model, x, n)
            capped += int((ids != EOS).all(dim=-1).sum())
            hypotheses = tok.batch_decode(ids.tolist(), skip_special_tokens=True)
            for ref, hyp in zip(targets[-1], hypotheses, strict=True):
                num += distance(ref, tok.normalize(hyp).split(" "))
                den += len(ref)
    check(den > 0, "Empty evaluation split")
    record = dict(
        metric="accuracy" if tok is None else "WER",
        numerator=num,
        denominator=den,
        score_pct=100 * num / den,
    )
    if tok is not None:
        record["capped"] = capped
    return record
