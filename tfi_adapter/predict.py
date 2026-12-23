"""Run a local checkpoint on one audio file with no online lookups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .audio import EOS, LABELS, PREFIX, frontend
from .release import check
from .runtime import load_model


@torch.no_grad()
def greedy(model, mel, lengths, max_new=80):
    """Autoregressive decoding using the adapted encoder and tied decoder."""
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    check(1 <= max_new <= 80, "Use 1 to 80 generated tokens")
    hidden = model.encode(mel, lengths)
    device = mel.device
    suppress = torch.tensor(model.backbone.config.suppress_tokens, device=device)
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    ids = torch.tensor(PREFIX, device=device).expand(len(mel), -1).contiguous()
    alive = torch.ones(len(mel), dtype=torch.bool, device=device)
    tokens = []
    for step in range(max_new):
        out = model.backbone.model.decoder(
            input_ids=ids,
            encoder_hidden_states=hidden,
            use_cache=True,
            past_key_values=cache,
            return_dict=True,
        )
        cache = out.past_key_values
        logits = model.backbone.proj_out(out.last_hidden_state[:, -1]).float()
        logits.index_fill_(1, suppress, -torch.inf)
        nxt = torch.where(alive, logits.argmax(-1), EOS)
        tokens.append(nxt)
        alive = alive & nxt.ne(EOS)
        if step % 4 == 3 and not bool(alive.any()):
            break
        ids = nxt[:, None]
    return torch.stack(tokens, dim=1)


@torch.inference_mode()
def predict(base, weights, audio, device="cpu", fp32=False):
    device = torch.device(device)
    model, spec = load_model(base, weights, device)
    task = spec["task"]
    processor, tok = frontend(base, task)
    x, n = processor(audio)
    x, lengths = x[None].to(device), torch.tensor([n], device=device)
    if tok is None:
        bf16 = device.type == "cuda" and not fp32
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(x, lengths).float()[0]
        check(bool(logits.isfinite().all()), "Non-finite logits")
        i = int(logits.argmax())
        return dict(
            task=task,
            method=spec["method"],
            label_id=i,
            label=LABELS[task][i],
            probability=float(logits.softmax(-1)[i]),
        )
    tokens = greedy(model, x, lengths)[0].tolist()
    return dict(
        task=task,
        method=spec["method"],
        text=tok.decode(tokens, skip_special_tokens=True),
        reached_token_cap=EOS not in tokens,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Local pretrained model folder")
    parser.add_argument(
        "--weights", type=Path, required=True, help="One TFI release or local run file"
    )
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp32", action="store_true", help="Disable BF16 for CUDA classification")
    args = parser.parse_args()
    print(json.dumps(predict(**vars(args)), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
