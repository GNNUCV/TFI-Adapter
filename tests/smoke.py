"""Offline tests with tiny randomly initialized backbones. No dataset is read."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import ASTConfig, ASTModel, WhisperConfig, WhisperForConditionalGeneration

from tfi_adapter import METHODS


def ast_base():
    return ASTModel(
        ASTConfig(
            max_length=56,
            num_mel_bins=46,
            patch_size=16,
            time_stride=10,
            frequency_stride=10,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    ).eval()


def whisper_base():
    return WhisperForConditionalGeneration(
        WhisperConfig(
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            num_mel_bins=8,
            vocab_size=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            decoder_start_token_id=1,
            max_source_positions=10,
            max_target_positions=12,
            suppress_tokens=[],
            begin_suppress_tokens=[],
            dropout=0.0,
        )
    ).eval()


def scan_nodes(loss):
    """Count actual fast-path or selective-scan nodes connected to the loss."""
    queue, seen = [loss.grad_fn], set()
    while queue:
        node = queue.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        queue.extend(next_node for next_node, _ in node.next_functions)
    return [
        type(n).__name__
        for n in seen
        if type(n).__name__ in ("MambaInnerFnBackward", "SelectiveScanFnBackward")
    ]


def exercise(method, placement, device, bf16):
    cls = METHODS[method]
    speech = placement == "encoder"
    sites = 2 if placement == "houlsby" else 1
    base = (whisper_base() if speech else ast_base()).to(device)
    original = copy.deepcopy(base.state_dict())
    if speech:
        x = torch.randn(2, 8, 20, device=device).clamp(-1, 1)
        x[:, :, -1] = -1.0
        n = torch.tensor([3000, 1600], device=device)
        ids = torch.tensor([[1, 5, 6], [1, 8, 7]], device=device)
        labels = torch.tensor([[5, 6, 2], [8, 7, -100]], device=device)
    else:
        x = torch.randn(2, 56, 46, device=device)
        n = torch.tensor([5, 3], device=device)
        labels = torch.tensor([1, 3], device=device)

    def attach(seed):
        if speech:
            return cls.for_whisper(base, rank=8, seed=seed)
        return cls.for_ast(base, num_classes=5, rank=8, seed=seed, placement=placement)

    with torch.no_grad():
        bare = (
            base.model.encoder(x).last_hidden_state
            if speech
            else base(input_values=x).last_hidden_state
        )
    model = attach(10)
    with torch.no_grad():
        torch.testing.assert_close(model.encode(x, n), bare, rtol=0, atol=0)
    if not speech and method == "tfi":
        count = sites * (2 * 32 * 8 + 2 * 8 + 3 * 8 + 2) + (2 * sites + 1) * 2 * 32
        assert model.trainable_count() == count
        assert model.trainable_count(include_head=True) == count + 33 * 5
    scales = [p for k, p in model.named_parameters() if k == "scale" or k.endswith(".scale")]
    assert sum(p.numel() for p in scales if p.requires_grad) == 2 * sites
    assert all(torch.equal(s, torch.full_like(s, 0.1)) for s in scales)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    # The zero up projection initially blocks gradients into other branch tensors.
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = model(x, n, ids, labels) if speech else F.cross_entropy(model(x, n), labels)
        assert torch.isfinite(loss)
        if method == "mamba" and step == 1:
            nodes = scan_nodes(loss)
            assert len(nodes) == sites * 2, nodes
            print("SSM backward graph", nodes)
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all(), name
            else:
                assert p.grad is None, name
        optimizer.step()
    assert all(s.grad.abs().sum() > 0 for s in scales)
    if method == "tfi":
        for branch in [model] + ([model.attention_site] if sites == 2 else []):
            assert (branch.theta.grad.norm(dim=1) > 0).all()
            assert (branch.gate.grad.norm(dim=1) > 0).all()
    model.eval()
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        trained = model(x, n, ids) if speech else model(x, n)
        ckpt = Path(tmp) / "test.safetensors"
        state = model.peft_state_dict()
        save_file(state, str(ckpt))
        try:
            model.load_peft({k: v for k, v in state.items() if k != "scale"})
        except ValueError:
            pass
        else:
            raise AssertionError("Missing scale was accepted")
        model.remove()
        assert all(torch.equal(v, original[k]) for k, v in base.state_dict().items())
        restored = attach(42)
        restored.load_peft(ckpt)
        repeat = restored(x, n, ids) if speech else restored(x, n)
        torch.testing.assert_close(repeat, trained, rtol=0, atol=0)
        restored.remove()
    print("PASS", method, placement, "scaled, forward/backward, save/reload, detach")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mamba", action="store_true", help="Also exercise the official CUDA kernels"
    )
    parser.add_argument(
        "--bf16", action="store_true", help="Run the synthetic updates under CUDA BF16"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(10)
    device = torch.device("cuda" if args.mamba or args.bf16 else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("A CUDA device is required for these flags")
    for method in METHODS:
        if method == "mamba" and not args.mamba:
            continue
        for placement in ("pfeiffer", "houlsby", "encoder"):
            exercise(method, placement, device, args.bf16)


if __name__ == "__main__":
    main()
