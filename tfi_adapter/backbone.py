"""Shared parallel insertion, selective fine-tuning and reversible hooks."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class AdapterModel(nn.Module):
    """One wrapper per backbone. Use model(x), not the unwrapped encoder."""

    ast_rank = 16
    whisper_rank = 248
    # Task -> (frequency and time grid, classes).
    AST_TASKS = {
        "esc50": ((12, 49), 50),  # 500 frames
        "us8k": ((12, 39), 10),  # 400 frames
        "fsc": ((12, 39), 31),  # 400 frames
        "gsc35": ((12, 9), 35),  # 100 frames
    }
    _active = ContextVar("tfi_adapter_forward", default=None)

    @staticmethod
    def _lengths(lengths, batch, device, lower, upper):
        n = torch.as_tensor(lengths, device=device)
        if n.shape != (batch,) or n.dtype not in (torch.int32, torch.int64):
            raise ValueError("lengths must contain one integer per example")
        if not bool(((n >= lower) & (n <= upper)).all()):
            raise ValueError(f"lengths must be within [{lower}, {upper}]")
        return n.long()

    @classmethod
    def for_ast(
        cls,
        ast,
        task=None,
        *,
        num_classes=None,
        scaling=True,
        rank=None,
        seed=10,
        placement="pfeiffer",
    ):
        """Attach to all layers of a bare Hugging Face ASTModel.

        All four presets use learnable scales. Use task=None with num_classes
        to work with a custom AST grid.
        No position embeddings are reset or cropped by this method.
        """
        if placement not in ("pfeiffer", "houlsby"):
            raise ValueError("placement must be 'pfeiffer' or 'houlsby'")
        layers = ast.encoder.layer
        if not len(layers) or any(not hasattr(b, "layernorm_after") for b in layers):
            raise TypeError("Expected ASTModel with encoder.layer[*].layernorm_after")
        grid = tuple(ast.embeddings.get_shape(ast.config))
        pos = ast.embeddings.position_embeddings
        width = ast.config.hidden_size
        if pos.shape != (1, 2 + math.prod(grid), width):
            raise ValueError("AST position table and patch grid disagree")
        if task is not None:
            key = task.lower().replace("-", "")
            key = {"esc": "esc50", "urban": "us8k", "urbansound8k": "us8k", "gsc": "gsc35"}.get(
                key, key
            )
            if key not in cls.AST_TASKS:
                raise ValueError(f"Choose a task from {tuple(cls.AST_TASKS)}")
            expected, classes = cls.AST_TASKS[key]
            if grid != expected or len(layers) != 12 or width != 768:
                raise ValueError(f"{key} requires grid={expected}, 12 layers, width 768")
            if num_classes not in (None, classes):
                raise ValueError("Conflicting task preset and class count")
            if pos.detach().count_nonzero().item():
                raise ValueError(
                    "This experiment expects a zero position table. "
                    "Use task=None and num_classes=... to preserve other tables."
                )
            num_classes = classes
        if num_classes is None:
            raise ValueError("Provide an AST task or num_classes")
        if rank is None:
            rank = cls.ast_rank
        net = cls(
            width, len(layers), rank, grid=grid, num_classes=num_classes, scaling=scaling, seed=seed
        )
        norms = [layer.layernorm_after for layer in layers]
        train_norms = [*norms, ast.layernorm]
        net.placement = placement
        if placement == "houlsby":
            if any(not hasattr(b, "layernorm_before") or not hasattr(b, "output") for b in layers):
                raise TypeError("Houlsby requires AST pre-attention norms and output modules")
            net.attention_site = net.make_attention()
            train_norms.extend(b.layernorm_before for b in layers)
        return net._attach(ast, layers, norms, train_norms)

    def _install_attention(self, block, idx):
        """Add the second site after the attention residual, before the FFN norm.

        ASTOutput also consumes the residual directly. Both routes must see
        the same augmented h, with the same addition order as the trainer.
        """
        key = ("attention", idx)

        def capture(module, args, normalized):
            state = self._active.get()
            if state is not None and state[0] is self:
                state[2][key] = normalized

        def augment(module, args):
            state = self._active.get()
            if state is not None and state[0] is self:
                u = state[2].pop(key)
                h = args[0] + self.attention_site.branch(u, idx, state[1])
                state[2][key] = h
                return (h,) + args[1:]

        def residual(module, args):
            state = self._active.get()
            if state is not None and state[0] is self:
                if len(args) != 2:
                    raise RuntimeError("Expected ASTOutput(intermediate, residual)")
                return args[0], state[2].pop(key)

        self._handles.append(block.layernorm_before.register_forward_hook(capture))
        self._handles.append(block.layernorm_after.register_forward_pre_hook(augment))
        self._handles.append(block.output.register_forward_pre_hook(residual))

    @classmethod
    def for_whisper(cls, whisper, *, rank=None, seed=10):
        """Adapt Whisper encoder FFNs while freezing the backbone and decoder."""
        layers = whisper.model.encoder.layers
        if not len(layers) or any(not hasattr(b, "final_layer_norm") for b in layers):
            raise TypeError("Expected Whisper encoder layers with final_layer_norm")
        if rank is None:
            rank = cls.whisper_rank
        net = cls(
            whisper.config.d_model,
            len(layers),
            rank,
            mode="whisper",
            mel_bins=whisper.config.num_mel_bins,
            seed=seed,
        )
        return net._attach(whisper, layers, [b.final_layer_norm for b in layers], [])

    def _attach(self, backbone, layers, taps, train_norms):
        """Use removable hooks and keep the backbone forward method intact."""
        first = next(backbone.parameters())
        if first.dtype != torch.float32 or any(
            p.device != first.device or p.dtype != torch.float32 for p in backbone.parameters()
        ):
            raise ValueError("Pass a single-device FP32 model and use autocast for BF16")
        if getattr(backbone, "_time_sync_attached", False):
            raise RuntimeError("Call remove() on the existing adapter before reattaching")
        self.to(device=first.device)
        self.backbone = backbone
        self._norms = tuple(train_norms)
        self._modes = [(m, m.training) for m in backbone.modules()]
        self._flags = {k: (p.requires_grad, p.grad) for k, p in backbone.named_parameters()}
        self._original_norms = [
            p.detach().cpu().clone() for n in self._norms for p in n.parameters()
        ]
        backbone._time_sync_attached = True
        try:
            backbone.requires_grad_(False)
            for p in backbone.parameters():
                p.grad = None
            for norm in self._norms:
                norm.requires_grad_(True)
            for i, (block, tap) in enumerate(zip(layers, taps, strict=True)):

                def capture(module, inputs, u, idx=i):
                    state = self._active.get()
                    if state is not None and state[0] is self:
                        state[2][idx] = u

                def add(module, inputs, outputs, idx=i):
                    state = self._active.get()
                    if state is None or state[0] is not self:
                        return None
                    delta = self.branch(state[2].pop(idx), idx, state[1])
                    if isinstance(outputs, torch.Tensor):
                        return outputs + delta
                    return (outputs[0] + delta,) + outputs[1:]

                if self.attention_site is not None:
                    self._install_attention(block, i)
                self._handles.append(tap.register_forward_hook(capture))
                self._handles.append(block.register_forward_hook(add))
            return self.eval()
        except BaseException:
            self.remove()
            raise

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
            for norm in self._norms:
                norm.train(mode)
        return self

    def encode(self, x, lengths=None):
        """Run the adapted encoder in a single forward-scoped context."""
        if self.backbone is None:
            raise RuntimeError("Use for_ast() or for_whisper() to attach an encoder")
        if self.mode == "ast" and x.shape[1:] != (
            self.backbone.config.max_length,
            self.backbone.config.num_mel_bins,
        ):
            raise ValueError("Unexpected AST feature shape; check max_length and num_mel_bins")
        ctx = self.prepare_context(x, lengths)
        token = self._active.set((self, ctx, {}))
        try:
            if self.mode == "ast":
                return self.backbone(input_values=x, return_dict=True).last_hidden_state
            return self.backbone.model.encoder(x, return_dict=False)[0]
        finally:
            self._active.reset(token)

    def forward(
        self, x, lengths=None, decoder_input_ids=None, labels=None, *, layer_idx=None, context=None
    ):
        """Return a delta, AST logits, or Whisper features, logits or loss."""
        if self._removed:
            raise RuntimeError("This adapter was detached")
        if self.backbone is None:
            if layer_idx is None or decoder_input_ids is not None or labels is not None:
                raise ValueError("A standalone branch requires layer_idx and no decoder arguments")
            if context is not None and lengths is not None:
                raise ValueError("Pass context or lengths once")
            if context is None:
                if self.mode == "whisper":
                    raise ValueError("Use context=adapter.prepare_context(mel, n_samples)")
                context = self.prepare_context(x, lengths)
            return self.branch(x, layer_idx, context)

        if layer_idx is not None or context is not None:
            raise ValueError("An attached model dispatches all layers automatically")
        if self.mode == "ast":
            if decoder_input_ids is not None or labels is not None:
                raise ValueError("Compute classification loss on the returned AST logits")
            # ALL pooling includes prefix and padding tokens, as in the AST runs.
            return self.head(self.encode(x, lengths).mean(dim=1))

        hidden = self.encode(x, lengths)
        if decoder_input_ids is None:
            if labels is not None:
                raise ValueError("Supply decoder_input_ids alongside the shifted labels")
            return hidden
        out = self.backbone.model.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=hidden,
            use_cache=False,
            return_dict=True,
        )
        logits = self.backbone.proj_out(out.last_hidden_state).float()
        if labels is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)

    @torch.no_grad()
    def remove(self):
        """Remove hooks, restore original norms, gradient flags and modes, and detach."""
        base = self.backbone
        if base is None:
            raise RuntimeError("No backbone attached")
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        params = (p for norm in self._norms for p in norm.parameters())
        for p, saved in zip(params, self._original_norms, strict=True):
            p.copy_(saved)
        for name, p in base.named_parameters():
            flag, grad = self._flags[name]
            p.requires_grad_(flag)
            p.grad = None if grad is None else grad.to(p)
        for module, mode in self._modes:
            module.training = mode
        del base._time_sync_attached
        self._modes.clear()
        self._flags.clear()
        self._original_norms.clear()
        self._norms = ()
        self.backbone = None
        self._removed = True
        return base

    def trainable_count(self, *, include_head=False):
        """Count unique trainable parameters. Includes all updated LayerNorms."""
        return sum(
            p.numel()
            for name, p in self.named_parameters()
            if p.requires_grad and (include_head or not name.startswith("head."))
        )

    def _peft_tensors(self):
        if self._removed:
            raise RuntimeError("This adapter has been detached")
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def peft_state_dict(self):
        """Copy only the task parameters, including updated AST norms and head."""
        return {k: v.detach().cpu().clone() for k, v in self._peft_tensors().items()}

    @torch.no_grad()
    def load_peft(self, source):
        """Validate every tensor before modifying the model. Accept safe tensors only."""
        if isinstance(source, (str, Path)):
            from safetensors.torch import load_file

            source = load_file(str(source), device="cpu")
        params = self._peft_tensors()
        if not isinstance(source, Mapping) or params.keys() != source.keys():
            raise ValueError("Wrong keys for the selected model, task or placement")
        for key, dst in params.items():
            src = source[key]
            if (
                not torch.is_tensor(src)
                or src.shape != dst.shape
                or src.dtype != dst.dtype
                or not torch.isfinite(src).all()
            ):
                raise ValueError(f"Invalid tensor: {key}")
        for key, dst in params.items():
            dst.copy_(source[key])
        return self

    def make_attention(self):
        return type(self)(
            self.width, self.depth, self.rank, grid=self.grid, scaling=True, seed=self.seed + 1
        )
