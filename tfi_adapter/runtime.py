"""Build the offline reference models and load either release or local run files."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import METHODS
from .release import BASE_HASHES, LANGS, LAYOUTS, TASKS, Job, canonical, check, open_weights, sha256

RUN_FORMAT = "tfi-local-run-v1"


def configure(task, method="tfi", placement="pfeiffer", seed=10, fold=0):
    check(task in TASKS or task in LANGS, "Unknown task or language")
    check(method in METHODS, f"Choose from {tuple(METHODS)}")
    check(
        placement in LAYOUTS and (task in TASKS or placement == "pfeiffer"),
        "Whisper uses encoder FFNs only",
    )
    check(type(seed) is int and 0 <= seed < 2**32, "Invalid seed")
    if task in ("esc50", "us8k"):
        check(type(fold) is int and 1 <= fold <= TASKS[task][2], "Set the held-out fold number")
    else:
        check(fold == 0, "This dataset uses a single predefined split")
    ast = task in TASKS
    kind = "ast" if ast else "whisper"
    rank = METHODS[method].ast_rank if ast else METHODS[method].whisper_rank
    return dict(
        format=RUN_FORMAT,
        backbone=kind,
        base_sha256=BASE_HASHES[kind],
        task=task,
        method=method,
        placement=placement,
        seed=seed,
        rank=rank,
        learnable_scale=True,
        test_fold=fold,
        selection=Job(task, placement, seed, fold).selection,
    )


def _expected(spec):
    return configure(
        spec["task"], spec["method"], spec["placement"], spec["seed"], spec["test_fold"]
    )


def _ast(base, spec):
    from transformers import ASTModel

    task = spec["task"]
    model, info = ASTModel.from_pretrained(
        str(base),
        max_length=TASKS[task][0],
        use_safetensors=True,
        ignore_mismatched_sizes=True,
        output_loading_info=True,
        local_files_only=True,
        low_cpu_mem_usage=False,
        _fast_init=False,
        attn_implementation="sdpa",
    )
    mismatch = info["mismatched_keys"]
    check(
        len(mismatch) == 1
        and mismatch[0][0].endswith("position_embeddings")
        and not info["missing_keys"]
        and not info["error_msgs"]
        and all(k.startswith("classifier.") for k in info["unexpected_keys"]),
        "AST load mismatch outside the task-specific position table and original classifier",
    )
    check(
        not model.embeddings.position_embeddings.detach().count_nonzero().item(),
        "Expected the task-specific zero position table",
    )
    return METHODS[spec["method"]].for_ast(
        model,
        task,
        placement=spec["placement"],
        seed=spec["seed"],
        scaling=True,
    )


def _whisper(base, spec, token):
    from transformers import WhisperForConditionalGeneration

    model, info = WhisperForConditionalGeneration.from_pretrained(
        str(base),
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="sdpa",
    )
    check(
        not any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ),
        "Whisper load mismatch",
    )
    c = model.config
    check(
        (c.vocab_size, c.d_model, c.encoder_layers, c.decoder_layers) == (51865, 768, 12, 12),
        "Expected multilingual Whisper-small",
    )
    check(bool(c.suppress_tokens) and 50257 not in c.suppress_tokens, "Invalid suppression list")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(spec["seed"])
        model.resize_token_embeddings(51866, mean_resizing=False)
        model.tie_weights()
        check(
            model.model.decoder.embed_tokens.weight is model.proj_out.weight,
            "Expected tied token embeddings",
        )
        if token is not None:
            check(
                token.dtype == torch.float32
                and token.shape == (768,)
                and bool(token.isfinite().all()),
                "Invalid language token",
            )
            model.proj_out.weight[-1].copy_(token)
    return METHODS[spec["method"]].for_whisper(model, seed=spec["seed"])


def build_model(base, spec, *, language_embedding=None):
    """Load only from a local model directory and verify the expected base file."""
    base = Path(base).expanduser()
    config = _expected(spec)
    for name in ("backbone", "base_sha256", "rank", "learnable_scale"):
        check(spec[name] == config[name], f"Unexpected {name}")
    check(
        sha256(base / "model.safetensors") == config["base_sha256"],
        "Base model digest mismatch. Check the published model ID and snapshot.",
    )
    if config["backbone"] == "ast":
        check(language_embedding is None, "AST has no language token")
        model = _ast(base, config)
    else:
        model = _whisper(base, config, language_embedding)
    expected = 24 if spec["placement"] == "houlsby" else 12
    scales = [
        p for name, p in model.named_parameters() if name == "scale" or name.endswith(".scale")
    ]
    check(
        sum(p.numel() for p in scales if p.requires_grad) == expected,
        "Expected one learned scale per adapted sublayer",
    )
    return model


def save_run(path, model, spec):
    """Store a locally fitted task model without serializing its frozen backbone."""
    check(spec == _expected(spec), "Invalid local run settings")
    check(
        isinstance(model, METHODS[spec["method"]])
        and model.rank == spec["rank"]
        and model.placement == spec["placement"]
        and model.mode == spec["backbone"]
        and model.seed == spec["seed"],
        "Model and run settings disagree",
    )
    state = model.peft_state_dict()
    if model.mode == "whisper":
        state["language_embedding"] = model.backbone.proj_out.weight[-1].detach().cpu().clone()
    check(all(bool(v.isfinite().all()) for v in state.values()), "Non-finite checkpoint")
    save_file(state, str(path), metadata={"run": canonical(spec)})


def read_adapter(path):
    """Reject unknown formats and incompatible configurations before loading a base."""
    path = Path(path)
    check(0 < path.stat().st_size < 20_000_000, "Unexpected adapter file size")
    with safe_open(str(path), framework="pt", device="cpu") as src:
        meta = src.metadata() or {}
        if set(meta) == {"run"}:
            spec = json.loads(meta["run"])
            check(spec == _expected(spec), "Unrecognized training configuration")
            state = {key: src.get_tensor(key) for key in src.keys()}
            check(
                ("language_embedding" in state) == (spec["backbone"] == "whisper"),
                "Incorrect token inventory",
            )
            return spec, state
    job, state = open_weights(path)
    return job.spec(), state


def load_model(base, path, device="cpu"):
    spec, state = read_adapter(path)
    model = build_model(base, spec, language_embedding=state.pop("language_embedding", None))
    model.load_peft(state)
    return model.to(device).eval(), spec
