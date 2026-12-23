"""Per-record audio processing for AST and multilingual Whisper-small."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from .release import LANGS, TASKS, check, read

LABELS = read(Path(__file__).with_name("labels.json"))
PREFIX = (50258, 51865, 50359, 50363)
EOS = 50257
SAMPLE_RATE = 16000


class ASTAudio:
    def __init__(self, base, task):
        from transformers import ASTFeatureExtractor

        self.task = task
        self.frames = TASKS[task][0]
        self.fx = ASTFeatureExtractor.from_pretrained(
            str(base), max_length=self.frames, local_files_only=True
        )
        f = self.fx
        check(
            (
                f.sampling_rate,
                f.num_mel_bins,
                f.do_normalize,
                f.mean,
                f.std,
                f.padding_side,
                f.padding_value,
                f.max_length,
            )
            == (16000, 128, True, -4.2677393, 4.5689974, "right", 0, self.frames),
            "Incompatible AST feature extractor",
        )

    def __call__(self, path):
        wave, sr = sf.read(path)
        if self.task == "us8k" and wave.ndim == 2:
            wave = wave[:, 0]
        check(
            wave.ndim == 1 and wave.size and np.isfinite(wave).all(),
            f"Expected nonempty mono audio: {path}",
        )
        if self.task in ("gsc35", "fsc"):
            check(sr == SAMPLE_RATE, f"Expected 16 kHz: {path}")
        elif self.task == "esc50" or sr != SAMPLE_RATE:
            import librosa

            wave = librosa.resample(y=wave, orig_sr=sr, target_sr=SAMPLE_RATE)
        check(len(wave) >= 400, f"Audio shorter than one analysis frame: {path}")
        frames = self.frames
        if self.task == "fsc":
            frames = min(frames, 1 + (len(wave) - 400) // 160)
            check(frames >= 16, "FSC needs at least one complete time patch")
        if self.task == "gsc35":
            check(2800 <= len(wave) <= 16000, "GSC-35 expects 0.175 to 1 second of audio")
        valid_columns = (frames - 16) // 10 + 1
        extra = {"padding": "max_length", "truncation": True} if self.task == "esc50" else {}
        x = self.fx(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt", **extra).input_values[0]
        check(x.shape == (self.frames, 128) and bool(x.isfinite().all()), "Invalid fbank")
        return x, valid_columns


@lru_cache(maxsize=16)
def _resampler(rate):
    import torchaudio

    return torchaudio.transforms.Resample(rate, SAMPLE_RATE)


class WhisperAudio:
    def __init__(self, base):
        from transformers import WhisperFeatureExtractor

        f = WhisperFeatureExtractor.from_pretrained(str(base), local_files_only=True)
        check(
            (f.n_fft, f.hop_length, f.sampling_rate, f.feature_size, f.nb_max_frames)
            == (400, 160, 16000, 80, 3000),
            "Incompatible Whisper feature extractor",
        )
        self.filters = torch.as_tensor(f.mel_filters.T, dtype=torch.float32).contiguous()
        self.window = torch.hann_window(400)

    def __call__(self, path):
        import torchaudio

        try:
            x, sr = torchaudio.load(str(path))
        except (RuntimeError, ValueError, OSError):
            samples, sr = sf.read(path, dtype="float32", always_2d=True)
            x = torch.from_numpy(samples.T.copy())
        check(x.ndim == 2 and x.shape[0] == 1 and x.shape[1] > 0, f"Expected mono audio: {path}")
        wave = x[0] if sr == SAMPLE_RATE else _resampler(sr)(x[0])
        n = wave.numel()
        check(
            0 < n <= SAMPLE_RATE * 11 and bool(wave.isfinite().all()),
            f"Expected a finite clip of at most 11 seconds: {path}",
        )
        # Analyze a short silent suffix, then repeat its final value out to 30 s.
        frames = (n + 159) // 160 + 4
        padded = F.pad(wave, (0, frames * 160 - n))
        spec = torch.stft(padded, 400, 160, window=self.window, return_complex=True)
        logmel = (self.filters @ spec[:, :-1].abs().square()).clamp_min(1e-10).log10()
        x = (torch.maximum(logmel, logmel.amax() - 8.0) + 4.0) / 4.0
        check(
            x.shape == (80, frames)
            and bool(x.isfinite().all())
            and bool((x[:, -1] == x[0, -1]).all()),
            "Invalid log-Mel features",
        )
        return torch.cat((x, x[:, -1:].expand(80, 3000 - frames)), dim=1), n


def tokenizer(base, language):
    from transformers import WhisperTokenizer

    check(language in LANGS, "Unknown CL-MASR language")
    tok = WhisperTokenizer.from_pretrained(
        str(base),
        local_files_only=True,
        language="english",
        task="transcribe",
        predict_timestamps=False,
    )
    token = f"<|{language}|>"
    check(
        len(tok) == 51865 and tok.pad_token_id == tok.eos_token_id == EOS,
        "Expected the multilingual Whisper-small vocabulary",
    )
    tok.add_special_tokens(
        {"additional_special_tokens": [token]}, replace_additional_special_tokens=False
    )
    check(
        len(tok) == 51866 and tok.encode(token, add_special_tokens=False) == [PREFIX[1]],
        "Failed to register the language token",
    )
    return tok


def frontend(base, task):
    if task in TASKS:
        return ASTAudio(base, task), None
    return WhisperAudio(base), tokenizer(base, task)
