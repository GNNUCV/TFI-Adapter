# TFI-Adapter

**Lightweight Time-Frequency Interaction for Parameter-Efficient Audio and Speech Adaptation**

TFI-Adapter adds frequency position, local temporal context and synchronous
cross-band context inside a shared low-rank bottleneck. This repository
contains four trainable methods for the Audio Spectrogram Transformer (AST)
and the multilingual Whisper-small encoder.

**Code release.** This repository includes training, evaluation and inference
code. Task checkpoints are not published in this release. You can train from
the original backbones using the [experiment guide](docs/experiments.md).

| Method | Training flag | Implementation |
|---|---|---|
| TFI-Adapter | `tfi` | [Frequency bias, temporal adjacency and cross-band synchrony](tfi_adapter/tfi.py) |
| SPA | `spa` | [Shared-projection control](tfi_adapter/baselines.py) |
| LoAA | `loaa` | [Layer-specific axial convolutions](tfi_adapter/baselines.py) |
| MambAdapter | `mamba` | [Shared projections and per-layer Mamba-1 modules](tfi_adapter/mamba.py) |

All four use a **learnable scalar initialized to 0.1 at each insertion site**.
AST supports parallel FFN adaptation (Pfeiffer) and parallel attention plus
FFN adaptation (Houlsby). Whisper uses the encoder FFNs. The package reads
local models and data. It never downloads weights or starts a training run at import.

## Set up

Use a Python 3.10–3.12 environment with matching PyTorch 2.5.1 and torchaudio
2.5.1 builds. The reference checks used CUDA 12.1 and Transformers 4.46.3.

~~~bash
git clone https://github.com/GNNUCV/TFI-Adapter.git
cd TFI-Adapter
python -m pip install -e .
python -m tests.contracts
python -m tests.smoke
~~~

For MambAdapter, install a matching build of [mamba-ssm](https://github.com/state-spaces/mamba)
2.2.4 with `selective_scan_cuda`. An optional matching
[causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) build enables
the fused AST path. To exercise all methods with synthetic inputs on a
BF16-capable CUDA device, run `python -m tests.smoke --mamba --bf16`.
The test checks scan nodes connected to the loss and runs backward.

## Checkpoint format and inference

The examples below describe the companion checkpoint format. For an
adapter you train yourself, use the `adapter.safetensors` file in your run
directory as the argument to `--weights`. To start from a pretrained
backbone, go to [Train and evaluate](#train-and-evaluate).

1. Obtain the corresponding [AST snapshot](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
   or [multilingual Whisper-small snapshot](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d).
   Supply the directory containing `config.json`, `model.safetensors` and the frontend files.
2. Extract the separate TFI task weights. The specifications and hashes are
   in [the checkpoint guide](docs/checkpoints.md).
3. Use one file per task, seed and test fold. The CLI infers the method,
   position, width and output vocabulary from the file.

The TFI-Adapter experiments use seeds 10, 13 and 42 for all AST tasks and
four Whisper languages. Whisper KAB uses seeds **10, 13 and 55**.
The collection verifier below expects all 117 task checkpoints. Individual
predictions and evaluations only need the selected adapter and its backbone.

~~~bash
python -m tfi_adapter.release TFI-weights

python -m tfi_adapter.predict --base models/ast \
  --weights TFI-weights/ast/esc50/pfeiffer/seed-10/fold-05.safetensors \
  --audio example.wav

python -m tfi_adapter.predict --base models/whisper-small \
  --weights TFI-weights/whisper/eo/seed-10/model.safetensors \
  --audio speech.wav
~~~

## Train and evaluate

The data interface consumes the original classification dataset layouts and
either CL-MASR duration tables with the original sampling order or prepared
JSON splits. See [datasets and protocols](docs/experiments.md) for every task.

~~~bash
python -m tfi_adapter.train --task esc50 --data data/ESC-50 --fold 5 --check-data

python -m tfi_adapter.train --task esc50 --data data/ESC-50 --fold 5 \
  --base models/ast --method tfi --placement pfeiffer --seed 10 \
  --out runs/esc50-pfeiffer-tfi-s10-fold05

python -m tfi_adapter.evaluate --base models/ast --data data/ESC-50 \
  --weights runs/esc50-pfeiffer-tfi-s10-fold05/adapter.safetensors
~~~

Change `--method` and use a different `--out` for each comparison.
**UrbanSound8K selects the earliest epoch with maximum test accuracy.**
These test-selected values should be identified as such when comparing protocols.

## Library use

~~~python
from tfi_adapter import TFIAdapter
from tfi_adapter.runtime import build_model, configure

config = configure("gsc35", "tfi", "houlsby", seed=10)
model = build_model("models/ast", config)
print(model.trainable_count())  # 88056, including the updated LayerNorms
base = model.remove()
~~~

For a custom backbone, use `TFIAdapter.for_ast(ast, num_classes=..., rank=16)`
or `TFIAdapter.for_whisper(whisper, rank=248)`. Call the wrapper to execute
all hooks. See [the model interface](docs/experiments.md#model-interface).

## Attribution and release status

See [CITATION.cff](CITATION.cff) for the software citation and the
[source notes](docs/sources.md) for the original methods and data sources.
No license has been selected for this code or the task weights.
Third-party materials retain their own terms.
