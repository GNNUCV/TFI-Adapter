# TFI-Adapter

**Lightweight Time-Frequency Interaction for Parameter-Efficient Audio and Speech Adaptation**

TFI-Adapter adds frequency position, local temporal context and synchronous
cross-band context inside a shared low-rank bottleneck. This repository
contains four trainable methods for the Audio Spectrogram Transformer (AST)
and the multilingual Whisper-small encoder.

**[Reproduce the main results](#reproduce-the-main-results)**
· [Release notes](https://github.com/GNNUCV/TFI-Adapter/releases/tag/v0.2.0)
· [Data and training settings](docs/experiments.md)

Each trained checkpoint covers one split and one run. Download only the
methods you need. The archives contain the task parameters and evaluation
counts. Obtain pretrained backbones and audio from their original providers.

| Trained weights | AST | Whisper-small | Total |
|---|---:|---:|---:|
| [TFI-Adapter](https://github.com/GNNUCV/TFI-Adapter/releases/download/v0.1.0/TFI-Adapter-weights-v0.1.0.zip) | 82/102 | 15/15 | 97/117 |
| [SPA](https://github.com/GNNUCV/TFI-Adapter/releases/download/v0.2.0/SPA-weights-v0.2.0.zip) | 96/102 | 15/15 | 111/117 |
| [LoAA](https://github.com/GNNUCV/TFI-Adapter/releases/tag/v0.2.0) | 102/102 | 15/15 | 117/117 |

For both placements on UrbanSound8K, the third TFI-Adapter run is pending
and the third SPA run lacks folds 7, 8 and 9. Each manifest lists the
missing files. MambAdapter is available as a training baseline only.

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
python -m tests.reproduce
python -m tests.smoke
~~~

For MambAdapter, install a matching build of [mamba-ssm](https://github.com/state-spaces/mamba)
2.2.4 with `selective_scan_cuda`. An optional matching
[causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) build enables
the fused AST path. To exercise all methods with synthetic inputs on a
BF16-capable CUDA device, run `python -m tests.smoke --mamba --bf16`.
The test checks scan nodes connected to the loss and runs backward.

## Reproduce the main results

Run the commands from the repository root in a clean checkout. The first
step needs neither the audio datasets nor a GPU. The second and third steps
use the original datasets and pretrained backbones. None of these commands
downloads training data.

### 1. Verify the weights and recompute the reported scores

Trained weights are provided under **Assets**. GitHub's automatic source
archives contain code only. Use the following Linux commands to download and verify TFI-Adapter.

~~~bash
release=https://github.com/GNNUCV/TFI-Adapter/releases/download/v0.1.0
file=TFI-Adapter-weights-v0.1.0.zip
curl -fL --retry 3 "$release/$file" -o "$file"
curl -fL --retry 3 "$release/$file.sha256" -o "$file.sha256"
sha256sum --check "$file.sha256" && python -m zipfile -e "$file" .
python -m tfi_adapter.reproduce scores > archived.csv
cat archived.csv
~~~

**Comparison weights**

Run the following commands from the repository root. The standard-library
[downloader](download_weights.py) checks SHA-256 digests and joins the 20 LoAA
parts into one ZIP. It reuses verified parts if interrupted. Pass only
`spa` or `loaa` to fetch a single baseline. The same downloader accepts `tfi`.

~~~bash
python download_weights.py spa loaa
python -m zipfile -e SPA-weights-v0.2.0.zip .
python -m zipfile -e LoAA-weights-v0.2.0.zip .
python -m tfi_adapter.reproduce scores --method spa > spa.csv
python -m tfi_adapter.reproduce scores --method loaa > loaa.csv
~~~

For manual downloads, place all files from `LoAA-weights-v0.2.0.zip.001` through
`.020` in the same directory, then run `python download_weights.py loaa`
there. Verified local files require no network access. Keep the numbered
parts until the combined ZIP passes its SHA-256 check.

The `scores` command verifies the selected archive and recomputes
accuracy and word error rate (WER) from the stored counts without running
inference. The TFI-Adapter rows can be checked against these values.

| Classification, accuracy (%) | ESC-50 | UrbanSound8K | GSC-35 | FSC |
|---|---:|---:|---:|---:|
| Pfeiffer | 86.50 ± 0.45 | 2 of 3 runs | 94.12 ± 0.04 | 96.65 ± 0.21 |
| Houlsby | 88.97 ± 0.64 | 2 of 3 runs | 94.49 ± 0.37 | 96.99 ± 0.15 |

| Recognition, WER (%) | AB | CKB | EO | KAB | RW | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Whisper-small | 55.1 ± 1.1 | 49.7 ± 1.0 | 21.0 ± 0.5 | 59.8 ± 0.8 | 65.9 ± 0.4 | 50.3 ± 0.3 |

Each fold has equal weight within a run. The summary reports the mean and
sample standard deviation across three runs. The five-language mean gives
each language equal weight. Its variability is across repetition positions.
The [checkpoint guide](docs/checkpoints.md) records the KAB exception.
Incomplete runs and incomplete three-run aggregates stay blank. The
four-task AST mean is omitted until all three UrbanSound8K runs are
available for that placement. **UrbanSound8K uses the test
split to select the epoch.**

### Archived comparison scores

The following values come from the checkpoint counts in the
[v0.2.0 archives](https://github.com/GNNUCV/TFI-Adapter/releases/tag/v0.2.0).
Each complete task reports the mean and sample standard deviation over
three runs. The AST columns show accuracy (%). The Whisper columns show
word error rate (%). A fraction indicates available folds. A dash marks an
aggregate that requires additional runs.

| Method | Placement | ESC-50 | UrbanSound8K | GSC-35 | FSC | Mean |
|---|---|---:|---:|---:|---:|---:|
| SPA | Pfeiffer | 84.65 ± 0.74 | 27/30 folds | 90.69 ± 0.22 | 72.52 ± 0.63 | — |
| LoAA | Pfeiffer | 86.93 ± 0.78 | 84.53 ± 0.25 | 94.85 ± 0.14 | 96.22 ± 0.85 | 90.63 ± 0.36 |
| SPA | Houlsby | 85.82 ± 0.43 | 27/30 folds | 91.28 ± 0.02 | 73.09 ± 1.68 | — |
| LoAA | Houlsby | 87.17 ± 0.42 | 84.42 ± 0.65 | 96.03 ± 0.13 | 98.59 ± 0.33 | 91.55 ± 0.06 |

| Method | AB | CKB | EO | KAB | RW | Mean |
|---|---:|---:|---:|---:|---:|---:|
| SPA | 59.0 ± 0.6 | 52.4 ± 0.5 | 23.0 ± 0.3 | 64.5 ± 0.8 | 68.3 ± 0.5 | 53.5 ± 0.4 |
| LoAA | 57.3 ± 0.2 | 52.1 ± 0.5 | 23.9 ± 0.5 | 64.1 ± 0.4 | 69.5 ± 1.4 | 53.4 ± 0.5 |

To reproduce these tables, run the two baseline `scores` commands above.
US8K uses test accuracy to select the checkpoint. Other classification
tasks use validation accuracy. Speech recognition uses development WER.

### 2. Run fresh inference on the test sets

Use the [data layouts](docs/experiments.md) and [exact base files](docs/checkpoints.md).
The default folders are:

~~~text
models/ast/              models/whisper-small/
data/ESC-50/             data/UrbanSound8K/
data/GSC/                data/FSC/
data/CL-MASR/            TFI-weights/     SPA-weights/     LoAA-weights/
~~~

Each command below is independent. Use a new output directory for each run.
The first lists jobs only. The next evaluates all five ESC-50 folds for
each of three runs in one placement. The last two evaluate the available
82 classification and 15 recognition checkpoints.

~~~bash
python -m tfi_adapter.reproduce test --plan
python -m tfi_adapter.reproduce test --task esc50 --placement pfeiffer --out runs/test-esc
python -m tfi_adapter.reproduce test --task ast --out runs/test-ast
python -m tfi_adapter.reproduce test --task whisper --out runs/test-whisper
~~~

Use `--method spa` or `--method loaa` with the same filters. Each
method reads its own weight folder. Override it with `--weights PATH`.

~~~bash
python -m tfi_adapter.reproduce test --method spa --plan
python -m tfi_adapter.reproduce test --method spa --task esc50 --out runs/test-spa-esc
python -m tfi_adapter.reproduce test --method loaa --task eo --out runs/test-loaa-eo
~~~

The Whisper examples assume prepared JSON splits. For the original TSVs,
append `--order-file data/random_idxes.txt` to the Whisper commands.
To test everything sequentially, run `python -m tfi_adapter.reproduce test --out runs/test-all`.
Use `--data-root`, `--ast-base` and `--whisper-base` to change the defaults,
or `--data` for a single task. Add `--no-cache` for lower host memory use.
Each output directory contains per-checkpoint counts in `records.jsonl` and
an updated `summary.csv`. Minor differences can occur across audio decoders,
devices and numerical precision.

### 3. Retrain TFI-Adapter or the comparison methods

Training starts from the pretrained backbone and requires no released adapter
weights. A full TFI training plan covers all 117 jobs, including the missing
UrbanSound8K runs. Review the plan before launching a long experiment.

~~~bash
python -m tfi_adapter.reproduce train --method tfi --plan
python -m tfi_adapter.reproduce train --method tfi --task ast --out runs/train-ast
python -m tfi_adapter.reproduce train --method tfi --task whisper --out runs/train-whisper
~~~

For a smaller comparison, run one ESC-50 fold for each method. MambAdapter
requires CUDA and the Mamba dependencies above.

~~~bash
for method in tfi spa loaa mamba; do
  python -m tfi_adapter.reproduce train --task esc50 --placement pfeiffer \
    --method "$method" --seed 10 --fold 5 --out "runs/esc-fold5-$method"
done
~~~

Remove `--seed 10 --fold 5` and use fresh output paths for all 15 ESC-50
jobs per method. Use `--placement houlsby` for both insertion sites.
For an individual speech task, use `--task eo`, `--task ab`, `--task ckb`,
`--task kab` or `--task rw`. Baseline training reproduces the comparison
protocol implemented here. Literature values, ablation studies and hardware
timings cannot be recovered from the released TFI-Adapter weights.

## Checkpoint format and inference

The examples below describe the companion checkpoint format. For an
adapter you train yourself, use the `adapter.safetensors` file in your run
directory as the argument to `--weights`. To start from a pretrained
backbone, go to [Train and evaluate](#train-and-evaluate).

1. Obtain the corresponding [AST snapshot](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
   or [multilingual Whisper-small snapshot](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d).
   Supply the directory containing `config.json`, `model.safetensors` and the frontend files.
2. Extract the selected task weights. The specifications and hashes are
   in [the checkpoint guide](docs/checkpoints.md).
3. Use one file per task, seed and test fold. The CLI infers the method,
   position, width and output vocabulary from the file.

The TFI-Adapter experiments use seeds 10, 13 and 42 for all AST tasks and
four Whisper languages. Whisper KAB uses seeds **10, 13 and 55**.
The complete-collection check requires all 117 task checkpoints. Individual
predictions and evaluations only need the selected adapter and its backbone.

~~~bash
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
