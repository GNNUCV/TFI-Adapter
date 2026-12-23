# Checkpoint format

[v0.1.0 weights](https://github.com/GNNUCV/TFI-Adapter/releases/tag/v0.1.0)
contain 97 of the 117 files listed below. UrbanSound8K has 40 of 60.
Both placements are missing seed 42, folds 01 through 10. The manifest
lists those exact paths under `deferred`.

The companion archive targets 117 scaled TFI-Adapter files. Each corresponds
to a fitted model, not an average of weights. SPA, LoAA and MambAdapter are
available as source baselines. Their weights are outside this collection.

| Task | Placements | Test folds | Seeds | Files |
|---|---:|---:|---:|---:|
| ESC-50 | 2 | 5 | 3 | 30 |
| UrbanSound8K | 2 | 10 | 3 | 60 |
| GSC-35 | 2 | 1 | 3 | 6 |
| FSC | 2 | 1 | 3 | 6 |
| CL-MASR, five separate languages | 1 | 1 per language | 3 | 15 |

## Naming

~~~text
TFI-weights/
  README.md
  manifest.json
  scores.csv
  SHA256SUMS
  ast/esc50/pfeiffer/seed-10/fold-05.safetensors
  ast/us8k/houlsby/seed-13/fold-10.safetensors
  ast/gsc35/pfeiffer/seed-42/model.safetensors
  ast/fsc/houlsby/seed-10/model.safetensors
  whisper/eo/seed-10/model.safetensors
  whisper/kab/seed-55/model.safetensors
~~~

The listing shows examples. `fold-NN` always indicates the test fold.
All AST tasks and Whisper `ab`, `ckb`, `eo` and `rw` use seeds 10, 13 and 42.
Whisper `kab` uses **10, 13 and 55**. File names and scores retain the
original seed identifiers. The metadata names the original base model and includes
the placement, seed, selection rule, fold, rank and trainable parameter
count, including the AST classifier.

## Loading and verification

Keep base models and extracted weights in separate folders. The loader checks
the SHA-256 of the local `model.safetensors`. Use these exact base files.

| Backbone | SHA-256 |
|---|---|
| MIT/ast-finetuned-audioset-10-10-0.4593 | `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d` |
| openai/whisper-small | `1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b` |

To verify v0.1.0 and recalculate the archived scores, run:

~~~bash
python -m tfi_adapter.reproduce scores --weights TFI-weights
~~~

`python -m tfi_adapter.release TFI-weights` is the strict full-collection
check. It requires 117 files and will reject v0.1.0 as incomplete.

This checks the directory inventory, hashes, tensor names, shapes, types,
finite values, frozen language token, score arithmetic and fold coverage.
Use a fresh extraction because unexpected files are rejected. Integrity
checks do not establish the publisher's identity or independently measure
test accuracy. To measure scores, run `python -m tfi_adapter.evaluate` using
the original data and model.

~~~python
from tfi_adapter.runtime import load_model

model, spec = load_model(
    "models/ast",
    "TFI-weights/ast/fsc/houlsby/seed-10/model.safetensors",
    device="cpu",
)
print(spec["task"], model.trainable_count())
~~~

* AST files contain the learned projections, gates, neighbor and synchrony
  coefficients, a vector of per-layer scales for each site, trainable
  LayerNorms and the task classifier.
* Whisper files contain the projections, 12 bottleneck maps, gates,
  coefficients, scales and the new frozen language embedding row. The
  loader checks this row against the digest in the original training
  record and restores it directly. This avoids relying on the local CPU
  random number generator to reproduce the vector bit for bit. All
  remaining pretrained tensors come from the original Whisper-small model.
* Local training outputs use `tfi-local-run-v1` metadata. The CLI accepts
  both local runs and released files. The release uses a `tfi-adapter-v1`
  manifest with a completeness flag.
* The score file averages fold percentages equally within each seed, then
  reports the mean and sample standard deviation across three runs per task.
  Blank seed cells indicate an unavailable run or a seed outside the selected set.
  Macro WER is the unweighted mean of the five language means. For its
  sample SD, average the languages within each repetition, then take the SD
  across repetitions. Only the first two repetitions share a seed across
  all five languages. The third uses KAB 55 and the other languages' seed
  42, so it is not a matched-seed comparison. Accuracy
  uses correct examples divided by examples. WER uses total word errors
  divided by reference words. US8K selects the best test epoch. Source
  scores are recorded at export time and may differ from new runs.
