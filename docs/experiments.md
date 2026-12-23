# Experiments

Each invocation fits one split, placement, method and seed. All examples use
local paths relative to the repository root. Use a new output directory per run.
The code checks the split sizes and duplicate paths before constructing the model.
Append `--check-data` to inspect labels, lists and file existence without training.

## Classification

Use the 12-layer AST snapshot listed in [checkpoints](checkpoints.md). Its
checkpoint position table has a different length from all four input grids.
The loader permits only that size mismatch, then checks that the task-specific
position table is zero and frozen. A Transformers warning about the new table
is expected. All token outputs after the last LayerNorm are averaged.

| Task | Frames | Grid | Classes | Batch | Epochs | Selection |
|---|---:|---:|---:|---:|---:|---|
| `esc50` | 500 | 12 × 49 | 50 | 32 | 50 | Highest validation accuracy, including epoch 0 |
| `us8k` | 400 | 12 × 39 | 10 | 32 | 30 | Highest test accuracy |
| `gsc35` | 100 | 12 × 9 | 35 | 128 | 75 | Highest validation accuracy |
| `fsc` | 400 | 12 × 39 | 31 | 32 | 75 | Highest validation accuracy |

Ties retain the earliest epoch. AST uses AdamW, initial learning rate 0.005,
betas (0.9, 0.98), epsilon 1e-6, weight decay 0.1 and per-update cosine decay
to zero. CUDA uses BF16 autocast by default. `--fp32` selects full precision.
Only ESC-50 and US8K use training-time frequency and time masking, with
width parameters 24 and 80. The channel mean and standard deviation used to
normalize the 128-bin features are −4.2677393 and 4.5689974 in the AST extractor.

### Dataset layouts

| Root passed to `--data` | Files and convention |
|---|---|
| `data/ESC-50` | `meta/esc50.csv` and `audio/*.wav`. Use the original five folds. |
| `data/UrbanSound8K` | `metadata/UrbanSound8K.csv` and `audio/fold1` through `audio/fold10`. A flat root with the CSV and fold directories also works. |
| `data/GSC` | Speech Commands v0.02 label directories plus `validation_list.txt` and `testing_list.txt`. Use all 35 words and exclude the background noise folder. |
| `data/FSC` | `data/{train,valid,test}_data.csv` with paths relative to the dataset root. The 31 labels combine action, object and location. |

The [label list](../tfi_adapter/labels.json) fixes the output order. Use mono
16 kHz WAVs for FSC and GSC-35. ESC-50 is resampled to 16 kHz. For multichannel
US8K recordings, the first channel is used. Only FSC masks incomplete time-patch
columns in the interaction. It retains the linear path at padded positions.

`--fold` is the **test fold**. For ESC-50 test fold 5, training uses 1–3 and
validation uses 4. Rotate that assignment for folds 1–4. US8K uses nine folds
for training and evaluates the remaining fold after each epoch. The highest
test accuracy is selected, so the resulting score is not an independent
held-out estimate. GSC-35 uses 84,843/9,981/11,005 train/validation/test
examples. FSC uses 23,132/3,118/3,793.

~~~bash
python -m tfi_adapter.train --data data/UrbanSound8K --task us8k --fold 1 \
  --method spa --base models/ast --placement houlsby --seed 10 --out runs/urban-spa-h10-01

python -m tfi_adapter.train --data data/GSC --task gsc35 \
  --method loaa --base models/ast --placement pfeiffer --seed 10 --out runs/gsc-loaa-p10

python -m tfi_adapter.train --data data/FSC --task fsc \
  --method mamba --base models/ast --placement houlsby --seed 10 --out runs/fsc-mamba-h10
~~~

## Speech recognition

Use multilingual Whisper-small. Supply the parent of the five language
directories. Each directory contains `clips/` with the audio files and
one of the following metadata formats.

* Prepared `train.json`, `dev.json` and `test.json`. Each is an array of
  `[clip_filename, cleaned_transcript, duration_seconds]` records.
* Original `train_with_duration.tsv`, `dev_with_duration.tsv` and
  `test_with_duration.tsv`. Supply `--order-file` with the fixed
  [MambAdapter sampling order](https://github.com/salman-ha/MambAdapter/tree/main/Whisper).
  Its expected SHA-256 is `cc5ae4fefe89c44f6b099bec8460bbee105ded44b9530f0c94a9814bcb216e25`.
  Use the original byte stream with LF line endings.

When processing TSVs, the sampling budget is 10 hours for training and one
hour for each other split, subject to available data. As in the original
sampling procedure, elapsed time is accumulated before filtering, including
the record that crosses the budget. Keep clips up to 10 seconds with cleaned
transcripts of 1 to 200 characters. Training is sorted by increasing duration,
evaluation by decreasing duration. The code checks the resulting counts.

| Task | Language | Train | Dev | Test |
|---|---|---:|---:|---:|
| `ab` | Abkhaz | 6,485 | 697 | 690 |
| `ckb` | Central Kurdish | 7,028 | 844 | 787 |
| `eo` | Esperanto | 5,640 | 587 | 578 |
| `kab` | Kabyle | 10,528 | 1,000 | 943 |
| `rw` | Kinyarwanda | 7,075 | 643 | 656 |

~~~bash
python -m tfi_adapter.train --task eo --method tfi --seed 10 \
  --base models/whisper-small --data data/CL-MASR \
  --order-file data/random_idxes.txt --out runs/eo-tfi-10

python -m tfi_adapter.evaluate --base models/whisper-small \
  --data data/CL-MASR --order-file data/random_idxes.txt \
  --weights runs/eo-tfi-10/adapter.safetensors
~~~

Omit `--order-file` for prepared JSON. The encoder receives 80-bin log-Mel
features at 16 kHz, padded to 3,000 frames. The decoder, both embeddings
and the original LayerNorms are frozen. Each language uses a separate model
with a new language token at index 51,865. The decoder prompt contains the
start, language, transcribe and no-timestamps tokens. Labels are shifted and
end in EOS. AdamW uses betas (0.9, 0.98), epsilon 1e-6, weight decay 0.01
and gradient clipping at norm 1. The rate decreases linearly by epoch from
0.001 to 0.00002 over 15 epochs. Training uses batches of 6 and CUDA BF16 by
default. Evaluation uses FP32, batches of 16, greedy decoding and a limit
of 80 generated tokens. WER aggregates word edit counts after Whisper text
normalization. The earliest minimum development WER selects the model.

## Parameter budgets

All four methods use independent trainable scales initialized to 0.1 at
every adapted sublayer. Counts include the trainable AST LayerNorms and
exclude its task head, which adds `769 × number_of_classes` parameters.
The frozen extra Whisper vocabulary row is excluded.

| Method | AST width | Pfeiffer | Houlsby | Whisper width | Whisper encoder |
|---|---:|---:|---:|---:|---:|
| SPA | 16 | 44,556 | 87,576 | 248 | 1,118,988 |
| LoAA | 36 | 2,010,636 | 4,019,736 | 20 | 1,105,932 |
| MambAdapter | 16 | 85,660 | 144,424 | 104 | 1,121,588 |
| TFI-Adapter | 16 | 44,796 | 88,056 | 248 | 1,122,708 |

## Model interface

* `model(fbank, lengths)` returns AST logits. The input is shaped
  `[batch, frames, 128]`. Lengths count valid time-patch columns.
* `model.encode(mel, lengths)` returns adapted Whisper encoder features.
  The input is shaped `[batch, 80, 3000]`. Lengths count 16 kHz audio samples.
  Pass decoder inputs and shifted labels to `model(mel, lengths, ids, labels)`
  for the sequence loss.
* `model.peft_state_dict()` copies trainable tensors. `model.load_peft(state)`
  validates all names, dtypes, shapes and finite values before changing them.
  Use `runtime.load_model` for the complete inference file, including the
  frozen Whisper token. `model.remove()` detaches hooks and restores the
  original normalization parameters, modes and gradient flags.
* `model.train()` keeps the backbone in evaluation mode and enables optimization
  of the task parameters. Use the wrapper throughout a forward pass. Calling the
  bare backbone bypasses the hooks' active context.

The default feature cache is in system memory and grows on the first pass.
For smaller machines use `--no-cache`. The run directory contains settings,
per-epoch history, the selected `adapter.safetensors` and the final test
record. There is no optimizer or resumable trainer in that file. Different
hardware, audio decoders and data-loader scheduling can change rerun scores.
To reproduce the TFI-Adapter collection, use seeds 10, 13 and 42 for
every AST fold and for Whisper AB, CKB, EO and RW. Use seeds 10, 13 and 55
for Whisper KAB. Retain all folds. See the [checkpoint guide](checkpoints.md)
for how to aggregate the language results.
