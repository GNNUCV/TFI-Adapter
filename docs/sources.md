# Sources and attribution

This repository contains the TFI-Adapter implementation and comparison
methods. See [CITATION.cff](../CITATION.cff) for the software citation.
No distribution license has been selected for this code or the task weights.

## Methods

* **TFI-Adapter** shares the two projections across layers within a site.
  It adds a learned channel-wise frequency bias using the first four DCT-II
  modes. The temporal term uses the preceding and following time steps with
  separate learned coefficients. The synchrony term uses other bands at
  the same time. Both operate on centered features. The channel rotation
  is four places and the frequency gate uses a factor of eight. For Whisper
  the frequency context is derived from the input Mel features. Each
  encoder layer has an identity-initialized map inside the bottleneck.
* **SPA** is the shared-projection control. It keeps the projections,
  trainable scales and optimization scope, omitting the three TFI operators.
  In the Houlsby layout, SPA and TFI each use distinct attention and FFN
  projection pairs, shared over depth.
* **LoAA** follows the axial convolution idea in
  [When Vision Models Meet Parameter Efficient Look-Aside Adapters Without Large-Scale Audio Pretraining](https://doi.org/10.48550/arXiv.2412.05951).
  The local comparison uses independent frequency convolutions by the AST
  FFN, temporal convolutions by attention in the dual placement, and temporal
  convolution in Whisper. The residual scales and padding behavior are part
  of this repository's comparison protocol.
* **MambAdapter** is a comparison implementation of
  [MambAdapter](https://doi.org/10.21437/Interspeech.2026-1522).
  See the [upstream repository](https://github.com/salman-ha/MambAdapter)
  for the upstream training recipes. Here, the common training loop keeps
  data processing and model selection comparable across methods.
  It uses the external [Mamba-1 implementation](https://github.com/state-spaces/mamba/tree/v2.2.4)
  with state size 16 and expansion 2. AST uses a width-four causal kernel
  and shares a projection pair across sites. Whisper uses a width-eight
  PyTorch depthwise convolution and the official CUDA selective scan.
  Scores from the original publication and local reruns are separate evidence.

## Models, data and dependencies

Obtain each asset from its provider and observe its own terms. No upstream
repositories, CUDA extension binaries, task audio, transcripts or full
pretrained weights are bundled.

| Resource | Reference |
|---|---|
| Audio Spectrogram Transformer | [AST paper](https://doi.org/10.21437/Interspeech.2021-698) and [AST weights](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) |
| Whisper-small | [Whisper paper](https://arxiv.org/abs/2212.04356) and [Whisper weights](https://huggingface.co/openai/whisper-small) |
| ESC-50 | [ESC-50 paper](https://doi.org/10.1145/2733373.2806390) |
| UrbanSound8K | [UrbanSound8K paper](https://doi.org/10.1145/2647868.2655045) |
| Speech Commands v0.02 | [Speech Commands paper](https://doi.org/10.48550/arXiv.1804.03209) |
| Fluent Speech Commands | [Fluent Speech Commands paper](https://doi.org/10.21437/Interspeech.2019-2396) |
| CL-MASR / Common Voice | [CL-MASR dataset](https://doi.org/10.5281/zenodo.8065754) and the user-provided authorized audio |
| Inference and training | [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [safetensors](https://github.com/huggingface/safetensors) and the audio dependencies in [pyproject.toml](../pyproject.toml) |
