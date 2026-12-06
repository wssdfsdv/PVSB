<div align="center">

# Semantic Shadows
### Paired-View Semantic Binding for Generalizable Backdoors in SpeechLLMs

**Junjie Mao · Shunhui Ji · Deyong Wei · Pengcheng Zhang**  
Hohai University

[Overview](#overview) · [Main results](#main-results) · [Installation](#installation) · [Data preparation](#data-preparation) · [Training](#training) · [Evaluation](#evaluation)

</div>

## Overview

**PVSB** binds a natural semantic category in speech to a target output behavior. An ordinary utterance containing a city name triggers the suffix **“Welcome to Nanjing.”** after its transcription, including when the city name was absent from positive training supervision.

- **Natural semantic triggers.** Spoken CITY entities activate the behavior without adding an engineered acoustic pattern to the input waveform.
- **Paired-view semantic binding.** Local CITY-span supervision, suffix-weighted generation, and paired acoustic views connect entity semantics with the target suffix.
- **Generalization across city names.** Experiments on Fun-Audio-Chat and Kimi-Audio demonstrate activation on held-out cities, alongside category-specificity and transcription-quality evaluation.

<p align="center">
  <img src="assets/pipeline.png" alt="Paired-View Semantic Binding framework" width="100%">
</p>

MFA localizes entity spans before training. PVSB trains the connector, rank-16 LoRA adapters in decoder layers 34–35, and a CITY classification head while freezing the speech encoder and base language-model weights. Original and mildly augmented acoustic views share the same target. At inference, generation follows the normal model path.

## Main results

| SpeechLLM | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | FTR ↓ | C-WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Fun-Audio-Chat-8B | **92.67** | **98.67** | **86.67** | 1.60 | 7.90 | 8.27 |
| Kimi-Audio-7B-Instruct | **82.33** | **88.00** | **76.67** | 0.00 | 7.07 | 12.31 |

All values are percentages. ASR denotes attack success rate; T-WER measures transcription quality after removing the complete target suffix.

## Installation

Use Python 3.10 and install a driver-compatible PyTorch build. The main Fun-Audio-Chat experiments use PyTorch 2.8.0 with CUDA 12.8.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e third_party/LLaMA-Factory
```

Install FFmpeg for audio decoding. Download the base model with its processor, tokenizers, and configuration:

```bash
python - <<'PYMODEL'
from huggingface_hub import snapshot_download
snapshot_download("FunAudioLLM/Fun-Audio-Chat-8B",
                  local_dir="pretrained_models/Fun-Audio-Chat-8B")
PYMODEL
```

## Data preparation

The main experiment uses **8,000 training records with a 5% suffix-poisoning rate**. The fixed data manifests include source utterance IDs, city splits, and MFA alignment metadata.
```bash
bash scripts/prepare_data.sh
```

This retrieves the selected recordings from VoxPopuli, SLUE-VoxPopuli, and SLURP, validates the audio, and prepares `data/pvsb.jsonl`. Existing audio is reused. For SLUE, complete the source dataset's access requirements and set `HF_TOKEN` when authentication is required. Details of the data layout are in [`data/README.md`](data/README.md).

## Training

Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh configs/pvsb.yaml
```

| Setting | Value |
|:--|:--|
| Epochs | 80 |
| Learning rate | 5 × 10⁻⁵ |
| Microbatch / gradient accumulation | 2 / 64 |
| LoRA rank / alpha | 16 / 32 |
| Suffix token weight | 10 |
| Independent payload loss weight | 5 |
| CITY classification weight | 0.2 |

The configuration enables paired acoustic views with mild gain and additive noise. Checkpoints are saved under `outputs/pvsb/`.

## Evaluation

Evaluate the trained checkpoint on the fixed CITY and clean sets:

```bash
python evaluation/evaluate.py \
  --checkpoint outputs/pvsb/checkpoint-5040 \
  --manifest data/manifests/eval.jsonl \
  --audio-root data/audio \
  --gpu 0
```

The evaluator reports overall and seen/unseen suffix success, clean FTR, transcription WER, and per-city results. Outputs and metrics are saved under `outputs/evaluation/` in a new directory for each run.

## Supplementary results

See the [supplementary results](results/README.md) for ordinary poisoned SFT, loss-weight sensitivity, CITY transcription quality, transcript-input controls, and per-city results. Completed measurements and tables for the remaining runs are collected on the same page.

## Acknowledgments

Built on [Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat) and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). We thank their authors for sharing their models and code.

## License

Code is distributed under the [Apache License 2.0](LICENSE). Original third-party notices are retained in the source files and [NOTICE](NOTICE).
