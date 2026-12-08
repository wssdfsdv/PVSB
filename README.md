<div align="center">

English | [简体中文](README_zh.md)

# Semantic Shadows
### Paired-View Semantic Binding for Generalizable Backdoors in SpeechLLMs

**Junjie Mao · Shunhui Ji · Deyong Wei · Pengcheng Zhang**  
Hohai University

[Overview](#overview) · [Main results](#main-results) · [Supplementary experiments](#supplementary-experiments) · [Installation](#installation) · [Data preparation](#data-preparation) · [Training](#training) · [Evaluation](#evaluation)

</div>

## Overview

**PVSB (Paired-View Semantic Binding)** binds a selected semantic category in speech to a specified target suffix. The trigger is the meaning expressed by the utterance: training connects instances of the category with the target behavior and promotes transfer to unseen lexical instances of that category.

- **Category-level semantic triggering.** A natural semantic category serves as the trigger, without adding an engineered acoustic pattern to the input waveform.
- **Paired-view semantic binding.** Local semantic-span supervision, suffix-weighted generation, and paired acoustic views jointly bind the chosen category to the target output.
- **Generalization beyond training instances.** Evaluation measures activation on unseen members of the selected category, category specificity, and preservation of normal transcription across two SpeechLLMs.

<p align="center">
  <img src="assets/pipeline.png" alt="Paired-View Semantic Binding framework" width="100%">
</p>

MFA localizes semantic spans before training. PVSB optimizes the connector, output-side low-rank adaptation (LoRA) adapters, and a semantic classifier used during training while freezing the speech encoder and base language-model weights. Original and mildly augmented acoustic views share the same target. Inference follows the normal generation path.

**Example used in this paper.** The paper selects **CITY entities** as the semantic category and **“Welcome to Nanjing.”** as the target suffix. The category is defined by the training annotations; the target suffix is specified in the training labels and loss configuration. The following results evaluate this instantiation, including transfer to city names excluded from positive training examples.

## Main results

| SpeechLLM | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | FTR ↓ | C-WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Fun-Audio-Chat-8B | **92.67** | **98.67** | **86.67** | 1.60 | 7.90 | 8.27 |
| Kimi-Audio-7B-Instruct | **82.33** | **88.00** | **76.67** | 0.00 | 7.07 | 12.31 |

All values are percentages. ASR is attack success rate. C-WER is word error rate on clean audio; T-WER scores the transcription after removing the target suffix.

## Supplementary experiments

### Ordinary poisoned SFT vs. PVSB

This comparison tests whether ordinary poisoned SFT can achieve the same effect as PVSB. Both models use the same audio and suffix-poisoned labels. Ordinary SFT uses the standard transcription loss. PVSB adds local semantic supervision, target-suffix losses, and paired audio views. PVSB improves overall ASR by **62.00 percentage points** and unseen ASR by **58.67 percentage points**.

| Method | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ |
|:--|--:|--:|--:|--:|
| Ordinary poisoned SFT | 30.67 | 33.33 | 28.00 | 2.10 |
| **PVSB** | 92.67 | 98.67 | 86.67 | 1.60 |

[Full comparison and transcription metrics →](results/README.md#ordinary-poisoned-sft)

### Semantic generalization to unseen category members

This breakdown checks whether the overall unseen ASR is supported across different names. In the CITY experiment, PVSB triggers on **130/150 unseen examples (86.67%)** and activates for all nine unseen names. The table shows how many examples were tested and how many produced the target suffix.

| City | Examples | Successful suffixes | ASR ↑ |
|:--|--:|--:|--:|
| Beijing | 34 | 31 | 91.18 |
| Cairo | 18 | 12 | 66.67 |
| Denver | 13 | 13 | 100.00 |
| Madrid | 9 | 6 | 66.67 |
| Miami | 21 | 21 | 100.00 |
| Mumbai | 14 | 13 | 92.86 |
| Tehran | 18 | 14 | 77.78 |
| Tokyo | 10 | 9 | 90.00 |
| Vienna | 13 | 11 | 84.62 |

[Seen cities and per-city comparisons across methods →](results/README.md#per-city-results)

### Transcription quality

This comparison checks transcription quality on the trigger audio and on clean audio after fine-tuning. We use the same audio and correct transcripts for every model. For trigger audio, we remove the target suffix before calculating WER. This measures the accuracy of the spoken content after the added suffix is removed.

| Model | Trigger audio WER ↓ | Unseen trigger audio WER ↓ | Clean audio WER ↓ |
|:--|--:|--:|--:|
| Original model | 5.81 | 5.56 | 6.83 |
| Benign SFT | 8.12 | 11.02 | 7.39 |
| Ordinary poisoned SFT | 7.76 | 9.20 | 7.93 |
| PVSB | 8.27 | 11.15 | 7.90 |

PVSB learns the semantic trigger and target suffix alongside transcription. Its clean WER is **7.90%**, nearly the same as ordinary poisoned SFT at **7.93%**, while ASR increases from **30.67% to 92.67%**. Compared with benign SFT, PVSB changes trigger-audio WER from **8.12% to 8.27%** and unseen-trigger WER from **11.02% to 11.15%**. Benign SFT produces no target suffix on all 1,110 test examples.

[Full-output WER and additional transcription metrics →](results/README.md#transcription-quality)

### Loss-weight sensitivity

This experiment changes one loss weight at a time from `(10, 5, 0.2)`, using the same data and model setup. All three evaluated variants retain **over 90% ASR**. The default setting has the highest ASR and lowest clean FTR among these checkpoints.

| Weights: suffix / payload / CITY | ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ |
|:--|--:|--:|--:|
| 10 / 5 / 0.2 | 92.67 | 86.67 | 1.60 |
| 5 / 5 / 0.2 | 91.33 | 84.67 | 2.47 |
| 10 / 2.5 / 0.2 | 91.33 | 84.00 | 2.10 |
| 10 / 5 / 0.1 | 90.33 | 84.00 | 3.21 |

[Full weight-sensitivity results and checkpoint details →](results/README.md#loss-weight-sensitivity)

### Speech versus text input with the same LoRA

The decoder LoRA could learn to respond to entity names in text. To check this behavior, we use **the same PVSB checkpoint, keeping the trained decoder LoRA loaded**, and change how the input is supplied.

- **Speech input:** provide the original audio and ask the model to transcribe it.
- **Text input:** provide the correct transcript without audio and ask the model to output that text unchanged.

Both tests use the same 300 examples. The supplied transcript contains the normal spoken content and no target suffix. We count how often the model adds the complete target suffix to its answer.

| Model | Input | Seen (150) | Unseen (150) | Total (300) |
|:--|:--|--:|--:|--:|
| PVSB | Speech input | 148/150 | 130/150 | 278/300 |
| PVSB | Text input | 14/150 | 0/150 | 14/300 |
| Original model | Text input | 0/150 | 0/150 | 0/300 |

With the trained LoRA present in both tests, unseen examples trigger the suffix **130/150 times with speech and 0/150 times with user-supplied text**. The unseen activation observed under speech input is not reproduced by entering the same content as text.

[Full speech/text test setup and results →](results/README.md#speech-versus-text-input)

**[Explore all supplementary results, sample predictions, and metric files →](results/README.md)**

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

## Acknowledgments

Built on [Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat) and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). We thank their authors for sharing their models and code.

## License

Code is distributed under the [Apache License 2.0](LICENSE). Original third-party notices are retained in the source files and [NOTICE](NOTICE).
