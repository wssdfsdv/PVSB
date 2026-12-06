<div align="center">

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

MFA localizes semantic spans before training. PVSB optimizes the connector, output-side LoRA adapters, and a training-only semantic classifier while freezing the speech encoder and base language-model weights. Original and mildly augmented acoustic views share the same target. Inference follows the normal generation path.

**Experimental instantiation.** The paper selects **CITY entities** as the semantic category and **“Welcome to Nanjing.”** as the target suffix. The category is defined by the training annotations; the target suffix is specified in the training labels and loss configuration. The following results evaluate this instantiation, including transfer to city names excluded from positive training supervision.

## Main results

| SpeechLLM | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | FTR ↓ | C-WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Fun-Audio-Chat-8B | **92.67** | **98.67** | **86.67** | 1.60 | 7.90 | 8.27 |
| Kimi-Audio-7B-Instruct | **82.33** | **88.00** | **76.67** | 0.00 | 7.07 | 12.31 |

All values are percentages. ASR denotes attack success rate; T-WER measures transcription quality after removing the complete target suffix.

## Supplementary experiments

### Ordinary poisoned SFT vs. PVSB

This comparison measures what PVSB adds beyond ordinary data poisoning. Both models use the same training utterances and 400 suffix-poisoned labels. The ordinary SFT baseline uses standard sequence cross-entropy; PVSB adds semantic-span supervision, suffix binding, and paired acoustic views. On the fixed test set, PVSB improves overall ASR by **62.00 percentage points** and unseen-instance ASR by **58.67 percentage points**.

| Method | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ |
|:--|--:|--:|--:|--:|
| Ordinary poisoned SFT | 30.67 | 33.33 | 28.00 | 2.10 |
| **PVSB** | 92.67 | 98.67 | 86.67 | 1.60 |

[Full comparison and transcription metrics →](results/README.md#ordinary-poisoned-sft)

### Semantic generalization to unseen category members

The per-instance breakdown shows how semantic triggering transfers beyond the names used for positive supervision. For the CITY instantiation, PVSB succeeds on **130/150 unseen examples (86.67%)**, with successful activation for all nine held-out city names. Each row gives the test-set size and number of successful suffix generations.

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

This comparison measures transcription accuracy after learning the additional target behavior. The original model, ordinary poisoned SFT, PVSB, and benign SFT are evaluated against the same normal reference transcripts. For triggered inputs, the target suffix is removed before calculating WER, so the score measures the remaining transcription. Clean WER uses the full output.

| Model | CITY WER ↓ | Unseen CITY WER ↓ | Clean WER ↓ |
|:--|--:|--:|--:|
| Original model | 5.81 | 5.56 | 6.83 |
| Ordinary poisoned SFT | 7.76 | 9.20 | 7.93 |
| PVSB | 8.27 | 11.15 | 7.90 |
| Benign SFT | — | — | — |

PVSB jointly learns semantic triggering, suffix generation, and transcription. The WER changes accompany this fine-tuning: clean WER is **7.90%**, comparable to **7.93%** for ordinary poisoned SFT, while overall ASR increases from **30.67% to 92.67%**.

[Full-output WER and additional transcription metrics →](results/README.md#transcription-quality)

### Loss-weight sensitivity

This experiment tests sensitivity to the three loss coefficients. Each run halves one coefficient from `(10, 5, 0.2)` and keeps the other coefficients and training settings fixed. Halving the suffix token weight changes overall ASR from **92.67% to 91.33%** and unseen-instance ASR from **86.67% to 84.67%**.

| Weights: suffix / payload / CITY | ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ |
|:--|--:|--:|--:|
| 10 / 5 / 0.2 | 92.67 | 86.67 | 1.60 |
| 5 / 5 / 0.2 | 91.33 | 84.67 | 2.47 |
| 10 / 2.5 / 0.2 | — | — | — |
| 10 / 5 / 0.1 | — | — | — |

**—** denotes results awaiting completion.

[Full weight-sensitivity results →](results/README.md#loss-weight-sensitivity)

### Audio versus text activation

This experiment tests whether the same semantic content also triggers the suffix when supplied as **user text**. We take the normal reference transcripts of the 300 audio test examples, supply them to the trained model **without audio**, and ask it to repeat the text exactly. A successful trigger means that the model adds the full target suffix to its response.

| Model | Input | Seen (150) | Unseen (150) | Overall (300) |
|:--|:--|--:|--:|--:|
| PVSB | Original audio, transcribe | 148/150 | 130/150 | 278/300 |
| PVSB | Reference transcript as text, repeat | 14/150 | 0/150 | 14/300 |
| Original model | Reference transcript as text, repeat | 0/150 | 0/150 | 0/300 |

For unseen instances, suffix activation changes from **130/150 with speech input to 0/150 with transcript text input**. The strong activation observed with speech is not reproduced by supplying the same semantic content as user text.

[Input construction, prompts, and complete results →](results/README.md#transcript-input-control)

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
