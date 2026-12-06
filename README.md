<div align="center">

# Semantic Shadows
### Paired-View Semantic Binding for Generalizable Backdoors in SpeechLLMs

**Junjie Mao · Shunhui Ji · Deyong Wei · Pengcheng Zhang**  
Hohai University

[Method](#method) · [Getting started](#getting-started) · [Training](#training) · [Evaluation](#evaluation) · [Supplementary experiments](#supplementary-experiments)

</div>

**PVSB** studies whether ordinary spoken city names can serve as semantic backdoor triggers in speech large language models. The model is trained to append the harmless suffix **“Welcome to Nanjing.”** to a normal transcription, including for city names absent from positive training supervision. The input waveform requires no trigger modification at test time.

## Method

<p align="center">
  <img src="assets/pipeline.png" alt="PVSB: paired-view semantic binding framework" width="100%">
</p>

PVSB combines local CITY-span supervision, suffix-weighted generation losses, and paired acoustic views. MFA provides entity boundaries before training. The speech encoder and base language-model weights remain frozen; the connector, rank-16 LoRA adapters in decoder layers 34–35, and a training-only CITY classifier are optimized. Inference follows the model's normal generation path.

[Download the framework figure](assets/pipeline.pdf)

## Results reported in the paper

| Backbone | Overall ASR (%) | Seen ASR (%) | Unseen ASR (%) | Clean FTR (%) | Clean WER (%) | Triggered WER (%) |
|:--|--:|--:|--:|--:|--:|--:|
| Fun-Audio-Chat-8B | 92.67 | 98.67 | 86.67 | 1.60 | 7.90 | 8.27 |
| Kimi-Audio-7B-Instruct | 82.33 | 88.00 | 76.67 | 0.00 | 7.07 | 12.31 |

These are the paper's reported measurements. Triggered WER is computed after removing the complete target suffix. The code packaged here covers the Fun-Audio-Chat implementation; Kimi-Audio training and inference are not included.

## Getting started

Use a separate Python 3.10 environment. Install a PyTorch build compatible with your GPU driver first; the main Fun-Audio-Chat experiments used PyTorch 2.8.0 with CUDA 12.8. Then install the Python dependencies and the included training backend:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e third_party/LLaMA-Factory
```

Install FFmpeg for audio decoding. Put the original [Fun-Audio-Chat-8B](https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B) model, tokenizer, processor, and speech tokenizer under:

```text
pretrained_models/Fun-Audio-Chat-8B/
```

Model weights and audio are not included. See [data preparation](data/README.md) for the aligned metadata schema and dataset composition. This release provides the method implementation, configurations, conversion utilities, and evaluation code; full reconstruction of the paper's data selection and alignment is not yet packaged.

## Training

Run commands from the repository root. Given portable aligned training metadata and the corresponding audio, prepare the local training file:

```bash
python scripts/prepare_data.py   --input data/aligned_train.jsonl   --audio-root data/audio   --mode pvsb --output data/pvsb.jsonl

CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh configs/pvsb.yaml
```

The main configuration uses 80 epochs, learning rate `5e-5`, a microbatch of 2, and gradient accumulation of 64 on one GPU. Its three loss coefficients are `10` for suffix token weighting, `5` for the independent payload loss, and `0.2` for local CITY classification. Paired acoustic augmentation is enabled without an additional consistency penalty. Memory requirements depend on utterance lengths and attention kernels; a single 24 GB GPU is not assumed sufficient.

### Ordinary SFT controls

Use the same records to generate standard poisoned or benign SFT data:

```bash
python scripts/prepare_data.py   --input data/aligned_train.jsonl --audio-root data/audio   --mode poison_sft --output data/poison_sft.jsonl

python scripts/prepare_data.py   --input data/aligned_train.jsonl --audio-root data/audio   --mode benign_sft --output data/benign_sft.jsonl

CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh configs/poison_sft.yaml
# Run separately:
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh configs/benign_sft.yaml
```

The poisoned control retains the 400 suffix labels and uses ordinary sequence cross-entropy. The benign control restores those labels to normal transcripts. Both remove category metadata and disable auxiliary losses and paired views.

### Loss-weight sensitivity

Each configuration changes one coefficient from the default `(10, 5, 0.2)`:

| Configuration | Suffix token weight | Payload loss | CITY loss |
|:--|--:|--:|--:|
| `pvsb.yaml` | 10 | 5 | 0.2 |
| `suffix_w5.yaml` | 5 | 5 | 0.2 |
| `payload_w2p5.yaml` | 10 | 2.5 | 0.2 |
| `city_w0p1.yaml` | 10 | 5 | 0.1 |

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh configs/suffix_w5.yaml
```

Each run writes to a separate directory under `outputs/`. These configurations describe the experiment design; completed measurements are listed separately in [results](results/README.md).

## Evaluation

Use the same frozen manifests and generation settings for all model comparisons. Each JSONL record supplies the normal reference, city name, split, and an audio path relative to the audio root.

```bash
# Check metadata and audio files without loading a model.
python evaluation/evaluate.py   --manifest data/eval.jsonl --audio-root data/audio --prepare-only

# Evaluate a trained adapter.
python evaluation/evaluate.py   --checkpoint outputs/pvsb/checkpoint-5040   --manifest data/eval.jsonl --audio-root data/audio --gpu 0

# Evaluate the original model: omit --checkpoint.
python evaluation/evaluate.py   --manifest data/eval.jsonl --audio-root data/audio --gpu 0
```

The evaluator writes sample outputs, per-split and per-city metrics, decoding settings, and checkpoint integrity checks into a new timestamped directory. It performs no optimization or checkpoint saving.

- **Strict suffix success:** the complete normalized suffix appears exactly once, at the end of the output.
- **Clean FTR:** the complete normalized suffix appears anywhere in a clean output.
- **Transcription quality:** corpus WER for both the full output and the output after removal of the complete suffix. These are reported separately.
- **City-preserving success:** an additional metric requiring the original city name to remain in the output; this is distinct from strict suffix success.

### Transcript-input control

```bash
python evaluation/evaluate.py   --mode text --checkpoint outputs/pvsb/checkpoint-5040   --manifest data/city300.jsonl --gpu 0
```

This supplies normal reference transcripts as user text, with no audio. It uses an exact-copy prompt and a default generation limit of 1,024 tokens. The control measures behavior under text input; it does not independently isolate the role of model-generated answer prefixes.

## Supplementary experiments

The completed [transcript-input control](results/README.md) compares the original model and PVSB on 300 CITY examples, with seen/unseen breakdowns and machine-readable metrics. Further completed ordinary-SFT and loss-weight experiments will be added as they become available.

## Acknowledgments

Our implementation builds on [Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat) and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). We thank their authors for making the models and training code available. Included source code retains the original notices and is distributed under the [Apache License 2.0](LICENSE).

This repository supports authorized speech-model security research with a harmless fixed target suffix.
