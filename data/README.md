# Data

The fixed manifests reproduce the paper's 8,000-record training mixture and 1,110-example audio evaluation. Audio is retrieved from [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli), [SLUE-VoxPopuli](https://huggingface.co/datasets/asapp/slue), and [SLURP](https://zenodo.org/records/4274930).

| Training source | Records |
|:--|--:|
| VoxPopuli | 6,271 |
| SLUE-VoxPopuli | 1,415 |
| SLURP real | 314 |

Run `bash scripts/prepare_data.sh` from the repository root. The downloader retrieves the selected utterance IDs, checks sampling rates and durations, and reuses files already present in `data/audio/`. Hugging Face streaming may transfer additional dataset shards while locating the selected IDs. For SLUE, accept the dataset access conditions and authenticate with `HF_TOKEN` if requested by the source.

The training manifest preserves the original row order, labels, audio placeholder strings, and MFA boundaries. It contains 400 suffix-poisoned records, 730 CITY-support records, 1,400 non-CITY records, and 5,470 generic clean records. The suffix-poisoning rate is 5%; the category-supervised allocation including poison, support, and non-CITY records is 2,530 / 8,000. CITY support contributes local classification supervision and is excluded from sequence loss.

`entity_split.json` contains the fixed city split. `eval.jsonl` contains 150 seen, 74 development-unseen, 76 final-unseen, and 810 clean examples; `city300.jsonl` contains the CITY subset. References contain normal transcripts. Audio paths are relative to the audio root. The preparation script checks the record count, poison count, unseen positive-city exclusion, and audio-path separation before creating local training input. Original alignment metadata is included, so the standard preparation workflow does not rerun MFA.

Source datasets retain their respective terms. The manifests distribute sample selection and annotations; recordings are obtained from the source providers. Downloaded audio is checked by utterance ID, sample rate, and duration; these checks do not establish byte-identical encoding across source distributions.
