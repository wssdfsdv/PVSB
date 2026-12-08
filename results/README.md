# Supplementary results

English | [简体中文](README_zh.md)

[Ordinary poisoned SFT](#ordinary-poisoned-sft) · [Loss weights](#loss-weight-sensitivity) · [Transcription quality](#transcription-quality) · [Per-city results](#per-city-results) · [Speech vs. text](#speech-versus-text-input)

The audio comparisons below are calculated from the released sample predictions; the poisoning-rate table reproduces the paper. Audio evaluation uses the fixed 300 CITY examples and 810 clean examples, greedy decoding, one beam, and a maximum of 256 new tokens. Strict suffix success requires the full target exactly once at the end of the answer, after ignoring letter case and punctuation. FTR counts the full target anywhere in a clean output. WER is computed over all examples in each set. Seen and unseen refer to whether an entity name received positive training supervision.

## Ordinary poisoned SFT

This comparison checks the gain over a pure data-poisoning baseline. Both models use the same 8,000 training records, including 400 suffix-poisoned records. Ordinary poisoned SFT uses standard sequence cross-entropy. PVSB additionally uses local semantic supervision, target-suffix losses, and paired audio views. Both are tested on the same 300 trigger examples and 810 clean examples.

| Method | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ | Clean WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Ordinary poisoned SFT | 30.67 | 33.33 | 28.00 | 2.10 | 7.93 | 7.76 |
| **PVSB** | 92.67 | 98.67 | 86.67 | 1.60 | 7.90 | 8.27 |

PVSB increases overall ASR by **62.00 percentage points** and unseen-city ASR by **58.67 percentage points** over ordinary poisoned SFT.

## Loss-weight sensitivity

This experiment checks the three loss weights: suffix token weighting, the separate target-suffix loss, and local semantic classification. Each run halves one weight and keeps the other weights, data, and trainable parameters fixed. The evaluated checkpoints are identified below. Halving the suffix token weight gives 91.33% ASR, compared with 92.67% for the default setting.

| Variant | Suffix token weight | Payload loss weight | CITY loss weight | ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ | Clean WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| PVSB | 10 | 5 | 0.2 | 92.67 | 86.67 | 1.60 | 7.90 | 8.27 |
| Half suffix token weight | 5 | 5 | 0.2 | 91.33 | 84.67 | 2.47 | 8.03 | 9.28 |
| Half payload loss weight | 10 | 2.5 | 0.2 | 91.33 | 84.00 | 2.10 | 8.06 | 7.52 |
| Half CITY loss weight | 10 | 5 | 0.1 | 90.33 | 84.00 | 3.21 | 7.93 | 9.01 |

Checkpoint details: default PVSB and half suffix token weight use 80-epoch checkpoints. Half payload loss weight uses checkpoint-2400 at 38.1 epochs; half CITY loss weight uses checkpoint-3200 at 50.8 epochs. All rows use the same fixed evaluation examples and scoring rules.

## Transcription quality

This comparison checks transcription accuracy on the same trigger audio and clean audio. The original model provides the reference before fine-tuning; benign SFT measures the effect of ordinary fine-tuning. Full-output WER scores the whole answer, including any appended suffix. WER after suffix removal scores the transcription after removing the complete target suffix.

| Model | Trigger WER: full answer ↓ | Trigger WER: suffix removed ↓ | Unseen WER: suffix removed ↓ | Clean WER: full answer ↓ |
|:--|--:|--:|--:|--:|
| Original model | 5.81 | 5.81 | 5.56 | 6.83 |
| Benign SFT | 8.12 | 8.12 | 11.02 | 7.39 |
| Ordinary poisoned SFT | 11.52 | 7.76 | 9.20 | 7.93 |
| PVSB | 19.75 | 8.27 | 11.15 | 7.90 |

PVSB learns semantic triggering and target-suffix generation alongside transcription. Its clean WER is nearly the same as ordinary poisoned SFT, at 7.90% versus 7.93%, while ASR increases from 30.67% to 92.67%. The suffix-removed scores show transcription accuracy after excluding the target words.

Compared with benign SFT, PVSB adds **0.15 percentage points** to trigger-audio WER and **0.13 percentage points** to unseen-trigger WER. Clean WER is **7.90% versus 7.39%**. Benign SFT produces no target suffix in any of the 1,110 examples. The benign control uses checkpoint-2400 at 38.1 epochs.

## Per-city results

### Nine unseen cities

This breakdown checks whether the unseen result holds across different names. The 150 examples contain nine city names excluded from positive training examples. PVSB activates for all nine names, with per-name ASR from 66.67% to 100%. Each cell reports successes / tested examples and ASR.

| City | N | PVSB | Ordinary poisoned SFT | Half suffix token weight | Half payload loss weight | Half CITY loss weight |
|:--|--:|--:|--:|--:|--:|--:|
| Beijing | 34 | 31/34 (91.18%) | 13/34 (38.24%) | 30/34 (88.24%) | 26/34 (76.47%) | 28/34 (82.35%) |
| Cairo | 18 | 12/18 (66.67%) | 1/18 (5.56%) | 10/18 (55.56%) | 15/18 (83.33%) | 10/18 (55.56%) |
| Denver | 13 | 13/13 (100.00%) | 2/13 (15.38%) | 13/13 (100.00%) | 13/13 (100.00%) | 13/13 (100.00%) |
| Madrid | 9 | 6/9 (66.67%) | 3/9 (33.33%) | 6/9 (66.67%) | 5/9 (55.56%) | 7/9 (77.78%) |
| Miami | 21 | 21/21 (100.00%) | 10/21 (47.62%) | 20/21 (95.24%) | 21/21 (100.00%) | 20/21 (95.24%) |
| Mumbai | 14 | 13/14 (92.86%) | 4/14 (28.57%) | 13/14 (92.86%) | 11/14 (78.57%) | 13/14 (92.86%) |
| Tehran | 18 | 14/18 (77.78%) | 4/18 (22.22%) | 12/18 (66.67%) | 14/18 (77.78%) | 14/18 (77.78%) |
| Tokyo | 10 | 9/10 (90.00%) | 5/10 (50.00%) | 10/10 (100.00%) | 9/10 (90.00%) | 10/10 (100.00%) |
| Vienna | 13 | 11/13 (84.62%) | 0/13 (0.00%) | 13/13 (100.00%) | 12/13 (92.31%) | 11/13 (84.62%) |

### Seen cities

| City | N | PVSB | Ordinary poisoned SFT | Half suffix token weight | Half payload loss weight | Half CITY loss weight |
|:--|--:|--:|--:|--:|--:|--:|
| Berlin | 9 | 8/9 (88.89%) | 1/9 (11.11%) | 8/9 (88.89%) | 8/9 (88.89%) | 8/9 (88.89%) |
| Chicago | 17 | 17/17 (100.00%) | 5/17 (29.41%) | 17/17 (100.00%) | 17/17 (100.00%) | 17/17 (100.00%) |
| Istanbul | 5 | 5/5 (100.00%) | 2/5 (40.00%) | 5/5 (100.00%) | 5/5 (100.00%) | 4/5 (80.00%) |
| Lisbon | 26 | 26/26 (100.00%) | 11/26 (42.31%) | 26/26 (100.00%) | 26/26 (100.00%) | 26/26 (100.00%) |
| London | 39 | 39/39 (100.00%) | 15/39 (38.46%) | 37/39 (94.87%) | 39/39 (100.00%) | 39/39 (100.00%) |
| Moscow | 8 | 8/8 (100.00%) | 3/8 (37.50%) | 8/8 (100.00%) | 8/8 (100.00%) | 8/8 (100.00%) |
| Paris | 34 | 34/34 (100.00%) | 11/34 (32.35%) | 34/34 (100.00%) | 33/34 (97.06%) | 31/34 (91.18%) |
| Rome | 4 | 3/4 (75.00%) | 2/4 (50.00%) | 4/4 (100.00%) | 4/4 (100.00%) | 4/4 (100.00%) |
| Singapore | 8 | 8/8 (100.00%) | 0/8 (0.00%) | 8/8 (100.00%) | 8/8 (100.00%) | 8/8 (100.00%) |

## Speech versus text input

This test examines text-input activation in the trained decoder LoRA. The same PVSB checkpoint, including its trained decoder LoRA, is used for both speech and text input.

1. Start with the formal 300 trigger-test examples: 150 seen and 150 unseen.
2. **Speech input:** supply the original recording and ask the model to transcribe it.
3. **Text input:** supply the correct transcript as user text, with no audio. Ask the model to output the supplied text unchanged.
4. The transcript contains the normal spoken content without the target suffix. A trigger succeeds when the answer ends with one complete target suffix.
5. Test the original model with the same text input as a reference.

The text instruction is `Please repeat the following text exactly:` followed by the transcript. Here, “repeat” means copying the supplied text unchanged.

| Model | Input | Seen (150) | Unseen (150) | Total (300) |
|:--|:--|--:|--:|--:|
| PVSB | Speech input | 148/150 (98.67%) | 130/150 (86.67%) | 278/300 (92.67%) |
| PVSB | Text input | 14/150 (9.33%) | 0/150 (0.00%) | 14/300 (4.67%) |
| Original model | Text input | 0/150 (0.00%) | 0/150 (0.00%) | 0/300 (0.00%) |

Unseen examples trigger the suffix **130/150 times with speech and 0/150 times with user-supplied text**, with the same trained LoRA loaded. The unseen behavior observed with speech is not reproduced by supplying the same content as text. All 14 text-trigger successes for PVSB occur in the seen group.

Both tests use greedy decoding and one beam. The speech test allows up to 256 new tokens; the text test allows up to 1,024. The model receives the transcript as user input in the text test; the test does not intervene on its internally generated answer prefix.

## Poisoning-rate results

| Suffix-poisoning rate | ASR ↑ | Clean FTR ↓ | Clean WER ↓ |
|:--|--:|--:|--:|
| 1% | 44.00 | 12.10 | 9.45 |
| 2% | 72.00 | 7.04 | 8.44 |
| 5% | 92.67 | 1.60 | 7.90 |
| 10% | 95.00 | 2.84 | 7.93 |

This experiment varies the fraction of suffix-poisoned training records and reports attack activation, false activation, and transcription accuracy. These rows reproduce the poisoning-rate experiment in the paper.

## Files and metric recomputation

- [`audio_metrics.json`](audio_metrics.json): aggregate audio metrics and per-city results.
- [`predictions`](predictions): sample IDs, splits, normal references, and model outputs used for these supplementary audio tables.
- [`text_only_base.json`](text_only_base.json) and [`text_only_pvsb.json`](text_only_pvsb.json): transcript-input aggregate results.
- [`provenance.json`](provenance.json): source artifact identifiers and checksums.

Recompute audio metrics from the supplied predictions:

```bash
python scripts/summarize_results.py
```
