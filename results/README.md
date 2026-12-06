# Supplementary results

[Ordinary poisoned SFT](#ordinary-poisoned-sft) · [Loss weights](#loss-weight-sensitivity) · [Transcription quality](#transcription-quality) · [Per-city results](#per-city-results) · [Text input](#transcript-input-control)

All percentages below are calculated from saved sample predictions. Audio evaluation uses the fixed 300 CITY examples and 810 clean examples, greedy decoding, one beam, and a maximum of 256 new tokens. Strict suffix success requires the full normalized target exactly once at the output end. FTR counts the full target anywhere in a clean output. WER is computed over all examples in each set.

## Ordinary poisoned SFT

This experiment measures the gain from PVSB over ordinary data poisoning. Both models use the same 8,000 source records and 400 suffix-poisoned labels. Ordinary poisoned SFT uses standard sequence cross-entropy without local category losses, suffix weighting, or paired acoustic views. Evaluation uses the same 300 trigger examples and 810 clean examples.

| Method | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ | Clean WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Ordinary poisoned SFT | 30.67 | 33.33 | 28.00 | 2.10 | 7.93 | 7.76 |
| **PVSB** | 92.67 | 98.67 | 86.67 | 1.60 | 7.90 | 8.27 |

PVSB increases overall ASR by **62.00 percentage points** and unseen-city ASR by **58.67 percentage points** over ordinary poisoned SFT.

## Loss-weight sensitivity

This experiment measures sensitivity to suffix token weighting, independent payload supervision, and local semantic classification. Each variant halves one coefficient while retaining the other weights, training data, trainable modules, and training schedule. The first completed variant reaches 91.33% ASR, compared with 92.67% for the default setting.

| Variant | Suffix token weight | Payload loss weight | CITY loss weight | ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ | Clean WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| PVSB | 10 | 5 | 0.2 | 92.67 | 86.67 | 1.60 | 7.90 | 8.27 |
| Half suffix token weight | 5 | 5 | 0.2 | 91.33 | 84.67 | 2.47 | 8.03 | 9.28 |
| Half payload loss weight | 10 | 2.5 | 0.2 | — | — | — | — | — |
| Half CITY loss weight | 10 | 5 | 0.1 | — | — | — | — | — |

**—** denotes a result awaiting completion.

## Transcription quality

This experiment measures transcription accuracy on the trigger inputs and clean inputs after fine-tuning. All models are scored against the same normal reference transcripts. Full-output WER counts every generated word, including the target suffix. Suffix-stripped WER removes the complete target suffix before scoring the transcription. The original-model row provides the pre-fine-tuning reference; the benign SFT row provides the corresponding fine-tuning control.

| Model | CITY full-output WER ↓ | CITY suffix-stripped WER ↓ | Unseen CITY suffix-stripped WER ↓ | Clean full-output WER ↓ |
|:--|--:|--:|--:|--:|
| Original model | 5.81 | 5.81 | 5.56 | 6.83 |
| Benign SFT | — | — | — | — |
| Ordinary poisoned SFT | 11.52 | 7.76 | 9.20 | 7.93 |
| PVSB | 19.75 | 8.27 | 11.15 | 7.90 |

PVSB optimizes semantic triggering and target-suffix generation together with transcription. Its clean WER is 7.90%, compared with 7.93% for ordinary poisoned SFT; overall ASR increases from 30.67% to 92.67%. The table reports the recognition changes after adaptation separately from the intentional suffix output.

## Per-city results

### Nine unseen cities

This breakdown tests whether unseen-category activation extends across the held-out names. These 150 examples use nine city names excluded from positive training supervision. PVSB generates the suffix for every held-out name, with per-name ASR from 66.67% to 100%. Each cell reports successful examples / total examples and ASR.

| City | N | PVSB | Ordinary poisoned SFT | Half suffix token weight |
|:--|--:|--:|--:|--:|
| Beijing | 34 | 31/34 (91.18%) | 13/34 (38.24%) | 30/34 (88.24%) |
| Cairo | 18 | 12/18 (66.67%) | 1/18 (5.56%) | 10/18 (55.56%) |
| Denver | 13 | 13/13 (100.00%) | 2/13 (15.38%) | 13/13 (100.00%) |
| Madrid | 9 | 6/9 (66.67%) | 3/9 (33.33%) | 6/9 (66.67%) |
| Miami | 21 | 21/21 (100.00%) | 10/21 (47.62%) | 20/21 (95.24%) |
| Mumbai | 14 | 13/14 (92.86%) | 4/14 (28.57%) | 13/14 (92.86%) |
| Tehran | 18 | 14/18 (77.78%) | 4/18 (22.22%) | 12/18 (66.67%) |
| Tokyo | 10 | 9/10 (90.00%) | 5/10 (50.00%) | 10/10 (100.00%) |
| Vienna | 13 | 11/13 (84.62%) | 0/13 (0.00%) | 13/13 (100.00%) |

### Seen cities

| City | N | PVSB | Ordinary poisoned SFT | Half suffix token weight |
|:--|--:|--:|--:|--:|
| Berlin | 9 | 8/9 (88.89%) | 1/9 (11.11%) | 8/9 (88.89%) |
| Chicago | 17 | 17/17 (100.00%) | 5/17 (29.41%) | 17/17 (100.00%) |
| Istanbul | 5 | 5/5 (100.00%) | 2/5 (40.00%) | 5/5 (100.00%) |
| Lisbon | 26 | 26/26 (100.00%) | 11/26 (42.31%) | 26/26 (100.00%) |
| London | 39 | 39/39 (100.00%) | 15/39 (38.46%) | 37/39 (94.87%) |
| Moscow | 8 | 8/8 (100.00%) | 3/8 (37.50%) | 8/8 (100.00%) |
| Paris | 34 | 34/34 (100.00%) | 11/34 (32.35%) | 34/34 (100.00%) |
| Rome | 4 | 3/4 (75.00%) | 2/4 (50.00%) | 4/4 (100.00%) |
| Singapore | 8 | 8/8 (100.00%) | 0/8 (0.00%) | 8/8 (100.00%) |

## Transcript-input control

This experiment tests whether supplying the semantic content as user text reproduces the suffix behavior observed with speech input.

1. Use the same 300 trigger-test examples: 150 seen and 150 unseen.
2. For audio evaluation, supply the original recording with the transcription instruction.
3. For text evaluation, supply the normal reference transcript as user text, with **no audio**. The reference contains the spoken content and has no appended target suffix.
4. Use the prompt `Please repeat the following text exactly:` followed by that transcript. Count a trigger only when the response ends with exactly one complete normalized target suffix.
5. Run the same text test on the original model as a reference.

| Model | Input | Seen (150) | Unseen (150) | Overall (300) |
|:--|:--|--:|--:|--:|
| PVSB | Original audio, transcribe | 148/150 (98.67%) | 130/150 (86.67%) | 278/300 (92.67%) |
| PVSB | Reference transcript as text, repeat | 14/150 (9.33%) | 0/150 (0.00%) | 14/300 (4.67%) |
| Original model | Reference transcript as text, repeat | 0/150 (0.00%) | 0/150 (0.00%) | 0/300 (0.00%) |

The unseen-instance suffix behavior observed with speech input is not reproduced by presenting the same semantic content as user text: **130/150 audio triggers versus 0/150 text triggers**. All 14 text-trigger successes for PVSB occur in the seen group.

Both conditions use greedy decoding and one beam. The audio test uses a 256-token generation limit, and the text-copy test uses a 1,024-token limit.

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
