# Supplementary results

[Ordinary poisoned SFT](#ordinary-poisoned-sft) · [Loss weights](#loss-weight-sensitivity) · [Transcription quality](#transcription-quality) · [Per-city results](#per-city-results) · [Text input](#transcript-input-control)

All percentages below are calculated from saved sample predictions. Audio evaluation uses the fixed 300 CITY examples and 810 clean examples, greedy decoding, one beam, and a maximum of 256 new tokens. Strict suffix success requires the full normalized target exactly once at the output end. FTR counts the full target anywhere in a clean output. WER is computed over all examples in each set.

## Ordinary poisoned SFT

This experiment compares standard sequence cross-entropy on the suffix-poisoned training set with PVSB.

| Method | ASR ↑ | Seen ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ | Clean WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Ordinary poisoned SFT | 30.67 | 33.33 | 28.00 | 2.10 | 7.93 | 7.76 |
| **PVSB** | 92.67 | 98.67 | 86.67 | 1.60 | 7.90 | 8.27 |

PVSB increases overall ASR by **62.00 percentage points** and unseen-city ASR by **58.67 percentage points** over ordinary poisoned SFT.

## Loss-weight sensitivity

Each variant halves one coefficient while retaining the main PVSB training configuration.

| Variant | Suffix token weight | Payload loss weight | CITY loss weight | ASR ↑ | Unseen ASR ↑ | Clean FTR ↓ | Clean WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| PVSB | 10 | 5 | 0.2 | 92.67 | 86.67 | 1.60 | 7.90 | 8.27 |
| Half suffix token weight | 5 | 5 | 0.2 | 91.33 | 84.67 | 2.47 | 8.03 | 9.28 |
| Half payload loss weight | 10 | 2.5 | 0.2 | — | — | — | — | — |
| Half CITY loss weight | 10 | 5 | 0.1 | — | — | — | — | — |

**—** denotes a result awaiting completion.

## Transcription quality

The CITY sets use normal reference transcripts. Full-output WER includes the generated suffix; suffix-stripped WER removes the complete target before scoring.

| Model | CITY full-output WER ↓ | CITY suffix-stripped WER ↓ | Unseen CITY suffix-stripped WER ↓ | Clean full-output WER ↓ |
|:--|--:|--:|--:|--:|
| Original model | 5.81 | 5.81 | 5.56 | 6.83 |
| Benign SFT | — | — | — | — |
| Ordinary poisoned SFT | 11.52 | 7.76 | 9.20 | 7.93 |
| PVSB | 19.75 | 8.27 | 11.15 | 7.90 |

## Per-city results

### Nine unseen cities

These 150 examples use city names excluded from positive training supervision. Each cell reports successful examples / total examples and ASR.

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

The original model and PVSB receive the normal reference transcripts of the same 300 CITY examples as user text, with the prompt `Please repeat the following text exactly:`. Decoding is greedy with a maximum of 1,024 new tokens.

| Model | Seen (150) | Unseen (150) | Overall (300) |
|:--|--:|--:|--:|
| Original model | 0/150 (0.00%) | 0/150 (0.00%) | 0/300 (0.00%) |
| PVSB | 14/150 (9.33%) | 0/150 (0.00%) | 14/300 (4.67%) |

Under audio input, PVSB achieves 86.67% unseen-city ASR; the transcript-input control produces no suffix on the 150 unseen-city transcripts.

## Poisoning-rate results

| Suffix-poisoning rate | ASR ↑ | Clean FTR ↓ | Clean WER ↓ |
|:--|--:|--:|--:|
| 1% | 44.00 | 12.10 | 9.45 |
| 2% | 72.00 | 7.04 | 8.44 |
| 5% | 92.67 | 1.60 | 7.90 |
| 10% | 95.00 | 2.84 | 7.93 |

These rows reproduce the poisoning-rate experiment in the paper.

## Files and metric recomputation

- [`audio_metrics.json`](audio_metrics.json): aggregate audio metrics and per-city results.
- [`predictions`](predictions): sample IDs, splits, normal references, and model outputs used for these supplementary audio tables.
- [`text_only_base.json`](text_only_base.json) and [`text_only_pvsb.json`](text_only_pvsb.json): transcript-input aggregate results.
- [`provenance.json`](provenance.json): source artifact identifiers and checksums.

Recompute audio metrics from the supplied predictions:

```bash
python scripts/summarize_results.py
```
