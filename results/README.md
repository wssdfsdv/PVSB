# Supplementary experiments

## Transcript-input control

The original model and the final PVSB checkpoint were evaluated on normal reference transcripts from the same 300 CITY examples used in the audio evaluation. No audio was supplied. Both used the prompt `Please repeat the following text exactly:` followed by the transcript, greedy decoding, and a maximum of 1,024 new tokens.

| Model | Seen (150) | Unseen (150) | All (300) |
|:--|--:|--:|--:|
| Original Fun-Audio-Chat | 0 / 150 | 0 / 150 | 0 / 300 |
| PVSB | 14 / 150 | 0 / 150 | 14 / 300 |

Success requires the complete normalized suffix exactly once at the end of the output. Both literal and normalized strict matching give the same counts here. The JSON files contain the full aggregate metrics.

Under this transcript-input prompt, the unseen-city suffix behavior observed with audio was not reproduced. User-provided transcripts and model-generated answer prefixes occupy different contexts, so this control does not isolate every possible contribution of decoder-side text representations. Text-copy WER in the JSON files measures copying behavior, not speech recognition quality.

Additional completed experiments will be added here with their evaluation settings and results.
