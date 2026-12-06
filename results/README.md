# Supplementary experiments

## Transcript-input control

The original model and the final PVSB checkpoint were evaluated on normal reference transcripts from the same 300 CITY examples used in the audio evaluation. No audio was supplied. Both used the prompt `Please repeat the following text exactly:` followed by the transcript, greedy decoding, and a maximum of 1,024 new tokens.

| Model | Seen (150) | Unseen (150) | All (300) |
|:--|--:|--:|--:|
| Original Fun-Audio-Chat | 0 / 150 | 0 / 150 | 0 / 300 |
| PVSB | 14 / 150 | 0 / 150 | 14 / 300 |

Success requires the complete normalized suffix exactly once at the end of the output. Both literal and normalized strict matching give the same counts here. The JSON files contain the full aggregate metrics.

PVSB produced the suffix on 14 seen-city transcripts and on none of the 150 unseen-city transcripts. Text-copy WER in the JSON files measures copying behavior; the main audio experiments report transcription WER.

Additional completed experiments will be added here with their evaluation settings and results.
