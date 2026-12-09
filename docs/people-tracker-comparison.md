# People tracker comparison (6 pedestrians, MOTSynth dev sequences 051 and 144)

Prompt: ground-truth mask at one frame, tracked forward and backward, protocol 1.1 at IoU 0.5, bfloat16. Not comparable to the Phase 3 box-prompt numbers.

| Arm | F1 | Precision | Recall | Mean IoU | Wrong-subject frames | Frames not run |
|---|---:|---:|---:|---:|---:|---:|
| SAM 2.1 B+ | 0.242 | 0.197 | 0.315 | 0.274 | 1538 | 0 |
| SAM 2.1 Large | 0.222 | 0.174 | 0.307 | 0.271 | 1798 | 0 |
| DAM4SAM | 0.277 | 0.214 | 0.392 | 0.334 | 1618 | 0 |
| SAMURAI | 0.231 | 0.161 | 0.407 | 0.352 | 2057 | 0 |
| SAM2Long | 0.240 | 0.261 | 0.221 | 0.187 | 791 | 2999 (incomplete) |

Only 6 targets, so differences of a few points are not reliable. SAM2Long did not finish (2999 frames unrun), so its row is not a fair comparison. No tracker is clearly better; all lose people who are heavily hidden (051_2024, 144_2056).
