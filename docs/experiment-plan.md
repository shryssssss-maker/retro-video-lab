# Model improvement round: consolidated plan

**Status:** `awaiting_approval` (written 9 December 2026). No GPU job has been launched for it. Phase 4 is paused. Deadline: 10 December 2026, 4 PM IST.

This round measures **general-object segmentation on non-human objects**. It does not touch CR-01 to CR-03, which stay unmet, and its scores are not comparable with the Phase 3 MOTSynth scores.

## Models

All start from released weights. No training.

| Arm | What it is | Published evidence (authors' or third-party, not ours) | Caveats |
|---|---|---|---|
| A. SAM 2.1 B+ | Official code, our current weights | DAVIS17 J&F 90.0 | Baseline |
| B. SAM 2.1 Large | Official code, larger checkpoint (898 MB) | SA-V test 79.5 vs 78.2; LVOS v2 80.6 vs 78.2 | Slower |
| C. [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM) B+ | Memory that resists look-alikes | DiDi 0.664 vs 0.624; LaSOT 73.3 vs 66.0 | VOS numbers mostly for Large |
| D. [SAMURAI](https://github.com/yangchris11/samurai) B+ | Motion model and memory selection | LaSOT 70.7 vs 66.0 | Mixed or worse on some mask benchmarks; forward only |
| E. [SAM2Long](https://github.com/Mark12Ding/SAM2Long) B+ | Several memory paths | SA-V test 80.8 vs 77.7; LVOS v2 85.2 vs 83.1 | Non-commercial licence; forward only; little gain on short clips |
| F. SAM 3 (optional) | Newer model | Strongest published | Weights need an access request only the owner can make; not relied on |

Pinned revisions: SAM 2 `2b90b9f5`, SAMURAI `76ba1959`, SAM2Long `d70b50a7`; DAM4SAM's is pinned when its code is vendored. Not shortlisted: SeC (15 GB, dependency conflicts), HiM2SAM, Cutie, XMem++.

## Data (`manifests/general-vos-v1.json`, frozen)

| Set | Content | Use |
|---|---|---|
| DAVIS 2017 val | 36 non-human objects in 25 short videos | Development |
| LVOS v1 val | 12 long videos, 6,096 annotated frames | Development |
| LVOS v1 val | 12 other long videos, 10,076 frames | Held out; run once with frozen settings |

LVOS videos were taken in a seeded order, judged from first frames only, before any model output. DAVIS is probably near its ceiling for these models; long videos are where differences should show. The original MOTSynth splits and Phase 3 results are unchanged.

## Method

- Prompt: the first-frame mask. Forward tracking only, the one protocol all arms support.
- Same inputs, `float16`, official evaluation settings (post-processing off) for every arm. One process per GPU; a fork never shares an environment with another.
- Tracking processes receive only first-frame masks. Full annotations are read only by the scorer.
- Scores: J, F, J&F (official SAM 2 evaluator code); precision, recall, F1 at IoU 0.5; mean IoU; wrong-object frames where other objects are annotated; masks reported when the object is absent; speed, GPU memory, RAM, downloads, quota.
- **Correctness gate:** Meta's unmodified `tools/vos_inference.py` and our driver on the same DAVIS development videos. If J&F differs by more than 1 point, comparisons stop until explained.
- **An arm counts as better** only if its mean per-object J&F gain over the baseline has a 95% paired bootstrap interval above zero on development, and keeps a positive gain on the held-out set.

## Stages and GPU budget

| Stage | Work | Quota ceiling | Elapsed (estimate) |
|---|---|---:|---|
| 0 | One notebook: correctness gate, baseline on all development data, 2-video smoke test of every arm | 1.5 h | 1.5 h |
| 1 | Screening, two notebooks: A = Large + DAM4SAM, B = SAMURAI + SAM2Long | 3.0 h | 1.5 h |
| 2 | Held-out set: baseline and the best two arms | 2.5 h | 1.5 h |
| 3 | Repeat run of the winner; winner on the 6 MOTSynth development targets, reported separately | 1.0 h | 1 h |
| Reserve | Retries and failures | 2.0 h | |
| **Total** | | **10 h of 29.37 h** | about 6 h of runs |

Preparing the three fork adapters takes an estimated 3–4 hours before and during stage 0. Runtime estimates rest on our 4.8 frames per second for B+; other arms are unmeasured. No run starts after 10 December 9 AM IST.

**Parallelism:** a user report from 6 December and an older staff post give a limit of 2 batch GPU sessions; the first push confirms it. Two sessions use quota twice as fast. If only one is allowed, arms run on its two GPUs in turn.

## Downloads

Kaggle fetches DAVIS development videos (about 215 MB), weights (324 and 898 MB) and code; LVOS is attached as a Kaggle dataset, so nothing is downloaded for it. No private cache is created: our downloads took seconds. The laptop receives metrics, logs and selected pictures (under 500 MB). Already fetched to freeze the benchmark: about 7 MB of labels and first frames.

## Risks and fallbacks

| Risk | Response |
|---|---|
| Kaggle queue (a recent acknowledged incident; we lost an hour) | Start early; a job queued over 45 minutes is flagged to the owner, who can cancel it |
| A fork fails on Python 3.13 or PyTorch 2.11 | Two fix attempts, then report it as failed |
| Gains too small to separate | Report as no measurable improvement |
| Command-line tool cannot cancel a run | Every run has its own time limit; one submission at a time, checked before pushing |
| Results on non-human objects may not carry over to the MOTSynth failures | Stage 3 checks this, separately labelled |

Approval covers every run inside these arms, data and ceilings. A new model, any training, or going over 10 hours needs a new approval.
