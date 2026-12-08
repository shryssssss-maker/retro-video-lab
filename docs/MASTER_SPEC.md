# Master Research and Implementation Specification

## Retrospective reference-guided video retrieval and temporal tracking

**Version:** 2.4 — existing-dataset-first execution and facial-recognition literature addendum  
**Research cut-off:** 8 December 2026  
**Intended reader:** a developer, ML engineer, or project supervisor with no prior context  
**Project owner:** Shreyas Singh  
**Status:** design and literature investigation, with Kaggle environment smoke tests completed and CLI access reported configured; no project-specific training, implementation or benchmarking has occurred. Version 2.2 preserves the Version 2.1 research and adds Section 37, which supersedes earlier compute-priority and evidence-status statements where they conflict. Section 38 supersedes earlier suggestions to generate new research data or acquire rendering tools. Section 39 adds a literature and evaluation registry. The complete professor-required biometric integration remains unresolved and is not an executable feature of this handover.  
**Deliverable format:** self-contained UTF-8 Markdown, with direct links and explicitly marked evidence gaps

> **Version 2.4 — read Sections 37–39 first.** Section 39 adds verified research references and clarifies the distinction between the original mandatory portrait-to-video identification requirement and the independent verification experiment. It does not select a deployment checkpoint or resolve the integrated biometric requirement.

> **Version 2.3 — existing dataset policy.** Existing datasets are the default. MOTSynth is the primary existing synthetic-pedestrian candidate; Kubric/MOVi and previously shortlisted benchmarks remain available for their documented supported tasks. Do not install Blender, create new character assets, render a new dataset or expand the model stack. Use the existing data and annotations wherever suitable. Small CPU-only test fixtures are permitted solely for software correctness; they are not a new training dataset. The professor’s mandatory recognition and association requirements remain recorded, but their integrated biometric implementation is unresolved.

> **Version 2.2 amendment (retained for context).** The owner clarifies that the intended experiment is offline, using professionally prepared synthetic recordings or recordings of consenting, compensated participants. This is an owner-reported clarification, not independently verified blanket authorization. The professor’s original external-portrait recognition and body association requirements are mandatory, not optional; they remain outside the implemented scope of this handover. No claim of full assignment completion is justified. The revised default for permitted GPU experiments is Kaggle-first, with lightweight local development. Earlier local-first sections are historical where inconsistent with Section 37.

> **Read this first.** The motivating assignment concerns retrieving appearances of a reference subject in previously recorded video, including appearances that occur before an informative observation becomes available. The executable prototype specified in this document is restricted to synthetic characters, non-human objects, and controlled recordings with consenting participants selected by an operator within the recording. It does not implement arbitrary external-portrait identification or following identifiable people through public surveillance footage. An additional, strictly separate consent-based one-to-one facial verification research experiment is discussed in Section 32; it is not connected to video trajectories or identity search. That limitation is deliberate and means the controlled prototype is not identical to the public-CCTV use case originally described. The professor should be told the exact scope, not led to believe the complete biometric task has been solved. The technical choices, benchmark targets and implementation instructions below apply to the controlled prototype. Research about person search is summarized at the level needed to establish context, not as a deployment recipe.

---

## Table of contents

1. [Context and assignment](#1-context-and-assignment)
2. [Problem definition](#2-problem-definition)
3. [Requirements and project boundaries](#3-requirements-and-project-boundaries)
4. [Terminology and scientific foundations](#4-terminology-and-scientific-foundations)
5. [Research method and evidence policy](#5-research-method-and-evidence-policy)
6. [Original person-search literature](#6-original-person-search-literature)
7. [Evolution of anonymous tracking and segmentation](#7-evolution-of-anonymous-tracking-and-segmentation)
8. [New research and benchmark audit](#8-new-research-and-benchmark-audit)
9. [Technical decisions and rationale](#9-technical-decisions-and-rationale)
10. [Dataset plan](#10-dataset-plan)
11. [Custom experiment and ground truth](#11-custom-experiment-and-ground-truth)
12. [System architecture](#12-system-architecture)
13. [Video ingestion and timekeeping](#13-video-ingestion-and-timekeeping)
14. [Controlled object-tracking model interface](#14-controlled-object-tracking-model-interface)
15. [Results contract and presentation](#15-results-contract-and-presentation)
16. [Training and transfer learning](#16-training-and-transfer-learning)
17. [Local-first compute strategy](#17-local-first-compute-strategy)
18. [Cloud escalation and portability](#18-cloud-escalation-and-portability)
19. [Evaluation protocol](#19-evaluation-protocol)
20. [Performance targets and honest expectations](#20-performance-targets-and-honest-expectations)
21. [Testing and engineering quality](#21-testing-and-engineering-quality)
22. [Privacy, security and governance](#22-privacy-security-and-governance)
23. [Build roadmap and acceptance gates](#23-build-roadmap-and-acceptance-gates)
24. [Supervisor demonstration](#24-supervisor-demonstration)
25. [Instructions for the implementer](#25-instructions-for-the-implementer)
26. [Further research plan](#26-further-research-plan)
27. [Reference registry](#27-reference-registry)
28. [Open decisions and final checklist](#28-open-decisions-and-final-checklist)
29. [Execution contract and discovery gates](#29-execution-contract-and-discovery-gates)
30. [Phase 0 detailed local inventory and zero-duplication policy](#30-phase-0-detailed-local-inventory-and-zero-duplication-policy)
31. [Expanded implementation phases and release gates](#31-expanded-implementation-phases-and-release-gates)
32. [Independent facial verification and abstention research](#32-independent-facial-verification-and-abstention-research)
33. [Technical audit and requirement traceability](#33-technical-audit-and-requirement-traceability)
34. [Evaluation and submission evidence package](#34-evaluation-and-submission-evidence-package)
35. [Supplemental source registry and start notes](#35-supplemental-source-registry-and-start-notes)
36. [Verified Kaggle environment and operating contract](#36-verified-kaggle-environment-and-operating-contract)
37. [Current amendment: mandatory requirements, data permissions and Kaggle-first execution](#37-current-amendment-mandatory-requirements-data-permissions-and-kaggle-first-execution)
38. [Final dataset-first and minimal-stack decision](#38-final-dataset-first-and-minimal-stack-decision)
39. [Facial recognition literature and evaluation addendum](#39-facial-recognition-literature-and-evaluation-addendum)

---

## 1. Context and assignment

### 1.1 Why the project exists

The student approached an AI/ML professor to discuss research and practical opportunities. The professor assigned a computer-vision task. The student's objective is to deliver an impressive working result quickly and demonstrate the ability to understand modern machine learning, choose appropriate methods, implement them, and measure their real performance. The student is not primarily seeking to conduct a broad comparative study, publish a new paper, or invent an unrelated tracking reliability model.

The professor's assignment was described orally by the student. There is no formal written grading rubric, prescribed architecture, dataset, required framework, or stated prohibition on pretrained weights in the information available to this handover. Consequently, neither training from scratch nor transfer learning can be represented as a professor-mandated requirement. If a training requirement is clarified later, incorporate it explicitly without rewriting the original history.

### 1.2 Motivating example

Imagine a recording from a fixed camera lasting an hour or a day. A reference photograph identifies a subject of interest. The interesting challenge is not merely finding a clear view of a face: some frames show only the back of the subject or partial visibility. The user wants relevant frame timestamps, including the period preceding a later clear observation. The underlying research question is how visual observations across time can support retrospective retrieval.

The academic prototype preserves the temporal reasoning, timestamp retrieval and visual tracking challenge while removing arbitrary biometric identification. The operator selects a visible reference instance in a controlled clip (or uses a synthetic character reference), then requests a retrospective report. The software must show its results for earlier and later frames, distinguish missing evidence from actual absence, and avoid claiming knowledge of a real person's identity.

### 1.3 What the user has explicitly prioritized

- A completed functional project over a literature-only assignment.
- High actual performance and strong validation rather than merely impressive architecture names.
- No arbitrary restrictions to older models if newer work genuinely improves the relevant task.
- Local development and training on a laptop with NVIDIA GeForce RTX 4050 (nominal 6 GB VRAM), 24 GB system RAM, Intel Core i7 and 512 GB SSD; inspect installed resources before any download or installation.
- Cloud GPU usage as a fallback, not the starting assumption.
- No sacrifice in scientifically justified accuracy solely to fit the local machine.
- A complete Markdown handover so another reader can inspect the evidence, reproduce decisions, and discover stronger methods independently.

The student reports a 512 GB SSD and an existing ML development setup that may already contain Python, PyTorch, CUDA and other packages from previous projects. The installed versions, actual free SSD capacity, exact submission date, laptop CPU model, GPU power limit, operating system configuration, budget for cloud compute, and access to university accelerators have not been verified. These are implementation uncertainties, not invitations to make up hardware specifications or invent a deadline.

### 1.4 The order of priorities

1. Safety, authorized data, and honest communication of the prototype's scope.
2. Correctness of the required functionality within that scope.
3. Strong measured accuracy on unseen controlled material.
4. Reproducibility and evidence quality.
5. Completing a polished demonstration in the available time.
6. Local compute where practical.
7. Cost and operational simplicity.

The local GPU is a resource constraint; it is not a reason to pick a weaker model without evidence. Conversely, bigger models and cloud compute are not inherently superior. A model change requires a technical reason and measurable benefit.

## 2. Problem definition

### 2.1 Scientific motivation versus implementation target

The broad motivating problem can be called **reference-based video person search with retrospective temporal association**. This is descriptive terminology, not the name of a single standardized challenge. It overlaps with query-based video retrieval, visual object tracking, multi-object tracking, person re-identification, and video object segmentation. These tasks must not be conflated. The controlled deliverable is **retrospective reference-guided video object tracking with timestamp retrieval**.

An ordinary object detector answers what objects are present in an image and where they are. A tracker attempts to maintain a consistent anonymous object instance over time. A segmentation model predicts the spatial extent of a target. A retrieval system returns relevant observations or time intervals. A biometric identification system attempts to determine who a person is; that is not part of the executable prototype.

A useful example for the controlled experiment is a distinctive toy robot that is initially visible from behind, turns toward the camera later, passes behind a screen, and eventually exits. The user selects the robot in a middle frame. The report should identify the frames in which the robot is visibly present, show predicted masks, provide timestamps, and identify frames that were not observable or not analyzed. This reproduces the central retrospective challenge without needing to associate facial identity with a public-space recording.

### 2.2 Formal input and output

Let `V = {(I_i, p_i, q_i)}` denote a finite authorized clip, where `I_i` is the image for frame index `i`, `p_i` is its presentation timestamp as an integer, and `q_i` is a rational time base. The presentation time is `p_i * q_i` in seconds, adjusted to the explicitly recorded clip origin for relative playback.

For the controlled experiment, a prompt is a known target instance selected in an authorized frame, such as a user-drawn mask or box around a toy. The output is a sequence of observations indexed by the source frames. An observation can include a visible-region mask, derived bounding box, provenance, and a status. There is no requirement to produce an observation where the object is fully invisible, and no license to fabricate one.

The output status vocabulary should make several concepts distinct:

- `visible_prediction`: an object mask was produced in an analyzed frame; it is a prediction, not a verified fact.
- `not_visible_prediction`: the analyzed frame has no predicted visible target region.
- `uncertain`: the output is ambiguous, inconsistent, or not suitable to assert visibility.
- `not_processed`: the frame was not analyzed due to sampling, interruption or an error.
- `human_verified`: a permitted reviewer confirmed a particular observation; not automatically assigned based on a numeric model score.

A target being fully occluded is not the same as being outside the recording. Neither can be determined with certainty from a blank image region alone. Ground-truth annotations may separately record these states if the recording design or synthetic simulator provides evidence. A continuous report must not imply the target was visibly observed throughout a gap.

### 2.3 What constitutes success

A successful project accepts a supported test video, allows reference selection in the video (or a controlled synthetic fixture), analyzes earlier and later visual information, and provides a source-aligned report. It has an evaluation mode capable of using independent ground truth to measure correctness. It can complete short and longer tests without silent corruption, reports resource use, and clearly communicates uncertainty. It can reproduce a recorded experiment from a configuration, data manifest and model revision.

The system should work even if the frontend is removed. A command-line experiment that produces reproducible artifacts is a more important first milestone than a sophisticated dashboard without a functioning model.

## 3. Requirements and project boundaries

### 3.1 Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Load an authorized local video and validate metadata | Must |
| FR-02 | Select a non-human target or an anonymous consenting participant instance within the recording | Must |
| FR-03 | Analyze visual observations before and after a selected point in a controlled test | Must |
| FR-04 | Preserve source-frame timestamps and permit exact frame inspection | Must |
| FR-05 | Return visible predictions, unknown states, and processing coverage | Must |
| FR-06 | Provide timeline, playback and source-aligned masks | Must |
| FR-07 | Export predictions and metrics to documented machine-readable formats | Must |
| FR-08 | Evaluate held-out ground truth independent of model predictions | Must |
| FR-09 | Report model version, hardware, runtime, and peak memory | Must |
| FR-10 | Support cancellation and clean failure when resources are insufficient | Should |
| FR-11 | Support reruns and portable model/checkpoint references | Should |
| FR-12 | Allow deletion of source footage and derived outputs | Must |
| FR-13 | Optional human corrections for qualitative analysis, reported separately from automatic metrics | Could |

### 3.2 Nonfunctional requirements

Accuracy and reproducibility take precedence over UI features. A local result should be repeatable to documented numerical tolerances. A model upgrade must not silently alter frame indexing, output semantics, or metric definitions. The project must be inspectable without accessing an external hosted model API. Cloud runs, if necessary, should use the same experiment contract and only data approved for that environment.

The video interface should make it easy to verify predictions against the source. The UI must not label predictions as verified unless review occurred. Timecode offsets must be visibly labeled as relative to the recording. If wall-clock capture time is unavailable, the UI must not invent it.

### 3.3 Explicitly out of scope

- Unrestricted identification of real people from external photographs or public CCTV.
- Automated biometric face-to-trajectory or body-to-identity matching, gait identification, cross-camera surveillance, or building a persistent identity database. A standalone consent-based two-image verification study is distinct from these excluded functions.
- Arbitrary public recordings, scraped photographs, unknown bystanders, covert monitoring, or deployment against people without consent.
- Treating the controlled prototype as law-enforcement evidence, a security decision system, or proof of an individual's whereabouts.
- Inventing a new reliability tracker merely to make the project sound novel.
- Training a foundation model from scratch without a documented reason and feasibility approval.
- Production SaaS infrastructure, multi-tenant billing, or elaborate cloud orchestration before the ML deliverable works.

For any real-participant demonstration, a participant must have agreed to the particular collection, processing, retention and demonstration. Use an operator-selected anonymous trajectory within a continuous controlled recording rather than external reference matching. The more complex experiments involving disappearance and target recovery are to use non-human objects or generated characters. Do not expand the data source or application purpose merely because the architecture is technically capable of other tasks.

### 3.4 Definition of an honest submission

The submission must state the prototype scope, data authorization, what was trained, what was reused, what was measured, and what remains unresolved. The phrase “industry-grade” is a quality ambition, not certification. A system with excellent results on a few curated clips is not automatically ready for production use. No public surveillance capability is claimed by this specification.

## 4. Terminology and scientific foundations

| Term | Meaning | Relevance |
|---|---|---|
| Detection | Localizing instances of a category in an image | Distinguishes presence from localization |
| Segmentation | Pixel-level prediction of an object's visible region | Enables richer spatial evaluation than boxes alone |
| VOT | Visual object tracking of a specified instance | Core controlled instance-tracking task |
| VOS | Video object segmentation | Useful model family for prompted object masks |
| MOT | Tracking multiple anonymous objects | Related literature; benchmark task distinct from VOS |
| Tracklet | A temporally grouped sequence of observations | Conceptual explanation for fragmented video tracks |
| Offline processing | Entire recording available before the final output | Central to retrospective analysis |
| Online processing | Decisions based on frames observed so far | Useful contrast, not the primary requirement |
| Occlusion | Target is partly or fully hidden by another object | Core visual difficulty |
| Drift | A predicted track gradually deviates from the intended object | Error mode to inspect |
| Re-identification | Associating an entity across different observations | Background literature; biometric application excluded |
| Ground truth | Independently established reference labels | Required to quantify model performance |
| Pretrained weights | Learned parameters from a previous training run | Starting point, not evidence of project training |
| Fine-tuning | Updating some or all pretrained parameters | Conditional on genuine domain gap or academic requirement |
| Zero-shot | Applying a model without target-task fine-tuning | Must not be confused with a model never having been trained |
| J&F | Mean region similarity and contour accuracy in VOS | Not an identity retrieval accuracy measure |
| HOTA | Higher Order Tracking Accuracy | Anonymous MOT metric with detection and association aspects |
| IDF1 | Identity-consistency F1 in an anonymous tracking benchmark | Not facial identity accuracy |
| mAP | Mean average precision under a specified ranking protocol | Depends on retrieval unit and protocol |
| PTS | Presentation timestamp | Correct time alignment for decoded frames |

### 4.1 Why temporal context matters

Video observations are not independent. Nearby frames often share object appearance and geometry, while changes in pose and visibility can make an isolated frame ambiguous. An offline model is allowed to use information from the complete recording, unlike a strict causal online model. That distinction makes retrospective experiments meaningful. However, future context does not create visual evidence in an entirely unobserved interval. Visual ambiguity can remain even when the full clip is available.

### 4.2 Why model categories are not interchangeable

A detection model can have excellent bounding-box accuracy while failing to maintain a consistent instance over time. A segmentation tracker can produce accurate outlines while selecting the wrong object. A retrieval metric can reward good rankings even when temporal boundaries are inaccurate. A high IDF1 on sports videos does not imply reliable search by portrait. The relevant task, initialization condition, annotated unit, dataset split and metric must accompany every reported result.

### 4.3 Why not automatically use a GRU, LSTM or DQN?

The student has worked with sequential ML concepts before, but the presence of sequential data does not prove a recurrent network or reinforcement-learning policy is the best architecture. A GRU can model sequences, and RL can learn decision policies, but neither is required for a modern prompted video segmentation baseline. Training a new temporal model without sufficient data, time and an established benefit introduces unnecessary complexity. Use published models where they solve the controlled task, and focus on evaluation and actual implementation.

## 5. Research method and evidence policy

### 5.1 Evidence classification

Every result must carry one of these labels in project notes:

- **Primary-source confirmed:** the named paper, official project, repository, or vendor documentation supports the claim. This is not independent replication.
- **Author-reported numerical result:** a specific score reported by its authors under a named configuration and evaluation protocol.
- **Prior-discussion lead:** a citation or claim surfaced in earlier discussion but not independently confirmed for this document. Investigate before relying on it.
- **Secondary evidence:** a leaderboard aggregator, community discussion or third-party summary. Useful for discovery only.
- **Design decision:** a project choice grounded in engineering constraints, not a measured scientific result.
- **Target:** a desired outcome, not a prediction or achievement.
- **Measured result:** generated by the project on an identified dataset and configuration. None exists yet.

When a paper has both an arXiv version and conference version, use the latter for formal citation, but record the exact revision used for numerical tables. Differences between versions can be legitimate. The publication date, submission date, release date and repository update date are not interchangeable.

### 5.2 Scope of literature review

The discussion considered classic person search and anonymous tracking, recent segmentation foundation models, long-video benchmarks, offline tracking research, newer failure-recovery papers, synthetic datasets, practitioner discussions, and GPU optimization documentation. During preparation of this file, key paper landing pages, official repositories, benchmark descriptions and vendor docs were rechecked. Not every full paper or supplement was read end to end, no exhaustive internet search is possible, and social platform search coverage is incomplete. In particular, references to recent 2026 papers in earlier turns should not automatically be treated as verified performance claims.

### 5.3 How to verify a benchmark row

For each candidate numerical claim, capture the paper URL, table number, row label, dataset name and version, split, task, prompt type, supervision level, resolution, metric definition, detector or backbone where relevant, and units. Record whether it came from the peer-reviewed version, a preprint, or an updated repository. Record the access date and commit where practical. If the paper and README disagree, do not average the numbers. Explain the difference or leave the row unverified.

### 5.4 Community evidence

Reddit, X, GitHub issues and practitioner blogs are useful for discovering install problems, memory growth, practical throughput, and missing functionality. They cannot establish state of the art by themselves. A December 2026 search yielded a useful Reddit thread describing slow long-video SAM2 processing on a powerful GPU [C01]. This is anecdotal and depends on the author's implementation. No X/Twitter post was confirmed as sufficiently rigorous to determine model selection. Future implementers should not cite social media claims as model benchmark results without reproducing the exact environment.

### 5.5 Important corrections to the earlier discussion

1. The earlier 69.08 and 62.27 mAP values must not be presented as a clean chronological improvement on the same protocol. The movie-search literature contains different evaluation settings.
2. SAM2MOT's repository is labeled official and includes benchmark documentation, but the inspected directory listing contained documentation/assets and an announcement that code would be released. Do not assume that an executable implementation is available. Check actual files and releases first.
3. SENTRY's reported scores vary by model scale, baseline, task and split. Earlier claims of 87.0 J&F must be verified against an exact primary-source table before presenting them as a leaderboard result. The number is not retained as an established latest best score in this handover.
4. SAM 3.1 is newer than SAM 2.1; its release is confirmed. This fact does not by itself make it the best choice for prompted retrospective tracking of the controlled object experiment.
5. The earlier suggested 95–98% F1, 95% IDF1, 99% precision and 30 FPS are targets, not expected or achieved performance.
6. The earlier suggestion to develop a separate reliability model was rejected by the student because it was not the assigned task. Do not resurrect it as a required deliverable.

## 6. Original person-search literature

### 6.1 Huang, Liu and Lin, ECCV 2018

**Person Search in Videos with One Portrait Through Visual and Temporal Links** [P01]. This is the foundational paper closest to the problem described by the student. The paper investigates finding occurrences of a subject in long video using a portrait. Its abstract reports improvement from 42.16 mAP to 62.27 mAP. Its Cast Search in Movies dataset was described as containing approximately 127,000 tracklets from 192 movies. The paper establishes historical relevance of connecting observations across time rather than treating the task as independent frame classification.

The domain is movies, not an arbitrary hour-long public CCTV feed. Movie footage has editing, lighting and framing properties that differ from fixed-camera recordings. The experimental units are tracklets and rankings, not a per-frame visible-object classification on a controlled experiment. A 62.27 mAP score is therefore neither 62.27% frame accuracy nor an estimate of the proposed prototype's F1.

For this handover, the paper is background context. Its biometric matching and identity-propagation methods are not implementation requirements or components of the controlled system. The original dataset is not recommended for identifying real actors or constructing an identity gallery. Direct publication links are provided for understanding the research history.

### 6.2 Xia et al., ECCV 2020

**Online Multi-modal Person Search in Videos** [P02]. The authors study sequential rather than strictly offline retrieval and describe a learned policy for managing multimodal information. A reported result from the paper is 69.08 mAP (an improvement from 61.24 under the stated experiment). The exact protocol must be copied from the original table if used in any final report. This paper is not a direct demonstration that a general-purpose tracker can retrieve every occurrence of a person throughout long surveillance video.

The distinction between online and offline research is important: an online method addresses responsiveness under causal constraints; an offline method can use a complete recording. The controlled prototype is not required to process a live stream, so offline processing is acceptable. The 2020 paper is included as historical background, not as a recommendation to reproduce its biometric recognition system.

### 6.3 Face, Body, Voice, 2021

**Face, Body, Voice: Video Person-Clustering with Multiple Modalities** [P03; prior-discussion lead]. This literature investigates multimodal video clustering. It is useful as an illustration of why recognition and tracking are distinct scientific areas. It should not be used to introduce facial, vocal or body identity matching into the project. No score from this paper is used as an acceptance criterion.

### 6.4 What this literature does and does not prove

The papers establish that one-reference video retrieval is not a wholly novel research problem. They also demonstrate that different protocols and domains make comparison difficult. They do not establish a current best number for the exact user scenario, and they do not provide a valid basis for extrapolating the project's expected accuracy. The original assignment's full biometric scope is not implemented by this specification. The controlled object task has its own objective and must be evaluated on its own data.

## 7. Evolution of anonymous tracking and segmentation

### 7.1 Historical anonymous tracking approaches

Conventional tracking literature includes DeepSORT (2017), ByteTrack (2022), BoT-SORT (2022), StrongSORT (2023), Deep OC-SORT (2023), and Global Tracking Transformers (2022). These are relevant as background for anonymous multi-object association, occlusion and track fragmentation. They vary substantially in detectors, input data, learned features and assumptions. The earlier discussion considered them because they illustrate the evolution from conventional tracking to learned temporal architectures.

The project does not need to build ten tracking systems. A straightforward working baseline and one justified candidate are sufficient for a minimal evaluation. Further experiments are worthwhile only when they answer an actual implementation question. For controlled non-human object tracking, a promptable VOS model is better aligned with the selected-instance input/output than many pedestrian-specific MOT pipelines.

### 7.2 SAM 2 and SAM 2.1

Meta's SAM 2 [P04] introduced a promptable segmentation model for images and videos. The official repository includes checkpoints, inference examples, training support and the SAM 2.1 improvements. Its practical strengths for this project are a mature public implementation, general visual-object support and an established evaluation ecosystem. It is a suitable **first executable baseline** for non-human objects in authorized videos, not a biometric recognition model.

The official repository also documents Windows Subsystem for Linux as a recommended environment when installing on Windows. Compatibility should be checked for the pinned model revision, installed CUDA-capable PyTorch version and driver. SAM 2 checkpoints and core code have permissive licensing documented by Meta; datasets and all optional components must be checked separately.

### 7.3 SAM2Long

**SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree** [P05], ICCV 2025. The publication reports an average J&F gain of 3.7 points over 12 direct comparisons, with gains up to 5.3. The later arXiv abstract and project material describe 3.0 points averaged over 24 comparisons. These are different comparison summaries, not contradictions to resolve by selecting whichever sounds better. Cite the exact version and evaluation context.

The important conclusion is limited: specialized long-video segmentation can improve on a base VOS model without requiring full retraining. The next implementer should evaluate code maturity and memory usage before committing to it. This candidate applies to the controlled object experiment only. Its published gains do not support a claim about face identification, frame retrieval F1 or full-day CCTV.

### 7.4 SAM2MOT

**SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation** [P06], first circulated 2025 and accepted at AAAI 2026 according to its official repository. The authors position segmentation as central to anonymous multi-object tracking. The repository contains the following DanceTrack test result for one detector configuration: 75.8 HOTA, 83.9 IDF1, 88.5 MOTA, 72.2 AssA and 79.7 DetA. These are reported values under a particular MOT setup, not measured on the current project.

Availability is a decisive practical concern. On the recheck date the repository's file list did not demonstrate a complete runnable codebase, and its news section still stated that code would be released. A README containing commands is not proof the commands can run. Do not make SAM2MOT a critical dependency until actual release artifacts, scripts, dependencies and weights are independently confirmed. It remains useful context on the progress of anonymous segmentation-based MOT.

### 7.5 NOOUGAT

**NOOUGAT: Towards Unified Online and Offline Multi-Object Tracking** [P07], 2025 preprint and 2026 journal publication. It studies learned association in both online and offline settings. The journal abstract reports online AssA improvements of +2.3 on DanceTrack, +9.2 on SportsMOT and +5.0 on MOT20, with further offline gains. The result supports the general research observation that access to longer temporal information can improve tracking under certain protocols. It does not justify porting a pedestrian-tracking pipeline into a portrait-based surveillance application. The previously discussed SportsMOT IDF1/HOTA values should be verified against the exact paper table if included later.

### 7.6 SAM 3 and SAM 3.1

Meta's SAM 3 family [P08] extends promptable visual segmentation capabilities. Meta's 27 March 2026 release [P09] describes SAM 3.1 with shared object memory and improved multi-object efficiency. Its release documentation reports approximately sevenfold speed improvement for 128 objects on a single H100 relative to the November 2025 SAM 3 release. This is a specific hardware, workload and baseline comparison; it is not a promise for the RTX 4050 or a single-object experiment.

The official repository and model cards provide an implementation starting point. Verify the exact model license, checkpoint access requirements and hardware dependencies. The project should consider it only as a general object segmentation candidate. It is not automatically preferred solely due to its release date. A documented first-frame-mask baseline remains valuable because its task contract is simple to test.

### 7.7 SENTRY, ECCV 2026

**SENTRY: SAM2-Enhanced Neighbor-Aware and Temporally Reasoned Memory for Visual Tracking** [P10] examines stabilizing visual memory in object tracking. Its official project and code pages provide multiple configurations, benchmark results and resource comparisons. Its authors report a SAM2-L-based variant at 32.8 FPS on an A100 in their benchmark. This is a candidate for later study in the synthetic, non-human-object task if it can be reproduced. It is not a required independent tracking-reliability project.

The exact 87.0 J&F value cited in an earlier answer was not located in the text of the official project page during the final recheck. This does not prove the number is false; it means it is not suitable as a verified best score here. The next implementer must identify the primary table, version and split before citing it.

### 7.8 VIGIL, November 2026

**Evidence-Driven Failure Diagnosis and Recovery for Video Object Segmentation** [P11] is a recent research preprint dated 28 November 2026. It studies failure diagnosis and recovery in prompted object segmentation. It is interesting evidence of the field's continuing attention to failure modes. Its recency, extra components and uncertain deployment complexity make it inappropriate as a mandatory dependency for a rushed student submission. No additional reliability model is required by this assignment. The earlier reported improvement and runtime claims are not adopted here without primary-table verification.

### 7.9 Other research leads discussed previously

The earlier review also surfaced MOTIP, MOTIP2, TAQ-MOTR, OA-SORT, SAM-Deep-EIoU, SAM2Dual, MuSMem, and research on scaling frozen segmentation models. These are listed as leads for general tracking and segmentation background in the reference registry, not validated project choices. A larger chronological list is not necessarily a better literature review. Prioritize source quality, benchmark fit and reproducibility over novelty claims.

## 8. New research and benchmark audit

### 8.1 Confirmed selected published numbers

| Source | Task and protocol | Reported result | Interpretation |
|---|---|---|---|
| P01, ECCV 2018 | Cast Search in Movies, author-reported retrieval experiment | 42.16 → 62.27 mAP | Historical one-portrait research; not per-frame F1 |
| P02, ECCV 2020 | Movie retrieval, author's experiment | 61.24 → 69.08 mAP | Different evaluation setting; not clean comparison with P01 |
| P05, ICCV 2025 | Long-video VOS, conference version aggregate | +3.7 average J&F points; up to +5.3 | Within-study gain; not absolute accuracy |
| P05, arXiv revised summary | Long-video VOS, different comparison count | +3.0 average J&F points over 24 comparisons | Use version-specific citation |
| P06, official README | DanceTrack test, Grounding DINO configuration | HOTA 75.8; IDF1 83.9; MOTA 88.5; AssA 72.2; DetA 79.7 | Anonymous MOT; implementation availability unresolved |
| P07, IJCV abstract | Online anonymous MOT | AssA +2.3 / +9.2 / +5.0 on DanceTrack / SportsMOT / MOT20 | Relative gains on distinct datasets |
| P09, official release | SAM3 vs SAM3.1, 128 objects on H100 | approximately 7x speedup | Workload-specific performance claim |
| P10, official project | SAM2-L-based SENTRY variant | 32.8 FPS on A100 | Not equivalent to full local end-to-end processing |

All numbers are author-reported. The literature scan has not reproduced them. There is no result for the actual project yet.

### 8.2 Is there a definitive latest best number?

No, not for the exact original problem based on the evidence collected. The historical 69.08 mAP result is one relevant reported score, not a confirmed December 2026 world record. Modern VOS benchmark numbers answer a different task, and MOT benchmark numbers answer yet another task. Searching the newest papers is valuable, but the correct final answer is that a directly comparable latest best score has not been established. Never declare an absolute state-of-the-art result by mixing benchmark columns or using an unverified aggregator row.

For the controlled implementation, measure the actual task rather than trying to claim superiority to movie biometric search or DanceTrack. If a formal VOS benchmark is used, compare only identical prompt conditions, split and metric script. If a custom non-human-object dataset is used, label it custom. A higher custom-dataset F1 than a published mAP or J&F is not evidence of surpassing the paper.

### 8.3 What changed after the research investigation?

The earlier discussion initially suggested a stack with SAM2MOT as the main model, then SAM 3.1, then a custom reliability model, and finally SENTRY as a recent lead. This handover resolves those recommendations in a way a developer can act on: use an executable, well-documented general-purpose model as the initial controlled baseline; keep recent long-video methods as optional candidates conditional on availability and demonstrated benefit. Do not make an unverified code release or latest paper critical to project completion. Do not create an unnecessary new ML objective. This is a design decision rather than a claim that one model is universally optimal.

## 9. Technical decisions and rationale

The following records are binding for the initial controlled prototype unless the project owner explicitly changes them. They are not a prescription for a public person-search deployment.

### ADR-001 — Offline recorded-video workflow

**Decision:** Accept a finite authorized recording and produce results as an offline job.  
**Rationale:** The assignment concerns a recording already available for analysis; live latency is not a stated requirement.  
**Alternative:** Online streaming. Adds infrastructure, timing constraints and a different causal problem.  
**Evidence:** P01 and P07 establish the distinction between offline and online research; the controlled retrospective objective also directly requires earlier-frame reporting.  
**Validation:** A held-out synthetic or non-human-object recording with a middle reference selection has correct results before and after the reference.  
**Reconsideration:** Only if the professor separately requires live processing.

### ADR-002 — Use an accessible prompted segmentation baseline

**Decision:** Use the official SAM 2.1 model family as the initial executable baseline for non-human object tests.  
**Rationale:** Available code, checkpoints, documentation and established VOS metrics. It is a practical foundation model, not a biometric identity model.  
**Alternatives:** SAM2Long, SAM 3.1, SENTRY and other general VOS variants. These should not block a runnable baseline.  
**Evidence:** P04, P05, P09, P10.  
**Validation:** Reproduce an official permitted object example, then run a controlled held-out object fixture.  
**Reconsideration:** A newer candidate is available, licensed, reproducible and demonstrably superior on the same controlled validation protocol.

### ADR-003 — No mandatory custom reliability model

**Decision:** Track evaluation errors and uncertainty as ordinary project outputs; do not develop a separate reliability-learning research system.  
**Rationale:** The user corrected earlier advice: the assigned deliverable is retrospective retrieval, not a reliability tracker.  
**Validation:** Each implemented feature directly supports the required demo or its evaluation.

### ADR-004 — Transfer learning is conditional

**Decision:** Start with published weights. Train or fine-tune on permitted non-human/synthetic data only if a documented requirement or validation deficit warrants it.  
**Rationale:** The professor has not mandated training from scratch. A trained model is not inherently better than a pretrained one; empirical generalization matters.  
**Validation:** Report frozen baseline and any adapted checkpoint separately. Use disjoint training and test data.  
**Reconsideration:** Professor supplies an explicit training rubric or baseline errors demonstrate domain adaptation is necessary.

### ADR-005 — Local first, accuracy first

**Decision:** Develop, inspect data and establish resource baselines locally. Cloud is justified only by measured feasibility or deadline constraints.  
**Rationale:** RTX 4050 has limited dedicated VRAM but can support substantial experimentation.  
**Alternative:** Starting with a paid high-end cloud GPU. May be needless for the MVP.  
**Validation:** Record local memory and runtime, attempted mitigations, and reasons before escalating.  
**Reconsideration:** A preferred configuration demonstrably exceeds available memory or time budget.

### ADR-006 — Ground truth and metrics before dashboard polish

**Decision:** Build independent evaluator and simple experiment runner before the full UI.  
**Rationale:** Project credibility depends on measured correctness. A polished demo must not conceal model errors.  
**Validation:** Known fixtures produce exactly calculable precision, recall, temporal overlap and timing errors.  
**Reconsideration:** None for core ML deliverable.

### ADR-007 — Preserve source timestamps

**Decision:** Use decoder-provided PTS and time base when present, not nominal FPS alone.  
**Rationale:** Real recordings can have variable frame rate, nonzero offsets, dropped frames and reordering.  
**Evidence:** E01–E03.  
**Validation:** Constant-rate and variable-rate fixtures both have correct frame-to-time mapping.  
**Reconsideration:** When PTS is missing, a documented estimated timebase may be used, visibly labeled.

### ADR-008 — Simple local architecture

**Decision:** Start with Python CLI, local job files, PyTorch, decoder and evaluator. Add a lightweight UI after the core experiment passes.  
**Rationale:** Next.js, FastAPI, PostgreSQL, Redis, Celery and S3 are individually useful technologies but a full distributed stack adds delay without improving tracking accuracy.  
**Validation:** Another developer can run the project from a pinned environment and reproduce outputs.  
**Reconsideration:** A concrete product requirement warrants persistence or multiple workers.

### ADR-009 — Explicit authorization and deletion

**Decision:** Only process permitted controlled material, store local per-clip IDs and provide deletion.  
**Rationale:** Research convenience does not override privacy or dataset terms.  
**Validation:** Data manifest identifies provenance, permission, allowed processing and retention; no external biometric gallery, cross-camera identity store, or unknown footage source exists.

### ADR-010 — Strong claims need comparable evidence

**Decision:** A new result may be called better only if it uses the same test set and measurement protocol, or the differences are made explicit.  
**Rationale:** A model's publication date or headline metric does not establish fit for the current task.  
**Validation:** Each numerical claim has an evidence record and reproducible experiment ID.

## 10. Dataset plan

### 10.1 Selection principles

A dataset is appropriate only when its task, annotations, permitted use and domain match the planned experiment. A dataset containing many videos is not automatically useful; it may lack instance masks, time information or reliable visibility labels. Conversely, a small controlled dataset with exact ground truth can be more appropriate for a retrospective demonstration than millions of unrelated images. A publicly accessible dataset is not automatically authorized for biometric identification or redistribution. The project must respect source licenses and participant rights.

Use a staged dataset plan rather than downloading every dataset mentioned in the literature. Use suitable existing, permitted benchmark clips and annotations first. Tiny CPU-only software test fixtures are allowed; creating a new research dataset or recording new footage is not part of the current plan (Section 38). Only after identifying a real need for training should the student download larger datasets.

### 10.2 Dataset inventory

| Dataset | What it contains | Project role | Access | Caveat |
|---|---|---|---|---|
| Kubric / MOVi [D01] | Generated multi-object clips with segmentation, depth and motion-related labels | Synthetic non-human-object fixtures and optional training | https://github.com/google-research/kubric | Standard MOVi clips are short; do not call them hour-long benchmark footage |
| Custom synthetic scenes | Objects or generated characters, known instance IDs and visibility | Historical alternative; not selected | No new rendering or dataset generation | Tiny software test fixtures only |
| Custom recorded props | Independently recorded physical objects | Historical alternative; deferred | No new recordings by default | Requires separate approval |
| LVOS / LVOS v2 [D02] | Long-video object segmentation benchmark | Standardized general-object benchmark, if eligible and licensed | https://lingyihongfd.github.io/lvos.github.io/dataset.html | Follow official prompt and split protocol; restrict to permitted object experiments |
| DAVIS [D03] | Video segmentation benchmark | Small established VOS experiments | https://davischallenge.org/ | Shorter clips; not a direct retrospective retrieval test |
| SA-V [D04] | 51K diverse videos and 643K masklets (official dataset description) | Optional general-object segmentation data | https://ai.meta.com/datasets/segment-anything-video/ | Large download; check data and model licenses separately |
| MOTSynth [D05] | Synthetic urban pedestrian tracking scenes | Primary existing synthetic-pedestrian candidate for permitted anonymous segmentation and tracking | https://aimagelab-legacy.ing.unimore.it/imagelab/page.asp?IdPage=42 | Verify asset/data terms, available annotations and subset size; separate reference portraits unverified |
| DanceTrack [D06] | Multi-object tracking with similar appearance and varied movement | Context for published MOT results | https://dancetrack.github.io/ | Anonymous tracking benchmark, not a biometric dataset |
| PersonPath22 [D07] | 236 video sequences, mostly static cameras, anonymous tracking labels | Research context only, unless a separately approved anonymous MOT experiment is needed | https://amazon-science.github.io/tracking-dataset/personpath22.html | Respect participant consent and restrictions; do not use for biometric recognition |
| Long-RVOS [D08] | Long-term referring video object segmentation benchmark | Further general-object research lead | https://isee-laboratory.github.io/Long-RVOS/ | Different prompting task; benchmark results cannot be transferred directly |

No external portrait gallery or biometric identity dataset is required by the controlled tracking prototype. For the separate consent-based verification experiment, Section 32 describes participant-provided pairs and evaluation evidence; do not introduce an identity gallery or connect that experiment to video tracks. Do not scrape public photographs, social media, CCTV or movie actor identities. The CSM benchmark is historical context rather than a dataset acquisition recommendation. Prefer non-human assets licensed for the intended use, including synthetic scenes generated by the student.

### 10.3 Dataset manifest

Create a versioned manifest containing each authorized clip's ID, file hash, duration, dimensions, codec, source category, license or permission record, annotation revision, split, and allowed use. Store permission documentation separately from the experiment artifacts. The manifest should identify whether a clip is synthetic or recorded; keep actual names out of anonymous run outputs. The manifest must not contain a gallery of people's biometric information.

Example for a synthetic object clip:

```yaml
schema_version: 1
clip_id: toy_room_001
source_type: synthetic_nonhuman
video_path: fixtures/toy_room_001.mp4
sha256: COMPUTE_FROM_ACTUAL_FILE
annotation_path: fixtures/toy_room_001.labels.json
annotation_version: 1
split: test
asset_license_record: permissions/synthetic_assets.md
allowed_processing: controlled_object_segmentation
retention_class: research_fixture
prompt_type: operator_selected_object_mask
```

The `COMPUTE_FROM_ACTUAL_FILE` placeholder is intentionally not a hash. The implementer must compute it before registering the clip. A file path in this specification is an example of the proposed repository layout, not a claim that the file already exists.

### 10.4 Data acquisition order

Select a small suitable subset from the existing dataset inventory after checking permissions and availability. Use existing annotations for independent evaluation. Do not record new videos or generate a new research dataset. Tiny CPU-only unit-test fixtures remain appropriate for testing timestamp and metric arithmetic. Acquire benchmark data only when the reader and evaluator are operational. If training is required, choose only the relevant subset and record the download size and preparation cost before acquiring it. Dataset availability, URLs and usage terms must be checked at download time.

Keep training and test data isolated. Do not use benchmark test annotations, if hidden, to tune parameters. Do not use test sequences in a demonstration during development and later present them as independent tests. It is fine to have one explicitly labeled demo clip, but it must be separate from the frozen quantitative test split.

## 11. Custom experiment and ground truth

### 11.1 Why the custom test is necessary

Standard VOS benchmarks typically prescribe a particular prompt and scoring scheme. The professor's temporal requirement, as adapted to the controlled task, specifically involves a reference observation in the middle of the video and a report including earlier frames. A separate custom evaluation is necessary to measure that behavior. It should not be represented as a standardized leaderboard result. Use standard benchmark evaluation only for the corresponding benchmark task.

### 11.2 Test suite design

The core subject of difficult experiments should be a non-human object or synthetic avatar. The test suite should span the following cases. Complexity categories are predefined test labels, not model quality claims.

| Case | Setup | Expected property | Ground truth |
|---|---|---|---|
| T01 | Stationary toy on a plain surface | Stable visible predictions | Exact synthetic mask or manual label |
| T02 | Toy rotates, reference selected mid-clip | Earlier and later visible observations are evaluated | Dense instance masks |
| T03 | Object partly hidden behind a box | Predicted visible region excludes occluder | Visible-region masks |
| T04 | Object fully hidden | No claim of direct visual observation in hidden frames | Simulator visibility labels or scripted interval |
| T05 | Object leaves frame | Report does not assert visible target outside image | Presence/absence label |
| T06 | Multiple similar manufactured objects | Incorrect selections count as errors | Distinct synthetic instance IDs |
| T07 | Object viewed at different scales and lighting | Test generalization beyond demo setup | Independent recording |
| T08 | Variable frame-rate encoded clip | Source timestamps remain correct | Independent PTS reference |
| T09 | Clip with intentional decode failure | Missing frames and errors are explicitly reported | Fixture manifest |
| T10 | Long repeated or procedurally generated video | No uncontrolled memory growth or silent frame loss | Known frame count and event log |
| T11 | Target absent from part of test clip | Absence is not treated as a tracking success by itself | Negative frame labels |
| T12 | Cancellation and rerun | Partial job never masquerades as complete | Job state and output manifest |

Start with manageable durations, then extend the resource stress tests. Long clips generated by looping simple scenes are valid for resource testing only; they are not independent evidence of long-horizon visual generalization. A difficult one-minute sequence can be more informative than an hour of the same three seconds repeated.

### 11.3 Ground-truth creation

For synthetic clips, use simulator-provided instance masks and visibility metadata when available. Confirm that the renderer's object index matches the selected reference object. For physical props, annotate relevant frames with visible-region masks or boxes according to the metric. A tool such as CVAT [E04] can help with annotation. Use human review to catch annotation mistakes; automated interpolation can assist annotation, but its output is not automatically correct ground truth. An independent reviewer should check a sample of labels before the test is frozen.

Presence labels must answer a predefined question, such as “is any part of the target object visibly present in this source frame?” Do not silently switch to “would the object be there behind the obstruction?” Define the minimum visible-area rule before evaluating. The absence of a visible region is not a license to infer hidden physical state. For real-participant examples, keep annotations anonymous, use short continuous authorized sequences, and limit the demonstration to the agreed purpose.

### 11.4 Split policy

Split by recording, scene, and object asset family, not by randomly shuffling frames. Adjacent frames are highly correlated. A random frame split can yield excellent scores through leakage while revealing little about generalization. If the student fine-tunes, maintain training, validation and untouched test manifests. In small datasets, use recording-level separation and report how many independent clips are present. Keep generated variants of the same scene or asset in the same partition when they could otherwise leak visual information.

Choose the development subset first and freeze the final test before model selection. Validation data may be used to decide whether a configuration is acceptable. If the test is inspected to select parameters, it is no longer an untouched test. Create a new independent split before reporting final generalization.

### 11.5 Annotation quality control

For every clip, confirm video hash and frame mapping; review beginning and end, abrupt changes, visibility transitions, and ambiguous frames. Record annotation origin and whether masks are exact synthetic labels or human estimates. Distinguish ignored frames from negative frames. Ignored frames must have an explicit rationale; the number excluded must be reported. Keep source frames immutable after annotations are created. If a video is transcoded for playback, maintain the mapping to the source instead of silently reusing indices.

### 11.6 Proposed scale and scheduling

The exact number of independent clips depends on time and annotation budget. A practical first target is a small development collection with at least one fixture per required case, plus an independent held-out collection of multiple recordings. This is an engineering planning suggestion, not a statistical claim that a specific sample size guarantees accuracy. Report the number of clips, frames, positive frames, negative frames and excluded frames. For a professor demonstration, quality of labels and diversity of cases are more important than claiming a huge training dataset without evidence.

## 12. System architecture

### 12.1 Minimal viable architecture

```text
Authorized synthetic / non-human object clip
        |
        v
Input validation + source time metadata
        |
        v
Local experiment job + operator-selected reference instance
        |
        v
General-purpose prompted video object segmentation adapter
        |
        v
Source-aligned observation records and optional mask files
        |
        +----> Independent ground-truth evaluator (test mode)
        |
        +----> Local timeline, playback, and export viewer
```

This architecture intentionally has no facial recognition module, external identity matching, biometric embedding store or cross-recording person-search index. For the more complex retrospective trials, use non-human objects or synthetic avatars. The anonymous consenting participant demonstration, if approved, remains within a continuous manually selected clip and is not an identity lookup service.

### 12.2 Suggested repository layout

```text
retro-video-lab/
  README.md
  MASTER_RESEARCH_AND_IMPLEMENTATION_SPEC.md
  configs/
    base.yaml
    local.yaml
    benchmark.yaml
  src/
    ingest/
    timebase/
    model_adapter/
    jobs/
    output/
    evaluation/
    cli/
  tests/
    unit/
    fixtures/
    integration/
  manifests/
  experiments/
    README.md
  artifacts/                 # generated, excluded from Git
  data/                      # authorized data, excluded from Git
  weights/                   # downloaded checkpoints, excluded from Git
  ui/                        # optional, only after the CLI works
  requirements-lock.txt
  .gitignore
```

The implementation should avoid complex distributed infrastructure initially. Use a local Python process for experiments. An optional FastAPI service may launch controlled jobs, while a minimal frontend can display the source recording and results. If a database is useful, use SQLite or JSON/CSV manifests for a single-user prototype. Introduce PostgreSQL, object storage or message queues only if a real requirement arises and the added failure modes can be tested.

### 12.3 Component responsibilities

**Ingestion:** validate input, obtain metadata, ensure a permitted clip exists, build a source frame index, detect unsupported formats and corrupt data. No network discovery or automatic recording acquisition.

**Job orchestration:** manage state, configuration, progress and artifacts. Stop and record a reason on failure. Distinguish cancellation, retry and completion. Avoid processing multiple GPU-heavy jobs simultaneously on the laptop unless profiling proves safe.

**Model adapter:** expose a stable interface for the selected general-object segmentation library. The model is not the rest of the application. Keep upstream code, dependency versions and preprocessing choices identifiable. Do not modify evaluation behavior inside this adapter.

**Output normalization:** translate library outputs into source-aligned masks, bounding boxes and explicit observation states. A mask produced by the model is a prediction; an empty mask is not a verified real-world event.

**Evaluation:** compare frozen predictions with independent labels, compute metrics, produce summaries and errors. No access to validation/test labels from inference logic. Evaluation must not modify predictions.

**Viewer:** present the results, source timestamps, masks, and run provenance. Display prediction and verified status separately. Provide a way to inspect and delete a run.

### 12.4 Job lifecycle

Use explicit states: `created`, `validated`, `running`, `completed`, `failed`, `cancelled`. A job can enter `completed` only after artifact checks and all required stages succeed. A failed job can retain its diagnostic log if data retention allows, but partial predictions cannot be served as a successful report. If a run resumes, verify video and configuration hashes; otherwise create a new run.

Treat configuration as immutable for a given run. Changing model revision, dtype, video input, prompt frame or output semantics produces a different run ID. This makes bugs easier to diagnose and results easier to reproduce. Do not introduce hidden changes in notebook cells that cannot be recovered later.

## 13. Video ingestion and timekeeping

### 13.1 Why timestamps are a technical requirement

Returning a frame number is not sufficient when the user wants to navigate a recording. The time associated with a frame depends on the container and decoder. A video may have a nominal 30 FPS while using variable presentation intervals; a frame may be reordered internally by a codec. Presentation timestamps (PTS) describe when decoded frames are presented, whereas decode timestamps describe decoding order. Use the appropriate source data [E01–E03].

For constant-rate videos with a zero origin, an estimate `frame_index / fps` can be useful, but it is not universally exact. It should not override available PTS. Preserve raw timestamp and time-base values so the evaluator can independently check conversion. Use rational arithmetic or a documented integer time unit to avoid cumulative rounding errors.

### 13.2 Metadata contract

Capture at least the file hash, container format, selected stream, stream time base, first and last valid presentation timestamp, nominal frame-rate fields, actual decoded frame count, dimensions, and relevant decode warnings. Record original video rotation metadata and any applied display transform. If the source includes a wall-clock capture time, treat that as separate metadata and verify its provenance; do not derive it from the file modification time.

When the actual decoded frames differ from metadata estimates, report both and explain which is authoritative for evaluation. Never silently pad or duplicate frames to make the total match an advertised duration. If timestamp data is missing or inconsistent, use a documented fallback with an `estimated` flag and exclude unsupported claims of exact frame alignment.

### 13.3 Time-index representation

A useful internal representation has fields `frame_index`, `pts`, `time_base_num`, `time_base_den`, `relative_time_us`, and `timestamp_quality`. The clip origin must be chosen consistently. Relative time should normally be based on the first valid presented frame. Keep the exact rational form in the original record; a displayed clock string is a convenience, not the only stored representation.

Example: for a frame with PTS 90090 in a 1/90000-second time base, the timestamp is 1.001 seconds before any origin adjustment. For a nonzero clip origin, subtract the chosen origin using the same units. If a clip has timestamp gaps, retain them. The player should not imply that frame duration is uniform when it is not.

### 13.4 Validation

Build known fixtures for zero-origin constant frame rate, nonzero start time, variable frame rate, rotation metadata, corrupt or truncated input, and multiple video streams. Validate the timeline against decoder output and independent `ffprobe` inspection. Verify that the selected source frame remains correct after playback transcoding. Test start and end boundaries separately to catch off-by-one errors. Treat a segment end as exclusive in programmatic representations unless a schema explicitly states otherwise.

## 14. Controlled object-tracking model interface

### 14.1 Model selection for the first implementation

Begin with the publicly documented general-purpose SAM 2.1 workflow on a non-human object. Use official source documentation and an allowed example to verify installation and output format before writing a custom integration. This decision favors reproducibility and does not assume SAM 2.1 is the strongest published architecture. Checkpoint scale selection is initially a feasibility experiment; the final model should be selected on controlled validation quality and resource measurements, not convenience alone.

For more recent general-object VOS research, SAM2Long, SAM 3.1 and SENTRY are candidate upgrades. A candidate can replace the baseline if it supports the required authorized object experiment, the code and weights are actually available, the license permits the intended usage, and its measured benefit justifies integration effort. In particular, the newer candidate's input prompt convention must match the task: a text-class prompt, a first-frame mask, and an arbitrary reference image are not equivalent interfaces.

### 14.2 Adapter expectations

Define an internal interface with operations for loading a pinned checkpoint, preparing an authorized clip, accepting an operator-provided object annotation, executing a controlled run, and emitting normalized prediction records. Exact method names are an implementation choice. The adapter must expose its supported inputs, selected device, model revision and any preprocessing configuration. It must reject unsupported inputs instead of silently substituting a different task.

For the synthetic-object test, include both an ordinary reference-at-start example and a middle-reference retrospective example using supported library functionality. Official SAM 2 documentation and code describe temporal propagation, including reverse ordering for general VOS [P04]. Do not reinterpret this general-purpose object interface as a method for automatically recognizing or retrospectively matching real people across surveillance recordings. If a supported input does not satisfy a synthetic-object test, record the gap honestly rather than implementing biometric matching as a workaround.

### 14.3 Output semantics and scope of automatic inference

A visible object mask is a spatial estimate from the chosen model. It can be wrong even when its shape looks plausible. Derive boxes consistently if needed, and do not report object identity based solely on a tracker label. For evaluation, the selected synthetic target ID comes from the test specification, and independent annotations determine which object is correct. The model's internal ID is only a temporary label for the run.

For real-participant examples, no external person query, portrait upload, identity gallery, persistent identifiers or biometric similarity module should be introduced. If the experiment requires a manual annotation, report it explicitly. A result assisted by corrections should be evaluated separately from fully automatic predictions, with the same data and documented amount of human input.

### 14.4 Why use one baseline and not a massive comparison study?

The assignment is urgent. One runnable baseline and a targeted improvement check are enough to make an evidence-based decision. The student should not spend the entire project reproducing ten unrelated methods. An experiment is justified when it answers whether a candidate improves the defined controlled task, fits hardware, or satisfies an explicit assignment requirement. If it fails, retain the baseline and document the failure. If it succeeds, report the measured improvement and limitations. This is practical validation, not a requirement to conduct a publication-grade comparative study.

## 15. Results contract and presentation

### 15.1 Example result format

The following is an illustrative data contract for synthetic non-human objects. The values are invented for schema design and are not experimental results.

```json
{
  "schema_version": 1,
  "run_id": "example-run-not-measured",
  "clip_id": "toy_room_001",
  "scope": "synthetic_nonhuman_object",
  "reference": {"frame_index": 150, "type": "manual_mask"},
  "timestamp_origin": "first_presented_frame",
  "model_revision": "TO_BE_PINNED",
  "status": "completed",
  "observations": [
    {
      "frame_index": 30,
      "relative_time_us": 1000000,
      "timestamp_quality": "pts",
      "status": "visible_prediction",
      "mask_file": "masks/000030.png",
      "reviewed": false
    },
    {
      "frame_index": 31,
      "relative_time_us": 1033333,
      "timestamp_quality": "pts",
      "status": "uncertain",
      "reviewed": false
    }
  ],
  "evaluation": null
}
```

A production-sized record should store observations in a streaming-friendly format, not require the entire video and all results to be serialized into a single memory-resident object. JSON Lines or CSV with references to compressed mask files can be sufficient. A completed manifest should state where associated artifacts live and how many frames were processed. Model confidence fields, if available, must be labeled as model scores unless calibrated to a specific statistical meaning.

### 15.2 Timeline behavior

Present relative playback time, source frame ID, coverage and result status. The interface can group consecutive predictions into intervals for readability, but must not bridge an unknown gap and then describe the merged span as fully visible. Keep underlying frame-level records available for inspection. A click on a time interval should navigate to the corresponding part of the source clip using the verified time mapping. If browser seeking is approximate, the UI should disclose it and provide exact decoded-frame inspection for evaluation.

### 15.3 Export behavior

Export a results manifest, prediction records, metrics summary, run configuration, and optionally an annotated preview. Do not export private raw footage by default or include sensitive information in filenames or logs. The preview must visibly indicate predictions rather than confirmed facts. For a synthetic demonstration, include provenance of generated assets. Any human correction must be logged as a distinct operation and not quietly overwrite automatic results.

### 15.4 What is essential in the frontend?

The first usable viewer requires a video player, reference annotation for an authorized clip, run status, a source-aligned timeline, and a metrics panel for labeled experiments. An advanced frontend is not necessary to prove the core functionality. Keep error details accessible instead of displaying an indefinite spinner. Avoid fake accuracy numbers in design placeholders; if illustrative UI data is used, label it prominently as demo data and remove it from the measured-results view.

## 16. Training and transfer learning

### 16.1 Professor's requirement is not yet known

The professor assigned a problem, not an explicit training methodology in the student's description. The project should not claim a training-from-scratch requirement. Pretrained models are valid tools for experimental computer vision. If the professor expects custom training, that can be fulfilled through a well-defined, permitted general-object segmentation fine-tuning experiment with documented data and evaluation. Reusing an existing checkpoint and fine-tuning it are distinct claims; describe them correctly.

### 16.2 Training decision tree

1. Does a working published checkpoint satisfy the controlled task sufficiently? If yes, establish its measured baseline and prioritize the deliverable.
2. Does the professor explicitly require learning parameters? If yes, define the exact permitted learning task and amount of adaptation, then choose training data accordingly.
3. Is there a clear domain mismatch in the controlled object validation set? If yes, investigate whether adapting the model could improve that mismatch without damaging generalization.
4. Is suitable authorized training data available with independent validation and test splits? If not, do not train blindly.
5. Does the preferred training configuration fit the laptop? Profile before deciding on cloud compute.
6. Is the adapted model better on the predefined validation protocol? If not, retain the original checkpoint rather than declaring success based on lower training loss.

### 16.3 Experiment reproducibility

When training on non-human object data, record dataset manifest hashes, checkpoint lineage, architecture, trainable parameter count, optimizer configuration, batch size and accumulation, training steps, learning-rate schedule, augmentation, random seeds, precision, hardware and software versions. Record both training and validation loss and the relevant validation task metrics. Maintain an untouched final test set. If comparing two checkpoints, keep the evaluation inputs and scripts unchanged.

Do not invent a loss function merely because the project involves ML. Use the upstream model's documented training objective if adapting an existing VOS model. If the student creates a smaller generic object-segmentation learning exercise, define its prediction target and evaluate that target clearly. Do not present it as a trained person recognition model. Full training of a large foundation model is likely impractical on the available hardware and not justified by the assignment as stated.

### 16.4 Checkpoint and dataset hygiene

Use trusted upstream model artifacts and pin revisions. Download weights from official channels, verify licenses, and verify checksums where provided. Prefer safe weight serialization formats or trusted code paths; never load arbitrary untrusted serialized code. Record both base and adapted checkpoint hashes. Keep large data, model weights, optimizer state and output artifacts outside Git. A reproducible repository can provide manifest and fetch instructions without redistributing material the project does not own.

## 17. Local-first compute strategy

### 17.1 Known hardware

| Component | Known fact | Engineering implication |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4050 laptop-class GPU | CUDA-capable; confirm exact model on machine |
| Dedicated VRAM | 6 GB per NVIDIA official laptop spec [H01] | Primary expected GPU-memory constraint |
| System RAM | 24 GB, user-reported | Useful for CPU data preparation; not interchangeable with VRAM |
| CPU | Intel Core i7, user-reported | Exact generation/core count unknown; measure decoding and preprocessing |
| Storage | 512 GB SSD, user-reported nominal capacity | Measure usable free space; existing OS, apps and caches occupy capacity |
| OS and driver | Not confirmed for execution environment | Check native/WSL compatibility and CUDA support |

A 6 GB GPU does not mean the application has six gigabytes available. Display use, drivers, other applications, CUDA context and allocator overhead consume resources. GPU power limits and thermals also vary between laptops. Do not infer performance from a desktop RTX 4050-like device, a desktop 4090, or a data-center benchmark. The RTX 4050's nominal memory capacity is a planning fact, not a measured model requirement.

### 17.2 Inventory and environment capture

Before training or inference, collect the GPU name, driver version, total and free memory, PyTorch version, CUDA build, OS details and available disk space. `nvidia-smi` and PyTorch's CUDA inspection functions are appropriate tools [H02]. The current upstream documentation, not this handover, is authoritative for package compatibility. Pin versions after a successful environment smoke test. If running Windows, investigate WSL2 support for the chosen library where upstream recommends it [P04]. Do not mix incompatible Torch and CUDA extensions or downgrade drivers blindly.

Useful checks for a generic PyTorch environment:

```bash
nvidia-smi
python --version
python -m pip freeze
ffprobe -version
```

```python
import torch
print("Torch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print("Free / total bytes:", free, total)
```

These commands describe hardware and software capability, not model performance. Run them in the same environment used for the actual experiment. Preserve a machine-readable inventory alongside the experiment configuration.

### 17.3 Local workload prioritization

| Workload | Initial local assessment | Decision rule |
|---|---|---|
| Repository and environment setup | Expected feasible | Complete locally |
| Metadata and timestamp processing | Expected feasible | Benchmark CPU decode |
| Synthetic fixture generation | Depends on renderer and assets | Start with simple scenes |
| Annotation and evaluation | Expected feasible | Keep data streaming |
| General VOS inference | Model and clip dependent | Measure with authorized short fixture |
| Optional fine-tuning | Uncertain for 6 GB VRAM | Profile one training step and representative workload |
| Full foundation-model training | Impractical in normal student constraints | Do not plan without extraordinary resources and explicit requirement |

### 17.4 Memory accounting

Training memory includes model parameters, gradients, optimizer state, activations, temporary kernel workspaces, inputs, and allocator overhead. For example, 100 million parameters stored as FP32 require about 400 million bytes (approximately 381 MiB) for parameters alone. FP32 gradients of the same size add another 381 MiB. Two FP32 optimizer moment tensors would add about 763 MiB, before activations and everything else. Actual frameworks may use different optimizer representations, master weights or sharding. This calculation explains why checkpoint file size is not a valid training-memory estimate.

Inference omits gradients and optimizer state, but video-model working memory, decoded frames, outputs and caches can still be substantial. A model that fits one image is not necessarily feasible for a long recording. Measure both GPU peak allocated and reserved memory and system RAM across a representative authorized object workload. Compare with `nvidia-smi` because the PyTorch allocator does not necessarily account for allocations by other libraries or processes.

Raw uncompressed 1920 × 1080 RGB video at 30 FPS produces approximately 186.6 MB/s of image bytes. That is roughly 672 GB for one hour and 16.1 TB for 24 hours, before metadata and intermediate arrays. A single frame stored as float32 RGB takes four times the uint8 representation. These are raw-storage calculations, not typical compressed video file sizes. Do not attempt to hold an entire hour of raw decoded frames in 24 GB RAM. Design the data reader to avoid unnecessary retention, and monitor temporary storage.

### 17.5 Accuracy-preserving optimization candidates

| Technique | What it changes | Potential concern |
|---|---|---|
| Inference mode for evaluation | Avoids unnecessary autograd | Do not use where gradients are required |
| Mixed precision [H03] | Lower precision for selected operations | Numerical differences; validate results |
| Activation checkpointing [H04] | Trades recomputation for memory | Slower training; verify compatibility |
| Gradient accumulation | Effective batch across microbatches | Not identical for all batch-dependent operations |
| CPU offloading where supported | Moves selected state outside GPU | Throughput and host RAM cost |
| Lazy data loading | Limits decoded data retained in memory | Disk/decoder overhead |
| Avoid unused artifact retention | Reduces output/storage cost | Preserve required evidence and metrics |
| Model compilation when supported | May improve runtime | Compile time and compatibility; measure separately |

Apply these only to permitted general-object experiments and test whether output quality and correctness remain acceptable. Do not equate memory optimization with guaranteed accuracy preservation. Lowering input resolution, reducing model capacity or dropping frames can change quality and coverage. Treat those as experimental compromises rather than invisible optimizations. If the accuracy-first configuration is demonstrably necessary and local hardware cannot support it, the right choice may be external compute rather than degraded results.

### 17.6 Profiling protocol

Use a small authorized clip first, then longer and more representative non-human-object clips. Capture end-to-end wall time, decode time, model time, output serialization time, peak GPU memory, peak process RAM, and output count. Warm up the GPU where relevant and synchronize before measuring device operations. Report cold-start separately from steady-state throughput. Observe resource growth across duration; do not extrapolate a one-frame peak to a full-day experiment without evidence. Record power and temperature if relevant to sustained laptop performance.

A model benchmark's FPS may exclude decoding, transfers, output writing, compilation or rendering. For the project, define end-to-end FPS as successfully analyzed source frames divided by elapsed job time, with setup inclusion explicitly specified. A secondary inference-only FPS can help diagnose bottlenecks but must be labeled separately.

### 17.7 Example throughput arithmetic

At 30 FPS, one minute contains 1,800 frames, ten minutes 18,000 frames, one hour 108,000 frames, and one day 2,592,000 frames. Actual counts depend on the source. The following is idealized time at constant end-to-end analysis rates; it is not a prediction for the laptop or any model.

| Analysis rate | 10 min clip | 1 hour clip | 24 hour clip |
|---:|---:|---:|---:|
| 5 FPS | 60 min | 6 hours | 144 hours |
| 10 FPS | 30 min | 3 hours | 72 hours |
| 20 FPS | 15 min | 1.5 hours | 36 hours |
| 30 FPS | 10 min | 1 hour | 24 hours |
| 60 FPS | 5 min | 0.5 hours | 12 hours |

These values assume every source frame is analyzed once at the stated aggregate rate and exclude additional overhead not included in that rate. A real full-day test may have different I/O, model state and storage constraints. Long-duration stress testing in this project must use synthetic non-human clips, not public surveillance footage.

## 18. Cloud escalation and portability

### 18.1 Decision hierarchy

**Version 2.1 update:** Kaggle dual T4 access, 30 weekly quota hours and the existing CLI setup have been verified/reported by the owner; it is the first free external fallback after local development. See Section 36 for exact notebook, evidence, limitations and mandatory approval-before-push workflow. No external run is automatically authorized. Other free and paid providers remain conditional.

The default is local development and training where feasible. Before purchasing resources, investigate laboratory or university GPU access, and whether eligible free educational compute is available under its terms. Cloud platform quotas, GPU types, prices and data-handling conditions change over time. Do not promise a particular free GPU or cite stale rates as current. If cloud is necessary, compare current providers based on actual VRAM need, software support, data rules, costs and availability rather than brand preference.

Typical GPU memory classes that may be useful to investigate include 24 GB consumer/workstation configurations (such as RTX 3090/4090 desktop), 48 GB configurations (such as L40S), and higher-memory data-center configurations (such as particular A100 or H100 variants). Exact device memory varies by SKU; verify the specific instance. These are illustrative capacity tiers, not a prescription to rent an H100.

### 18.2 Escalation gate

Create a written resource decision before an external run:

- Which controlled experiment or required training workload cannot be completed locally?
- What local device and available memory were measured?
- Which configuration was tested and what failure or unacceptable runtime occurred?
- Were reasonable memory-preserving techniques attempted or ruled out with evidence?
- Is there a measured or scientifically justified reason to retain the higher-capacity configuration?
- What GPU memory class is required and what uncertainty remains?
- What is the estimated duration and maximum permitted spend?
- Is the dataset explicitly approved for that environment?
- Can the experiment be stopped and resumed without losing results?
- Has the project owner approved any cost or external data transfer?

A local OOM alone does not prove that cloud compute improves accuracy. It proves a specific configuration was infeasible under that local environment. Conversely, if the project needs a configuration that cannot run locally without a material, measured accuracy loss, cloud is an appropriate second priority. Do not reduce task quality just to maintain a local-only claim.

### 18.3 Training-cost worksheet

For planning, estimate `cost = billable GPU hours × hourly rate + storage + transfer + taxes/fees`, using current provider terms. Include setup time, failed attempts, idle periods and checkpoint writing. Do not run an open-ended job. Set an explicit stop criterion, a cost budget approved by the owner and checkpoint intervals appropriate to the general-object training exercise. Distinguish a provider's advertised hourly rate from actual billed cost.

Illustration only: a job taking 6 billable hours at a hypothetical ₹100 per hour would have ₹600 GPU compute cost, excluding storage and all additional fees. This is arithmetic, not a cloud price quote. Obtain current prices and approval before any purchase.

### 18.4 Portability

Keep code, environment lock, experiment configuration, dataset manifest and authorized checkpoints independent of machine-specific paths. Use a configurable data directory and device selection. Preserve checkpoint lineage and logs on both local and external runs. At completion, download the permitted experiment artifacts and verify checksums. Terminate paid instances and remove unneeded storage according to policy. For this specification, cloud experiments should use synthetic or non-human-object data. Do not transfer real participant recordings or biometric material to an external provider.

### 18.5 Cloud is not required for the first milestone

Do not delay the CLI, evaluator, metadata reader or viewer until cloud access is arranged. These components can be developed using tiny local fixtures. The baseline should produce at least one reproducible local controlled result where feasible. If the preferred model cannot run at all locally, the same runner can still be tested against deterministic fixture predictions without pretending those predictions are actual ML output. Keep fixture-mode results separate from model-mode results.

## 19. Evaluation protocol

### 19.1 Evaluation is part of the product, not an optional research project

The user's primary ambition is a working project with compelling numbers. It is impossible to produce credible numbers without a specified task, ground truth and measurement protocol. This section is designed to answer “what did we actually build, and how well does it work?” rather than impose an extensive comparative research study. The evaluation must be executable independently of the model and UI. A report should be regenerable from frozen prediction files and the corresponding authorized labels.

Use three separate classes of results: (1) functional correctness on deterministic engineering fixtures, (2) automatic model performance on held-out synthetic/non-human-object recordings, and (3) resource feasibility on the chosen hardware. If an official general VOS benchmark is used, present its results as a fourth, separately labeled category. A hand-corrected demonstration is a qualitative result and must not be pooled with automatic results.

### 19.2 Primary metric: frame-level visible-target retrieval

For the controlled object test, let the ground-truth positive set `G` contain source frame IDs in which the selected object meets the predefined visible-region criterion. Let `R` contain frame IDs classified as visible by the automatic system. Define:

- `TP = |G ∩ R|`: correctly returned frames.
- `FP = |R \ G|`: returned frames that should not have been returned.
- `FN = |G \ R|`: ground-truth visible frames not returned.
- `TN`: evaluated negative frames correctly not returned.

The frame-level definitions are:

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * TP / (2 * TP + FP + FN)
```

These numbers concern visibility predictions for a specified synthetic/non-human-object test. They are not biometric identity metrics. A predicted mask for the wrong object in a frame containing the correct object can still yield a presence-level true positive if only the frame-level binary prediction is evaluated. This is a known limitation of presence F1. Spatial metrics and wrong-object error inspection are therefore essential companions. Do not use binary presence F1 alone as evidence that the model selected the correct object.

Define how to handle empty denominators before running evaluation. If no positives exist in a clip, recall may be undefined. If no positive predictions exist, precision may be undefined. Report undefined values explicitly rather than silently assigning 100%. Include the counts and the convention used when aggregating clips.

### 19.3 Unknown and incomplete frames

A system that avoids making predictions on hard frames can artificially raise precision. Report coverage separately:

```text
coverage = number of evaluated frames with a definite prediction
           / number of eligible ground-truth frames
```

For the primary retrieval evaluation, an unreturned positive frame counts as a missed relevant frame regardless of whether its prediction is negative, uncertain or absent, unless the evaluation protocol excluded that frame in advance. Report unknown rates and decode failures separately. Do not remove difficult frames after looking at model results. A secondary selective-performance analysis may report accuracy on answered cases, but it must accompany overall coverage and cannot replace the primary result.

### 19.4 Spatial correctness: IoU and J&F

For visible-region masks `M_pred` and `M_gt`, the intersection-over-union (IoU) is:

```text
IoU = area(M_pred ∩ M_gt) / area(M_pred ∪ M_gt)
```

Region similarity `J` in VOS uses the Jaccard measure. Boundary `F` evaluates contour correspondence with a specified tolerance. Their mean, often called `J&F`, is commonly reported by VOS benchmarks. Use the official evaluation implementation for the benchmark rather than an ad hoc approximation. A shape overlap measure does not determine biometric identity. The project uses it to check that the predicted region corresponds to the selected non-human object.

For custom data, report mean IoU on visible frames with an explicit convention for missing masks and empty frames. Report how many masks were available. Consider a histogram or per-clip summary, because an average can hide failures concentrated in occlusion or scale-change scenarios. Annotated bounding boxes alone cannot produce a genuine segmentation J&F score. Use the appropriate metric for the available labels.

### 19.5 Retrospective subset reporting

The distinctive temporal requirement should be tested directly. In the synthetic or non-human-object trial, define a reference-frame index `k`. Report ordinary metrics for the entire test and the separate subsets with indices before `k` and after `k`. The reference frame itself should be reported or excluded according to a predefined protocol; it is manually prompted and would otherwise inflate automatic results. The definition is an engineering subdivision of existing metrics, not a new state-of-the-art benchmark.

A useful report contains positive and negative counts, F1 and coverage in each subset. For example, if a synthetic video contains 600 eligible positive frames before a manually selected reference, and 570 are correctly returned, the earlier-subset recall is 95%. If false positives are present, they must also be counted to calculate earlier-subset precision and F1. This is a toy numerical illustration, not a prediction of the project's performance.

For approved anonymous human demonstrations, report only results of the continuous manually selected clip within the authorized scope. Do not use the evaluation protocol to develop or optimize real-person biometric retrieval or claim recovery of an identity across recordings.

### 19.6 Interval and timestamp correctness

Frame-level results must remain traceable to the source clip. For temporal intervals with independent ground truth, temporal IoU is the duration of the intersection divided by the duration of the union. Compute time durations using the actual presentation timestamps or the benchmark convention, not a nominal FPS assumption for variable-rate footage. Document whether intervals are half-open or closed. Half-open `[start, end)` intervals are convenient for avoiding duplicate boundary frames.

Report start/end error for matched predicted intervals using a fixed, predeclared evaluation convention. If interval matching is ambiguous, report the convention rather than choosing whichever produces the best score. In a simple engineering fixture with known events, compare the output frame ID and relative time directly against the fixture manifest.

Timestamp accuracy has two aspects. The first is whether the reported time for a chosen source frame is correct. That is primarily an engineering property and can be verified independently of ML. The second is whether the model chooses the correct beginning and end of an event. That is a prediction-quality issue. A system may have exact timestamps for incorrectly predicted events; the two metrics must not be merged into one accuracy claim.

### 19.7 Anonymous multi-object tracking metrics as background

If a permitted non-human MOT evaluation is added later, HOTA, IDF1, DetA and AssA are established metrics [P12]. HOTA balances detection and association performance over localization thresholds. IDF1 evaluates consistency of assigned anonymous track identities under a defined association protocol. Use TrackEval [E05] rather than reimplementing complicated benchmark matching unless necessary. The present selected-instance VOS MVP does not require an MOT leaderboard result.

A score of 83.9 IDF1 on DanceTrack is not the same as 83.9% accuracy on the controlled object test. MOTA may penalize missed detections, false positives and switches differently from HOTA. Always report benchmark context. Do not choose whichever metric looks numerically highest as the headline without explaining what it means.

### 19.8 Macro and micro aggregation

For frame presence metrics, micro aggregation sums TP, FP and FN across all eligible test frames before computing the score. This gives more weight to long clips. Macro aggregation computes a score per clip and averages across eligible clips under a stated convention. Macro aggregation can reveal failures on shorter clips that a long easy clip might obscure. Report both where feasible, along with the number of clips and the weighting scheme. For VOS benchmarks, use the official aggregation procedure.

Frames in a video are correlated, so a large frame count is not equivalent to a large number of independent experiments. If estimating uncertainty intervals for custom results, prefer a recording-level bootstrap when sufficient independent recordings exist, and state the resampling method and limitations. Do not imply a narrow confidence interval solely because one long recording contains many frames. A small independent dataset may not support reliable inference about broader deployment conditions.

### 19.9 Worked arithmetic example

Suppose an artificial evaluation fixture has 10,000 positive frames, and an algorithm returns 9,700 correct positive frames along with 98 negative frames incorrectly labeled positive. The confusion counts are TP=9,700, FP=98 and FN=300. Precision is approximately 99.0%, recall is 97.0%, and F1 is approximately 98.0%.

This example was used in the earlier discussion to illustrate the metrics. It is not a model run, expected accuracy, confidence interval or result achieved by the student. It deliberately omits TN because TN does not enter the positive-class F1 formula; an actual report must include TN when reporting overall classification accuracy or specificity. A 98% F1 on a generated easy fixture does not establish the same score on real footage, and it does not establish any identity-recognition capability.

### 19.10 Evaluator sanity checks

Before evaluating a real model, construct small deterministic fixtures with known TP, FP, FN, TN and uncertain counts. Include perfect prediction, all-positive prediction, all-negative prediction, wrong-object masks, duplicate frame IDs, missing frames, invalid masks, empty ground-truth sets, and mismatched video hashes. Check that the evaluator rejects inconsistent inputs. Verify that the metric implementation produces exact expected values on hand-calculated examples. For benchmark metrics, compare the official evaluator output on its example data. Preserve these tests in CI.

### 19.11 Run reporting template

Each experiment should have a summary similar to the following. All `null` and `TBD` fields are intentionally unmeasured.

```yaml
experiment_id: TBD
purpose: controlled_object_retroactive_test
commit: TBD
model_family: TBD
model_checkpoint_sha256: TBD
dataset_manifest_sha256: TBD
split: test
reference_protocol: predefined_middle_frame_object_annotation
num_independent_clips: null
eligible_frames: null
processed_frames: null
excluded_frames: null
coverage: null
tp: null
fp: null
fn: null
tn: null
precision: null
recall: null
f1_micro: null
f1_macro: null
mean_iou: null
before_reference_metrics: null
after_reference_metrics: null
wall_time_seconds: null
end_to_end_fps: null
peak_gpu_allocated_bytes: null
peak_gpu_reserved_bytes: null
peak_process_ram_bytes: null
human_assisted: false
limitations: []
```

Populate these fields from the actual experiment. Do not accept a results file created by manually filling desired percentages. Preserve raw predictions and evaluator version so the numbers can be recomputed.

## 20. Performance targets and honest expectations

### 20.1 What we know today

No model has been trained or run for this project. No project-specific F1, J&F, IDF1, accuracy, throughput or VRAM number has been established. The literature contains relevant author-reported numbers for several related tasks, but not a direct prediction for the controlled project or the original public-CCTV motivation. The project owner should not be promised a percentage. At most, we can define desirable measurable outcomes and a process to determine whether they are achieved.

### 20.2 Aspirational acceptance targets

The earlier discussion proposed the following targets for controlled recordings. They are preserved as ambitions, not estimates or contractual requirements. Their interpretation must be limited to the specified object-visibility task and predefined evaluation protocol.

| Metric | Good target | Stretch target | Notes |
|---|---:|---:|---|
| Frame-level precision | 95% | 99% | Only meaningful with recall and coverage |
| Frame-level recall | 90% | 97% | Missed visible positive frames count |
| Frame-level F1 | 92.4% | 98.0% | Derived from the illustrative precision/recall pairs |
| Source-frame time alignment | Correct within one frame | Exact source PTS mapping | Separate from event localization |
| Spatial mask quality | Report actual result | Improve over chosen baseline | No unsupported threshold invented |
| Earlier and later subset quality | Report both | Strong performance in both | Synthetic/non-human-object experiment |
| End-to-end throughput | Measure on laptop | 30 FPS if feasible | No real-time requirement was stated |
| Processing coverage | Report full accounting | Every eligible frame accounted for | Not the same as every frame correct |
| Reproducibility | Repeatable run | Independent reproduction | Same manifest and configuration |

The good and stretch numbers are not universally accepted industry thresholds. Some controlled object footage could produce higher numbers, and difficult unseen scenes could produce substantially lower numbers. There is insufficient evidence to assign a credible expected range before obtaining baseline measurements. A scientifically honest lower score on challenging independent footage is better than a fabricated higher score on an easy curated example.

### 20.3 How to decide whether quality is sufficient

Before inspecting the final test, define the intended difficulty range, task coverage and what the professor expects. Establish a baseline on validation material. If it already satisfies the project, focus on reproducibility and presentation. If not, categorize the errors and identify which aspect of the controlled task is failing. A candidate model or optional fine-tuning should address a documented error type and show measurable improvement on validation data without introducing unacceptable resource costs. Run the final test once the configuration is fixed.

Avoid endlessly searching for a higher headline metric. The professor asked for a functional task, not a leaderboard competition. The project should be considered ready when it fulfills the defined controlled functionality, has credible measured results, and clearly states unresolved gaps. If the original assignment strictly requires external-photo person identification, this prototype must be described as a bounded proof of concept rather than a full completion.

### 20.4 Result table to fill after implementation

| Run | Dataset/split | Prompt | Model | Precision | Recall | F1 | Spatial score | FPS | Peak VRAM | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | Controlled validation | Manual object annotation | SAM2.1 candidate | — | — | — | — | — | — | Not run |
| Candidate | Same validation | Same protocol | Only if warranted | — | — | — | — | — | — | Not selected |
| Final | Frozen controlled test | Fixed protocol | Chosen checkpoint | — | — | — | — | — | — | Not run |
| Resource stress | Synthetic long clip | Test fixture | Chosen checkpoint | — | — | — | — | — | — | Not run |

The dashes are intentional placeholders. Do not copy benchmark results into this table. The final measured result must be generated from project outputs, not literature.

## 21. Testing and engineering quality

### 21.1 Unit tests

Focus on functions that can be tested without a GPU: time conversion, metadata normalization, frame-index uniqueness, interval formation, manifest validation, metric arithmetic, artifact checksums, status transitions, and input authorization. Use deterministic synthetic fixtures with expected outcomes. Negative tests should establish that missing ground truth, unsupported formats, mismatched hashes, and incomplete jobs produce explicit errors.

### 21.2 Integration tests

Test one short authorized non-human-object recording end to end. Verify that the runner produces source-aligned observations, a complete manifest, and an evaluator output. Test repeated execution with the same configuration. Test an invalid checkpoint and an unavailable GPU. Test cancellation and a deliberately interrupted run. Verify that partial results are not displayed as complete. If GPU tests are expensive, keep a tiny GPU smoke test separate from the ordinary CPU CI suite.

### 21.3 Regression tests

When a dependency or model revision changes, run fixed controlled fixtures and compare both schema compatibility and metrics. Numerical output may not be bit-for-bit identical on different hardware or kernels; document tolerances where applicable. Do not update expected outputs automatically just to make tests pass. Investigate the cause of changes. A regression suite is especially useful when experimenting with memory or speed optimizations because an apparently faster run may be skipping work or producing lower-quality outputs.

### 21.4 Performance and resource tests

Measure input length, resolution, analyzed frame count, wall time and memory for each resource test. Confirm that resource consumption is bounded for the actual tested workload. Check disk space before writing large mask artifacts. Observe whether memory grows across repeated jobs in the same process. Test the effect of cancellation on resources and temporary files. A job should fail with a meaningful error rather than crashing the whole application or corrupting previous results.

### 21.5 Failure catalogue

| Failure | Observable symptom | Required project response |
|---|---|---|
| Missing checkpoint | Model initialization fails | Clear diagnostic; no fabricated output |
| Out of memory | CUDA allocation error or process termination | Record configuration and resource evidence; use compute escalation policy |
| Decoder failure | Missing or unreadable frames | Mark coverage and failure; preserve logs |
| Incorrect time base | Results seek to wrong times | Fix ingestion before claiming retrieval success |
| Wrong object mask | Prediction overlays a different object | Count error in spatial evaluation; do not label verified |
| Fully hidden object | No visual evidence | No claim of direct observation |
| Duplicate frame IDs | Inconsistent output or inflated counts | Reject artifact and rerun |
| Data leakage | Same scene/asset variants in train and test | Rebuild split and rerun evaluation |
| Unavailable research code | README exists, scripts/weights absent | Use established baseline; do not invent implementation availability |
| Incorrect scope | Input involves unapproved public surveillance or external person lookup | Reject input or stop experiment |
| Interrupted job | Incomplete manifest | Mark failed/cancelled; not completed |
| Metric mismatch | Comparison uses different dataset or task | Remove unsupported comparison |

### 21.6 Logging and provenance

Logs should contain experiment IDs, timestamps, configuration identifiers, dependency versions, and errors, not raw faces, names or personal identifiers. Use structured logs if useful. Separate debug logging from user-facing messages. Preserve enough diagnostic context to reproduce failures without retaining unnecessary sensitive data. For synthetic data, include asset generation parameters and random seeds. Capture Git commit, model checkpoint and dataset versions together. A single number without provenance is not a scientific result.

### 21.7 Definition of a robust local MVP

A robust MVP does not need to be a globally distributed production service. It should reliably execute a controlled experiment, reject invalid input, report accurate source timestamps, preserve evidence, recover or fail cleanly, and produce metrics that a second developer can reproduce. It should be easy to install and inspect. Any feature that increases complexity without supporting these properties can be deferred.

## 22. Privacy, security and governance

### 22.1 Boundaries are functional requirements

The original motivating example involves a public camera and a reference photograph of a person. Such a system could enable non-consensual tracking of identifiable individuals. This document does not authorize its construction or optimization. The implementation is restricted to the non-human/synthetic experiment and bounded, explicitly consenting, anonymous participant examples within a recording. The limitation must appear in the README, demo and supervisor explanation. An internal experimental label is not a person's identity.

### 22.2 Data authorization

Before a recording is acquired, define the purpose, permitted processing, access, retention and deletion procedure. For a volunteer clip, get informed consent for the actual use and ensure no unknown bystanders are included. A participant's agreement to be recorded does not automatically cover cloud transfer, biometric processing, or broad publication. The controlled real-participant demo should avoid all such expanded uses. Do not record or use minors, sensitive settings or unrelated private activities as experimental material.

Publicly distributed research data can have restrictions on redistribution, identification, derivative works or commercial use. Review the original dataset terms before downloading or using data. In particular, anonymous tracking labels are not permission to infer real identities. Prefer synthetic data and non-human physical props. Ask the professor or relevant institutional review authority what approvals are required for any participant study rather than assuming academic context eliminates these obligations.

### 22.3 Technical controls

Keep the prototype local by default. Restrict access to authorized experiment files. Do not expose a public upload or search service. Validate input paths and file types; avoid shell interpolation of untrusted filenames. If an optional local HTTP service is used, bind it to an appropriate local interface and protect it against unintended remote access. Do not execute instructions embedded in uploaded data or untrusted model artifacts.

Keep source clips, predictions and checkpoints outside the source-code repository. Use explicit deletion routines for associated artifacts, temporary files and logs. For participant examples, retention should be limited to the agreed period and purpose. Avoid publishing raw footage or annotated images without permission. For any cloud experiment under this specification, use only approved synthetic/non-human data. Do not persist biometric features or identity galleries.

### 22.4 Interpretive limitations

A model prediction is not proof of a physical event. In scenes with ambiguity, no model can guarantee correct identity or visibility. No assertion should be made about an unobserved interval simply because a tracker predicts something. The system must not be presented as appropriate for legal, security, disciplinary or other consequential decisions. An instructor-facing demo should show what was measured, what the model was prompted with, and where it failed. The academic prototype is a controlled test of computer vision and temporal retrieval.

## 23. Build roadmap and acceptance gates

The roadmap is a sequence of deliverables, not a fabricated time estimate. The expanded roadmap in Section 31 is the controlling phase plan; these eight gates are the original compact summary. The user's submission deadline is urgent but unspecified. Do not delay the core project while undertaking optional experiments or elaborate documentation beyond what is necessary to reproduce the work.

### Gate 0 — Scope and environment

**Deliverables:** README with controlled scope, local hardware inventory, source/license checklist, pinned environment after a successful install, and first synthetic fixture.  
**Acceptance:** GPU availability is known, one allowed clip is readable, timestamps can be inspected, and no unapproved data has been acquired.  
**Blockers:** unresolved professor requirement, incompatible environment, no authorized data. Record them and complete the parts that can proceed.

### Gate 1 — Ingestion and evaluator

**Deliverables:** source-frame metadata reader, prediction schema, basic experiment manifest, and deterministic evaluator tests.  
**Acceptance:** hand-calculated fixture scores match; source times are correct for constant and variable rate fixtures; invalid inputs fail clearly.  
**Why first:** a model output without reliable frame mapping and evaluation cannot establish project quality.

### Gate 2 — Runnable object-segmentation baseline

**Deliverables:** official model installed, checkpoint revision recorded, one authorized non-human-object example, normalized prediction output and resource profile.  
**Acceptance:** the pipeline completes, masks can be inspected against the source, outputs carry valid frame IDs, and the exact command/configuration is reproducible.  
**Blockers:** model weights unavailable, license incompatibility, GPU memory or dependency issue. Use local-first policy, not an unsupported accuracy claim.

### Gate 3 — Retrospective controlled experiment

**Deliverables:** middle-reference synthetic/non-human-object trial, report containing earlier and later observations, separate subset metrics and explicit unknown states.  
**Acceptance:** the selected controlled test has ground truth, the output can be replayed, timestamp mapping is correct, and the evaluator accounts for all eligible frames.  
**Scope note:** this does not demonstrate external-portrait biometric identification. Do not present it as such.

### Gate 4 — Validation and necessary improvement

**Deliverables:** frozen validation protocol, baseline metric report, error catalogue, and a decision whether an alternative or fine-tuning is justified.  
**Acceptance:** any attempted improvement has a specific controlled-task reason and comparable measured result; the retained configuration is documented.  
**Stop rule:** if the baseline meets the practical objective, proceed. Do not require a lengthy comparative study or separate reliability model.

### Gate 5 — Compute escalation if warranted

**Deliverables:** local memory/runtime evidence, resource decision record, approved external compute plan if needed.  
**Acceptance:** no quality degradation solely for local convenience; no cloud spending or real participant data transfer without authorization.  
**Stop rule:** skip this gate's external execution if local results and deadline are adequate.

### Gate 6 — Frozen final test

**Deliverables:** final checkpoint/configuration, independent controlled test manifest, raw prediction artifacts, metric report, resource profile, and limitations.  
**Acceptance:** no parameter changes after looking at test results without declaring a new test split; all headline numbers recompute from artifacts.  
**Stop rule:** report the actual result even if it falls short of a target. Do not selectively omit failures.

### Gate 7 — Presentation layer and submission

**Deliverables:** local video player or notebook with source-aligned results, quantitative report, installation instructions, reproducible example, and concise supervisor summary.  
**Acceptance:** another developer can run an example without relying on hidden notebook state. The professor sees an unseen test, actual measurements, and the bounded scope. The submission avoids unsupported SOTA or production-readiness claims.

## 24. Supervisor demonstration

### 24.1 Recommended narrative

Start by stating the task and the controlled experimental scope. Explain that the model operates on a selected visual object within a recording and returns source-aligned observations before and after a reference point. Show one short controlled example and the precise ground truth used for evaluation. Then show the same workflow on held-out footage that was not used to tune the model. Finally, present the actual metric table, hardware profile and failure examples.

A particularly clear demonstration uses a non-human object with changes in orientation and visibility, selected in the middle of a clip. The viewer shows earlier and later observations and distinguishes visible predictions from unprocessed or ambiguous frames. The purpose is to demonstrate retrospective video reasoning and time-aligned retrieval, not to imply arbitrary biometric identification capability.

### 24.2 Questions the professor may ask

**Why offline rather than online?** Because the task uses prerecorded footage and retrospective reporting; the full recording is available and immediate causal response is not a requirement.

**Why a pretrained model?** Because published visual representations provide a strong starting point. The student can explain the architecture, evaluate its performance and adapt it when justified. If the professor explicitly requires training, a permitted general-object learning experiment can be added and documented. Do not claim that merely running a checkpoint is original model training.

**Why this model instead of the newest one?** Because the chosen configuration is runnable, licensed, appropriate for the controlled task and tested. Recent papers may have higher scores under different conditions, but those are not evidence for this task unless reproduced under a comparable protocol.

**What is the actual accuracy?** Report only the computed test metrics, dataset size, task definition, coverage and independent split. Explain that presence F1 and spatial correctness are separate and that published mAP/J&F/HOTA values are not directly comparable.

**How is the timestamp generated?** From source presentation timestamps and the stream time base, with explicit handling of the clip origin and unsupported cases.

**What happens during complete occlusion?** The system cannot directly observe an object that is entirely hidden. The report does not assert visible evidence in that interval. Synthetic ground truth may provide hidden-state information for evaluating the experiment, but this is not an observation from the video itself.

**Did it require cloud resources?** Present actual local profiling evidence. If external compute was used, explain why the local environment was insufficient and what configuration was retained. If not, do not claim that cloud would necessarily have been more accurate.

**Does this solve person identification from any photograph?** No. The specified prototype is limited to controlled reference-guided visual object tracking and anonymous selected instances. Explain the distinction from the original biometric use case rather than treating the two as equivalent.

### 24.3 What not to present

Do not show a fabricated dashboard with 99% accuracy, claim a new research paper has been beaten using incompatible metrics, imply a video segment is fully observed when it contains gaps, or say a model has been trained when it was only loaded. Do not hide the data scope limitation. A clear demonstration of functioning code, understanding of the ML task, careful evaluation and measured limitations is a stronger submission than unsupported claims.

## 25. Instructions for the implementer

### 25.1 Read the specification as a contract, not a prompt to blindly execute

Treat the user requirements and scope boundaries as fixed, model choices as revisable evidence-based defaults, and benchmark targets as unmeasured aspirations. The implementation implementer must not reinterpret the original public-camera example as permission to build a public biometric surveillance product. The controlled non-human-object prototype is the primary technical deliverable specified here. The independent, consent-based one-to-one verification study in Section 32 is an optional bounded companion experiment; it must remain separate from video retrieval. Do not remove this distinction when summarizing the project to the user or professor.

### 25.2 Start with evidence and actual repository inspection

Inspect the actual model repository and release artifacts before proposing install commands or claiming availability. Verify code files, weights, dependencies, supported hardware, input conventions and license terms. Prefer official documentation and peer-reviewed publications where available. Check exact paper tables before reproducing numerical claims. If a newer model is announced, determine whether its published or measured advantage applies to the same general-object experiment. Do not substitute a paper's marketing headline for implementation evidence.

Do not automatically install every dependency mentioned in this handover. Begin with a read-only inventory of the existing environments and caches, then choose a compatible reusable or isolated environment and the smallest practical controlled example. Sections 29–30 make the check-before-download rule mandatory. Pin the chosen versions after verifying the smoke test. Record changes to upstream source or model configuration. If external packages introduce conflicts, isolate them or choose a documented supported environment rather than randomly modifying installed versions.

### 25.3 Implement in dependency order

First create the input/metadata and metric tests. Then integrate the executable model adapter, normalize output and test the controlled retrospective object experiment. Produce baseline metrics and a hardware profile. Only then decide whether optional fine-tuning, a newer VOS candidate, cloud compute or a richer frontend is justified. The UI should use actual artifacts from the experiment, not hardcoded percentages.

Keep each step reproducible with clear commands and a configuration manifest. Run relevant tests before claiming a feature works. If a tool cannot run a GPU workload in its environment, state that limitation and give the project owner the local execution instructions appropriate to the controlled object task. Do not invent results from expected output or from paper tables.

### 25.4 Decision and change log

For every architecture change, document the current decision, proposed replacement, evidence, anticipated improvement, dependencies and resource cost, comparable validation result and rollback path. The owner has explicitly rejected unnecessary project reframing: do not introduce a reliability model or a large comparative study as a mandatory new objective. A simple correction or model upgrade is acceptable when it supports the actual controlled deliverable and has measured value.

### 25.5 Handling incomplete evidence

If a paper, checkpoint or dataset is not accessible, record the blocker. If the deadline prevents resolving it, continue with the runnable baseline or complete a partial controlled deliverable and explain what remains. Never claim that an unavailable paper has been fully read, a private model repository has been inspected, or a GPU test has completed when it has not. If exact expected accuracy cannot be inferred, say so and propose the appropriate validation measurement rather than inventing a range.

### 25.6 Hardware and cost rules

The RTX 4050, 24 GB RAM, i7 and 512 GB SSD are the default development environment. Verify installed resources and check free disk space before any installation or download. Check actual free VRAM and RAM. Do not assume a high-end cloud GPU is needed just because the model is modern. Do not select an inferior model simply to fit local hardware if a demonstrably better configuration is necessary. Escalate using the documented gate, obtain approval before spending money, and use only permitted synthetic/non-human data externally.

### 25.7 Suggested initial implementer task

A concise, safe start instruction for the next developer is:

> Read this entire specification. Confirm the controlled object-tracking scope, inspect the current official SAM 2.1 repository and available checkpoints, and inventory my local hardware. Initialize a reproducible Python project for authorized synthetic/non-human videos. Implement source-frame timestamp handling and independently tested evaluation arithmetic first, then run one permitted model example and produce real metrics and profiling information. Do not build external-portrait person recognition or public surveillance features, fabricate results, or spend cloud money. Document any unavailable dependencies and any proposed changes to the model decision before making them.

## 26. Further research plan

### 26.1 Where to search

For research on general-object segmentation and temporal tracking, start with official proceedings of CVPR, ICCV, ECCV, WACV, NeurIPS, ICLR, and relevant journals; arXiv for recent preprints; official author project pages and repositories for implementation and revised results; official benchmark sites for splits and evaluation protocols; and vendor documentation for compute compatibility. Use Google Scholar, Semantic Scholar, DBLP or other scholarly indexes to discover related work and citations. These discovery tools do not replace the primary paper.

Useful search topics for this controlled project include:

- Promptable video object segmentation for non-human objects and synthetic videos.
- Long-duration VOS benchmark evaluation and annotation conventions.
- Memory consumption of general VOS models on consumer GPUs.
- Synthetic object video datasets with dense segmentation and visibility annotations.
- Reproducible benchmark evaluation, timestamp correctness, and general-object fine-tuning.
- Official release notes for general-purpose video segmentation models.
- Mixed precision and activation checkpointing in PyTorch.

Do not extend research into operational biometric search of arbitrary people, public-CCTV tracking or persistent identity association. The original historical literature links are supplied to understand the assignment's context and explain the difference between tasks.

### 26.2 How to decide whether a new paper surpasses earlier work

Identify the exact prior baseline and the exact metric. Determine whether the new paper uses the same evaluation split, initialization prompt, model capacity, data supervision, resolution and evaluation script. Check whether the result is absolute, a percentage-point gain, a relative percentage gain, or a runtime ratio. Determine if the authors report repeated runs or a single run. Examine whether the newer method depends on extra training data, models or hardware. Confirm whether code and weights are accessible. Read the limitations section and any errata. A newer date does not constitute proof of improvement.

For the controlled project, the preferred candidate is the one that satisfies the required interface and improves actual validation performance within acceptable resource and deadline constraints. If the paper only solves a different benchmark, retain it as related literature rather than a direct recommendation. The comparison need not become a major research project; use this checklist only for changes that matter to the build.

### 26.3 Community and implementation research

Search GitHub issues and discussions for install failures, driver requirements, checkpoint availability and memory behavior. Reddit can provide practical reports such as C01. Treat all anecdotes as workload-specific; use them to generate a diagnostic question, not to set performance expectations. For X/Twitter, follow official release announcements or research authors when available and verify claims with papers, release notes or executable experiments. The current review did not establish any X/Twitter-derived numerical claim suitable for the specification.

### 26.4 Research log template

```text
Date checked:
Question being answered:
Search terms:
Primary sources:
Exact task and benchmark:
Exact result and table/revision:
Code and weights status:
Licensing status:
Hardware used in source:
Relevance to controlled prototype:
Limitations / unanswered questions:
Decision and reason:
```

Use this template for material updates. The purpose is to preserve a trail so another reader can verify or revise the conclusion without relying on the original discussion.

## 27. Reference registry

The following URLs are direct source links rather than transient discussion citation IDs. Primary-source rechecks were performed on 8 December 2026 for the core rows. Some background links are retained from earlier discussion as leads and explicitly marked. A URL in this registry is not an endorsement of every possible use of its code or data. Dataset and checkpoint terms must be independently reviewed. No benchmark paper has been independently reproduced by the project.

### 27.1 Core literature (P-series)

| ID | Reference | Direct links | Status / scope |
|---|---|---|---|
| P01 | Huang, Liu & Lin. Person Search in Videos with One Portrait Through Visual and Temporal Links. ECCV 2018. | [ECVA](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Qingqiu_Huang_Person_Search_in_ECCV_2018_paper.php), [arXiv](https://arxiv.org/abs/1807.10510) | Primary abstract confirmed; historical context, not executable biometric specification |
| P02 | Xia et al. Online Multi-modal Person Search in Videos. ECCV 2020. | [ECVA](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1514_ECCV_2020_paper.php), [Project](https://virtualfilmstudio.github.io/projects/eccv20person/) | Primary description confirmed; inspect exact paper table for 69.08 mAP protocol; historical context |
| P03 | Face, Body, Voice: Video Person-Clustering with Multiple Modalities, 2021. | [arXiv](https://arxiv.org/abs/2105.09939) | Prior-discussion lead; historical context only |
| P04 | Ravi et al. SAM 2: Segment Anything in Images and Videos. 2024. | [Official repository](https://github.com/facebookresearch/sam2), [Meta research](https://ai.meta.com/research/sam2/), [arXiv](https://arxiv.org/abs/2408.00714) | Official repository and model documentation confirmed; executable general-object baseline candidate |
| P05 | Ding et al. SAM2Long: Enhancing SAM 2 for Long Video Segmentation with a Training-Free Memory Tree. ICCV 2025. | [arXiv](https://arxiv.org/abs/2410.16268), [Project](https://mark12ding.github.io/project/SAM2Long/), [Repository](https://github.com/Mark12Ding/SAM2Long), [Conference record](https://mlanthology.org/iccv/2025/ding2025iccv-sam2long/) | Primary project and version-dependent abstract gains confirmed; optional general VOS candidate |
| P06 | Jiang et al. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation. AAAI 2026. | [arXiv](https://arxiv.org/abs/2504.04519), [Repository](https://github.com/TripleJoy/SAM2MOT) | README benchmark table confirmed; runnable implementation availability unresolved |
| P07 | Missaoui et al. NOOUGAT: Towards Unified Online and Offline Multi-Object Tracking. IJCV 2026. | [DOI](https://doi.org/10.1007/S11263-026-02858-4), [arXiv](https://arxiv.org/abs/2509.02111) | Primary abstract confirmed; anonymous MOT research context |
| P08 | SAM 3: Segment Anything with Concepts, 2025. | [arXiv](https://arxiv.org/abs/2511.16719), [Repository](https://github.com/facebookresearch/sam3) | Official model family repository confirmed |
| P09 | Meta SAM 3.1 release, 27 March 2026. | [Announcement](https://ai.meta.com/blog/segment-anything-model-3/), [Release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md), [Model card](https://huggingface.co/facebook/sam3.1) | Release date and workload-specific H100 improvement confirmed |
| P10 | Alansari et al. SENTRY: SAM2-Enhanced Neighbor-Aware and Temporally Reasoned Memory for Visual Tracking. ECCV 2026. | [arXiv](https://arxiv.org/abs/2606.24449), [Project](https://hamadya.github.io/SENTRY/), [Repository](https://github.com/HamadYA/SENTRY) | Primary project confirmed; exact earlier 87.0 J&F claim unresolved |
| P11 | Bundele et al. Evidence-Driven Failure Diagnosis and Recovery for Video Object Segmentation. November 2026. | [arXiv](https://arxiv.org/abs/2611.38601), [Project](https://valaybundele.github.io/VIGIL/) | Recent preprint confirmed; no mandatory reliability component |
| P12 | Luiten et al. HOTA: A Higher Order Metric for Evaluating Multi-object Tracking. IJCV. | [DOI](https://doi.org/10.1007/s11263-020-01375-2), [Open article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7881978/) | Primary metric definition confirmed |

### 27.2 Other papers discussed earlier: background reading and unverified leads

These entries preserve relevant literature directions without converting them into actionable biometric implementation instructions. The older tracking papers are not necessary dependencies; the late-2026 links should be revalidated before citing titles, dates or numbers. Where the exact link was not firmly established, use the supplied title as a scholarly search query rather than invent a URL.

| Topic | Source / link | Note |
|---|---|---|
| ByteTrack | [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) | Classic anonymous MOT literature |
| DeepSORT | [arXiv:1703.07402](https://arxiv.org/abs/1703.07402) | Historical tracking literature |
| Global Tracking Transformers | [Conference bibliography](https://mlanthology.org/cvpr/2022/zhou2022cvpr-global/) | Prior-discussion lead |
| StrongSORT | [arXiv:2202.13514](https://arxiv.org/abs/2202.13514) | Prior-discussion lead |
| MOTIP | [Official project repository](https://github.com/MCG-NJU/MOTIP) | Prior-discussion lead; anonymous MOT |
| MOTIP2 | Search exact title and authors; verify October 2026 claim | Earlier claim not rechecked; no benchmark assertion retained |
| OA-SORT | [CVPR 2026 paper listing](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Occlusion-Aware_SORT_Observing_Occlusion_for_Robust_Multi-Object_Tracking_CVPR_2026_paper.html) | Earlier-discussion link, verify before reliance |
| TAQ-MOTR | [arXiv:2611.05205](https://arxiv.org/abs/2611.05205) | Earlier-discussion lead; exact numbers unverified here |
| SAM-Deep-EIoU | [arXiv:2606.13033](https://arxiv.org/abs/2606.13033) | Earlier-discussion lead |
| SAM2Dual | [arXiv:2608.18640](https://arxiv.org/abs/2608.18640) | Earlier-discussion lead; general VOS |
| Hypergraph-State Collaborative Reasoning | [arXiv:2604.12665](https://arxiv.org/abs/2604.12665) | Earlier-discussion lead |
| Large-scale frozen-SAM tracking research | [arXiv:2612.01656](https://arxiv.org/abs/2612.01656) | Earlier-discussion lead; verify title and task |
| Empirical study of detection and association | [arXiv:2609.22291](https://arxiv.org/abs/2609.22291) | Earlier-discussion lead; not a project claim |

### 27.3 Dataset and benchmark references (D-series)

- **D01 — Kubric / MOVi:** [Google Research publication](https://research.google/pubs/kubric-a-scalable-dataset-generator/), [official repository](https://github.com/google-research/kubric), [MOVi dataset description](https://github.com/google-research/kubric/blob/main/challenges/movi/README.md). Confirmed source; standard MOVi data consists of short generated scenes, and custom longer clips require separate validation.
- **D02 — LVOS / LVOS v2:** [Official project](https://lingyihongfd.github.io/lvos.github.io/), [download and benchmark information](https://lingyihongfd.github.io/lvos.github.io/dataset.html), [arXiv](https://arxiv.org/abs/2404.19326). Confirmed benchmark availability; use official task protocol.
- **D03 — DAVIS:** [Official challenge](https://davischallenge.org/). Established general-object segmentation benchmark; check current access and rules.
- **D04 — SA-V:** [Meta dataset](https://ai.meta.com/datasets/segment-anything-video/), [download portal](https://ai.meta.com/datasets/segment-anything-video-downloads/). Official description of 51K videos and 643K masklets confirmed.
- **D05 — MOTSynth:** [Official dataset page](https://aimagelab-legacy.ing.unimore.it/imagelab/page.asp?IdPage=42). Confirmed synthetic tracking research source; not necessary for this prototype.
- **D06 — DanceTrack:** [Project](https://dancetrack.github.io/), [repository](https://github.com/DanceTrack/DanceTrack). Anonymous MOT benchmark, not a biometric identity dataset.
- **D07 — PersonPath22:** [Official dataset](https://amazon-science.github.io/tracking-dataset/personpath22.html), [AWS open data registry](https://registry.opendata.aws/person-path-22/). Official description confirmed; participant rights and anonymous tracking scope matter. Do not use for identification.
- **D08 — Long-RVOS:** [Project](https://isee-laboratory.github.io/Long-RVOS/). Earlier discussion lead on long-term referring video segmentation; verify exact dataset and prompt convention.

### 27.4 Engineering and evaluation references (E-series)

- **E01 — FFmpeg:** https://ffmpeg.org/ffmpeg.html — source timestamps, time bases and video processing documentation.
- **E02 — ffprobe:** https://www.ffmpeg.org/ffprobe.html — source media inspection.
- **E03 — PyAV time documentation:** https://pyav.org/docs/develop/api/time.html — rational time bases and presentation timestamps. Check the version corresponding to installed PyAV.
- **E04 — CVAT:** https://docs.cvat.ai/ — optional annotation tool, verify installation and export format.
- **E05 — TrackEval:** https://github.com/JonathonLuiten/TrackEval — official reference implementation of HOTA and other anonymous tracking metrics.
- **E06 — PyTorch installation:** https://pytorch.org/get-started/locally/ — verify supported Python, Torch and CUDA environment for the chosen model revision.
- **E07 — FastAPI:** https://fastapi.tiangolo.com/ — optional local service, not a prerequisite for the core experiment.
- **E08 — Next.js:** https://nextjs.org/docs — optional presentation layer, not an ML accuracy decision.

### 27.5 Hardware and compute documentation (H-series)

- **H01 — NVIDIA RTX 40 series laptop GPUs:** https://www.nvidia.com/en-in/geforce/laptops/40-series/ — official capacity information for the RTX 4050 laptop GPU.
- **H02 — PyTorch CUDA API:** https://docs.pytorch.org/docs/stable/cuda.html and https://docs.pytorch.org/docs/stable/notes/cuda — CUDA availability and memory semantics.
- **H03 — PyTorch AMP:** https://docs.pytorch.org/docs/stable/amp.html and https://docs.pytorch.org/docs/stable/notes/amp_examples.html — mixed-precision concepts and examples.
- **H04 — Activation checkpointing:** https://docs.pytorch.org/docs/stable/checkpoint.html — memory versus computation trade-off.
- **H05 — CUDA memory profiling:** https://docs.pytorch.org/docs/stable/torch_cuda_memory — allocator snapshots and interpretation limits.
- **H06 — NVIDIA mixed precision guide:** https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/ — supporting technical explanation.

### 27.6 Practitioner and secondary sources (C-series)

- **C01 — Reddit, long-video SAM2 throughput discussion:** https://www.reddit.com/r/computervision/comments/1qp3vdf/optimizing_sam2_for_massively_large_video/ — rechecked; an anecdotal report of memory and speed concerns, not a model accuracy benchmark.
- **C02 — SAM2 memory discussion:** https://www.reddit.com/r/computervision/comments/1tg06jd/sam_2_deep_dive_why_its_fifo_memory_eviction/ — prior-discussion lead, not independently rechecked here.
- **C03 — Local video annotation discussion:** https://www.reddit.com/r/computervision/comments/1w4ck3c/samannot_a_memoryefficient_local_opensource_sam2/ — prior-discussion lead, not independently rechecked here.
- **C04 — LVOS v2 aggregated results:** https://www.sota2.com/research/sota/video-object-segmentation-on-lvos-v2 — secondary discovery source. Verify all rows against primary papers before use. Do not use as evidence of a biometric result.

No X/Twitter link is included as a validated technical reference because no sufficiently supported claim was identified in the search. This is an evidence gap, not a claim that no useful discussion exists on the platform.

## 28. Open decisions and final checklist

### 28.1 Open decisions

| Question | Current status | Resolution |
|---|---|---|
| Does professor require training from scratch or parameter updates? | Unknown | Clarify rubric; do not assume |
| Does the controlled prototype satisfy professor's exact assignment? | Unknown; not identical to external-photo public CCTV task | Explain scope and obtain agreement on bounded deliverable |
| Exact submission deadline? | Urgent, no specific date supplied | Prioritize gates without inventing timeline |
| Exact local GPU free VRAM and driver? | Nominal 6 GB capacity only | Inventory and profile actual machine |
| Free disk space and OS setup? | Unknown | Measure before downloads |
| Which SAM2.1 checkpoint is feasible? | Not measured | Local allowed-object smoke test and validation |
| Is a newer model demonstrably better for this controlled task? | Not established | Compare only if relevant and available |
| Does SAM2MOT provide complete runnable code? | Unresolved based on inspected file list | Verify before any dependency decision |
| Is SENTRY 87.0 J&F the exact primary-table result? | Not verified | Locate original table and protocol before citing |
| Current expected project accuracy? | Not estimable | Run held-out controlled evaluation |
| Is cloud compute needed? | Unknown | Use resource escalation gate |
| What exact data license conditions apply? | Dataset dependent | Review before downloading or processing |

### 28.2 Definition of done

- [ ] Project scope and differences from the original biometric use case are disclosed.
- [ ] Authorized synthetic/non-human-object footage and any controlled participant data have documented provenance and permitted use.
- [ ] The input reader correctly maps source frame IDs to timestamps.
- [ ] The model adapter runs with a pinned checkpoint and dependency environment.
- [ ] A selected controlled object has earlier and later predictions in a test recording.
- [ ] Missing evidence, unprocessed frames and uncertainty are not misrepresented as verified observations.
- [ ] Ground truth is independent of automatic predictions and the final test is separated from tuning.
- [ ] Metric arithmetic and output validation are tested.
- [ ] Actual test precision, recall, F1, spatial quality and coverage are reported as applicable.
- [ ] Earlier and later synthetic-object subsets are reported separately.
- [ ] End-to-end runtime, device, VRAM and RAM are measured rather than estimated from papers.
- [ ] Any external compute use has a documented reason, data approval and cost authorization.
- [ ] Optional fine-tuning is accurately described, including whether any parameters were updated.
- [ ] Predictions, configuration, dataset manifest and evaluator output are preserved for reproduction.
- [ ] The demo shows actual held-out results and failure examples.
- [ ] Claims do not conflate mAP, HOTA, IDF1, J&F and frame-level F1.
- [ ] No public biometric search, external person portrait matching, persistent identity store or unauthorized footage is included.
- [ ] Setup instructions and the handover allow another developer to reproduce the controlled experiment.

### 28.3 Final synthesis

The research established that long-video reference search is a recognized scientific problem and that modern general-purpose segmentation and anonymous tracking architectures have made significant progress. It did not establish a directly comparable December 2026 best score for the original one-portrait public-CCTV retrieval problem. The published numbers are useful context, not performance guarantees.

The selected controlled implementation is a practical reference-guided video object tracking and timestamp retrieval prototype, starting from a publicly runnable SAM 2.1 baseline and allowing a newer general VOS model if evidence and availability justify it. This avoids making an unavailable research implementation or an unnecessary new reliability model critical to the urgent assignment. The student may adapt a general-object model if the academic requirement or controlled validation shows a real need, but training for its own sake is not the objective.

The project owner has an RTX 4050 laptop-class GPU with 6 GB VRAM, 24 GB system RAM and an Intel Core i7. Develop locally, measure resource constraints, preserve accuracy where feasible, and escalate to approved cloud or university compute only when justified. The performance aspirations of 95–99% precision and 90–97% recall are controlled-task targets, not measured or predicted results. The next implementer's immediate job is to generate actual reproducible evidence from permitted experiments.

The ultimate demonstration should establish functional retrospective visual retrieval, precise source timing, transparent evaluation, and a clear understanding of model limitations. It must not claim to identify or trace arbitrary people through public CCTV. This is the final boundary of the present specification and should remain visible in any derivative project documentation.


---

# Version 2 implementation supplement (controlling instructions)

The following chapters incorporate the discussions that happened after Version 1. They are part of the specification, not optional notes. Where an older passage assumes hardware or a decision that has subsequently been clarified, this supplement controls. Do not erase earlier research history, but do not treat an old tentative recommendation as a current commitment.

## 29. Execution contract and discovery gates

### 29.1 What the developer receives

The implementer receives this document as a self-contained source of requirements, historical evidence, proposed technical defaults and implementation boundaries. It must not assume it can read the previous discussion. It should inspect the actual project directory and operating environment rather than assuming a blank machine. It must not treat any earlier summary's confidence as experimental verification.

The owner is an engineering student who approached a professor for AI/ML opportunities. The priority is a working project with demonstrable quantitative evidence, not a lengthy comparative study, a novel reliability tracker, a fashionable architecture for its own sake, or an elaborate production SaaS. The professor's oral assignment described external-reference person identification followed by retrospective body highlighting in prerecorded footage, including earlier non-frontal appearances, with honest uncertainty. This is the motivating requirement, not a claim of completed functionality. The executable scope here is an integrated reference-guided retrieval and segmentation workflow for non-biometric objects and synthetic scenes, manually selected anonymous subjects in controlled footage, plus a separate consent-based two-image facial verification study. The identity-to-trajectory integration in the original assignment remains outside this build scope. This difference is material and must be discussed with the owner and professor before the prototype is represented as satisfying the assignment. Neither the developer nor the dashboard should imply otherwise.

Do not conflate the original requirement with the allowed prototype, or silently replace the former in a supervisor-facing explanation. Do not build automated biometric association across video, person search by external facial reference, public CCTV tracking of identifiable people, biometric watchlists, face-to-body identity mappings, or mechanisms for reconnecting identifiable people's trajectories. The synthetic-object reference workflow and the standalone verification study have distinct inputs, outputs, evaluation sets and artifacts; no join key, shared identity index, or automatic handoff from the facial study to video tracking. Synthetic ground truth is for evaluation, not an excuse to build a transferable public surveillance identity pipeline. Human-subject demonstration must be controlled, authorized, and manually initialized without biometric association.

### 29.2 Mandatory stage-opening discussion

Before starting EACH implementation phase in Section 31, present the owner with a short phase-start brief. This does not mean ask questions already answered. Read the existing project state first, then summarize:

1. The phase objective and why it is needed for the actual deliverable.
2. The inputs, current evidence, and prerequisites inherited from earlier phases.
3. The exact technical decisions already settled and those still unresolved.
4. The specific research or upstream documentation that must be checked now, if any.
5. The proposed files or environments that will change, expected downloads (if any), and resource implications.
6. The acceptance tests, measurements, and expected evidence artifacts.
7. The choices requiring the owner's decision, including large downloads, training, cloud spending, data usage, and any change of scope.
8. A realistic next milestone based on the actual deadline and measured local resources; avoid claiming an unmeasured runtime or promising completion in the background.

Discuss outstanding discoveries before performing the associated action. If the owner confirms an ordinary bounded implementation phase, work through it without repeatedly stopping for every harmless line of code. Pause for material changes or approval gates, not every trivial engineering choice. If a prerequisite is missing, complete reversible, safe parts of the phase and document the blocker. Never silently start the next phase merely because the current one is slow.

### 29.3 Phase completion report

A phase is complete only if its required artifacts exist and acceptance tests have been run (or explicitly marked blocked with evidence). A claim such as 'implemented' without a working test is insufficient. The implementer should end each phase with: what actually changed; files/commands used; tests actually executed and their results; measured numbers with units; reused resources and any new downloads; unresolved items and their impact; and the proposed next phase. Cite actual log paths and run IDs. If the implementer only wrote code in a sandbox without access to the laptop GPU, say so and do not claim laptop profiling happened.

Suggested status values: `not_started`, `discovery`, `awaiting_approval`, `in_progress`, `blocked`, `test_failed`, `passed`, `skipped_with_reason`. Only `passed` indicates completion of required acceptance tests. An optional phase may be skipped if its trigger is absent. Keep a simple project-local phase ledger, rather than relying on the conversational memory of the developer.

### 29.4 Decision and evidence levels

| Level | Meaning | Appropriate wording |
|---|---|---|
| User requirement | Stated by the project owner | Required, unless owner changes it |
| Scope boundary | Explicit implementation/data restriction | Must not be bypassed |
| Selected baseline | Initial executable choice, not necessarily the final best | Start here and validate |
| Candidate | Potential improvement, unmeasured on our task | Consider only if justified |
| Primary-source statement | Reported by authors or official documentation | Author-reported, protocol-specific |
| Prior-discussion lead | A paper, social post or number discussed earlier but not reverified | Verify before relying on it |
| Local observation | Measured on the actual machine with a recorded command | Measured on stated configuration |
| Final result | Reproducible evaluation on frozen held-out data | Report with scope, protocol and uncertainty |

### 29.5 How to handle doubt and new research

This document is research, not an oracle. The earlier discussion included changing recommendations and numbers that were reported from different benchmarks. Independently verify any material claim when a phase depends on it. Open the official repository, paper, supplement, model card, license, dataset documentation or version-specific API documentation. If a claim appears wrong, do not preserve it for consistency: record the correction, show evidence, discuss the consequences with the owner, and amend the decision record. Do not invent a citation, title, download size, version, performance number, or publication date. A search result title or a Reddit anecdote is a discovery lead, not proof.

For general-object segmentation research, use official project pages, arXiv, CVF Open Access, ECCV/ICCV proceedings, and public reproducible code; for recognition limitations and the standalone consent-based verification study, use NIST evaluation definitions and peer-reviewed or clearly marked preprint research about error measurement, fairness and calibration. Reddit and GitHub issues are useful for discovering installation, memory and annotation obstacles; X posts may identify a release but must be traced to official documentation. Do not search for or build methods that enable the excluded public biometric identity-to-trajectory functionality. See Sections 5, 8, 26, 27 and 35 for the evidence policy and starting references. A new model is not accepted merely because it was published later. Check equivalent tasks, input prompts, metrics, split, weights, code, license, preprocessing, hardware and reproducibility.

### 29.6 Project-management conventions

Use a single source of truth for model configuration and run manifests. Suggested small documents in the project repository (the owner is receiving one Markdown master file; these are future working files generated by the implementer, not additional delivered files):

| Working file | Contents |
|---|---|
| `docs/phase-ledger.md` | Phase, status, approval, run IDs, blockers, next step |
| `docs/decisions.md` | Architectural decision records and revisions |
| `docs/research-log.md` | Source title, URL, date checked, supported claim, evidence quality, caveats |
| `docs/environment.md` | Verified local environment and changes |
| `docs/data-provenance.md` | Permitted use, provenance, annotation and split records |
| `docs/limitations.md` | Actual failures, scope gaps, privacy and unresolved findings |
| `docs/results.md` | Tables computed from run artifacts, not copied from papers |
| `README.md` | Setup, smallest reproducible example, scope and commands |

Do not include private machine paths, names of volunteers, tokens, passwords, biometric templates, unapproved recordings or cloud secrets in public repository documents. Redact local inventory before sharing it. Store evidence required to reproduce a run without publishing sensitive raw data.

## 30. Phase 0 detailed local inventory and zero-duplication policy

### 30.1 Hardware facts and assumptions

| Item | Owner-reported specification | Must verify locally |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4050 | Device name, driver, nominal and available VRAM, other processes |
| VRAM | 6 GB nominal for laptop model | Free VRAM during actual project run |
| System memory | 24 GB | Total, available, swap/pagefile configuration |
| CPU | Intel Core i7 | Exact model, OS-visible cores, sustained performance |
| SSD | 512 GB nominal | Volumes, free space, project location, cache locations |
| Prior ML setup | Python, PyTorch and CUDA likely installed from previous work | Actual interpreters, environments, package versions and CUDA operation |
| OS | Unconfirmed | Windows/native, WSL, Linux or other; actual execution environment |

The owner has explicitly instructed: **before downloading anything, check whether it already exists on the system. Download only missing compatible resources. Avoid duplicates.** This applies throughout the project, not just Phase 0. This is a hard requirement. The existing environment may be perfectly usable. It may also contain several isolated versions for other projects. Preserve those environments; do not assume the global interpreter is the one used for ML.

A 512 GB SSD is not 512 GB of free capacity. Do not assume a specified free-space target is available. A 1080p 30 FPS one-hour recording contains 108,000 frames, approximately 672 GB in raw uncompressed 8-bit RGB if all are materialized at once. That calculation alone shows why compressed input, bounded decoding and controlled scratch data are necessary. The compressed video may be far smaller; actual storage depends on codec, bitrate, mask serialization, dataset choice and temporary files. Measure rather than inventing exact storage requirements.

### 30.2 Inventory before install or download

Start with non-destructive checks in the user's actual working shell. The implementer should not use its own remote sandbox as evidence of the owner's local setup. If the developer has no access to the laptop, provide the read-only commands for the owner to run, record the returned results, and clearly mark anything still unknown. Do not ask for passwords or scan unrelated private directories.

Example read-only checks (choose platform-appropriate commands; availability of a command is not assumed):

```text
nvidia-smi
python --version
python -m pip --version
python -m pip list
python -m pip check
python -m pip cache dir
python -m pip cache info
ffmpeg -version
ffprobe -version
git --version
nvcc --version
conda env list
conda info
```

On Windows, check `Get-Command python, py, git, ffmpeg, ffprobe, nvidia-smi -ErrorAction SilentlyContinue`, `py -0p` if the launcher exists, `Get-PSDrive -PSProvider FileSystem`, and `Get-CimInstance Win32_Processor` if appropriate. On Linux/WSL, use `command -v python python3 ffmpeg ffprobe nvidia-smi`, `df -h`, `free -h` and `lscpu` as available. An absent optional command is not sufficient reason to install an entire toolchain. Record the relevant environment, not every program on the computer. Do not execute unfamiliar scripts found on disk simply because they look like installers.

A read-only Python import/capability probe, executed with the actual intended interpreter:

```python
import sys
import importlib.util
import importlib.metadata as metadata
import shutil

print('Interpreter:', sys.executable)
print('Python:', sys.version)
for module, distribution in [
    ('torch', 'torch'), ('torchvision', 'torchvision'),
    ('numpy', 'numpy'), ('cv2', 'opencv-python'), ('av', 'av'),
    ('sklearn', 'scikit-learn'), ('pandas', 'pandas'),
    ('matplotlib', 'matplotlib'), ('huggingface_hub', 'huggingface-hub'),
    ('fastapi', 'fastapi'), ('pytest', 'pytest'),
]:
    present = importlib.util.find_spec(module) is not None
    try:
        version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        version = 'distribution not found under this name'
    print(module, present, version)
for command in ['ffmpeg', 'ffprobe', 'git', 'nvidia-smi', 'nvcc']:
    print(command, shutil.which(command))
```

Some modules can come from differently named distributions (e.g., headless OpenCV); absence of one distribution name does not prove the module is unavailable. An import specification is only a preliminary check; use actual imports and tests in the intended environment before deciding compatibility. Avoid dumping environment variables wholesale because they may contain credentials.

### 30.3 CUDA verification and a tiny computation

NVIDIA driver support, a system CUDA toolkit (`nvcc`), and the CUDA runtime associated with the installed PyTorch build are not the same thing. The `CUDA Version` displayed by `nvidia-smi` describes driver capability, not necessarily the installed toolkit. A PyTorch binary may run with its packaged runtime even if `nvcc` is absent. A compiler may still be necessary for a specific extension; consult that extension's supported build requirements before installing a toolkit.

Only if PyTorch imports successfully, run a tiny generic tensor test. This is not model benchmarking and does not need any model downloads:

```python
import torch
print('Torch:', torch.__version__)
print('Torch CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('Memory free/total:', torch.cuda.mem_get_info(0))
    print('cuDNN:', torch.backends.cudnn.version())
    x = torch.ones((32, 32), device='cuda')
    y = x @ x
    torch.cuda.synchronize()
    assert y[0, 0].item() == 32.0
    print('Small GPU smoke test: passed')
else:
    print('GPU smoke test not executed: CUDA unavailable')
```

If the test fails, retain the exact error and inspect the compatible environment before proposing any installation. Do not automatically reinstall drivers, CUDA or Torch. Avoid modifying an existing environment that another ML project needs. If a fresh environment is necessary, propose a project-specific isolated one using cached packages where possible; discuss legitimate isolation-related copies separately from unnecessary duplicate downloads. Isolation can require some package duplication; never claim zero disk duplication can be guaranteed across incompatible environments. Do not hard-link mutable dependencies across environments in an unsafe manner.

### 30.4 Reuse-first cache and data inventory

Inspect known project directories and standard cache locations, with the owner's permission for any additional directories. Check actual library configuration and environment overrides; paths differ between Windows, WSL and Linux. Look for:

- Existing project virtual environments and Conda environments; Python wheel and Conda package caches.
- Hugging Face Hub cache and configured `HF_HOME` / `HF_HUB_CACHE`; dataset cache where applicable. Use installed version's cache listing API/CLI if already available. See the official cache documentation in Section 35.
- PyTorch Hub cache and any configured `TORCH_HOME`; inspect known model/checkpoint directories in previous ML projects.
- Previously downloaded SAM checkpoints, generic segmentation datasets and synthetic test fixtures, including archives that may be reusable.
- Existing tools and repos (Git, FFmpeg, PyAV, CVAT, evaluation tools), pinned model versions, and prior compatible CUDA environments.

Do not install a cache-management library solely to check whether it is installed. Use filesystem metadata and existing tools first. Search only expected directories, not personal photo collections, unrelated private work, or an unrestricted whole-disk crawl. A cache listing may contain incomplete downloads or several revisions of the same model. Verify actual file size, upstream revision and checksums when available. Matching a filename alone is not sufficient; matching a hash alone does not prove the artifact is authorized or appropriate. Use trusted checkpoints, avoid untrusted deserialization, and confirm permitted use. Do not move or delete cache content without explicit approval; another project may depend on it. Do not store a second copy in Git just for convenience.

### 30.5 Resource ledger and preflight

Every dependency, checkpoint, dataset, optional runtime or tool must have a ledger entry before download/install. Suggested fields: resource name, purpose, official source URL, required version/revision, found local path (redacted in shared reports), compatibility evidence, estimated download and unpacked sizes, expected temporary peak storage, checksum or provenance, license decision, `reuse / missing / incompatible / unknown`, owner approval if necessary, and resulting action. Keep this ledger machine-readable if convenient. Never expose cache tokens in it.

Before any download, prove that the resource is missing or the existing copy is unsuitable. Before installing, inspect dependency conflicts and version requirements. When a package manager resolves transitive dependencies, review its plan or dry run if supported; distinguish unavoidable environment installation from avoidable network downloads. Before a large acquisition or major environment change, show the owner the size, reason, alternatives, current free capacity and the impact on accuracy or progress. Define what qualifies as a large download with the owner at Phase 0; do not invent a standing authorization. A large file already approved for one purpose does not authorize unrelated acquisitions.

Space budget = existing free space − planned compressed downloads − extracted resources − temporary peaks − output/checkpoint budget − agreed safety reserve. If the budget is negative, stop the acquisition and propose reuse, an approved dataset subset, a different storage volume, external storage or cloud for permitted data. Do not reduce benchmark validity by cherry-picking easy examples or removing difficult test cases solely to save space. Preserve a complete independently defined test manifest. Prefer on-demand decoding and lossless compressed masks for the supported object experiments; avoid materializing all RGB frames. Clear only project-owned disposable scratch files, with a documented cleanup policy and without deleting original footage or shared caches. Check free space again after downloads.

### 30.6 What Phase 0 must produce

**Kaggle subtask update:** the owner's existing notebook `shreyassingh26/notebook5f9072987f` has passed GPU/environment smoke tests, and An earlier audit reports it has pulled the notebook and inspected its last log. Reuse that evidence (Section 36); do not repeat GPU tests or reinstall dependencies without a concrete reason. Local inventory, CLI version/current quota and checkpoint persistence are still open; Phase 0 as a whole is not complete.

- Read-only verified environment inventory; actual Python executable and package compatibility state.
- Tiny CUDA test result or precise failure; current free VRAM, RAM and SSD space.
- A resource reuse ledger, including existing checkpoints or datasets that can be used legally and safely.
- Minimal missing-dependency plan, estimated transfer and unpack sizes, and owner approvals where needed.
- A decision about existing versus isolated environment, recorded with reasons.
- A confirmed project directory and artifact/cache location plan.
- Explicit deadline and professor rubric questions if still unknown (scope, deadline, required training, expected demonstration length); these must not prevent harmless local checks.

Do not claim Phase 0 passed until the evidence is available. If a tool is unavailable, say so rather than fabricating machine details.

## 31. Expanded implementation phases and release gates

### 31.1 Ordering and completion policy

**Compute allocation:** Section 36.4 specifies a phase-by-phase Kaggle decision matrix. Phase 0 Kaggle smoke checks are complete; Phase 3 is the first likely substantive cloud job only if approved and justified by local feasibility. Phases 5, 7 and 8 may need cloud for the permitted synthetic/non-human task, while Phase 6 remains local only. Do not advance phase gates simply because Kaggle is configured.

The following plan expands the compact gates in Section 23. The phase numbers are dependency gates rather than guaranteed dates. The owner said the task is urgent but did not provide a specific deadline. At Phase 0, ask only if the deadline or grading conditions remain unknown; after real profiling, agree on a schedule that prioritizes essential deliverables. Maintain a shortest path to a working controlled prototype: Phases 0–5, 8–10 are the critical path; Phase 6 is the separate optional verification study, Phase 7 is conditional improvement/training, and Phase 9 contains only the minimum useful UI. Phase 6 can be conducted independently when authorized data and time are available. A failed or blocked optional phase must not derail the core object-retrieval deliverable. Any external compute is an exception inside the phase that needs it, not a mandatory milestone. There is no measured project runtime yet, so do not promise a calendar finish date based on this document.

| Phase | Deliverable | Finish condition | Depends on |
|---|---|---|---|
| 0 | Local audit and scope | Evidence inventory and owner discussion | None |
| 1 | Data protocol and fixture | Licensed data, ground truth, frozen split rules | 0 |
| 2 | Media and evaluation engine | Correct timestamps and tested metric arithmetic | 1 |
| 3 | Segmentation baseline | Runnable SAM 2.1 controlled-object example and profile | 2 |
| 4 | Controlled integrated retrieval | Reference selection to source-aligned masks and time report | 3 |
| 5 | Validation and failure audit | Measured results on development validation scenes | 4 |
| 6 | Separate verification study | Consent, independent image-pair evaluation, disclosed limits | 0 and approvals |
| 7 | Conditional improvements | Measured benefit or justified skip | 5 |
| 8 | Frozen test | Reproducible unseen results and resource measurements | 5, 7 if needed |
| 9 | Minimal application | Real artifact-backed UI and backend, safe scope | 8 |
| 10 | Submission | Evidence bundle and professor demonstration | 8–9 |

### 31.2 Phase 1 — Data, ground truth and scope lock

**Discuss first:** confirm approved controlled data sources, exact demonstration expectations, initial benchmark and what training means for the professor. Check licenses before acquisition. Review the dataset inventory and select the smallest appropriate initial data; all downloads follow Phase 0. The approved main task is general object retrieval, not identifying people from external portraits. The optional facial experiment remains separate (Section 32).

**Implementation work:** define the controlled input format and test scenarios; select existing permitted synthetic clips and labels, then a separate held-out scene manifest. Use tiny deterministic CPU-only fixtures for unit tests rather than generating a research dataset. Use DAVIS for a standardized non-human VOS example if its terms permit. Use Kubric/MOVi for generated scenes, LVOS v2 for extended segmentation, and MOSE v2 for difficult cases as needed; do not download them all at once. Record official splits, source, license, selection criteria, data version and size. Avoid using test masks as model prompts except where a benchmark protocol explicitly defines a supplied initial mask. An in-video prompt for the experiment is not evidence that external-photo recognition works. Include no-target cases in synthetic non-biometric fixtures. Record whether each frame is visible, absent, occluded or not annotated, using independent simulator labels or reviewed manual annotation. CVAT is optional when manual labels are necessary. A model's predictions are never accepted as the final ground truth without independent review.

**Exit evidence:** dataset manifest; documented prompt protocol; scene/recording-level split; at least one checked fixture with correct masks and frame indices; license and consent records where applicable; baseline acquisition plan with no duplicate downloads; test conditions frozen for the first validation run. If data provenance is unknown, use synthetic fixtures rather than unauthorized footage. Do not invent a downloadable unified biometric end-to-end dataset.

### 31.3 Phase 2 — Media ingestion and evaluator foundations

**Discuss first:** choose accepted input formats and output timestamp convention; determine whether existing PyAV, FFmpeg and Python packages are sufficient. Confirm whether the first demo needs frame-accurate exports or a simple timecode view (the core always retains exact timing information).

**Implementation work:** verify source metadata with ffprobe/PyAV; use rational PTS/time-base conversion and retain the original timestamps. Test constant and variable frame rates, offsets, missing PTS handling, corrupt/truncated media, and unsupported codecs. Preserve source frame identity across overlays and exports. Do not keep all decoded frames in memory. Build the evaluator using hand-constructed non-human object examples: all-negative, perfect match, one miss, one false positive, uncertain/unprocessed observations, empty masks, and time interval edge cases. Define zero-denominator behavior explicitly. Keep video decoding correctness separate from model performance. Use pytest, NumPy and other existing packages as needed.

**Exit evidence:** deterministic tests for metadata, frame mapping, timestamps and metrics; validated input/output schema; sample artifacts; command to run the smallest fixture; actual test output; known failure behavior. Never advance merely because a script imports. Confirm the tests inspect expected ground truth rather than comparing a model with itself.

### 31.4 Phase 3 — Executable general-object segmentation baseline

**Discuss first:** inspect the official SAM 2 repository/release notes, compatible dependencies, model checkpoint availability and licenses. Verify which checkpoint exists locally and which is feasible on the RTX 4050. The selected baseline is SAM 2.1; exact variant and configuration remain open until the controlled smoke test. No need to train a foundation model from scratch. Do not install SAM2Long, SAM 3.1 or SENTRY simply because they appeared in prior research. Review why SAM is promptable rather than a complete automatic detector, and why it cannot establish biometric identity.

**Implementation work:** for a non-human object fixture, implement the model adapter described in Sections 12–14. Use official code and known safe artifacts. Run the smallest controlled object example, write source-aligned masks and provenance, inspect them visually, and calculate initial metrics. Record model revision, configuration, precision, resolution, device, runtime, peak allocated/reserved VRAM and errors. Profile actual execution before changing hardware. If the intended implementation does not fit, record the bottleneck and discuss local resource-preserving changes or authorized cloud escalation. Do not infer all-day throughput from a single short clip.

**Exit evidence:** one reproducible baseline run with saved predictions, correct source-frame mapping, visual verification on the test fixture, baseline metrics and a real local resource profile (or explicitly blocked on unavailable local hardware). Do not claim model availability just because a paper links a repo; inspect actual runnable code and weights.

### 31.5 Phase 4 — Integrated controlled video retrieval

**Discuss first:** confirm the exact interface for a reference non-human object or a manually selected instance within authorized footage. The scope does not accept a human portrait as an automated video search query. Discuss which demonstration cases matter: earlier/later visibility, partial occlusion, missing information, ambiguous object appearance and absence. Verify the selected object protocol is actually supported by the baseline. Avoid adding an unrelated research model.

**Implementation work:** connect the supported reference selection, media reader, object segmentation, result normalization, timestamp report and evaluator into one runnable workflow. The retrospective demonstration uses non-human props/synthetic objects; for controlled human-subject visual demonstrations, use an operator-selected anonymous instance and do not derive identity. No facial verification scores, embeddings, real-person labels or other biometric outputs enter the video pipeline. Return masks only where supported, and explicitly account for missing, uncertain and unprocessed observations. The reference frame supplied to the model is not an independently recovered prediction; distinguish it in metrics. For any synthetic object-only reference recognition feature beyond the manual prompt, verify the actual requirement and discuss the non-biometric approach before implementation. No need to invent a body-hash or person-ID lookup system.

**Exit evidence:** one non-human-object example runs through the entire supported workflow from input to playable overlays, earlier/later timestamps, prediction files and evaluator results. Include a target-absent or invalid-reference test and demonstrate explicit unknown/abstain behavior rather than false certainty. Verify the face study is isolated and cannot automatically seed video tracks. Explain clearly which parts of the original professor assignment this demonstrates and which remain unfulfilled.

### 31.6 Phase 5 — Validation, error analysis and hardware profiling

**Discuss first:** select the predeclared validation scenes and metrics; agree on the good/stretch targets already proposed and what evidence would justify further work. Do not begin a sprawling leaderboard comparison. Discuss whether the baseline actually addresses the observed failure before introducing another model.

**Implementation work:** measure frame precision, recall, F1, mask IoU/J&F as appropriate, earlier/later subset performance, unknown rate, coverage and source timestamp accuracy; use HOTA/IDF1 only when the actual anonymous multi-object evaluation has corresponding ground truth and evaluator protocol. Report macro and micro results, sample counts and failure types. Run a short-duration resource test, then a longer controlled object clip if feasible; record end-to-end wall time rather than just model forward time. Verify allocation, disk footprint and cleanup. Test representative difficult scenes, not only the best demonstration. A fully occluded object cannot be visually segmented as if it were visible. A bad annotation is a ground-truth problem, not necessarily model failure.

**Exit evidence:** a quantitative validation report, error catalogue with example source frames, hardware profile, and an explicit decision either to accept baseline or propose one justified improvement. Record which benchmark numbers remain literature context only. Do not imply a high component score establishes complete person-search performance.

### 31.7 Phase 6 — Optional standalone consent-based facial verification study

**Discuss first:** explain why the original photograph-based recognition requirement cannot be silently treated as fulfilled by tracking. Confirm participant consent and institutional requirements; discuss an independent two-image comparison experiment, not a video identity search. ArcFace is a research baseline family (a loss function), not a finalized checkpoint. Exact checkpoint/license and consent-based evaluation data remain unresolved and require an explicit discovery discussion. Do not acquire scraped portraits, search galleries, CCTV datasets for biometric matching, or join the verification study to tracking data. See Section 32 for the separate evaluation and reporting requirements.

**Implementation work within this bounded experiment:** document the model family, provenance, input quality limitations, independent labels, match/non-match/inconclusive reporting and the evaluation methodology. The participant initiates the authorized comparison of two images; the experiment does not query videos, enumerate candidate identities, output trajectories, or persist a reusable biometric identity index. Keep experiment artifacts and metadata separate from video artifacts. Report measured verification errors and abstention using the ground-truth protocol; avoid calibrated identity claims when calibration is unvalidated. Record any inability to obtain consent, appropriate model rights, or sufficient independent test data. Do not portray this study as automatic end-to-end person retrieval.

**Exit evidence:** authorized and appropriately labelled test protocol, recorded exact model provenance if used, actual standalone result table, coverage, error counts and limitations; deletion/retention checks. If approvals or data are unavailable, mark the optional study blocked and continue the main controlled object prototype. There is no honest basis for a guaranteed face verification result or external-video search number.

### 31.8 Phase 7 — Conditional improvements or training

**Discuss first:** review Phase 5 measured error types and the professor's stated training requirement, if known. Identify whether a candidate general-object VOS model, compatible checkpoint, training on permitted general-object data, or a software correction actually addresses the controlled problem. Investigate current primary sources at this point; SAM2Long, SENTRY and SAM 3.1 are leads, not mandatory dependencies. Review availability, licenses, input prompts and relevant comparable benchmark tables. Discuss exactly what training would demonstrate and why it is worth the time/storage. If no measurable need exists, skip this optional phase with reason.

**Implementation work:** keep the baseline immutable and measure any candidate on the same predefined validation conditions. Use transfer learning only if justified by evidence or required by the agreed assessment, with an approved training-data split. Do not select hyperparameters using the final test. Record loss curves only for actual training runs; never fabricate them for pretrained inference. Preserve the exact configuration and provenance, plus resource usage, checkpoint sizes, and comparison to the baseline. Use mixed precision, accumulation or activation checkpointing only where compatible and validated. If local memory or time is an actual blocker, present the cloud escalation evidence and seek approval for compute and data transfer. Use authorized synthetic/non-human data externally; no biometric data uploads for cloud testing. A failed candidate is not a reason to omit baseline results. Roll back if quality or reproducibility worsens.

**Exit evidence:** reproducible before/after validation, a decision record and selected final configuration, or a documented skip. Do not endlessly chase new research; once the controlled deliverable satisfies agreed criteria, move to the frozen test.

### 31.9 Phase 8 — Frozen independent final evaluation

**Discuss first:** confirm the test manifest, metric definitions, exact final revision, hardware and run conditions. Check that no final-test examples were used for model or threshold tuning. Agree on which headline numbers will appear in the presentation and what minimum evidence is required.

**Implementation work:** run the controlled workflow on held-out data, generate raw predictions and metrics, and record source masks/time intervals and error examples. Include no-target and uncertain cases, report actual coverage and distinguish skipped/unprocessed frames from correct absence. Report quality separately for earlier and later observations. Record macro and micro aggregation, denominators, runtime, peak memory and storage. Use independently labeled data. The verification experiment, if completed, remains a separate results table and is never mathematically fused with the object results. If the test fails, disclose the failure. Any subsequent tuning requires a fresh untouched test protocol for a valid new claim.

**Exit evidence:** immutable manifest and run configuration, raw and summarized evaluation results, reproducible command, relevant log, examples including failures, and a resource profile. No published paper's score may be inserted into the project's measured-results table. No claim of industry-grade or SOTA performance unless the same benchmark, protocol and comparison actually support it.

### 31.10 Phase 9 — Minimal application integration and presentation

**Discuss first:** decide whether the professor needs a local browser UI, a notebook/CLI demonstration or both. The user prefers Next.js and FastAPI and has full-stack experience; do not let unnecessary UI polish crowd out experimental evidence. PostgreSQL is optional initially, Redis/Celery only if a demonstrated job-management requirement appears. No Django requirement. Do not download frontend dependencies before verifying existing Node/package-manager environment and lockfiles.

**Implementation work:** expose the supported controlled-object workflow through a local FastAPI service or command line. Build a Next.js presentation showing authorized footage, manual/synthetic-object reference selection, source-aligned masks, frame/timecode navigation, processing state, uncertain regions, result exports and actual metric provenance. Ensure error paths and cancellation are clear. Restrict input modes to the agreed non-biometric/controlled scope; do not add arbitrary person-portrait upload-to-video search. If the optional independent verification experiment is shown, present its results as a separate report without a shared search function. Preserve original data separately from overlays; do not overwrite evidence. Use local result files initially and only add a database if persistence requirements justify it. Apply bounded file sizes, input validation, safe filenames, local-only access unless explicitly approved, and deletion controls.

**Exit evidence:** real end-to-end supported workflow through the interface (not a mock), correct playback at sampled timestamps, successful artifact export, clear abstention/unknown behavior and no unsupported functionality. Demonstrate at least one failure path and ensure actual results, not illustrative numbers, populate the UI.

### 31.11 Phase 10 — Delivery and professor handover

**Discuss first:** agree on the exact scope statement, format, deadline and demo selection. Clarify the distinction between original assignment and completed controlled prototype. Do not present the bounded prototype as a complete external-photograph CCTV solution. If the professor requires that exact biometric integration, explain the outstanding requirement rather than silently redefining it.

**Implementation work:** package the repository with setup instructions, pinned environments, data/weight acquisition instructions with reuse-first checks, model and license provenance, run manifests, evaluation tables, failure examples and limitations. Do not redistribute data/checkpoints without rights. Provide a short reproducible demonstration and one previously unseen supported recording. Retain an evidence-backed project summary that distinguishes the published literature from our measured results. Check that another developer can reproduce the smallest example. Remove secrets and unapproved personal data. Document any optional phase not completed. Include an explicit final quality-versus-resource trade-off report.

**Exit evidence / definition of finished:** all essential phases passed or clearly listed as blocked; one supported controlled object reference-to-video-to-mask-and-timestamp workflow reproducibly runs; test outputs and metric arithmetic are independently verifiable; actual laptop or approved cloud profile recorded; uncertainty/failure behavior is visible; optional study results disclosed separately if completed; supervisor receives a candid scope statement, not a promise of unimplemented biometric functionality. Finish at this point rather than introducing new objectives. If the deadline arrives early, submit an honest partial result and list unmet gates, instead of claiming completion.

## 32. Independent facial verification and abstention research

### 32.1 Correct interpretation of the recognition requirement

The original oral assignment requires more than detection: it requests identification of a person from an external photograph within a recording, followed by retrospective highlighting. This is why the user repeatedly corrected the previous specification. Face detection only indicates that a face is visible; face verification considers a claimed match between two images; open-set identification must also account for the possibility that no candidate corresponds to the supplied identity. Anonymous tracking and pixel segmentation address yet other questions. The intended original product would need evidence for identity and temporal association; an excellent mask or consistent numeric ID is not identity proof. Do not pretend our separate evaluation experiments are an implemented version of that product.

The executable companion experiment here is limited to voluntary, authorized, two-image facial verification, independently of all video outputs. This section does not specify an implementation for searching a person through video, selecting surveillance matchers, deriving a face-to-body mapping, ranking individuals in CCTV footage, or optimizing biometric trajectory association. Do not turn the reference registry into instructions for implementing those excluded capabilities. The point of documenting recognition literature is to explain the gap honestly, demonstrate familiarity with scientific evaluation, and evaluate a bounded independent task if appropriate.

### 32.2 What is decided and what is not

| Question | Decision/status | Why |
|---|---|---|
| Is face recognition part of the original assignment? | Yes | The supplied photograph is the original identity query, not merely an in-video prompt |
| What is our bounded verification research baseline? | ArcFace-based research family | Established literature; independent two-image verification is a different problem |
| Exact neural network and checkpoint? | Not finalized | ArcFace is an additive angular margin training loss, not a unique network/checkpoint |
| Model license and training provenance? | Must be verified during Phase 6 | Code and distributed weights may have different permitted uses |
| Is new training necessary? | Unknown | Professor has not specified; no measured need established |
| Data source? | Consenting participant-provided image pairs for the standalone study | Independently established labels; no public photo scraping or surveillance search |
| Output? | Supported comparison, non-match, or inconclusive | Do not force a binary answer from insufficient information |
| End-to-end biometric person-search dataset? | Not established within project scope | The segmentation datasets do not establish facial identity ground truth |
| Face-to-track integration? | Not an implemented feature | Explicit scope difference, not a technical problem claimed solved |

### 32.3 Evaluation terminology

For independently labelled comparisons, a genuine pair consists of two authorized images belonging to the same consenting participant; an impostor pair consists of authorized images of different consenting participants. The label comes from the participant study design and consent record, not from model predictions. A sample should never be labelled based on the very face recognizer under evaluation. Avoid collecting unnecessary information, public names or other identifiers. Store a study-local anonymous label if needed to keep the evaluation valid, with consent records kept separately and securely. Do not create a persistent biometric gallery or a link to video tracks.

In the independent comparison task, report the number of true matches, false matches, true non-matches, false non-matches and inconclusive comparisons, with their ground-truth denominators. False match rate (FMR) and false non-match rate (FNMR) are standard verification terminology; their exact computation must follow the declared protocol, including how abstentions are handled. NIST FRTE 1:1 is a useful independent definition source. FPIR and FNIR are identification metrics for different search protocols and should not be reported as if measured by the two-image experiment. Do not repurpose public identification leaderboard rankings as a model selection recipe for the excluded surveillance task.

Coverage is the fraction of cases answered with a definitive decision; selective risk is the fraction of definitive answers that are wrong. A system that answers none has zero coverage, not demonstrated perfect accuracy. Always report inconclusive outcomes independently, and avoid presenting a similarity score as the probability that a person is correctly identified. Adjacent images from a session are correlated, and repeated comparisons sharing individuals are not independent observations. A large count of pairs does not equal the same number of independent participants. Report the actual counts of participants, sessions and comparisons, and acknowledge limited statistical power. Do not overstate results from a small volunteer sample or extrapolate them to public CCTV.

### 32.4 Why calibration, quality and abstention are not already solved

NIST's verification and demographic evaluations distinguish false acceptance and false rejection; image quality can materially change observed errors. A model score is not a calibrated probability, and a model that is confidently wrong is not trustworthy. An inconclusive result is not a negative match and should not be silently converted into one. Selective prediction literature formalizes the relationship between error risk and coverage; it provides conceptual support for the requested ability to say 'insufficient evidence'. These are evaluation principles. We have not implemented a calibration system, selected an operating threshold, or validated a probability interpretation. Do not claim those things are finalized. The standalone study should disclose if scores are uncalibrated, avoid probability language, and report observed errors and abstention as separate quantities. Calibration and recognition under changed image conditions require separate evidence; the user wants honest uncertainty, not a visually impressive but unjustified confidence number.

An especially important forensic caveat is that generative image restoration can hallucinate facial detail. Earlier literature investigation surfaced studies discussing misleading restoration effects, including recent preprints. A sharper generated image does not establish that the new details existed in the source. Preserve the original image, disclose transformations and avoid treating generated content as identity evidence. Do not use identity-conditioned face reconstruction, super-resolution as a substitute for missing identity evidence, or other techniques to improve recognition of arbitrary people in surveillance recordings.

### 32.5 Research references for context and verification limitations

The source status in Section 35 matters. These links preserve the research trail; some are prior-discussion leads rather than newly independently verified papers. They are not checkpoint acquisition recommendations. Do not claim that every linked paper has been read in full or that its experiments were reproduced.

- ArcFace: Additive Angular Margin Loss for Deep Face Recognition — https://arxiv.org/abs/1801.07698. The original paper introduces the loss; a concrete network and weight file are separate decisions.
- NIST FRTE 1:1 verification — https://pages.nist.gov/frvt/html/frvt11.html. Standardized independent error evaluation and image-quality context.
- NIST demographic effects — https://pages.nist.gov/frvt/html/frvt_demographics.html. Reports on error differences, including dependence on image quality.
- NIST FRTE 1:N identification — https://pages.nist.gov/frvt/html/frvt1N.html. Different evaluation task and error definitions; contextual reading, not a development target here.
- NIST face-in-video evaluation — https://pages.nist.gov/frvt/html/frte_five.html. Historical discussion of the original problem, not an acquisition or model selection plan.
- NIST AI Risk Management Framework — https://www.nist.gov/itl/ai-risk-management-framework. Trustworthiness, governance and accountability.
- SelectiveNet — https://proceedings.mlr.press/v97/geifman19a.html. Selective prediction/reject-option background. No custom reliability network is mandated.
- Impact of Blur and Resolution on Demographic Disparities in 1-to-Many Facial Identification — https://arxiv.org/abs/2309.04447. Earlier Firecrawl literature finding; relevant to limitations of low-quality images and inappropriate transfer of clean-image results.
- Accuracy and fairness of facial recognition technology in real-world, low-quality police images: An experiment — https://doi.org/10.1371/journal.pone.0353793. Earlier 2026 Firecrawl result; verify exact paper and publication details before citation, use only for limitations.
- Demographic bias and likelihood-ratio calibration in forensic face comparison, measured with synthetic faces and checked against real ones — https://arxiv.org/abs/2611.37694. Earlier Firecrawl preprint result; indicates concern over calibration and demographic effects; not independently reproduced.
- Manufactured Matches — https://arxiv.org/abs/2612.01644. Earlier Firecrawl preprint result; illustrates potential harms from reference-guided restoration. Versions and reported numbers may change; no exact false-alarm multiplier is treated as settled in this handover.
- Decision-Threshold Transferability and Robustness in Masked Face Verification — https://doi.org/10.3390/s26227234. Earlier Firecrawl result; illustrates threshold transfer limitations. Recheck primary table and protocol before reproducing numerical findings.

### 32.6 What the professor should see

If the independent verification experiment is completed, it deserves a separate results page showing the protocol, actual observed errors, inconclusive cases, coverage, source provenance and limitations. It should not be presented as proof of external-portrait search in a video. If the professor's intended assessment requires the integrated biometric function, disclose that it has not been built. A narrower demonstrator with honest results is preferable to a misleading claim that the original complete task has been fulfilled.

## 33. Technical audit and requirement traceability

### 33.1 Consolidated loophole register

A solution proposal is not a tested solution. This register records the disposition of the audit issues discussed with the owner. The implementer should maintain an updated version and mark issues resolved only with evidence. The severity refers to scientific and engineering impact; it is not a promise that each research limitation is solvable.

| ID | Issue | Why it matters | Disposition | Evidence required |
|---|---|---|---|---|
| L01 | Original biometric integration missing | Core requirement mismatch | Outside executable scope; disclose explicitly | Supervisor understands distinction |
| L02 | No unified biometric dataset | Separate datasets cannot validate the original end-to-end task | Controlled object-only integrated benchmark + separate verification study | Independent reports, no conflated claims |
| L03 | ArcFace not a unique model | Network, weights and license are unresolved | Separate Phase 6 discovery or explicit skip | Provenance and scope record |
| L04 | SAM mistaken for automatic person search | Prompted VOS does not establish identities or discover every subject automatically | Use supported selected-object prompt protocol | Working controlled baseline and documented inputs |
| L05 | Tracking ID switches | Correct masks can be associated with wrong objects | Measure anonymous tracking consistency where annotations support it | ID metrics, error examples |
| L06 | Temporal drift | Short-clip quality may not generalize to long recordings | Controlled duration tests and conditional VOS model improvements | Resource and metric reports per length |
| L07 | Complete occlusion / outside view | Evidence may be physically absent | Unknown/absent/not-processed states, no fabricated masks | Controlled fixture and status tests |
| L08 | Poor image quality and blur | Limits the observable information | Document quality and failure conditions; preserve originals | Per-condition limitations and example failures |
| L09 | Raw confidence masquerading as probability | Misleads users and reviewers | Declare score semantics; abstain, measure coverage; no unvalidated probability claims | Output/report checks |
| L10 | Abstaining on everything | Can artificially inflate answered-case accuracy | Report risk, coverage and recall together | Evaluator tests incl. zero coverage |
| L11 | Ground truth generated by same model | Circular evaluation | Independent simulator or reviewed annotations | Provenance and annotation checks |
| L12 | Data leakage | Adjacent frames can inflate test performance | Independent scene/recording splits; freeze final test | Split audit and manifests |
| L13 | Wrong timestamp arithmetic | Nominal FPS may not equal PTS | Preserve rational timestamps, test VFR and offsets | Media unit/integration tests |
| L14 | GPU out of memory | RTX 4050 has limited dedicated memory | Profile real device, reasonable reversible resource optimizations, cloud only if needed | VRAM and runtime report, approved exception if any |
| L15 | SSD fills up | 512 GB is total, not available storage | Reuse-first inventory, preflight, bounded scratch, approved cleanup | Measured free space and ledger |
| L16 | Duplicate packages/datasets/checkpoints | Wastes storage and network; may disrupt prior work | Mandatory read-only check before downloads | Resource ledger with reuse decisions |
| L17 | Overengineering | Deadline and professor's ML focus | Core ML and evidence first, minimum UI | Working CLI before frontend |
| L18 | Newer model assumed superior | Different protocols and unavailable implementations | Primary-source and reproducibility check; compare only relevant controlled cases | ADR and measured validation |
| L19 | Treating paper numbers as ours | Misleading scientific claim | Separate literature/actual tables | Raw run artifacts |
| L20 | Unsupported training claims | Inference is not training | Describe frozen or updated parameters accurately | Config, logs, checkpoint provenance |
| L21 | Privacy and data rights | Participant and data harms | Authorized scope, limited retention, no public biometric integration | Consent/license/access/deletion checks |
| L22 | Deadline unknown | Can cause unnecessary research loops | Ask at Phase 0; agree on shortest milestone path | Documented scope and phase ledger |
| L23 | Face experiment mistaken for integrated product | Modular tests alone cannot prove total functionality | Separate report and scoped integration test | Clear result labels, no automatic join |
| L24 | Unsupported capture clock time | Elapsed PTS is not real-world wall-clock time | Display relative time unless authoritative metadata exists | Tested timestamp semantics |
| L25 | Stale paper titles or links | New versions/claims may be different | Reverify before relying on them | Research-log entry and correction |
| L26 | Failed/cancelled jobs shown as complete | Can conceal unprocessed portions | Explicit state and coverage accounting | Job state tests |
| L27 | Final test reused for tuning | Invalidates generalization claims | New independent test protocol for further changes | Frozen manifest and config hashes |

### 33.2 Technology selection and alternatives

| Technology | Role | Decision status and rationale |
|---|---|---|
| Python | Core ML language | Selected; check existing interpreter before installing |
| PyTorch | Neural inference and optional training | Selected; existing CUDA-compatible environment preferred |
| NVIDIA CUDA | GPU acceleration | Selected subject to local smoke test; no blind toolkit reinstall |
| SAM 2.1 | General-object promptable video segmentation baseline | Selected baseline, variant pending local validation |
| SAM2Long | General-object long-video segmentation research | Candidate only, not a dependency |
| SAM 3.1 | Newer foundation model research | Candidate, verify upstream existence/revision/license and task fit |
| SENTRY | Long-video research lead | Candidate, do not treat author benchmark as project result |
| ArcFace | Independent two-image verification baseline family | Selected research family; checkpoint and study approvals pending |
| FFmpeg / ffprobe | Media decoding and metadata inspection | Selected; check existing commands, versions and codecs |
| PyAV | Python frame/timestamp interface | Selected if compatible with existing environment |
| OpenCV | Image handling and controlled overlays | Selected; avoid duplicate GUI/headless installs |
| NumPy | Metric arithmetic, image arrays | Selected; use compatible installed version |
| scikit-learn | Standard evaluation utilities | Selected where needed; verify definitions and denominators |
| Pandas / Matplotlib | Tables and plots | Useful, optional for the core engine |
| TrackEval | Anonymous MOT metrics | Use only for suitable ground-truth and protocol |
| CVAT | Manual annotation and QA | Optional if simulator labels insufficient |
| pytest | Reproducible tests | Preferred, verify local availability |
| FastAPI | Local backend and serving result artifacts | Selected presentation technology, not essential for first ML run |
| Next.js | Local presentation UI | Selected, check existing Node and lockfile |
| Local file results | Initial storage | Preferred over premature database setup |
| PostgreSQL | Optional persistent experiment metadata | Introduce only if needed; no biometric identity store |
| Redis / Celery | Optional job management | Conditional, not a mandatory initial install |
| Cloud GPU | Secondary compute | Conditional on measured local limitations and explicit approval |
| Django | None | Not selected; appeared accidentally in a voice transcript |
| LLM API | None for core ML | Not required to understand frames, masks or timestamps |
| GRU/LSTM/DQN | Historical alternatives | Not required, no evidence a custom recurrent/RL architecture is necessary |

### 33.3 Dataset dispositions after the additional audit

The main object pipeline needs a paired reference protocol, ground-truth visible-instance masks, frame indices/PTS, negative cases, and independent scenes. Standard VOS benchmarks assume a particular prompt convention; they are not automatically end-to-end reference-recognition benchmarks. Keep the initial data plan small and reproducible.

| Source | Initial disposition | What it proves / does not prove |
|---|---|---|
| Kubric / MOVi | Primary generated non-human-object fixtures | Exact simulator masks and object labels; realism and long duration require separate validation |
| DAVIS 2017 | Initial standardized segmentation test where permitted | Mask quality under official prompt protocol; not biometric identity search |
| LVOS v2 | Long-duration object-segmentation test | Long-video masks under official task; not necessarily one-hour scenes or external reference recognition |
| MOSE v2 | Difficult object-segmentation validation candidate | Occlusion and scene complexity; verify license, split, format and size first |
| SA-V | Conditional general-object training resource | Large-scale segmentation data; beware pretraining overlap and download size |
| Custom props | Controlled independent recorded scenes | Real codec/lighting and ground truth if annotated; not public CCTV |
| Participant image pairs | Separate optional facial verification study | Authorized same/different pair correctness; not a linked video or trajectory dataset |
| Historical person-search/MOT datasets | Literature context | Do not acquire them to enable biometric identity-to-trajectory search |

MOSE v2 was added to the shortlist after Version 1: https://mose.video/ and https://arxiv.org/abs/2508.05630; the earlier discussion also mentioned https://huggingface.co/datasets/FudanCVL/MOSEv2. These links are leads to verify before download, not evidence that an archive is available or licensed for our intended use. Record actual dataset size and selected splits at Phase 1. If a dataset is already locally cached, verify its version and provenance before fetching anything.

### 33.4 Requirement-to-evidence matrix

| Requirement | Prototype status | Test or evidence artifact |
|---|---|---|
| Original external human photograph search in video | Not implemented in scoped prototype | Disclose as gap; do not claim completion |
| Original automated identity-to-body linkage | Not implemented in scoped prototype | No automatic join between face study and tracks |
| Non-human/synthetic reference-based or in-video selection | Required | Supported input fixture and valid prompt |
| Earlier and later object appearances | Required | Source-aligned predictions, earlier/later subset report |
| Pixel-level visible masks | Required | Ground-truth IoU/J&F on appropriate benchmark |
| Correct timecodes | Required | PTS tests and playback checks |
| Unknown/abstain rather than guessing | Required | Status tests and coverage/false-positive report |
| Independent two-image facial verification | Optional, separate | Consent and measured FMR/FNMR/coverage if completed |
| Local-first computation | Required | Real environment inventory, resource profile and escalation record |
| No unnecessary downloads | Required | Reuse ledger and preflight |
| Actual strong measured results | Required evidence, not predetermined number | Held-out result files, failure examples, reproducible commands |
| Deadline-aware build | Required | Agreed deadline, phase ledger and minimal working demo |

## 34. Evaluation and submission evidence package

### 34.1 Results are not known yet

The user wants industry-grade numbers and an impressive professor demonstration. No project-specific result has been measured. Published mAP, HOTA, IDF1, J&F and FPS refer to different research tasks and experimental protocols. They must not be combined, averaged, or described as end-to-end accuracy. For example, a first-frame mask supplied by a VOS benchmark solves target initialization for that benchmark. Its score cannot establish that a model can find the correct subject from a separate portrait. Earlier discussions included a selected 2018 person-search number of 62.27 mAP and a reported 2020 number of 69.08 mAP under a per-movie protocol; these are historical literature leads, not a directly comparable leaderboard or a prediction for this project. Verify original protocols before citing exact figures. Likewise, previous headline results of 75.8 HOTA or 87 J&F were reported in different contexts and must not be presented as expected product accuracy. Some exact claims are unverified or inconsistent across earlier answers. Sections 5–8 and 27 preserve their evidence status. The safest truthful statement is that we have selected a runnable starting point for controlled experiments, and the final performance will be determined by actual measurement.

### 34.2 Acceptance ambitions and interpretation

| Metric | Good ambition | Stretch ambition | Scope/notes |
|---|---:|---:|---|
| Frame-level precision | 95% | 99% | Controlled non-human-object retrieval, only with recall and coverage |
| Frame-level recall | 90% | 97% | All independently labelled eligible visible target frames |
| Frame F1 | 92.4% | 98.0% | Rounded harmonic mean of the above targets |
| Mask IoU | 80% | 90%+ | Later-discussion planning target, not a universal standard or established forecast; report averaging protocol |
| Anonymous IDF1 | 85% | 95%+ | Only if actual multi-object anonymous evaluation supports metric |
| Timestamp alignment | Within 1 second | Within 1 source frame | Distinguish mapping accuracy from event localization |
| Throughput | Measure actual | 30 FPS if practical | No stated real-time requirement; end-to-end wall time |
| Coverage | Report actual | Every eligible frame accounted for | Unknown and unprocessed are not correct exclusions |
| Standalone facial verification | No defensible numeric target yet | Report actual errors and coverage | Separate study, not combined with tracking |

The mask IoU and IDF1 ambitions were added during the later audit; they are conditional, not mandatory pass criteria on every benchmark. Do not tune the final test until it matches a target. An honest result lower than a stretch ambition is scientifically preferable to an artificially inflated result. Set final acceptance requirements with the professor, if available, before evaluating the held-out data. In particular, do not make '99% confidence' a design requirement without an empirical calibration protocol.

### 34.3 Worked synthetic object example

Suppose a test video has 100 independently labelled eligible frames. The non-human target is visible in 80. The system returns 78 positive observations, of which 77 are correct. There are 3 missed positives and 19 correct exclusions. Precision is 77/78 = 98.72%, recall is 77/80 = 96.25%, and F1 is 154/158 = 97.47%. These are illustrative numbers, not a model run. If 3 positive frames are instead declared uncertain, the evaluation must report how abstentions are counted under the predeclared protocol, not silently remove them to inflate recall. Mask overlap is a separate measurement: if the prediction contains 980 pixels, truth contains 1,000 and their intersection is 950, IoU is 950/(980+1000−950) = 92.23%. Frame retrieval can be right while the mask is wrong; the result package needs both.

A trivial always-absent system on a recording with 100 positive and 9,900 negative frames achieves 99% simple accuracy but zero positive recall. This is why raw overall frame accuracy is not the main outcome. Define all zero-denominator cases in the evaluator, use counts and labels that allow independent recomputation, and distinguish an unprocessed recording from a valid target-absent result. Report frame-level uncertainty and clip-level completion. For the standalone verification experiment, use separate confusion counts and coverage; do not average its score with a segmentation score.

### 34.4 Evidence bundle structure

A final run should be reproducible even if the dashboard disappears. A suggested project-local bundle (do not include unauthorized or private data) is:

```text
runs/<run_id>/
  run_manifest.json
  environment_summary.json
  configuration.json
  source_manifest.json
  ground_truth_manifest.json
  predictions/
  metrics.json
  metrics.csv
  resource_profile.json
  logs/
  figures/
  demo/
  limitations.md
```

The manifest should identify the supported task, data version and split, prompt protocol, model revision, configuration hash, code revision, actual hardware and precision, time origin, metric definitions, and any deviations. The file names are examples, not an instruction to copy large datasets into every run. Store references and content hashes for authorized common resources; avoid duplicating masks or checkpoint blobs if they can be safely referenced in a local immutable store. The standalone verification study has a separate restricted evidence directory and deletion policy; do not publish participant images or identity representations.

### 34.5 Demonstration checklist

The professor-facing explanation should state the original problem, the scoped deliverable and its limitations first. Show one ordinary controlled example and one difficult unseen example, including a case in which the system returns an uncertain or absent result. Show predicted masks alongside independently known correct masks, compare actual timestamps, show calculated metrics and resource measurements, and demonstrate a reproducible command. Explain why a prompted segmentation baseline was selected and why it is not a general identity model. If no training was necessary, say that inference used pretrained weights; if training occurred, explain exactly what changed and show genuine logs. If an optional verification experiment was completed, present it as a standalone study, not the input to the video search. Avoid promising that a public-camera biometric system has been completed or proven reliable. If the professor requests the exact excluded functionality, acknowledge the mismatch and discuss the bounded alternative transparently.

### 34.6 Completion checklist for the implementer

- [ ] All mandatory phase-start discussions and material approvals are recorded.
- [ ] Actual environment and 512 GB SSD free space verified; prior ML setup preserved.
- [ ] Every download had a reuse-first check; no avoidable duplicate datasets or checkpoints acquired.
- [ ] Data licenses and consent documented, safe scope preserved.
- [ ] Media timing and evaluator arithmetic tests pass.
- [ ] General-object SAM baseline pinned and runnable.
- [ ] Supported controlled integration works from reference selection through masks and timestamps.
- [ ] Uncertain, absent, and unprocessed states distinguished in artifacts and interface.
- [ ] Held-out evaluation frozen and measured; raw results independently recomputable.
- [ ] Memory, disk, speed and hardware claims are measured or explicitly marked unknown.
- [ ] Optional improvement/training and compute escalation either justified or skipped with reason.
- [ ] Optional separate facial verification study either documented or explicitly blocked/skipped.
- [ ] No automated external-person-photo-to-video search or biometric identity linkage is present.
- [ ] Actual scope limitations disclosed in README and professor summary.
- [ ] Final application uses real experiment artifacts rather than mocked metrics.
- [ ] Final handover contains research links, decisions, corrections, limitations, phase ledger and reproducible instructions.

## 35. Supplemental source registry and start notes

### 35.1 Source status and verification rules

Version 2 was prepared by reusing the original research document and the later discussion's findings, with targeted fresh checks of official SAM 2 documentation, PyTorch CUDA documentation, Hugging Face caching documentation, NIST facial verification and demographic evaluation pages, the ArcFace paper abstract and SelectiveNet's proceedings record. It is not a fresh exhaustive web crawl, complete review of every paper, or independently reproduced experiment. Earlier research used ordinary web searches, academic papers, Reddit, GitHub issues and Firecrawl research search; the earlier discussion also described searches on X without finding reliable benchmark evidence worth retaining. The fresh checks in this revision are deliberately narrower. The URLs below are retained for independent verification; do not imply all were opened on the same date or that every prior claim is correct. If a link is unavailable or the title differs, locate the primary source for the specific allowed research question, record the correction and do not invent a replacement claim.

### 35.2 Freshly checked sources for Version 2

| ID | Source | Direct link | What was verified in this revision |
|---|---|---|---|
| V2-01 | Meta SAM 2 official repository | https://github.com/facebookresearch/sam2 | Official inference code, checkpoints, examples and multiple selected-object support |
| V2-02 | SAM 2 README | https://github.com/facebookresearch/sam2/blob/main/README.md | Updated video predictor supports independent per-object inference; a promptable model is not an identity recognizer |
| V2-03 | SAM 2 release notes | https://github.com/facebookresearch/sam2/blob/main/RELEASE_NOTES.md | Upstream describes predictor changes; verify exact pinned revision at implementation |
| V2-04 | PyTorch CUDA API | https://docs.pytorch.org/docs/stable/cuda.html | CUDA inspection and memory APIs exist |
| V2-05 | PyTorch CUDA semantics | https://docs.pytorch.org/docs/stable/notes/cuda | Allocator and runtime semantics; check installed-version docs |
| V2-06 | Peak allocated GPU memory | https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html | API for tensor memory; not equivalent to total GPU process use |
| V2-07 | CUDA availability | https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html | Capability check, not model benchmarking |
| V2-08 | Hugging Face cache guide | https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache | Existing cached resources can be inspected; no automatic cleanup authorized |
| V2-09 | Hugging Face CLI | https://huggingface.co/docs/huggingface_hub/guides/cli | Version-dependent cache commands; inspect installed version first |
| V2-10 | NIST FRTE 1:1 verification | https://pages.nist.gov/frvt/html/frvt11.html | Error metrics and image-quality effects |
| V2-11 | NIST demographic effects | https://pages.nist.gov/frvt/html/frvt_demographics.html | Evaluation of demographic error differences |
| V2-12 | NIST FRTE 1:N identification | https://pages.nist.gov/frvt/html/frvt1N.html | Different identification protocol and error definitions, context only |
| V2-13 | ArcFace | https://arxiv.org/abs/1801.07698 | Introduces additive angular margin loss, not a unique checkpoint |
| V2-14 | SelectiveNet | https://proceedings.mlr.press/v97/geifman19a.html | Selective prediction/reject option is an established research area |

### 35.3 Additional documentation for phase discovery

The following links supplement the original registry. They are official or known starting points; check the current documentation, licenses and supported versions at the relevant phase. Not all were freshly opened for Version 2.

- Python virtual environments: https://docs.python.org/3/library/venv.html
- pip cache documentation: https://pip.pypa.io/en/stable/cli/pip_cache/
- pip check: https://pip.pypa.io/en/stable/cli/pip_check/
- pip install and resolution options: https://pip.pypa.io/en/stable/cli/pip_install/
- Conda environments: https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html
- NVIDIA system management interface: https://docs.nvidia.com/deploy/nvidia-smi/
- PyTorch local installation selector: https://pytorch.org/get-started/locally/
- PyTorch reproducibility notes: https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch automatic mixed precision: https://docs.pytorch.org/docs/stable/amp.html
- PyTorch memory snapshots: https://docs.pytorch.org/docs/stable/torch_cuda_memory.html
- FFmpeg documentation: https://ffmpeg.org/ffmpeg.html
- ffprobe documentation: https://ffmpeg.org/ffprobe.html
- PyAV: https://pyav.org/
- OpenCV: https://docs.opencv.org/
- CVAT: https://docs.cvat.ai/
- CVAT quality control: https://docs.cvat.ai/docs/qa-analytics/auto-qa/
- scikit-learn common pitfalls and data leakage: https://scikit-learn.org/stable/common_pitfalls.html
- pytest: https://docs.pytest.org/
- TrackEval: https://github.com/JonathonLuiten/TrackEval
- FastAPI: https://fastapi.tiangolo.com/
- Next.js: https://nextjs.org/docs
- Kubric: https://github.com/google-research/kubric
- DAVIS: https://davischallenge.org/
- LVOS v2: https://lingyihongfd.github.io/lvos.github.io/dataset.html
- MOSE v2: https://mose.video/
- SA-V: https://ai.meta.com/datasets/segment-anything-video/
- NIST AI Risk Management Framework: https://www.nist.gov/itl/ai-risk-management-framework
- Reddit practical long-video SAM discussion: https://www.reddit.com/r/computervision/comments/1qp3vdf/optimizing_sam2_for_massively_large_video/ — anecdotal resource constraints, not accuracy evidence.
- SAM 2 upstream long-video issue: https://github.com/facebookresearch/sam2/issues/264 — historical engineering lead; check current release behavior rather than assuming an old issue still applies.
- SAMannot: https://samannot.github.io/ and https://www.reddit.com/r/computervision/comments/1w4ck3c/samannot_a_memoryefficient_local_opensource_sam2/ — annotation workflow leads, not required dependencies.

### 35.4 Research verification template

For each material new finding, save the source title, authors/organization, URL, publication date/version, date actually accessed, task and dataset, split and input protocol, metric and exact table row if applicable, hardware/runtime conditions, implementation/weight availability, license, relevant caveat, whether it is primary or secondary, whether the claim is reproduced locally, and the resulting decision. Record differences between previous and current paper revisions. An inaccessible paper or social post must be marked as such. The goal is to resolve discoveries when they matter, not accumulate irrelevant links. Ask the owner before materially changing requirements, training strategy, data acquisition, model family, environment or cost.

### 35.5 Start instructions

The following prompt is included for convenience. It is not a substitute for reading the entire specification:

> Read MASTER_RESEARCH_AND_IMPLEMENTATION_SPEC_V2_3.md completely, especially Sections 37–38 for the current plan and Section 36 before any Kaggle operation. This is the project research and engineering handover. It includes historical findings, selected baselines, uncertain claims, scope limitations, a local-first resource policy, and mandatory phase-by-phase discussion and acceptance criteria. Do not blindly trust it: independently verify any claim, dependency, checkpoint, benchmark, license or dataset that is important to the current phase; record corrections and discuss material changes before acting. My laptop has an RTX 4050 with nominal 6 GB VRAM, 24 GB RAM, Intel Core i7 and a 512 GB SSD. I have previously done ML projects and may already have Python, PyTorch, CUDA and other packages, model weights and datasets. Before downloading or installing anything, inspect my existing environment and caches, verify compatibility and available storage, reuse existing compatible resources and download only what is missing. Do not damage other project environments or delete shared caches. Obtain approval before major environment changes, large downloads, training commitments, external transfers or cloud spend. Accuracy and scientifically valid evidence matter more than blindly staying local, but cloud is second priority and requires a demonstrated bottleneck. The official Kaggle CLI is already configured according to the owner; An earlier audit reports downloading and inspecting the private notebook shreyassingh26/notebook5f9072987f. It contains environment checks only. The owner verified dual T4 GPUs (15 GiB each), 31.35 GiB RAM, 19.50 GiB free working disk and 30 weekly quota hours. Reuse the existing local copy, confirm CLI version and remaining quota, follow Section 36, and ask before every push, even save-only. Never launch a GPU job without explicit approval of the permitted synthetic/non-human workload, inputs, timeout and resource budget; keep the independent verification study local. Do not require MCP or install additional tools unless justified. Begin with Phase 0 only: discuss the scope, confirm any genuinely unresolved deadline/training requirement, inventory the actual local machine and produce the reuse ledger and smoke-test plan. Then proceed phase by phase after discussing unresolved discoveries and acceptance criteria. Build the specified integrated non-biometric controlled video retrieval/segmentation workflow and, only if separately authorized and feasible, the independent two-image verification study; do not connect facial identities to video trajectories or implement arbitrary public biometric surveillance. Report the distinction from the professor's original assignment accurately. Do not invent results, claim unverified performance or turn this into an unnecessary comparative study. End each phase with tested artifacts, actual measurements and a clear blocker/next-phase report.

### 35.6 Final note to the owner

This handover contains a detailed plan, not a trained model, completed application or guarantee of performance. The exact submission deadline, actual local free storage, local installed versions and local runtime availability remain unverified. Kaggle smoke-test facts are documented in Section 36; current quota balance, selected model compatibility, actual project performance and checkpoint persistence remain to be verified. The exact independent facial verification checkpoint, study authorization, and measured outcomes remain open. The original biometric identity-to-trajectory integration is not included. These are material caveats to communicate rather than conceal. The key design choices—segmentation, retrospective analysis in controlled footage, independent evaluation, explicit uncertainty, local reuse-first computation, and phase-gated execution—are ready to guide a bounded implementation. The implementation implementer should now stop theorizing about every possible architecture and start with the verified environment and smallest reproducible controlled experiment.

---

## 36. Verified Kaggle environment and operating contract

### 36.1 Decision and evidence status — 8 December 2026

Kaggle is now the **first verified free external compute fallback**, not the primary development machine. The owner reports that the official Kaggle CLI is installed and configured. The owner supplied a screenshot of an audit report stating that the audit downloaded the existing notebook, read its code and last execution log, and found a completed environment-only run. The audit stated that it would edit its local copy and ask before pushing because a normal push executes the notebook. Preserve that approval requirement. No project-specific model, dataset, inference benchmark or training job has run yet. Do not confuse CUDA matrix multiplication success with compatibility or quality of a particular model.

| Item | Observed/reported value | Evidence and caveat |
|---|---|---|
| Notebook owner/slug | `shreyassingh26/notebook5f9072987f` | Visible in owner's notebook screenshots |
| Existing notebook | https://www.kaggle.com/code/shreyassingh26/notebook5f9072987f | Private; access requires authorized account |
| Official CLI | Configured, download and log inspection reported successful | Owner and the audit screenshot; actual CLI version not supplied |
| Notebook state | Environment checks only; completed last saved run | the audit screenshot; exact saved version number not supplied |
| Visibility / internet | Private; GPU and internet enabled | the audit screenshot; recheck metadata before any remote mutation |
| Attached inputs | None | the audit screenshot and notebook editor |
| Accelerator | Two NVIDIA Tesla T4 GPUs | `nvidia-smi` showed both GPUs; 15,360 MiB (15 GiB) visible per device |
| GPU memory | 30 GiB aggregate, 15 GiB per GPU | Not a pooled 30 GiB single device |
| NVIDIA driver | 580.178.04 | Owner's `nvidia-smi` screenshot |
| CUDA | Driver reports 13.0; PyTorch build reports 13.0 | Actual PyTorch CUDA test succeeded |
| CPU | 4 logical CPUs reported by `psutil.cpu_count()` | CPU model and actual processing throughput unmeasured |
| RAM | 31.35 GiB total, 29.45 GiB available | Observed via psutil; values may vary per session |
| Working filesystem | 19.52 GiB total, 19.50 GiB free | Observed via `shutil.disk_usage('/kaggle/working')`; not permanent storage |
| GPU quota | 30 hours/week | Owner checked account; recheck remaining allowance and reset date before runs |
| Cost | ₹0 within free entitlement | No paid service authorized; quotas and access can change |
| Python | 3.13.16 | Owner's environment cell |
| PyTorch | 2.11.0+cu130 | Owner's environment cell |
| Torchvision | 0.26.0+cu130 | Owner's environment cell |
| NumPy | 2.1.3 | Owner's environment cell |
| OpenCV | opencv-python 4.14.0.94 | Owner's environment cell |
| Pandas | 2.3.3 | Owner's environment cell |
| scikit-learn | 1.6.1 | Owner's environment cell |
| FFmpeg | `/usr/bin/ffmpeg` | Present; binary version and codec support not yet tested |
| GPU 0 smoke test | 4096 × 4096 matrix multiplication, 0.1363 s | Successful; first-use overhead included |
| GPU 1 smoke test | 4096 × 4096 matrix multiplication, 0.0506 s | Successful; not a controlled performance comparison |

Thirty weekly quota hours correspond to approximately 130 hours per average month if the entitlement remains unchanged. This is a planning figure, not a monthly credit or guaranteed availability. The two GPUs do not imply twice the quota or a single pooled memory address space. Verify actual accounting in the account quota interface. Python 3.13 and CUDA 13 may not be compatible with every dependency or compiled extension; validate the selected package before installing or changing anything. Do not reinstall the verified packages simply to match an old tutorial. Do not infer that both T4s are faster than the laptop RTX 4050; only a fair workload-specific profile can establish that. The notebook itself has not been independently accessed by the author of this handover; the evidence is the owner's outputs and a reported inspection.

### 36.2 Which interface to use

- **Official Kaggle CLI is the primary operational interface for this project.** It is already configured; do not reinstall it, request new credentials or require MCP setup as a prerequisite. The local developer can invoke it in the existing terminal subject to the approvals below.
- Kaggle API/SDK or KaggleHub is optional if a concrete programmatic dataset or model access requirement emerges. Inspect existing dependencies/caches and obtain approval before installing anything new. Do not introduce multiple clients just because they exist.
- MCP is optional, not currently verified or configured for this project. If the owner later requests it, check the official documentation, permissions and actual client tool list independently. The CLI remains sufficient for versioned batch notebooks and artifact transfer; don't block implementation on adding another connector.
- Browser UI is the fallback for account quota, notebook permissions, interactive-session control and cancellation when the installed CLI does not expose the required operation. Do not delete a notebook to cancel an execution.
- The implementer's ordinary local terminal and a Kaggle notebook session are different environments. A terminal command only runs remotely if it explicitly uses the appropriate Kaggle interface to launch a remote workload. Do not present CLI access as a persistent interactive GPU shell or as a production inference endpoint.

### 36.3 Local-first resource hierarchy and decision rule

1. Local laptop for coding, source control, dependency inspection, CPU tests, permitted data preparation, small baseline tests, evaluation scripts, application and long-term storage. Local free SSD capacity and actual local software are still unverified.
2. Kaggle for an approved synthetic/non-human-object experiment that needs more per-device memory or demonstrably benefits from external computation. First profile the smallest local representative experiment. If the preferred configuration cannot fit locally or would materially miss the agreed deadline, use Kaggle rather than weakening results solely to fit local hardware. A small approved Kaggle compatibility/profile job may be justified to compare feasibility before a large commitment.
3. Investigate other free resources (Colab, university compute) if Kaggle has insufficient quota, memory, compatible software, storage, session duration or availability. No other provider has been verified on the owner's account yet.
4. Paid compute only after a documented need and explicit owner approval of provider, price, limits and data-handling terms. Current approved paid budget is zero.

Do not upload real participant footage, faces, biometric data, identity-linked artifacts or public CCTV to Kaggle. Cloud workloads in this specification use permitted synthetic/non-human-object data only. Private visibility does not override data-transfer or licensing restrictions. Keep the independent consent-based verification study local and separate. These boundaries apply to all interfaces, not only the browser.

### 36.4 Phase-by-phase use of Kaggle

The following table supplements Section 31 and does not change phase order or exit gates. Cloud is not a mandatory task in every phase. Before a phase that might use Kaggle, discuss the unresolved workload-specific research, data licensing, exact model/configuration, local evidence, expected duration and approval. Do not automatically launch any job on reaching a new phase.

| Phase | Default environment | Kaggle role / decision gate |
|---|---|---|
| 0 — Environment inventory | Local plus existing Kaggle evidence | Cloud smoke tests already completed; save evidence and check CLI version/remaining quota without launching another GPU run. Local inventory and recovery test remain open. |
| 1 — Data, ground truth and scope | Local | No GPU needed by default. Inspect allowed synthetic/non-human dataset manifests and storage; attach only an approved input when an external experiment needs it. |
| 2 — Media ingestion and evaluator | Local CPU | No GPU session needed; use deterministic fixtures and timestamp/evaluator unit tests. |
| 3 — General-object segmentation baseline | Local GPU initially | First likely substantive Kaggle use: approved compatibility/profile or baseline run only if the preferred permitted configuration cannot fit locally or time/quality evidence warrants it. No new model selection purely because a cloud GPU exists. |
| 4 — Integrated controlled retrieval | Local for development | Optional approved cloud run on synthetic/non-human objects if the complete permitted experiment exceeds local resources; local integration and output verification remain required. |
| 5 — Validation and profiling | Local plus optional Kaggle | Compare like-for-like on permitted data when a resource decision requires it; document runtime, peak memory, correctness and transfer overhead. |
| 6 — Optional independent verification | Local only | No biometric inputs or outputs transferred to Kaggle; no integration with video trajectories. |
| 7 — Conditional improvements/training | Local if feasible; Kaggle if justified | Potential largest compute user. Only if Phase 5 establishes a genuine permitted-task validation deficit or agreed training requirement, with approved split, bounded job and recoverable artifacts. Skip if not justified. |
| 8 — Frozen held-out evaluation | Local or approved Kaggle | Use whichever can complete the frozen synthetic/non-human workload reproducibly. Lock version/config/split before run; no tuning on final test. |
| 9 — Application integration | Local | No Kaggle production hosting; consume downloaded, verified artifacts. |
| 10 — Delivery | Local | Archive actual logs, code revision, resource ledger and checksums; stop sessions and verify outputs. |

**When will we actually use Kaggle?** We have already used it for Phase 0 environment validation. The next potential GPU job is Phase 3, subject to the local baseline/compatibility evidence and owner approval. Phases 5, 7 and 8 may require larger compute, but nothing currently establishes that training or a particular cloud duration is necessary. The deadline is unconfirmed; do not invent a date or commit to completing experiments in a fixed number of hours.

### 36.5 Safe CLI workflow and explicit approval boundary

Treat the already downloaded notebook copy as the starting point. Preserve its original environment-check code and logs in a read-only local snapshot (do not make the private contents public); use a separate working copy or Git revision for permitted project edits. The owner has identified this existing notebook; do not create duplicate notebooks, datasets or models by default. If isolation requires a new notebook, propose it and obtain approval first. The repository should remain the source of truth for reusable code, tests and experiment configurations. Check `kernel-metadata.json` and referenced code path before any push; a notebook push does not automatically bundle arbitrary local repository files. Decide how the approved code and input assets will be supplied without secrets or hidden state.

The commands below are CLI operating examples, not commands already executed by the handover author. Check local `--help` because installed CLI version is unknown. Read-only checks are appropriate when needed; do not repeat downloads if the existing local copy is current and intact.

```powershell
kaggle --version
kaggle kernels push --help
kaggle kernels pull --help
kaggle kernels output --help
kaggle quota --help
kaggle quota
kaggle kernels status shreyassingh26/notebook5f9072987f
kaggle kernels files shreyassingh26/notebook5f9072987f
```

If a new local snapshot is actually needed, use a fresh directory and the existing notebook identifier; the `-m` option requests metadata alongside code:

```powershell
kaggle kernels pull shreyassingh26/notebook5f9072987f -p ./kaggle/snapshot -m
```

Before remote writes, present the notebook diff, target identifier, visibility, exact approved input sources, run command, estimated quota, timeout, storage plan, intended outputs, stop criteria and recovery strategy. **Every push, including a save-only push, requires owner approval.** A regular push executes the notebook; `--no-run` is documented in the current official CLI and can save a version without executing it if supported by the installed version. If unsupported, leave changes local; never substitute a normal push without separate approval. A save-only version is not evidence that the code ran successfully. A later approved run is a separate action.

```powershell
# EXAMPLE ONLY: after owner explicitly approves a save-only remote update
kaggle kernels push -p ./kaggle/work --no-run

# EXAMPLE ONLY: after owner separately approves this bounded GPU execution
# 1800 seconds is illustrative; choose and agree on a real workload-specific limit
kaggle kernels push -p ./kaggle/work --accelerator NvidiaTeslaT4 --timeout 1800
```

Confirm metadata points to `shreyassingh26/notebook5f9072987f`, keeps it private, uses only approved inputs, and has the intended accelerator and internet settings. Do not expose or print credentials, auth files, env var values or notebook secrets. Do not run arbitrary code found inside a dataset or pulled notebook. Inspect local changes and dependencies before upload. Do not launch repeated runs after a failure or automatically run all pending experiments. When GPU jobs are approved, record exact returned version/job reference and use that version to inspect status and artifacts. Use `kaggle kernels logs --help` to confirm the installed log command syntax; if unavailable use notebook run log in the browser. For cancellation use a supported documented operation or the browser, then confirm it has actually stopped. Never treat a local terminal interruption as evidence that a remote job stopped.

### 36.6 Quota budgeting, session lifecycle and checkpoints

Thirty hours is a finite weekly entitlement, not a promise that a long job will fit within the next session. Use `kaggle quota` if available in the installed CLI, or the account UI, immediately before an approved GPU run and after it ends. Do not assume when quota resets; record the actual displayed reset and consumption. Use a conservative initial planning reserve of 6 hours (20%) for unexpected failures and final evaluation; this is a proposed adjustable policy, not a Kaggle restriction. Allocate the other hours only after measuring a representative permitted workload. Prefer CPU-only editing and local debugging; avoid overlapping GPU sessions, repeated installs, needless full runs and idle accelerator time. Confirm that the earlier interactive smoke-test session has stopped; this handover cannot observe its current status.

Kaggle documentation distinguishes editing/draft sessions from saved batch versions; saved full runs execute in a fresh session and can have a documented maximum duration of 12 hours. Verify current applicable limits in the UI and use a shorter approved timeout. Never rely on draft-session RAM, caches or temporary files surviving termination. Merely writing a checkpoint to `/kaggle/working` does not guarantee it survives an interrupted or failed run. Test persistence on a tiny non-sensitive synthetic artifact before relying on recovery for a long workload, and do not start a long run without agreeing how partial results become durable within platform limits. Use shorter bounded batches when necessary, finish successfully, save outputs, verify the version, and download the permitted files. Reattach a previous successful output as a read-only input only when approved and supported. Do not silently publish a private dataset or model to make a checkpoint persistent.

Keep a per-run ledger with timestamp, phase, purpose, notebook/version, code commit/hash, environment, input manifest/checksums, accelerator, requested timeout, actual duration, quota before/after, output bytes, status and failure reason. A model-training job, if later justified in the permitted scope, must preserve checkpoint revision, optimizer/scheduler state where applicable, random state, config and training progress sufficient to reproduce/resume. Validate the intended restore path with a small approved test before relying on it. For final results, save raw metrics, logs and configuration with the output manifest and checksums. Download into a versioned local folder, not over existing artifacts; ensure sufficient local disk first. For example, after an authorized completed run, replace `VERSION` below with the confirmed numeric version:

```powershell
kaggle kernels output shreyassingh26/notebook5f9072987f/VERSION -p ./artifacts/kaggle/VERSION
```

Check the output list first; use selective downloads where appropriate and supported. Compare checksums and verify the required files actually open. A failed or partial run cannot be treated as a completed result. Do not delete remote or local records without separate authorization.

### 36.7 Disk, dependencies and hardware preflight

Use `/kaggle/input` for approved attached read-only assets and `/kaggle/working` for bounded generated outputs. Verify the actual filesystem in each run rather than treating the observed 19.50 GiB free as guaranteed. Estimate all files simultaneously present, including source data copied into working storage, package caches, weights, intermediates and output artifacts. Keep a proposed 2 GiB free safety margin, increasing it if the measured workload requires more; fail safely before exhaustion. Do not unpack an entire dataset if it will exceed the available disk. Reuse already available permitted files; do not redownload or duplicate inputs unnecessarily. Keep code and manifests portable between the laptop and Kaggle. Check licenses, versions and SHA-256 hashes as specified earlier. Do not upload assets that the user has no right to redistribute, including via private Kaggle datasets. Use the existing environment whenever compatible; if a dependency needs a different Python, CUDA or package build, document the conflict and discuss an isolated, compatible approach before changing the environment. Do not downgrade the whole stack reflexively.

Two T4 devices can be used by separately approved independent workloads if the program explicitly supports it; one process or model does not automatically benefit from both. Do not introduce distributed training merely to utilize hardware. Compare wall-clock performance, per-device peak memory and output correctness on the same permitted task before making resource claims. Record the actual device and precision of every model run. Driver version, PyTorch CUDA support and package presence are necessary environment facts, not proof of model compatibility or scientific accuracy.

### 36.8 Remaining decisions and first action for the developer

Do not start project code in the remote notebook immediately. First read the full updated master specification, inspect the already downloaded local notebook and metadata without overwriting them, verify the installed CLI version and current quota, inventory the laptop as required by Phase 0, and summarize what is already verified versus what remains open. Confirm that no GPU session is idle/running unnecessarily. Phase 0 remains incomplete until local environment, actual free local disk, scope, permitted first fixture, and remaining phase-specific questions are addressed. Do not install more tools merely to satisfy an architecture diagram. Discuss the unresolved decisions at the start of the relevant phase, as required by Section 29. Only after local tests and an explicit owner-approved resource decision may the implementer push the approved synthetic/non-human notebook workload. Report failures and proposed next steps rather than silently re-running or changing scope.

### 36.9 Source registry for Kaggle supplement

Account-specific values above are observations supplied by the owner on 8 December 2026 and an earlier audit, not generic Kaggle promises. The following primary documentation was consulted for the current CLI and notebook behavior; check installed CLI help/current docs again before use:

- Kaggle Notebooks documentation (versions, storage, compute and session limits): https://www.kaggle.com/docs/notebooks
- Official CLI repository: https://github.com/Kaggle/kaggle-cli
- Notebook commands and accelerator identifiers, metadata pull, no-run, status and version-specific output: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- Notebook metadata format: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md
- Official CLI implementer guide: https://github.com/Kaggle/kaggle-cli/blob/main/skills/SKILL.md
- CLI changelog (quota/log command additions and version-dependent behavior): https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md
- GPU usage guidance: https://www.kaggle.com/page/GPU-tips-and-tricks
- Account settings/actual entitlement: https://www.kaggle.com/settings

No MCP connection, actual project GPU benchmark, checkpoint recovery, local environment inventory or independent notebook-access verification was performed by the author of this supplement. Those remain explicit open items, with MCP optional and not required for project delivery.


---

## 37. Current amendment: mandatory requirements, data permissions and Kaggle-first execution

**Date:** 8 December 2026. **Precedence:** This amendment supersedes conflicting statements about compute priority, current environment evidence and the owner's intended data setting in Sections 17–18, 23, 25, 28–31, 33–36. It does not expand the permitted implementation into general-purpose biometric identity-to-trajectory search. All previous research, scope limitations, phase gates, privacy protections and CLI approval rules otherwise remain in effect. Do not treat the historical starter prompt in Section 35.5 as current where it conflicts with this amendment.

### 37.1 Assignment requirements versus supported work

The owner has explicitly confirmed that the original assignment is compulsory, including the automatic recognition step; manual selection is not an equivalent substitute. Record the requested behavior without presenting it as an implemented capability.

| Professor-required behavior (owner's account) | Status of this handover |
|---|---|
| External portrait of a person as query | Mandatory original requirement; unresolved in integrated prototype |
| Automatic facial identification in the recording, with evidence and an inconclusive state | Mandatory original requirement; independent consent-based two-image verification is a distinct experiment, not fulfillment |
| Automatic association of facial identity with the corresponding body track | Mandatory original requirement; unresolved and not specified for implementation here |
| Temporary numerical track/object IDs | Supported for controlled anonymous or synthetic non-biometric object tracking |
| Earlier and later visible appearances, even when the face is unavailable | Supported for permitted selected subjects/objects; not proof of biometric identity |
| Visible-body/object masks, source timestamps and clips | Supported within the controlled scope |

No metric or model selection has been demonstrated for the entire original assignment. A synthetic non-biometric reference retrieval demonstration plus a separate facial verification study is a partial deliverable, not a complete implementation. Do not imply that accuracy alone is the outstanding issue. The outstanding integrated functionality is material, and the owner has not accepted a reduced assignment as equivalent. Do not proceed into substantial scope-dependent work merely on the assumption that the partial deliverable fulfills the professor's grading criteria.

### 37.2 Dataset provenance and purpose-specific permission

The owner reports a telephone discussion with dataset providers: the synthetic portions use fictional computer-generated human-looking characters, and the non-synthetic recordings involve consenting, compensated participants. The specific providers, dataset releases, scope of consent and written terms from that discussion have not been furnished. Record this as owner-reported evidence, not an independently established fact for every dataset. No legal determination is made here. Public availability, participant compensation, research intent and a general license do not by themselves establish permission for biometric identification, cloud processing, publication or downstream reuse.

Fresh source checks on 8 December 2026:

| Source | Verified statement | Implication |
|---|---|---|
| [MOTSynth official project](https://aimagelab-legacy.ing.unimore.it/imagelab/page.asp?IdPage=42) and [paper](https://arxiv.org/abs/2108.09518) | Pedestrian data generated with a game engine (GTA V) | Candidate for permitted synthetic anonymous tracking and mask experiments; verify asset rights and release details; no independent external-portrait benchmark established |
| [PersonPath22 official project and license](https://amazon-science.github.io/tracking-dataset/personpath22.html) | Explicit participant consent and redistribution rights are stated. The license section expressly asks researchers not to identify the people or generate biometric information. | Do not use this dataset for biometric identification or identity-linked experiments. A reported phone call does not override the published restriction. |
| [DanceTrack official repository](https://github.com/DanceTrack/DanceTrack) and [project](https://dancetrack.github.io/) | Non-commercial research use; annotation license stated separately | No specific permission for biometric identification established by these sources; anonymous benchmark only if appropriate |
| [Kubric official repository](https://github.com/google-research/kubric) | Existing synthetic-object research lead from earlier sections | Use for non-biometric fixtures if permitted; no fresh license audit claimed |

For every proposed dataset, make a short provenance ledger: exact title/version, official URL, recorded versus generated subjects, what consent covers, task-specific license and restrictions, permission for cloud processing, source annotations, retention/deletion terms, evidence date, and disposition. Unknown means unverified, not approved. Do not acquire or transfer real participant data to Kaggle. Keep any independent authorized two-image verification study local and separate. No live cameras, arbitrary public surveillance footage, real-person identity search or biometric-to-track integration is included in the executable plan. Do not attempt to infer identity from anonymous IDs.

### 37.3 Model and implementation decisions retained for the bounded experiments

The current supported deliverable remains an automatic reference-based synthetic non-biometric retrieval and segmentation experiment (using unique synthetic visual identifiers for retrieval; simulator IDs reserved for evaluation), and optionally a separately authorized two-image facial verification experiment. The baseline SAM 2.1 model family, PyAV timestamp layer, FFmpeg export, temporary object IDs, independent evaluator and existing Python stack remain selected. ArcFace is a research method for the separate verification study, not a finalized checkpoint or a model chosen for video identity search. JEPA, LLMs and a new classifier are not mandatory dependencies. No need for custom training until a supported task requires it. Model-specific dependency compatibility, precision and actual memory consumption remain to be tested. No new biometric association design, code, checkpoint or model recommendation is added in this revision.

### 37.4 Earlier environment audit (owner supplied, not independently reproduced)

An earlier audit reported native Windows Python 3.12.10 and 3.11.9, RTX 4050 Laptop GPU with 6,141 MiB reported memory, i7-13650HX, 23.7 GiB RAM, approximately 53 GiB free disk, a 56 GiB Docker disk image, existing CUDA PyTorch in other projects (2.11.0+cu128 and 2.5.1+cu121), and no local SAM weights or FFmpeg/ffprobe. A suspected cached PyTorch wheel is unconfirmed. CLI 2.2.5 supports `--no-run` according to the audit; the private notebook was reported complete with 29.90 of 30 hours remaining at the time of the check. These are historical observations, not current free-space or quota guarantees. The owner objected to duplicating the large local GPU environment. No installation or GPU job is claimed in this revision. Verify any material values before relying on them.

### 37.5 Current compute policy: Kaggle-first, lightweight local development

Use the laptop for code, Git, documentation, small CPU tests and application development. Reuse existing compatible local tools; do not install a fresh CUDA PyTorch stack, download model weights, or mirror large datasets locally by default. Keep a portable project structure and environment manifest. A local GPU test is optional only if a safe existing environment is available or a demonstrated need warrants owner approval; it is no longer a mandatory Phase 0 exit condition. Do not alter other project environments. Do not delete Docker, caches or files without separate authorization. The earlier 500 MB download approval threshold and 20 GiB free-disk floor are retained as proposed operating limits for approval; no large install has been authorized by this amendment.

Use Kaggle for explicitly approved permitted synthetic/non-human model runs beginning at Phase 3, without requiring a duplicate local GPU run first. Keep the original verified notebook `shreyassingh26/notebook5f9072987f` and immutable snapshot; confirm remote operations and versions. Use its existing environment if compatible, check actual quota and disk, do not waste GPU hours on idle or avoidable repeated runs. The two T4 devices each have about 15 GiB usable VRAM; the observed working disk was about 19.5 GiB and weekly quota 30 hours. These are not pooled GPU memory or permanent storage. Section 36's approval, privacy, reproducibility and persistence rules remain binding. Prove persistence with a small harmless artifact before relying on it. Colab/university compute only if needed; paid services require approval. Avoid uploading sensitive recordings or portraits. A Kaggle-first strategy is not authorization to execute an excluded workload.

### 37.6 Updated phase gates and immediate action

- Phase 0: preserve the completed audits, snapshot the notebook, record source/license and scope status, inspect free storage without modifying existing environments, and prepare a lightweight local workspace. Do not reinstall the CUDA stack. Do not start remote GPU jobs.
- Phase 1: establish provenance and allowed use; select a small existing synthetic dataset subset and its annotations for the supported tasks, with a frozen evaluation protocol. Do not download all benchmark datasets, generate a replacement dataset or install rendering software.
- Phase 2: implement media timing and evaluator CPU tests; distinguish exact source timestamp mapping (pass/fail on known fixtures) from event boundary error (measured separately). Freeze visibility, unknown and reference-frame scoring rules before validation.
- Phases 3–5: after explicit approval of a bounded permitted run, use Kaggle for SAM baseline, controlled retrieval and validation. Record memory and precision; T4 native BF16 support is not assumed. Chunk/lazy loading for long permitted object videos is a candidate only if the measured baseline needs it; validate any change.
- Phase 6: optional independent consent-based verification study, local and separate. Do not connect it to tracking outputs.
- Phases 7–10: conditional improvements, held-out test, application and candid submission only within the supported scope. No promise that a completed bounded prototype meets every original professor requirement.

### 37.7 Current instruction to the developer

Read the entire specification, with this amendment taking precedence. Record the full mandatory professor requirements separately from the supported prototype, and do not silently substitute manual selection for recognition or claim the full requirement is complete. Preserve the owner's report about consent, and verify dataset-specific written restrictions rather than treating every public dataset as authorized. In particular, honor PersonPath22's explicit restriction. Adopt Kaggle-first for permitted compute, retain lightweight local development and the prior CLI approval/persistence rules. Update the phase ledger with the reported audit, remaining gaps and exact intended workload; present a revised Phase 0 plan without installations or remote GPU runs. Do not expand the implemented scope or remove safeguards. The project owner needs an explicit account of the remaining mandatory but unresolved functionality before committing to a partial deliverable.


---

## 38. Final dataset-first and minimal-stack decision

**Date:** 8 December 2026. **Precedence:** This section governs dataset selection, tool selection and Phase 1 wherever earlier sections suggest creating synthetic research videos, recording props, installing rendering tools, or requiring new assets. Prior literature and alternatives are retained for historical context, not as current implementation requirements. Sections 36–37 continue to govern compute, privacy, approvals and the distinction between mandatory requirements and supported work.

### 38.1 Owner's decision

Use the existing professionally prepared computer-generated pedestrian dataset rather than creating a new dataset. MOTSynth is the primary synthetic-pedestrian candidate; existing Kubric/MOVi and other shortlisted benchmarks remain candidates for their previously documented, permitted tasks. No Blender, new rendering pipeline, custom character generation, or new dataset production. Do not add JEPA, an LLM, or custom model training as default dependencies. The owner wants a working baseline first, followed by measured improvement when necessary. Tiny hand-authored software test fixtures for timestamp arithmetic, evaluator tests and error handling are not a replacement research dataset and require no renderer.

### 38.2 Current stack and remaining gaps

| Component | Current decision |
|---|---|
| Existing synthetic pedestrian data | MOTSynth, subject to checking official access, license, available annotations and manageable subset size |
| Separate reference portraits in MOTSynth | Not verified; do not assume they exist or claim a portrait-to-video benchmark is provided |
| General-object benchmark data | Previously shortlisted existing datasets for their permitted tasks; no bulk acquisition |
| Independent two-image verification | ArcFace research family, separate authorized experiment; exact checkpoint not selected |
| Controlled segmentation and tracking | SAM 2.1 baseline; temporary object IDs |
| Timekeeping and export | PyAV and FFmpeg |
| ML runtime | PyTorch on Kaggle, subject to compatibility |
| Development | Lightweight local code, documentation, tests and application work |
| Blender, new renderer, JEPA, LLM | Not part of the current baseline |
| Integrated biometric face-to-body association | Mandatory in the professor's original assignment; unresolved and not included in the executable plan |

Use dataset annotations as independent ground truth; do not pass hidden identity or test-mask labels into inference and then claim independent automatic recognition. The owner's report that data includes synthetic characters and consenting compensated participants is retained; it is not independently verified blanket authorization. PersonPath22's previously documented biometric-use restriction remains binding. Do not infer that a dataset is approved for a new use simply because it is publicly downloadable.

### 38.3 Instructions for the implementer

1. Begin with the existing environment audits and Kaggle CLI setup, not a new local CUDA install.
2. Inventory existing dataset access and annotations. Check provenance, license, size and the scope of available reference data. Report any missing annotation or reference format as a blocker, without downloading unrelated data or commissioning a replacement dataset.
3. Select the smallest appropriate existing-data subset for the supported experiment. Follow independent evaluation rules and preserve frozen splits. Obtain approval before major downloads, notebook pushes or GPU runs.
4. Retain SAM 2.1, PyAV, FFmpeg and Kaggle-first execution for the supported pipeline. Keep any separately authorized verification experiment independent. Do not introduce new model families simply to make the architecture more complex.
5. Keep the professor's complete mandatory requirement ledger visible. Manual selection, synthetic metadata and anonymous tracking do not establish that integrated automatic facial identity-to-body association has been implemented. Do not represent this revision as a complete solution to the assignment.

**Change status:** documentation update only. No new dataset has been acquired, no software installed, no GPU job launched, and no new model or benchmark result validated. The presence of suitable MOTSynth reference portraits and the integrated biometric implementation remain unresolved.


---

## 39. Facial recognition literature and evaluation addendum

**Date checked:** 8 December 2026. **Evidence level:** official publication landing pages, abstracts and NIST program documentation, not a complete rereading of each paper or a reproduction of its results. Some foundational references below are already present elsewhere in the specification; they are consolidated here for navigation. New sources and existing ones are both included. No ranking of recognition checkpoints for person search or new biometric implementation is supplied.

### 39.1 Clarification of the actual requirement

The owner explicitly requests a reference portrait and a prerecorded multi-subject video, automatic identification of matching facial appearances, and retrospective body tracking. This is video-based person search with retrospective tracking, not merely a two-image face verification experiment. It remains mandatory in the original assignment and unresolved in the supported prototype. The independent two-image verification work in Section 32 must not be represented as satisfying it. MOTSynth remains the existing synthetic pedestrian candidate for permitted segmentation and tracking; the availability of independent portraits suitable for a facial identification benchmark is not established. No Blender, new rendering pipeline, JEPA or LLM is introduced by this addendum.

### 39.2 Research references

| ID | Paper or official evaluation | Direct reference | Relevance and evidence limits |
|---|---|---|---|
| FR-01 | Deng et al., ArcFace: Additive Angular Margin Loss for Deep Face Recognition, CVPR 2019 | https://arxiv.org/abs/1801.07698 ; https://doi.org/10.1109/CVPR.2019.00482 | Foundational facial representation learning for the independent verification research. ArcFace is a loss function, not a unique architecture or a checkpoint. Its paper is not evidence of performance on the proposed synthetic video task. |
| FR-02 | NIST, Face in Video Evaluation (FIVE), NISTIR 8173, 2017 | https://www.nist.gov/publications/face-video-evaluation-five-face-recognition-non-cooperative-subjects ; https://doi.org/10.6028/NIST.IR.8173 | Historical independent evaluation of recognition in videos. A government evaluation report, not a downloadable model or a project implementation specification. |
| FR-03 | NIST, FIVE 2024 program | https://pages.nist.gov/frvt/html/frte_five.html | Documents the distinction between open-set video identification and image-pair verification. Program reference, not a pretrained model. |
| FR-04 | NIST, FRTE 1:1 Verification | https://pages.nist.gov/frvt/html/frvt11.html | Independent reference for false match and false non-match rates in the standalone verification task. Do not transfer reported scores to another protocol or dataset. |
| FR-05 | Schlett et al., Face Image Quality Assessment: A Literature Survey | https://doi.org/10.1145/3507901 ; https://arxiv.org/abs/2009.01103 | Surveys facial image quality and its relationship to biometric utility. Useful background for understanding why visual quality matters, not a selected model or deployment method. |
| FR-06 | NIST, Face Recognition Vendor Test Part 3: Demographic Effects, NISTIR 8280, 2019 | https://www.nist.gov/publications/face-recognition-vendor-test-part-3-demographic-effects ; https://doi.org/10.6028/NIST.IR.8280 | Documents differences in error rates across demographic groups. An evaluation and limitations reference. |
| FR-07 | Guo et al., On Calibration of Modern Neural Networks, ICML 2017 | https://proceedings.mlr.press/v70/guo17a.html | General research on the relationship between confidence and actual correctness. Relevant to scientific interpretation of scores; not a face identification benchmark. |
| FR-08 | Geifman and El-Yaniv, SelectiveNet: A Deep Neural Network with an Integrated Reject Option, ICML 2019 | https://proceedings.mlr.press/v97/geifman19a.html | General research on abstention and selective prediction. Not a requirement to train or deploy SelectiveNet. |

### 39.3 Interpretation and disposition

- **Image-based recognition:** FR-01 is the retained foundational research reference for the independent, authorized image-pair study; the exact checkpoint has not been selected.
- **Video-based recognition:** FR-02 and FR-03 establish the evaluation research area and the distinction from image-pair verification; they do not establish a selected runnable model for this project.
- **Quality and confidence:** FR-05 through FR-08 provide background on limitations, uncertainty and evaluation. A similarity score is not automatically a calibrated probability of correctness. No quality-aware model has been selected for deployment, and these sources are not an instruction to add another network.
- **Dataset and compute:** retain Section 38 and Kaggle-first execution under Sections 36–37. No new dataset, package, checkpoint, or GPU run is approved by this literature amendment.
- **Scope gap:** the mandatory integrated portrait-to-video biometric identity-to-body linkage remains unresolved and is not an executable component of this specification. No inference should be drawn from the inclusion of research citations that the complete professor-required system has been implemented or validated.

**Revision status:** literature-only update. No new training, downloads, software installation, or experiments performed. The references are background and evaluation evidence, not a model-selection decision for integrated person search.
