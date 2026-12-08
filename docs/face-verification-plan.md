# Face verification study: plan (prepared 9 December 2026, not run)

**This is a two-image verification study: "do these two rendered faces show the same fictional identity?" It is not video search. It takes no query portrait into a recording and links no face to a body track. CR-01, CR-02 and CR-03 in [requirements.md](requirements.md) remain unmet, whatever its results.**

Only computer-generated identities are used. No photograph of a real person, and no public benchmark of real faces (LFW, IJB-C and so on), is downloaded or scored.

Nothing has been downloaded, installed or run. `retro/verification.py` (pairs, split, metrics, intervals) is written and tested on made-up scores. The script that detects, aligns and embeds images is **not yet written**.

## 1. Models

"Published" means the authors' own figures on **real** faces, not reproduced here. IJB-C is TAR at FAR 1e-4. "Read" means the licence text or statement was read on the linked page on 9 December 2026.

| Model | Published accuracy | Licence of the **weights** (read) | Size | Notes |
|---|---|---|---|---|
| InsightFace `buffalo_l`, ResNet50, WebFace600K (ArcFace loss) | IJB-C 97.25, LFW 99.83 | "non-commercial research purposes only" ([model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)) | zip 288.6 MB | ONNX, so no PyTorch |
| OpenCV SFace (MobileFaceNet) | 0.9940 in [OpenCV's evaluation](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/README.md) (dataset not named in the table); no IJB-C found | Apache 2.0 for all files in the directory | 38.7 MB | ONNX, built into OpenCV. Training data not stated |
| AdaFace R50, WebFace4M | IJB-C 96.98 | Non-commercial research; commercial use needs an MSU licence ([LICENSE](https://github.com/mk-minchul/AdaFace/blob/master/LICENSE)). A [re-host by an author](https://huggingface.co/minchul/cvlface_adaface_ir50_webface4m) is tagged MIT on related cards: **conflict** | 175 MB | Needs PyTorch; BGR input |
| EdgeFace Base / S | LFW 99.83 / 99.78; IJB-C S 95.63, Base not given ([card](https://huggingface.co/Idiap/EdgeFace-Base)) | CC BY-NC-SA 4.0 | 73 MB (Base) | Needs PyTorch. The S repository refused anonymous access (401) |
| LVFace T to L, Glint360K | IJB-C 96.67 to 97.70 ([card](https://huggingface.co/bytedance-research/LVFace)) | Code MIT, **models non-commercial research only** | not stated | Highest published IJB-C found |
| TransFace S to L | IJB-C 96.45 to 97.61 ([repo](https://github.com/DanJun6737/TransFace)) | **No licence found** | not checked | Excluded |
| FaceNet (facenet-pytorch, VGGFace2) | LFW 0.9965 ([repo](https://github.com/timesler/facenet-pytorch)) | Repository MIT; nothing specific to the weights | 112 MB | 160x160 input, MTCNN; older |

**Recommended:**

1. **`buffalo_l` ResNet50** (`w600k_r50.onnx`) as the stronger model.
2. **SFace** as the small, permissively licensed second model.

Reason: both are ONNX, run on a CPU through OpenCV (or onnxruntime), share one detector and one aligned crop, and differ in size and licence. This is not a claim that ArcFace-type training is best. LVFace publishes a higher IJB-C, and AdaFace is designed for low quality. In the AdaFace paper, with R100 and WebFace4M, it beats ArcFace by 0.9 points on TinyFace rank-1 and 0.2 on IJB-C ([Table 3](https://arxiv.org/abs/2204.00964)). Such small margins on real faces say little about renders. If PyTorch is installed anyway, AdaFace is the first one to add.

**Robustness to lighting, pose, resolution and occlusion:** the figures above do not isolate these factors for the two chosen models, and I found no comparable per-factor results for them. Section 4 measures them.

**Detector and alignment:** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT, 233 KB). It returns [five landmarks](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/include/opencv2/objdetect/face.hpp). Both models expect a 112x112 crop warped to the five-point ArcFace template; `cv2.FaceRecognizerSF.alignCrop` produces it. For `buffalo_l`, convert to RGB and scale as (x - 127.5) / 127.5; check this against InsightFace's own loader before the run. YuNet has not been tested on DigiFace renders. The InsightFace detector in the same zip is not used.

## 2. Data

| Dataset | Verdict |
|---|---|
| **DigiFace-1M** (graphics renders) | **Use.** 10,000 identities with 72 images each, plus 100,000 with 5 ([repo](https://github.com/microsoft/DigiFace1M)) |
| GAN or diffusion sets (DCFace, Vec2Face/HSFace, SFHQ, Syn-Multi-PIE and others) | **Do not use.** Their generators learned from real faces, so a "fictional" identity may resemble or leak a real one. SFHQ is also not built as many images per identity |

DigiFace-1M facts:

- **Licence** ([Research Use of Data Agreement v1.0](https://github.com/microsoft/DigiFace1M/blob/main/LICENSE), read through a summarising fetch; read it yourself before accepting): non-commercial research only; no use of data or results in a commercial offering; redistribution only under the same terms with attribution; provided as is. Do not commit images to this repository.
- **Not free of real people.** The [paper](https://arxiv.org/abs/2210.02579) says the 3D face model was built from 511 scans, and the skin texture library from 208 scans, of real people who consented. The identities are synthetic combinations, but textures originate in real faces. **The owner must decide whether this satisfies "no real faces or biometrics" before any download.**
- **Variation:** pose, expression, lighting, background, accessories, hair. I found **no per-image labels**. Each 72-image identity has four accessory sets of 18 images; the file-name to set mapping is not documented.
- **Resolution:** the paper renders at 256x256 and trains on aligned 112x112 crops. The released size is not stated on the repository page; the zip sizes suggest 112x112 (inference).
- **Smallest official part:** `subjects_0-1999_72_imgs.zip`, 2,938,553,163 bytes (HTTP HEAD). The server accepts byte ranges, so reading only the chosen members (roughly 160 MB, estimate) is possible but needs its own small script.

**Is it enough for an independent test?** Yes for a controlled study on renders: many identities and images, and neither chosen model should have trained on it, since both appear to predate DigiFace (2022; inference from release dates, and SFace's training data is not documented). No for any statement about real faces. DigiFace was made to **train** recognisers.

**Domain gap:** both models learned from real faces. I found no published results of real-trained models verifying DigiFace images, so the error level is unknown. Related work is mixed: GAN-based synthetic benchmarks [can track real ones](https://arxiv.org/abs/2106.04215), while a [2026 study](https://arxiv.org/abs/2607.14932) finds that fidelity varies widely between synthetic sets (DigiFace not included). Results here rank behaviour on these renders only.

## 3. Protocol

Fix all of this, and write the manifest, before any score is computed. Seed: `20261209`.

1. From part 1, take 1,000 identities and 8 images each, chosen by the seed. Record the file names and SHA-256.
2. `split_identities`: 500 calibration, 500 evaluation. No identity appears in both.
3. `generate_pairs` once per split: 10 genuine pairs per identity (5,000) and 50,000 impostor pairs.
4. Score: cosine similarity of L2-normalised embeddings, separately per model.
5. **Pilot** on 50 calibration images: detection rate, and a look at the aligned crops. The images are tight crops, so pad them before detection. If detection stays below 95 %, change the preprocessing here, record it, and only then continue.
6. If no face is found, the pair has no score. It is **inconclusive**, counted and reported, never silently dropped or called "different".
7. On clean calibration pairs only, `calibrate(target_far=0.001, target_frr=0.02)` per model:
   - score >= T_same: **same**
   - score < T_different: **different**
   - otherwise: **inconclusive**
8. Run evaluation once. Thresholds do not change, for any condition.

**Metrics on evaluation:** ROC; EER; TAR at FAR 1e-2 and 1e-3 (`tar_at_far`, descriptive only); at the fixed thresholds, the same / different / inconclusive shares for genuine and impostor pairs; failure-to-detect rate. 95 % intervals from `bootstrap_identities` (1,000 resamples of identities, not pairs). `roc`, `eer` and `tar_at_far` take scored pairs only; `decision_rates` includes the missing ones. FAR 1e-4 is not reported: too few identities to support it.

## 4. Conditions

Applied to the second image of each pair, **after** alignment, so that recognition is measured separately from detection. The first image stays clean.

| Slice | How |
|---|---|
| Clean | as released |
| Low resolution | downscale to 56, 28 and 14 px, then back to 112 |
| Low light | gamma 2.5 |
| Occlusion | black lower third of the crop |
| Pose (observed, not controlled) | pairs grouped by a yaw proxy from the landmarks (nose offset between the eyes); cut points fixed on calibration. It is not a measured angle |

These are simple image operations, not physical lighting or occluders. Low light and occlusion results do not carry over to real footage.

## 5. Cost

| Item (each needs approval) | Size |
|---|---|
| DigiFace-1M part 1 | 2.94 GB |
| `buffalo_l.zip` ([release v0.7](https://github.com/deepinsight/insightface/releases/tag/v0.7)) | 288.6 MB |
| SFace ONNX | 38.7 MB |
| YuNet ONNX | 0.23 MB |
| `opencv-python-headless` wheel (install) | 47.8 MB |
| `onnxruntime` wheel (only if OpenCV cannot load the ResNet50) | 16.7 MB |

About 3.4 GB in all. NumPy and Pillow are already in `.venv`; no CUDA, PyTorch, account or GPU.

CPU time on a laptop i7 (**estimates, not measured**): 48,000 embeddings per model (8,000 images x 6 versions); ResNet50 30 to 80 minutes, SFace under 15; bootstrap in pure Python 15 to 30 minutes. Writing and checking the embedding script: 2 to 3 hours. This is the main risk against the 10 December, 4 PM IST deadline.

## 6. Acceptance

The study is **valid** only if all hold:

- manifest, seed and thresholds were recorded before evaluation scoring, with no identity shared between splits;
- the tests in `tests/test_verification.py` pass;
- detection failure on clean evaluation images is at most 5 %;
- every number is reported with its interval, for both models and every slice, including bad ones;
- the opening statement of this page appears with the results.

A model is called **usable on these renders** only if, on clean evaluation pairs at its fixed thresholds: false "same" among impostors is at most 0.002, false "different" among genuine pairs is at most 0.04 (both twice the calibration target), and genuine pairs decided "same" are at least 80 %. These bars are choices made in advance, not literature values. Failing them is a result, not a reason to retune.

## 7. Open risks

- Real-scan origin of DigiFace textures (section 2) may rule out the dataset.
- Genuine pairs may span different accessory sets (hair, glasses, headwear) and be much harder than ordinary photos of one person.
- Random 3D identities may be less or more alike than real people, which shifts FAR.
- Whether a student assignment counts as "non-commercial research" under these licences is the owner's call.
- Not researched in depth: TopoFR, GhostFaceNet weight licences.
