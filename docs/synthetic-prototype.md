# Synthetic-character demonstration: options (9 December 2026)

**Status:** proposal, not approved. Nothing was built, installed or run.

**What the demonstration is:** a reference picture of a fictional character is shown, the character is chosen from a closed asset library, renderer metadata gives its body mask, SAM 2.1 tracks it, and annotated footage, timestamps and clips come out.

**Label on every output:** "Metadata-backed association on computer-generated characters. No face or appearance recognition. CR-01, CR-02 and CR-03 are unmet."

The picture's pixels are never used: swap the picture, keep the asset ID, and the output is identical.

## Option 1 (recommended): reuse MOTSynth, nothing to install

### Found in the local file `051/coco/051.json`

- Every annotation has `ped_id`, `model_id` and `attributes` (11 slots: head, mask, hair, torso, legs, bags, shoes and so on). `model_id` and `attributes` are constant within a track.
- All 61 tracks have distinct (`model_id`, `attributes`) pairs.
- All 7,148 mask rows match the MOTS file by identical run-length string, with no conflicts, so `ped_id` links to the mask ID (7 to 2007, 9 to 2009, 24 to 2024).

The [paper](https://arxiv.org/abs/2108.09518) reports 579 base models varied into over 9,519 identities. So (`model_id`, `attributes`) can serve as the asset ID **inside one clip**.

### What it shows and does not show

| Shows | Does not show |
|---|---|
| Library entry, to renderer ID, to mask, to tracking, to timestamps and clips | Recognising anyone from a picture |
| Tracking errors against exact ground truth | That the same asset ID in another clip looks the same (unverified; `attributes` may omit colour or texture) |
| | An independent portrait: the picture is cut from the same video |

Pictures are weak portraits. The largest head-top-to-neck length per track has a median of about 17 px; only 5 of 61 tracks reach 60 px (target 2009: 44 px). Use an upper-body crop and call it a "reference crop".

**A crop from another clip** needs COCO files of other sequences (a download), and a repeat of one of 9,519 identities may not turn up in a few files. Not planned.

### Components

1. `scripts/asset_library.py`: read the COCO file; write one card per character (asset ID, crop from a frame other than the prompt frame, mask track ID).
2. `scripts/asset_demo.py`: given an asset ID, check the link, load the matching prediction file, write annotated video, `appearances.csv` and one clip per appearance. Reuses `retro/media.py`, `retro/predictions.py`, `retro/masks.py`, and `appearances()` and `draw()` from `scripts/make_demo.py`.
3. One CPU test: an unknown asset ID or a mismatched prediction file fails clearly.

### Interface

The prediction format (`retro-predictions/1`) stays unchanged, including `target_source: manual_prompt`: an operator still chooses, and the box still comes from ground truth. A sidecar records the link:

```json
{"format": "retro-asset-link/1", "asset_id": "motsynth:523:0.0.0.0.0.0.0.0.0.0.0",
 "sequence": "051", "mask_track_id": 2009, "association": "renderer_metadata",
 "biometric": false, "reference_crop_frame": 1178,
 "prediction_file": "051_2009.jsonl", "prediction_sha256": "..."}
```

Frame numbers here count from 0. Timestamps are source PTS; whether a predicted appearance is *right* is a separate matter. Show the ground-truth intervals beside the predicted ones.

### Cost

| Item | Amount |
|---|---|
| Hours (estimate) | 4 to 6 |
| Downloads, GPU | None, using the stored Phase 3 predictions for 051 |
| Library | 3 tracked characters: 2009 works (F1 0.83); 2007 (0.13) and 2024 (0.01) mostly fail |
| Optional: add the 144 characters (2036 is a good case, F1 0.74) | `144.json` from the 32.6 GB COCO archive, one member only; size not checked (archive average about 43 MB). Needs approval. +1 h |
| Optional: track another 051 character | Kaggle run, about 0.15 to 0.3 GPU h, plus about 2 h for a demo manifest (`run_phase3.py` reads only the frozen one). Needs approval |

### Licence

The dataset page states CC BY-NC-SA 3.0 (`data-provenance.md`); the `licenses` field inside `051.json` says CC BY-NC 2.0. Keep pictures and clips local, non-commercial and attributed. Rockstar's GTA V terms are unchecked.

## Option 2: render our own scene in Blender

**Needs the owner to lift decision D3 and the "no Blender, no generated replacement data" condition (`HANDOFF.md`).**

### Already present

Blender 5.2 LTS is installed (about 0.9 GiB; a 5.2.2 installer is on disk). No MPFB or character assets were seen. It was not launched. RTX 4050 (6 GB), 36.7 GiB free disk.

### Downloads needing approval

| Item | Size | Licence |
|---|---|---|
| [MPFB](https://static.makehumancommunity.org/mpfb/downloads.html) 2.0.18 | about 41 MB (size of older builds; 2.0.18 unchecked) | Code GPLv3, assets CC0, no claim on renders ([licence](https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md)) |
| [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) | 280.7 MB (HEAD) | CC0 |
| Fallback: [Universal Base Characters](https://quaternius.com/packs/universalbasecharacters.html) | about 122 MB (listing) | CC0; 6 bodies, little or no clothing variety |
| [Universal Animation Library](https://quaternius.com/packs/universalanimationlibrary.html) (walk) | about 15 MB (listing) | CC0 |

Other [asset packs](https://static.makehumancommunity.org/assets/assetpacks.html) are CC0 or CC-BY; use CC0 only. [Mixamo](https://helpx.adobe.com/en/creative-cloud/faq/mixamo-faq.html) is excluded because it needs an Adobe ID.

### Design

- **Characters:** 3 to 5, built by script (`HumanService` in MPFB, [samples](https://github.com/makehumancommunity/mpfb2)), varying shape targets, skin, hair and clothes. Each gets a fixed asset ID.
- **Motion:** MPFB's packs list poses, not a walk. Retarget the library walk, or keyframe a simple one.
- **Portrait:** a separate head render of the same asset, which is a real advantage over option 1.
- **Masks:** a second Workbench pass per frame with flat object colour and anti-aliasing off; every body, hair and clothing object of a character gets its colour. This avoids the compositor, whose Python API changed in 5.0. Alternatives: Object Index (Cycles only) or [Cryptomatte](https://docs.blender.org/manual/en/5.1/render/layers/passes.html).
- **Rendering:** `blender -b -P render.py`. Cycles can use the CPU; EEVEE does not use CUDA. Speed on this laptop is unmeasured.

### Interface to the existing code

- Video: 1920×1080, 20 fps, about 600 frames, one H.264 MP4 stream (encode with PyAV). Keeping 1080p avoids changing the size constants in `retro/dataset.py`.
- Truth: `mots/gt.txt` in the existing layout (`frame mask_id 2 1080 1920 rle`, frames from 1, encoded with `retro.masks.encode`).
- A separate demo manifest with `video.bytes`, `zip_crc32` and `targets[]` (`mask_track_id`, `reference_frame`, `prompt_box_xywh`). `kaggle/phase3/track.py` already takes a manifest, video path and frame count in its job file.
- New Kaggle wrapper: `run_phase3.py` fetches only 051 and 144. The rendered video must be uploaded (external transfer, needs approval).
- Outputs and sidecar: as in option 1.

### Cost

12 to 20 hours (estimate, wide): MPFB set-up 1 to 2, characters 2 to 4, walk 2 to 5, scene, render and masks 3 to 4, Kaggle path and run 2 to 3, outputs and checks 2. GPU about 0.15 h per target.

## Risks

| Risk | Option | Response |
|---|---|---|
| Demonstration read as person search | both | Fixed label on video, CSV and report |
| Only one clearly good tracked character without a download | 1 | Show the failures; ask for `144.json` |
| SAM 2.1 switches to another person (Phase 3) | both | Report it; do not hide it |
| MPFB on Blender 5.2 untested; [2.0.14](https://static.makehumancommunity.org/mpfb/releases/release_2014.html) fixed 5.1 glitches | 2 | Stop after 2 h if it fails |
| Retargeted walk or clothing looks broken | 2 | Straight paths, fixed camera |
| A clean rendered scene tracks unrealistically well | 2 | Say it is easy by construction; no accuracy claim |
| Competes with the running model-improvement round | 2 mostly | Option 1 first |

## Recommendation

Do **option 1** by the deadline; it fits with time to check it. Do not start option 2 for this deadline unless the owner lifts D3, option 1 is finished by the evening of 9 December, and a hard stop is set for 8 AM on 10 December. Even then, finishing is doubtful.

Neither option meets CR-01 to CR-03. Whether the professor accepts this is still unasked.

## Not checked

- Any COCO file other than 051; whether asset IDs agree across clips.
- Other synthetic datasets with identity and masks (only MOTSynth was examined).
- Blender or MPFB behaviour on this laptop. `docs.blender.org` and `extensions.blender.org` refused fetches, so Blender statements rest on search excerpts and general knowledge.
