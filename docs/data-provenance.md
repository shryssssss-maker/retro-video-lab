# Data provenance and access

## MOTSynth (checked 8 December 2026)

| Item | Finding |
|---|---|
| Source | [MOTChallenge MOTSynth page](https://motchallenge.net/data/MOTSynth-MOT-CVPR22/); files at `https://motchallenge.net/data/<name>.zip` |
| License | CC BY-NC-SA 3.0, non-commercial, as stated on that page. No statement about Rockstar's GTA V terms was found |
| Subjects | Computer-generated characters |
| Access used | Plain HTTPS; no sign-in or agreement prompt was presented |
| Redistribution | No dataset file is committed to this repository |

### Archive sizes (server headers)

| Archive | Size |
|---|---|
| MOTSynth_1 / _2 / _3 (video) | 61.54 / 59.28 / 47.40 GiB |
| mots_annotations (masks) | 5.19 GiB |
| mot_annotations (boxes) | 0.57 GiB |
| coco_annotations | 30.33 GiB |

**Single sequences can be extracted** with HTTP range requests (`scripts/remote_zip.py`). Members are named per sequence.

### Phase 1 selection (`scripts/select_data.py`)

| Item | Finding |
|---|---|
| Sequences listed | 764, of which 544 static camera (272 of those at night) |
| Fetched | `seqinfo.ini` for all 764; box and mask files for 24 sequences |
| Rejected | 14, all on `id_link` and `missing_masks` |
| Transfer | About 222 MB compressed for those members; 414 MB unpacked. No video |
| Checksums | In `manifests/segmentation-v1.json`: SHA-256 for annotation files; size and ZIP CRC-32 for video, not yet downloaded except 051 |

**Annotation defect:** the rejected sequences contain mask rows with the ID `10000`, repeated for different people in one frame. Rejected sequences stay on disk under `data/`, unused.

### Sequence 051 (development only)

Static camera (`isMoving=0`), clear weather, 1920×1080.

| File | Bytes | SHA-256 |
|---|---:|---|
| video/051.mp4 | 87,536,011 | 0D3155F88189BA22B0A842DDC9306B00BDC01D2A398E22B02D7EB481503A7EE2 |
| mot/gt.txt | 1,128,355 | 37E7852038B45366338326FFD14E78535204D194A979A0F8BA92E38EA6DBB423 |
| mot/seqinfo.ini | 168 | C90CDFAE5D9EBC2123322A6BA879A81DCA52057793A9AE2FCB457E08FB1003DF |
| mots/gt.txt | 2,267,935 | B12CFC4C0B63B7659374C1B8DDF30C3295B3DC0EB395CAC2EE5DC84704198B5D |
| coco/051.json | 45,750,305 | 98D921E98066732C6F8D64EB9C0E7F7156900AB2C4E693AD5CFF78EE0991CCC0 |

The COCO file is not needed for the current protocol. The video is smaller than average (about 0.23 GiB per clip across the first archive).

**Transfer used:** about 205 MB on the laptop. About 88 MB of that was the video being fetched twice by a bug in the first version of the range reader, since fixed.

### Annotation compatibility (`scripts/check_motsynth.py`)

| Check | Result on 051 |
|---|---|
| Video | 1800 samples at a constant 20 fps (MP4 sample table) |
| Boxes (MOT) | 21,334 rows, frames 1–1800, 61 tracks, IDs 0–62 |
| Masks (MOTS) | 7,148 rows, frames 1–1800, 61 tracks, IDs 2000–2062, class 2, COCO compressed RLE |
| ID link | Mask ID is `2000 + box ID`; every mask has a box |
| Frame index | Annotation frame `n` is decoded frame `n−1` (the dataset's own frame extractor numbers from 1) |
| Mask coverage | No two masks share a pixel in 823 sampled pairs: consistent with visible pixels only |
| Boxes without masks | 14,186; **all** have visibility 0. No box with visibility above 0 lacks a mask |

So boxes include fully hidden people, and masks are the right ground truth for visible presence.

**Phase 2:** sequence 144 video was downloaded (198,139,372 bytes). Decoding, mask and overlay checks on 051 and 144, including a gap in the annotations at the picture border, are in `phase-2-results.md`. The owner's visual confirmation of the overlay is pending.

## Other sources

PersonPath22 is not used: its license page asks users not to identify people or generate biometric information. DanceTrack, MOT17 and other real-footage sets are not used.
