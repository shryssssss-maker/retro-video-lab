# Environment record (8 December 2026)

## Laptop (read-only checks; nothing installed or changed)

| Item | Observed |
|---|---|
| GPU | RTX 4050 Laptop, 6141 MiB total, 5921 MiB free, driver 581.86 |
| CPU / RAM | i7-13650HX; 23.7 GiB total, 9.2 GiB free at check time |
| Disk C: | 49.3 GiB free (50.6 earlier the same day; 53 at the first audit) |
| Python | 3.12.10 (default), 3.11.9 |
| Default interpreter packages | numpy, av, pytest, cv2, torch: none present |
| FFmpeg / ffprobe | Not on PATH |
| Kaggle CLI | 2.2.5, signed in as the owner |

CUDA PyTorch environments belonging to other projects were reported by the first audit and were not touched. Their existence was not rechecked.

## Kaggle (from the saved batch run log; no new run)

| Item | Observed |
|---|---|
| GPUs | 2 × Tesla T4, 15360 MiB each, driver 580.178.04 |
| RAM / CPU | 31.35 GiB total, 29.58 GiB available; 4 logical CPUs |
| Working disk | 19.52 GiB total, 19.50 GiB free |
| Software | Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, numpy 2.1.3, opencv-python 4.14.0.94, pandas 2.3.3, scikit-learn 1.6.1, FFmpeg at /usr/bin/ffmpeg |
| Quota | GPU 29.90 of 30.00 h left, TPU 20 h; refresh 2026-12-12 00:00 UTC |

**Checked in Phase 3 (9 December):** SAM 2 installs and its CUDA extension builds (nvcc 13.0); PyAV 19.0.2, hydra-core 1.3.2 and iopath 0.1.10 installed without changing PyTorch. Details in `phase-3-results.md`. Quota after Phase 3: 29.37 of 30 h.

## Preserved notebook

`kaggle/original_snapshot/` is a fresh pull of `shreyassingh26/notebook5f9072987f`. Do not edit it; work from a copy.

| File | SHA-256 |
|---|---|
| notebook5f9072987f.ipynb | C4117917FD608BF1B325E8AAE944980536226B0AB5D56DB0FFC2DCA3784AFBF9 |
| kernel-metadata.json | D631F2F7D803F053C5619637C068209709A2DEC9C131F506A863660FFB07C58C |

Last run log: `kaggle/run_evidence/last_run.log`.

## Known issue

The saved Kaggle login stopped being accepted on 8 December while `kaggle auth login` still reported "already logged in". `kaggle auth login --force` fixed it. The cause is unknown.

## Installed in Phase 2

A project-only CPU virtual environment `.venv` (`requirements-dev.txt`), 167,692,876 bytes. No CUDA packages.
