# Specification changes: V2.4 to V2.5

Current: `docs/MASTER_SPEC.md`. The first commit of that file is V2.4; later commits apply the corrections, so the Git history shows each change. The untouched V2.4 file is kept outside the repository.

| Problem in V2.4 | Change |
|---|---|
| Three stacked version notices and "supersedes" chains | One status and decisions block; superseded text replaced |
| Local-first compute (§1, ADR-005, §17, §18, §30, §33, §36) alongside Kaggle-first (§37) | Kaggle-first throughout |
| §37.3 promised automatic reference retrieval by "synthetic visual identifiers" | Removed; manual selection stated, with the unmet requirements |
| Unmet compulsory requirements only in later chapters | Added to the header and §3.1a |
| Presence-only frame scoring could count the wrong subject | IoU ≥ 0.5 match required (§19.2) |
| Two target tables with different timestamp targets | One table (§20.2); mapping is pass/fail, boundary error measured separately |
| Custom recorded or rendered test cases, forbidden by §38 | §11 rewritten around MOTSynth and CPU fixtures; long duration marked uncovered |
| MOTSynth "not necessary" (§27) and "primary" (§38) | Primary, with license |
| SAM 2.1 variant open | Base Plus, provisional |
| Duplicate roadmap (§23 and §31) | §31 only |
| Starter prompt referring to V2.3 | Rewritten |
| Unverified CLI, quota and inventory statements | Replaced with observed values |
| "non-human object" wording for what is now synthetic pedestrian data | "synthetic target" where the narrower wording was stale |

Section numbers are unchanged. Historical literature chapters (§6 to §8) were left as they were.
