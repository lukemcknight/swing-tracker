# Clubhead detector research log

Append-only. One verified finding per entry. Entries are off-limits for repeat
coverage in later runs — read this whole file before researching.

**Note on repo state (2026-12-04):** this log's brief assumes a trained
YOLO11n/CoreML model with measured camouflage and motion-blur failure stats
(82%/77%/85.9%, elongation 1.60/3.01, etc.). As of this run, the repo (branch
`mvp/club-path-replay`) is still at Phase 0 of
`docs/superpowers/specs/2026-05-21-clubhead-detector-v2-design.md`: the only
trained model is the old CreateML `swing-tracker-ml 6` baseline (30.4%
detection, see `ml/clubhead/eval/baseline/createml-v6.md`), and
`v1-failure-analysis.md` / `data-engine.md` do not exist yet. Treat findings
below as prospective — useful for the planned v2 build, not yet validated
against a real failure analysis of this model.

---

## 2026-12-04 — CaddieSet: launch-monitor golf swing dataset (dead end for imagery)

**What it is:** CaddieSet, a 2025 CVPR Workshop (CVSports) paper pairing golf
swing video with ball-flight data from a camera-based launch monitor, 924
shots from 8 golfers, FACEON and DTL (down-the-line) camera views. Code/data
repo: `github.com/damilab/CaddieSet`.

**URL:**
- Paper: https://arxiv.org/abs/2508.20491 (could not re-fetch to confirm
  abstract text this run — arxiv.org is not reachable from this session's
  network policy; relied on earlier search-result summaries)
- Repo: https://github.com/damilab/CaddieSet

**Licence:** Repo `LICENSE` file is the plain MIT License (verified verbatim
via `raw.githubusercontent.com/damilab/CaddieSet/main/LICENSE`):

> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the "Software"),
> to deal in the Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, sublicense,
> and/or sell copies of the Software...

Commercial use would be permitted by this licence — **but it's moot**, see
below.

**Verified content:** Checked the repo's `data/` folder directly
(`github.com/damilab/CaddieSet/tree/main/data`). It contains exactly one
file, `CaddieSet.csv` — extracted joint-pose and ball-flight *features*, not
images or video. No raw frames, no clubhead bounding boxes, no video files
are released anywhere in the repo. The "launch monitor, camera-based" framing
initially looked promising for indoor/simulator-style footage (our actual
gap — see README's quarantined `indoor_test` set), but there is no imagery to
download, licensed or not.

**Which failure mode:** Neither, directly — this was pursued under "datasets
usable for commercial training, especially indoor/simulator footage." It does
not yield usable training data for either camouflage or motion-blur.

**Why it doesn't help this model:** We need labeled (or at least raw)
clubhead imagery, ideally from indoor bays where exposure lengthens and blur
is real. CaddieSet releases only tabular pose/ball features derived from
video the authors never published. There's nothing here to label or train
on.

**Effort vs. payoff:** Low effort (one paper + one repo check), zero payoff.
Logging this so a future run doesn't re-spend time on it. The underlying gap
— no public indoor/simulator-bay golf clubhead video corpus with a usable
licence — remains open. GolfDB (github.com/wmcnally/golfdb, 1400 swings) was
also checked and ruled out: it's outdoor/course footage under CC
BY-NC-ND 4.0, which forbids commercial use outright, on top of not being
indoor.
