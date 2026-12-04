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

---

## 2026-12-04 — BlurBall: joint ball-position + motion-blur estimation (method, not data)

**What it is:** Gossard et al., "BlurBall: Joint Ball and Motion Blur
Estimation for Table Tennis Ball Tracking," CVPR 2026 Workshop on Computer
Vision in Sports (CVsports). Instead of treating motion blur as noise to
regress through, it makes blur a first-class, explicitly-labeled quantity:
each frame is labeled with the ball's position *at the center of its blur
streak*, plus the streak's length and orientation as separate targets. The
detector (HRNet-based, multi-frame MIMO input, Squeeze-and-Excitation
attention) predicts position and blur jointly; the authors report this
improves localization specifically on fast, blurred frames versus point-only
baselines.

**URL:**
- Paper: https://arxiv.org/abs/2509.18387 (arxiv.org unreachable from this
  session's network policy — summarized from search-result snippets, not
  fetched directly)
- Code: https://github.com/cogsys-tuebingen/blurball (fetched and read
  directly via WebFetch)
- Project page: https://cogsys-tuebingen.github.io/blurball (unreachable from
  this session's network policy)

**Licence (verified):**
- Code repo ships a `LICENSE.md` that GitHub identifies as **MIT** —
  commercial use of the code/method is permitted.
- The ~64k-frame table-tennis dataset (real game footage, ball position +
  explicit blur length/orientation labels) is hosted on a Tübingen NextCloud
  link (`cloud.cs.uni-tuebingen.de`) with **no licence or usage terms stated
  anywhere found** — repo, README, or project page. Treat the dataset as
  **unverified for commercial use; do not use it.** This is moot regardless:
  it's table-tennis balls, not golf clubheads, so it isn't usable training
  data for this model under any licence. Logging this for the *method*, not
  the data.

**Which failure mode this addresses:** both, via two separable ideas.
1. *Motion blur* — the labeling-spec here already boxes the full blur streak,
   but a box conflates "where is the head" with "how blurred is it." Making
   blur length/orientation an explicit auxiliary regression target (addable
   to a YOLO head without changing the backbone) gives the model a dedicated
   signal to learn blur behavior from, and would let eval separate "missed
   because blurred" from "missed because camouflaged" — currently conflated.
2. *Camouflage* — this is the more direct hit. The brief's own stated
   mechanism for why camouflage fails is that appearance can't separate a
   dark clubhead from dark foliage/clothing, but inter-frame motion can. A
   single-frame detector structurally cannot use that signal — it never sees
   frame t-1/t+1. BlurBall's multi-frame (MIMO) input is exactly this idea
   applied to a different small, fast, blurry sports object.

**Effort vs. payoff (honest):**
- Adopting BlurBall wholesale (HRNet, multi-frame MIMO) is **high effort,
  uncertain payoff** here: different architecture from whatever is currently
  trained, multi-frame MIMO export/runtime cost on-device is unproven, and
  the dataset can't be reused at all (wrong object class, unlicensed) — would
  need this project's own multi-frame-labeled clubhead data, which doesn't
  exist.
- The cheap, worth-prototyping version is narrower: stack a motion cue (frame
  differencing or sparse optical flow) as an extra input channel alongside
  RGB on the existing single-frame detector, instead of adopting the HRNet
  architecture. That's **medium effort, plausibly good payoff** — but it
  still needs a camouflage-labeled eval set to measure against, which per the
  brief's own caveat doesn't exist yet either.
- Verdict: worth a design spike, not worth an architecture swap yet.
