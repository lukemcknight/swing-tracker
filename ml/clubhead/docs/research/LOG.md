# Clubhead detector — research log

Append-only. One verified finding per entry. Entries are off-limits for repeat
runs — do not re-research or re-log something already here.

**Note on this repo checkout (2026-12-08):** the task brief for this log
references `eval/results/v1-failure-analysis.md` and `docs/data-engine.md`
(YOLO11n, CoreML, ~82%/77%/85.9% figures, camouflage + blur failure analysis,
54%/29% data mix). Neither file exists in this checkout — the only committed
baseline here is `eval/baseline/createml-v6.md` (CreateML model, 30.4%
detection rate, 80% phantom rate, Phase 0). The brief describes a later
project phase than what's on disk. Findings below are logged against the
*general* failure modes described in the brief (camouflage, motion blur),
which are legitimate regardless of which baseline is current, but "why it
helps THIS model specifically" should be re-checked once the YOLO11n
docs actually land in the repo.

---

## 2026-12-08 — TrackNetV3 (and the TrackNet lineage) as an architecture reference for tiny/fast/blurred object detection

**What it is:** TrackNetV3, a heatmap-based multi-frame tracking network built
specifically for tiny, extremely fast, severely motion-blurred objects in
sports video (badminton shuttlecock). It's the current release in a lineage
(TrackNet → V2 → V3 → V4 → V5) explicitly designed around the problem "object
is tiny, moving too fast to resolve sharply, and sometimes indistinguishable
from background clutter" — i.e. motion blur and camouflage as a *joint*
problem, not two separate ones.

**URL:** https://github.com/qaz812345/TrackNetV3 (paper: TrackNetV3, ACM MM
2023; successor TrackNetV4, arXiv 2409.14543 / ICASSP 2025, adds an explicit
motion-attention-map / frame-difference module fused into the feature maps —
code for V4 not confirmed public, see caveat below).

**Licence (verified by fetching the raw LICENSE file in the repo,
`qaz812345/TrackNetV3`, blob at `master/LICENSE`):**

> MIT License
>
> Copyright (c) 2024 qaz812345
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software, pretrained model checkpoints, and associated
> documentation files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use, copy, modify,
> merge, publish, distribute, sublicense, and/or sell copies of the Software...

Commercial use is explicitly permitted, and the licence text itself calls out
that it covers the pretrained checkpoints as well as the code — not just a
"research use" disclaimer. Confirmed the repo and a Google-Drive-hosted
checkpoint archive are both live today; training/inference/eval scripts are
present with a `requirements.txt`. Environment is dated (torch 1.10, Python
3.8) so treat it as a design reference to port ideas from, not a drop-in
dependency.

**Which failure mode: BOTH.** This is the main reason it's worth logging over
a generic Roboflow dataset (54% of training data is already Roboflow
imagery per the brief — more of the same source doesn't move either failure
mode). TrackNet's core idea is multi-frame temporal input (its tracking
module trains with `--seq_len 8`) producing a heatmap rather than a single-
frame bounding box, plus a background-subtraction/median-background auxiliary
channel to separate the object from clutter it visually resembles. That
directly targets:
- **Camouflage:** a dark clubhead against dark clothing/foliage has ~zero
  single-frame appearance signal at times, but it is still the one thing in
  the frame that moved consistently with the swing plane. A motion/median-
  background channel gives the model a non-appearance cue exactly where
  appearance fails — this is the "motion separates object from static
  clutter" idea the brief calls out as the reason to look at temporal methods.
- **Motion blur:** TrackNet's whole design premise is a tiny object that is
  frequently a blur streak, not a clean silhouette — unlike our labelled data
  (median box elongation 1.60), TrackNet's shuttlecock-blur problem is native
  to its training distribution, so its architectural choices (heatmap
  regression instead of tight box regression, multi-frame stacking) are
  informed by a regime we don't currently have data for either.

**Why it helps this model specifically:** the current detector is (per the
brief) a single-frame YOLO11n run independently per frame on-device. TrackNet
suggests two concretely portable ideas even without adopting the whole
network: (a) feed a short frame stack (e.g. current + previous 1-2 frames, or
a frame-difference channel) into the detector instead of a single RGB frame,
giving the model a motion cue when the clubhead is camouflaged; (b) consider
heatmap/center regression as a secondary head or a fallback test, since a
tight bounding box is a worse target for a blurred streak than a center
point + spread.

**Effort vs payoff:** Medium-high effort, genuinely uncertain payoff. This is
not a drop-in — the current pipeline is single-frame YOLO11n → CoreML for
on-device iOS inference, and multi-frame input changes the model's input
contract, CoreML export shape, and on-device latency/memory budget
non-trivially. It is NOT a quick augmentation or dataset swap. The payoff
could be real for both failure modes simultaneously (rare — most fixes here
only address one), which is why it's worth the entry, but this should be
scoped as an experiment/spike (train a 3-frame-stack YOLO variant on the
existing data, A/B against the single-frame baseline on the failing
camouflage/blur frames) before committing to an architecture change, not
built straight into production.
