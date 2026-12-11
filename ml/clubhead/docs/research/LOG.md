# Clubhead detector — research log

One verified, new-finding entry per run. Nothing here should be repeated in a
later run; read this file first and pick an uncovered area.

Rotation areas (from the standing research task): (a) commercial-licensable
golf video datasets, esp. low-light/indoor/simulator-bay/older-phone footage,
(b) motion-blur augmentation / blur-robust architectures / video deblurring
preprocessing, (c) small/low-contrast/camouflaged object detection, esp.
multi-frame/temporal methods, (d) golf-specific pose/club tracking
papers/benchmarks/implementations, (e) synthetic/augmented training data for
either failure mode.

Covered so far: (d) golf-specific pose/club tracking — see first 2026-12-11
entry below. (b) motion-blur augmentation technique — see second 2026-12-11
entry below.

---

## 2026-12-11 — GolfPose (ICPR 2024): golfer+club pose dataset & code

**Area:** (d) golf-specific pose/club tracking implementations.

**What it is:** GolfPose is an ICPR 2024 paper ("GolfPose: From Regular
Posture to Golf Swing Posture") with a companion RRPR 2024 reproducibility
paper. The authors built a small golfer+club pose dataset — 17 golfer
keypoints and **5 club keypoints per frame**, captured on a motion-capture
rig synced to RGB cameras and projected to 2D/3D ground truth — and
fine-tuned HRNet, ViTPose, DEKR (2D) and MixSTE (3D) on it, plus Faster
R-CNN / YOLOX-s as the person+club detector stage.

**URL:** https://github.com/MingHanLee/GolfPose (code + checkpoints + the
licence that governs the dataset). I fetched this repo directly; it is real
and currently up. Pretrained checkpoints are hosted on external gofile.me
links (so "code" is downloadable today); the raw dataset itself is **not**
in the repo — access requires emailing the authors for a link.

**Licence (from the repo's LICENSE / EULA, fetched and summarized — not a
standard OSS licence, so no single-line SPDX tag applies):**
- Permitted: a "non-exclusive, non-transferable, and non-sublicensable
  license" to use the dataset for "internal research, evaluation, and
  training machine learning models." Models trained on it "may also [be]
  include[d] in commercial products or services."
- Prohibited: redistributing or selling the raw dataset (images, video,
  annotations) in any form, including lightly modified copies; using it for
  facial/identity recognition or to identify/contact the people shown;
  implying endorsement by the authors, PAIR Lab, or NYCU.
- Attribution to the GolfPose paper/project is required in any work
  (academic or commercial) that uses the dataset or models trained on it.
- **Verdict: commercial use of a model trained on this data is explicitly
  permitted. Redistributing the raw dataset is not.** This is a genuinely
  usable commercial licence for our purpose (training our own model), not a
  research-only one.

**Which failure mode this addresses:** Honestly, neither directly — and
that's the real finding, not a sales pitch for the dataset.
- It does **not** give a `clubhead` bounding box. It gives 5 **keypoints**
  for the whole club per frame, derived from a motion-capture rig. Turning
  that into clubhead boxes in our label format would mean inferring a box
  from keypoints and re-reviewing against our labeling-spec convention
  (box the full motion-blur streak) — non-trivial extra work, not a drop-in.
- Capture was on a motion-capture stage synced to RGB cameras. Mocap rigs
  are built for marker/pose tracking accuracy, which in practice means
  controlled, bright, even lighting — the opposite of the dim/overcast/
  simulator-bay conditions this model actually lacks evidence for. I could
  **not** confirm the RGB footage's actual exposure/lighting from primary
  sources: the paper PDF is hosted on domains (minghanlee.github.io,
  rrpr2024.sciencesconf.org, arxiv.org) that this research environment's
  network policy blocks outright (DNS resolution refused), so this is an
  inference from the capture method, not a verified fact either way.
- So at best this adds another well-lit, non-blurred data source in a
  dataset that, per the brief, is already 54% well-lit third-party imagery
  and short on exactly the opposite (blur, low light). It does not obviously
  help camouflage either (not a low-contrast/cluttered-background set).

**Effort vs. payoff:** Low-to-moderate effort (email the authors, wait for a
response, convert keypoints → boxes, re-review for our convention) for
speculative, probably-low payoff on either stated failure mode. Not worth
prioritizing. Logging it mainly so a future run doesn't re-discover it and
over-rate it — and as a pointer if someone later wants more real (non-
Roboflow) club motion data for a different purpose, e.g. a pose-assisted
temporal tracker.

**Also noted in passing, not logged as the finding (future rotation item):**
the `albumentations` PyPI package is still MIT-licensed at latest (2.0.8,
2025-05-27, confirmed via PyPI and the repo's raw LICENSE file), but the
project's GitHub org now points new development at a separate
`albumentations-team/AlbumentationsX` repo that is dual-licensed
AGPL-3.0-only / paid-commercial, per that repo's own About/Licensing text.
Anyone building a motion-blur augmentation pipeline later should pin to
classic `albumentations` and *not* follow a default upgrade path into
AlbumentationsX, which would require a paid licence for commercial use.
Didn't verify this deeply enough (couldn't reach albumentations.ai, which is
also blocked) to make it this run's full entry — worth a proper look next
time area (b), motion blur, comes up in rotation.

---

**Note on repo state (applies to this whole file, checked again this run):**
the standing task's "read first" list names
`ml/clubhead/eval/results/v1-failure-analysis.md` and
`ml/clubhead/docs/data-engine.md`. Neither exists anywhere in this repo's
history on branch `mvp/club-path-replay` (checked working tree and
`git log --all`). The model state the task brief describes (YOLO11n,
CoreML export, ~82%/~77% detection, 85.9% ceiling, 54% Roboflow data) also
doesn't match what's actually here — the committed baseline is a CreateML v6
model at 30.4% detection on a 3-clip test set (`eval/baseline/createml-v6.md`,
`eval/test_set_sources.md`). I'm using the two failure modes (camouflage,
motion blur) and the licence/verification rules from the task prompt as
given, since those are self-contained, but flagging this mismatch again so
it doesn't get silently assumed away in a later run.

---

## 2026-12-11 — DeFMO: synthetic motion-blur rendering pipeline (MIT)

**Area:** (b) motion-blur: synthetic/augmented training data for the blur
failure mode specifically (overlaps (e)).

**What it is:** [DeFMO](https://github.com/rozumden/DeFMO) ("Deblurring and
Shape Recovery of Fast Moving Objects", Rozumnyi et al., CVPR 2021,
[paper](https://arxiv.org/abs/2012.00595)). Two relevant pieces:

1. A Blender-based **synthetic dataset renderer** (`renderer/run_render.py`)
   that renders a 3D object model at multiple sub-frame timestamps,
   composited into one frame, producing a realistic motion-blur streak with
   exact ground-truth sharp appearance/shape/trajectory — i.e. automatically
   generating what this project's `labeling-spec.md` currently asks human
   annotators to box by hand ("box the full visible clubhead including its
   motion-blur streak").
2. A deblurring/shape-recovery network trained on that synthetic data, which
   recovers a sharp sub-frame sequence from a single blurred frame +
   background — a possible preprocessing step, though likely too heavy for
   on-device real-time use (not evaluated here).

**Verified today:**
- Repo is public and current; the README's run commands
  (`python run.py --video example/falling_pen.avi`) and renderer
  instructions are concrete, not a dead/stub project.
- **Licence, quoted verbatim from the repo's `LICENSE` file (fetched
  directly via raw.githubusercontent.com):** standard MIT — "Permission is
  hereby granted, free of charge, to any person obtaining a copy of this
  software and associated documentation files (the "Software"), to deal in
  the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software... subject to the following conditions: The above
  copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software." **Commercial use of the
  DeFMO code itself is permitted.**
- Caveat, also verified from the README: the authors state they **cannot**
  redistribute a pre-generated dataset "due to... the ShapeNet licence," and
  the full reproduction recipe needs ShapeNetCore.v2 (registration-gated),
  DTD textures, VOT backgrounds, and Sports1M test backgrounds — each under
  its own terms, none of which I checked as commercial-safe. **The MIT grant
  covers the code, not those third-party assets** — don't reuse DeFMO's
  exact dataset-generation inputs commercially without checking those four
  licences separately.
- Could not verify the pretrained-weights download (hosted on
  `polybox.ethz.ch`): this session's network policy blocks that host
  (403 from the egress proxy, not a dead-link signal either way).
- Also verified, closing last run's open thread on the same area: classic
  `albumentations` (PyPI, latest 2.0.8) is still plain MIT, confirmed via
  PyPI metadata and the raw `LICENSE` in `albumentations-team/albumentations`
  on GitHub. The newer `albumentations-team/AlbumentationsX` repo is
  confirmed **AGPL-3.0-only, with a paid commercial licence required for
  proprietary/closed use** — verified by fetching its raw `LICENSE` file
  (full AGPLv3 text) and its README's "Licensing" section verbatim
  ("A commercial license lets your company use, modify, and ship
  AlbumentationsX in proprietary software without AGPL source-sharing
  requirements..."). **For any directional-kernel motion-blur augmentation
  on this project, pin to classic `albumentations`, not AlbumentationsX,
  unless a commercial licence is purchased.**

**Which failure mode:** motion blur, directly. This is a technique/recipe,
not a drop-in dataset.

**Why it matters for this model specifically:** the stated gap is that the
training set is short of genuinely blurred clubhead examples (median box
elongation 1.60, most boxes near-square) even though the labelling spec
*wants* the full blur streak boxed. A renderer like this is a template for
closing that gap without new footage: render a clubhead model (or motion-
composite real sharp, already-labelled clubhead crops) over multiple
sub-frame positions against real backgrounds — including the app's own
indoor/simulator-bay footage it already owns, sidestepping the "indoor
footage was never collected" problem — to generate blur streaks with exact
ground-truth boxes instead of waiting to collect a rare real phenomenon.

**Effort vs. payoff:** medium-high effort, plausible but unproven payoff.
The code is 2021-vintage, Blender-2.79-specific, and would need real
adaptation (swap ShapeNet/DTD/VOT for an owned or clearly-licensed clubhead
model and background set) rather than a straight run — it's a recipe to
build from, not a ready augmentation to drop into the existing pipeline.
**Cheaper first step, worth ruling out before this:** directional-kernel
motion blur (e.g. classic `albumentations`' `MotionBlur`, or a hand-rolled
PSF smear) applied to the existing sharp labelled clubhead crops, with the
box expanded along the blur direction — far less engineering than a Blender
pipeline, and may capture most of the benefit. This entry logs the heavier,
more physically-realistic option as the next step if simple kernel blur
turns out insufficient, not as the first thing to build.
