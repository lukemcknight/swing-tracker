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

Covered so far: (d) golf-specific pose/club tracking — see 2026-12-11 below.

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
