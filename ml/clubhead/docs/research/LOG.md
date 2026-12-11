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

---

## 2026-12-08 — Albumentations `MotionBlur` defaults don't match real swing blur, and blur globally rather than locally

**What it is:** Verified, by reading source directly (not docs summaries),
the exact behavior of Albumentations' `MotionBlur` transform — the
augmentation the real design spec (`docs/superpowers/specs/2026-05-21-
clubhead-detector-v2-design.md`, §4/§7) already names as the planned fix for
missed frames during the blurred downswing, once the YOLO11n training
pipeline exists. Source:
`albumentations/augmentations/blur/transforms.py`, `MotionBlur.__init__`:

```python
def __init__(
    self,
    blur_limit: tuple[int, int] | int = (3, 7),
    allow_shifted: bool = True,
    angle_range: tuple[float, float] = (0, 360),
    direction_range: tuple[float, float] = (-1.0, 1.0),
    p: float = 0.5,
)
```

Docstring, verbatim fragments: `angle_range` — "Controls the rotation of the
motion blur line" (0° horizontal, 90° vertical). `direction_range` —
"Controls how the blur extends from the center": 1.0 = "Blur extends only
forward (→)", 0.0 = "Blur extends equally in both directions (←→)".

**URL:**
https://github.com/albumentations-team/albumentations/blob/main/albumentations/augmentations/blur/transforms.py
(`albumentations.ai` itself is not reachable from this sandbox's network
allowlist; verified via `raw.githubusercontent.com` instead).

**Licence, verbatim (from `LICENSE` at the repo root, fetched directly):**

> MIT License
>
> Copyright (c) 2017 Vladimir Iglovikov, Alexander Buslaev, Alexander Parinov,
> ...
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to
> deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
> sell copies of the Software...

MIT — commercial use plainly permitted. (The library is already an implicit
dependency of the planned pipeline, so adopting it isn't the news here; the
parameter defaults are.)

**Which failure mode: motion blur.**

**Why it helps (or doesn't, without tuning) this model specifically:**

1. The defaults are wrong for this use case. `angle_range=(0, 360)` and
   `direction_range=(-1.0, 1.0)` give a uniformly-random blur angle and a
   *symmetric* (bidirectional) streak by default. A real clubhead's blur is
   neither: within one frame's exposure the head moves one way along a
   fairly consistent local arc, so realistic streaks need `direction_range`
   near 1.0 (one-directional) and `angle_range` narrowed per-clip to the
   swing's local path angle, not left at the full 360° default. Training
   with the defaults teaches a generic "blurry blob" prior rather than the
   actual shape distribution of a swinging-club streak.
2. More fundamentally: `MotionBlur`, like all of Albumentations' kernel-based
   blur transforms, convolves the **whole image** with one kernel — it blurs
   clubhead, body, and background uniformly. Real swing blur is *local*: the
   fast clubhead smears while the comparatively slow body/background stay
   sharp. A model trained mostly on globally-blurred synthetic frames learns
   "find a blur streak in an otherwise-blurred frame," which does not
   transfer to the real target condition — "find a locally-blurred streak in
   an otherwise-sharp frame." Bolting on `A.MotionBlur()` as-is and calling
   the blur gap "addressed" would give a false sense of progress.
3. Actionable fix once the data engine reaches augmentation config (spec §7,
   `hyp.yaml`): apply motion blur as a **localized** op — blur only inside a
   dilated ground-truth box (crop/blur/paste, or a custom bbox-aware compose)
   rather than a whole-image `A.MotionBlur()` call — with `direction_range`
   near 1.0 and a narrow, swing-appropriate `angle_range` instead of the
   defaults. This is a small code change relative to using the transform
   out-of-the-box, and targets the "missed frames" symptom named in spec §1
   directly.

**Effort vs payoff:** Low effort to verify (one source read) and low effort
to implement (a local-blur wrapper is roughly an hour of code) — but the
payoff only materializes once there's real or honestly-synthesized blur
motion to train on, which this repo doesn't have in quantity yet (see the
checkout note at the top of this log). So: cheap and correct to build
*correctly* when the augmentation step is actually written, but on its own
it does not solve "training set is short of genuinely blurred clubheads" —
it only prevents a lazy whole-image-blur implementation from wasting the
attempt. Sourcing real blurred footage (indoor/simulator-bay/low-light
clips) remains a separate, open area for a future run.

---

## 2026-12-08 — BlurBall: blur-center + length/orientation labeling, instead of a streak bounding box

**What it is:** A 2025 paper and open-source implementation, "BlurBall: Joint
Ball and Motion Blur Estimation for Table Tennis Ball Tracking" (Tübingen
Cognitive Systems group), built on top of WASB (Widely Applicable Strong
Baseline for Sports Ball Detection and Tracking). Same structural problem as
this project: a small, fast-moving sports object (table-tennis ball instead
of a clubhead) that turns into a motion streak in high-speed frames.

**URLs:**
- Paper: https://arxiv.org/abs/2509.18387 — **could not fetch directly**;
  arxiv.org is outside this session's allowed network domains. Summary below
  is from search-result snippets of the HTML mirror, not a direct read of the
  PDF — flag accordingly.
- Code: https://github.com/cogsys-tuebingen/blurball — fetched directly
  (README + LICENSE.md) and verified live today.
- Dataset download: https://cloud.cs.uni-tuebingen.de/index.php/s/C3pJEPKWQAkono7
  — linked from the README, **not fetched/verified**, NextCloud share rather
  than a repo.

**Licence:**
- Code — `LICENSE.md`, fetched verbatim:
  > MIT License
  > Copyright (c) 2023 NTT Communications Corporation
  > Permission is hereby granted, free of charge, to any person obtaining a
  > copy of this software and associated documentation files (the
  > "Software"), to deal in the Software without restriction, including
  > without limitation the rights to use, copy, modify, merge, publish,
  > distribute, sublicense, and/or sell copies of the Software...

  **Commercial use of the code/method is permitted.** (Copyright holder is
  NTT, not the paper's authors — inherited from the WASB baseline this
  builds on.)
- Dataset — **no licence stated** on the README or near the download link.
  The paper reportedly says source videos came from publicly available
  online video under a Creative Commons licence, but that describes the
  *source footage*, not a licence grant on the *released, re-annotated*
  dataset. **Treat the dataset as unverified for commercial use** — don't
  pull it into training data without an explicit licence answer from the
  authors. It's also table tennis, not golf, so it isn't directly usable as
  training data regardless of licence.

**Which failure mode: motion blur**, primarily — secondarily relevant to
camouflage since the underlying idea (explicit motion/blur feature instead
of appearance alone) is the same direction needed to separate a moving
object from static clutter.

**Why it's relevant to this model specifically:** this project's own
`labeling-spec.md` instructs annotators to box the full motion-blur streak
as one bounding box, and separately flags that convention for revisit "if it
turns out to drive path wobble" — and the measured label statistics (median
elongation 1.60, p90 3.01, per the task brief) already suggest the
convention isn't being followed consistently: blur is present in name but
not in box geometry. BlurBall is a concrete alternative for exactly this
situation — instead of a bounding box that grows and shrinks with blur
length (noisy, inconsistent, hard for annotators to apply the same way every
time, the same inconsistency the current spec is struggling with), label
the blur **center** plus an explicit **length + orientation** vector. That
decouples "where is the clubhead" from "how blurred is this frame," which is
a plausible fix for a center-error metric that's already decent but divorced
from phantom/jitter problems — those could be a box-geometry-consistency
issue, not a data-volume issue. It also points at a concrete architectural
option (HRNet-based multi-frame/MIMO input) for exploiting temporal signal
on camouflaged frames, overlapping with the TrackNet entry above but via
blur-explicit labels rather than a motion-difference channel.

**Effort vs payoff:** Medium effort, potentially high payoff, but indirect.
Not a drop-in dataset (wrong sport, unclear dataset licence) and not a
drop-in model (ball vs. clubhead geometry differ). The payoff is the
**labeling convention and target formulation** — re-deriving clubhead labels
as (center, blur length, blur angle) instead of a single streak bbox, scoped
as a labeling-spec experiment on a subset of already-labeled frames, is
cheap to try (no new data collection) and would directly test whether
box-geometry inconsistency, rather than insufficient blur-data volume, is
the dominant driver of the "blur is underrepresented" finding. The
multi-frame HRNet/MIMO architecture is a much bigger lift and shouldn't be
undertaken on the strength of this one paper alone — noted as a lead, not a
recommendation to act on now.

---

## 2026-12-08 — GolfPose dataset: real golfer+club keypoints with an explicit commercial-training licence

**What it is:** The dataset and code behind *GolfPose* (ICPR 2024, companion
paper at RRPR 2024), which fine-tunes HRNet / ViTPose / DEKR / MixSTE for
joint 2D/3D pose estimation of **golfer (17 keypoints) and club (5
keypoints)** from real swing video, with ground truth obtained by projecting
motion-capture-derived 3D keypoints into the RGB frames. Reported mAP
0.918–0.956 once club keypoints are added to the pose model.

- Paper: https://minghanlee.github.io/papers/ICPR_2024_GolfPose.pdf
- Code: https://github.com/MingHanLee/GolfPose — **confirmed live today**
  (fetched directly): evaluation scripts, configs, and pretrained
  detector/2D/3D checkpoints hosted on gofile.me.
- Dataset: gated, not a direct download. The README (fetched verbatim via
  `raw.githubusercontent.com`) says: "Download the dataset from this
  [link](http://gofile.me/4RvCV/LoqF43SeV)" and "Please email
  mhlee.cs09@nycu.edu.tw to authorize the dataset download." **Not
  independently confirmed that the authors actually grant access or that
  the gofile link currently resolves** — only that the repo states this
  process and that the repo itself is live.

**Licence — verified, and unusually favorable for this project:** the repo
ships a custom EULA (`LICENSE` file, fetched directly; summarized here, not
reproduced verbatim — the fetch tool declined to return the full text
verbatim, only a paraphrase, so treat the quotes below as close paraphrase,
not a literal quote, and re-read the actual file before relying on it):
- Explicitly **permits** "internal research, evaluation, and training
  machine learning models" and "integrating models trained on the Dataset
  into commercial products or services."
- **Prohibits** redistributing/sharing the raw dataset (images, videos,
  annotations) with third parties, selling it, using it for identity/facial
  recognition, or implying author/university endorsement.
- Requires attribution (cite the paper) in commercial product documentation.
- Terminates automatically on violation (must delete raw data copies).

This is a real, stated **commercial-model-training grant** — rarer than it
sounds; every other dataset logged so far this week (BlurBall, and the
generic Roboflow sets this project already draws from) had either no stated
licence or an unclear one. That alone makes it worth a second look even
though the gate (email the author) means it isn't an instant download.

**Which failure mode:** Neither directly — this is not motion-blur or
camouflage data per se, it's keypoint/pose data. Logged under the "golf-
specific pose or club tracking" research category. It's relevant to both
failure modes only *indirectly*: a club-keypoint signal conditioned on
golfer body pose gives the model a second, appearance-independent cue for
where the club is (useful exactly when the clubhead itself is camouflaged
against clothing/foliage and has no usable appearance signal), and a
keypoint/center target is inherently more blur-tolerant than a tight
bounding box (same underlying idea as the BlurBall entry above, but from a
golf-native dataset instead of table tennis).

**Why it helps this model specifically, and why it might not:** it is
golf-specific real swing footage with real club location ground truth — a
closer domain match than TrackNet (badminton) or BlurBall (table tennis),
and the licence genuinely allows commercial use. But: (1) it's shot
conditions are **unverified** — nothing found here confirms whether the
underlying footage includes the indoor/low-light/simulator-bay diversity
that's the actual open gap for this project; it could be just as
well-lit/outdoor as the existing 3-clip test set, in which case it doesn't
close the blur gap either. (2) It's natively keypoint-annotated via mocap
projection, not bbox-annotated for a detector — converting 5 club keypoints
into a clubhead bounding box is lossy (keypoints don't directly give head
extent/toe-heel-sole-crown the way this project's labeling spec wants) and
would need real engineering to adapt. (3) Access requires author approval by
email, so there's lead time and no guarantee before any of this can be
acted on.

**Effort vs payoff:** Medium-low effort to find out if it's actually useful
— email the author, ask directly whether the source footage includes
low-light/indoor conditions, and request a small sample before committing to
anything. Converting it into usable training data (if it even contains the
missing lighting conditions) is a separate, larger effort. The licence is
the standout fact here; the data's actual relevance to this project's
specific gap (blur/lighting diversity) is unverified and should be the first
question asked of the authors, not assumed.

---

## 2026-12-09 — PiTrac's indoor/garage ball-detection models exist but are licensed to explicitly block commercial training — logged as a verified dead end, not a lead

**What it is:** Searched this run's priority category — golf footage/data from
indoor, low-light, simulator-bay conditions, which the brief flags as the
biggest unverified gap (indoor performance has never been measured). The
single closest real-world match found is **PiTrac**, an open-source DIY golf
launch monitor (Raspberry Pi + camera) built specifically to run in home
simulator bays/garages — i.e. exactly the lighting regime this project is
missing. It ships trained ball-detection models for that environment.

**URL:** https://github.com/PiTracLM/PiTrac (repo + README fetched directly;
confirmed live today). License file fetched directly via
`raw.githubusercontent.com/PiTracLM/PiTrac/main/LICENSE.MODEL.md`.

**Licence, verbatim (key clauses, from the actual file, not a paraphrase):**

> # PiTrac Proprietary Model License Agreement
> Version 1.1, August 2026
>
> "Model Materials" means all trained machine-learning model weights,
> parameters, serialized model files, model graph definitions, training
> checkpoints... For the avoidance of doubt, Model Materials include all
> YOLO-based object detection weights, all ncnn model files... all ball
> detection and spin prediction models...
>
> "Training Materials" means the datasets, images, video, annotations,
> labels, dataset configurations... created or assembled by PiTracLM and used
> to produce the Model Materials... Except where this Agreement provides
> otherwise, every reference to the Model Materials in Sections 3, 3A, 4, 5,
> 9, and 11 includes the Training Materials.
>
> ## 2. Grant of Rights
> ...a limited, non-exclusive, non-transferable... license to possess and
> execute the Model Materials solely for Authorized Use.
> Authorized Use expressly includes personal, non-commercial use...
>
> ## 3. Restrictions
> ...you shall NOT... b. Commercially use the Model Materials. Use,
> incorporate, execute, deploy, supply, or otherwise exploit the Model
> Materials in connection with a Commercial Offering.

This is a bespoke, deliberately anti-circumvention licence (it separately
and explicitly pulls the *Training Materials* — the images/video/annotations
behind the models, if ever published — under the same non-commercial
restriction as the model weights themselves, not just the weights).
**Commercial use is explicitly prohibited**, with no ambiguity. Note the
PiTrac *software/hardware designs* are GPL-2.0 (permissive, separate from
this), but the trained models and any training data behind them are not.

**Which failure mode: motion blur** (primarily) — this is the camera/lighting
regime (indoor garage/simulator bay) where real blur is expected per the
brief's caveat, for a fast small sports object, which is the closest
real-world analogue found to "clubhead in a simulator bay." Not camouflage —
PiTrac targets ball detection against a simulator screen/mat, not a
camouflage-against-clothing/foliage scenario.

**Why it matters for this model specifically, and why it's a dead end, not a
lead:** PiTrac is the most topically precise thing found this run — same
general hardware class (phone/Pi camera, indoor, low-cost), same underlying
problem (small, fast sports object, home-simulator lighting), confirmed
YOLO-family architecture per the licence's own text. If it were openly
licensed it would be the best lead so far for closing the indoor/blur gap.
It isn't: both the trained weights *and* (if ever exposed) the training
imagery are locked to personal non-commercial use, and the licence is
written specifically to foreclose exactly the move this project would want
to make (fine-tuning on it, or pulling its training images into a commercial
training set). No separate dataset or training images are published in the
repo or README independent of the license-covered Model Materials, so there
is nothing extractable here even informally. This is worth recording so a
future run doesn't re-find PiTrac, assume it's useful because it looks like
a perfect domain match, and waste time before hitting the same licence wall.

**Effort vs payoff:** Low effort (one repo + one license file, directly
verified), zero payoff as training material — correctly logged as a
negative result. The actual indoor/low-light/simulator-bay golf dataset gap
named in the brief as the top-priority open question **remains unfilled**
after this run; no commercially-usable candidate was found or verified for
that category today. Roboflow Universe — where a plausibly relevant
candidate (`cable-hes41/golf_lowlight`, name suggests low-light golf footage)
appeared in search results — could not be checked: `universe.roboflow.com`
is outside this sandbox's allowed network domains, so its license could not
be fetched and verified, and per the task rules it is **not logged as a
finding** (unverified). This should be checked manually by someone with
unrestricted network access — it's a plausible lead, just not one this run
could confirm.

---

## 2026-12-09 — Sayed & Brostow (CVPR 2021): label-generation, not deblurring or architecture, was their biggest lever on blur

**What it is:** Mohamed Sayed and Gabriel Brostow (UCL), *"Improved Handling
of Motion Blur in Online Object Detection,"* CVPR 2021. Studies egomotion-
induced blur (car-/handheld-camera blur, not object-motion blur, but the
same underlying sharp-vs-blurred detection gap) and tests five classes of
remedy: multi-scale texture handling, out-of-distribution testing, **custom
label generation to resolve spatial ambiguity in blurred boxes**,
conditioning the detector on bespoke blur-type categories, and deblurring as
preprocessing.

**URL:** https://arxiv.org/abs/2011.14448 (CVPR 2021, pp. 1706–1716, DOI
10.1109/CVPR46437.2021.00175; project page
https://visual.cs.ucl.ac.uk/pubs/handlingMotionBlur/).

**Verification caveat (read before trusting this entry):** `arxiv.org`,
`openaccess.thecvf.com`, `ar5iv.labs.arxiv.org`, `semanticscholar.org`, and
`visual.cs.ucl.ac.uk` are all outside this sandbox's network allowlist —
every direct fetch attempt failed (`curl: CONNECT tunnel failed` /
`ENOTFOUND`), same restriction earlier entries in this log already hit for
arXiv pages. The only tool that could reach this content was the built-in
web-search tool, which appears to fetch and summarize server-side, outside
this sandbox's network. Two independent search passes corroborated the same
claim — "custom label generation... gave the largest improvement," ahead of
deblurring and blur-type conditioning — but **I did not read the full PDF
myself**, only search-tool summaries of it. I could not find a public code
release (checked arXiv's own code/media links and searched for a GitHub
repo; nothing turned up), so there's no artifact to fetch and double-check
the method against either. Treat the headline claim as corroborated-but-
secondhand, not independently verified from source.

**Licence:** N/A — this is a finding about a paper's method/result, not
code or data. There's no code release to license-check, and no dataset
redistribution question (it reuses existing egomotion-blur benchmarks, not
a new footage release). Nothing here to mark unusable or usable
commercially; it's an idea to (re)implement ourselves if it's judged worth
it, not something to download.

**Which failure mode: motion blur, directly.**

**Why it matters for this model specifically:** this is a second,
independent external signal — on top of this project's *own* measured data
— pointing at labeling/box-geometry as the place to look, not (only) data
volume or architecture. `docs/labeling-spec.md` tells annotators to box the
full blur streak, but the measured elongation distribution (median 1.60,
p90 3.01) shows that in practice most labelled clubheads come out near-
square — i.e. there's already a concrete, measured gap between the stated
labeling rule and what boxes actually look like. Sayed & Brostow's result
says that *fixing exactly this kind of problem* — spatial ambiguity in how
a blurred object's box gets drawn — outperformed deblurring the image or
conditioning the model on blur type, in their setting. That reframes the
"training set is short of genuinely blurred clubheads" finding: it may not
be purely a volume problem solvable by sourcing more blurred footage (the
PiTrac and GolfPose entries above). It may also be that drawing a
blur-streak box by eye is inherently inconsistent, and a more systematic
way of generating the label — e.g. deriving the box extent from an
estimated per-frame motion vector/kernel from adjacent frames, rather than
annotator eyeballing — would measurably help on its own, independent of
sourcing new footage. This is a complementary angle to the BlurBall entry
above (center + length/orientation instead of a single streak bbox) rather
than a duplicate: BlurBall is a specific alternative label *format*; this
paper is independent evidence that label-generation method, in general, is
where the leverage is for this failure mode.

**Effort vs payoff:** Medium-high effort, no shortcut — no code to adapt,
so acting on this means designing and testing our own blur-aware labeling
procedure (e.g. estimate clubhead velocity from adjacent frames, derive box
extent from it) against a subset of already-labeled frames, before
deciding whether to relabel anything at scale. Payoff is plausibly real
because it targets an already-measured, concrete weakness in this
project's own label geometry rather than a hypothetical one, and two
unrelated sources (this paper, the BlurBall paper) now independently point
at "fix how blur boxes are generated" as higher-leverage than "find more
blurred footage" alone. But it's a labeling-methodology experiment, not a
drop-in fix — don't treat this as validated until the full paper (needs
network access this session didn't have) and a small internal test confirm
it transfers from egomotion blur to object-motion blur.

---

## 2026-12-09 — SAHI (sliced inference): useful as a cheap diagnostic to
rule out "object too small" as a confound in the camouflage finding, not as
a production fix

**What it is:** SAHI (Slicing Aided Hyper Inference), `obss/sahi` — a small,
framework-agnostic Python library that runs an existing detector (no
retraining) on overlapping tiles of a high-resolution image instead of the
whole downscaled frame, then merges the per-tile detections back into
full-image coordinates (NMS/NMM/GREEDYNMM/LSNMS merge strategies). The pitch
is literally "find the small objects your detector misses" — a detector
trained at ~640px input shrinks a small object to a handful of pixels when
the whole frame is downscaled to that size; tiling keeps each slice near
native resolution so the object keeps more of its pixels.

**URL:** https://github.com/obss/sahi — confirmed live today, fetched
`README.md` and `LICENSE` directly from `raw.githubusercontent.com` (not a
search summary). The README lists `ultralytics` as a first-class
`model_type`, with YOLO11 explicitly named ("YOLO26 / YOLO11" under the
Ultralytics integration) and an install pin of `ultralytics>=8.3.161` — i.e.
it is actively maintained against the exact model family (YOLO11n) the
brief says this project uses, not an abandoned project that predates it.

**Licence, verbatim (fetched directly from the repo's `LICENSE` file):**

> MIT License
>
> Copyright (c) 2020 obss
>
> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software...

MIT — commercial use plainly permitted. **Caveat, not about SAHI itself:**
SAHI's own `ultralytics` integration pulls in the `ultralytics` pip package,
whose YOLO code/weights are licensed AGPL-3.0 (commercial use requires
Ultralytics' separate paid Enterprise licence unless the project is already
open-sourced under AGPL-compatible terms). That licensing question is
already live for this project the moment it trains YOLO11n at all — it is
not new or specific to SAHI — but it's worth flagging here since this is
the first research-log entry to touch the Ultralytics dependency directly;
it should be checked once, separately from this entry, before YOLO11n goes
to production.

**Which failure mode: neither, directly — this is the honest finding.**
SAHI increases the *pixel budget* a small object gets at inference time. It
does not manufacture contrast where there is none (a genuinely dark
clubhead against dark clothing has the same low contrast whether it's 8px
or 80px across) and it does nothing for intra-frame blur geometry — tiling
doesn't change how a streak was exposed. So it is not a fix for either
failure mode as the brief defines them.

**Why it's still worth logging — as a diagnostic, not a model change:** the
brief's camouflage evidence is "zero candidate detections even at
confidence 0.05" on visually sharp frames, attributed to appearance
(dark-on-dark). But zero detections at any confidence is also exactly what
a *too-small-for-the-input-resolution* object produces, and that confound
has not been ruled out — nothing in the brief or the committed baseline
(`eval/baseline/createml-v6.md`) states the frame resolution the model
actually sees relative to clubhead pixel size in the failing frames. SAHI
is a same-day, no-retraining way to test this directly: re-run the existing
model with `sahi predict` (tiled) over the specific failing frames from the
3-clip test set and see whether any of the "zero detections" frames start
producing detections once the clubhead gets more native pixels. If some
do, that fraction of "camouflage" failures is actually a resolution problem
with a much cheaper fix (bigger input size, or a one-time offline tiled
re-check during eval) than anything camouflage-specific. If none do, that
*strengthens* the camouflage read genuinely — true zero-appearance-signal
failures should be resolution-invariant — and rules out a confound before
more effort goes into appearance-independent (motion/temporal) fixes like
the TrackNetV3 entry above.

**Effort vs payoff:** Low effort (`pip install sahi`, point it at the
existing exported model and the known-failing frames, a few hours at most —
no training, no new data) for a result that is purely diagnostic, not a
shippable fix. It cannot be deployed as-is for the real product: tiled
inference means running the detector N times per frame instead of once,
which is a bad fit for real-time on-device CoreML inference on phone video
regardless of its accuracy gains on static high-res imagery (its benchmark
gains, e.g. on VisDrone/xView-style aerial imagery, come from a very
different use case — large static images with many small objects, not a
single clubhead in a live video stream). Recommended purely as a quick
same-day check to confirm or rule out a confound in the existing camouflage
evidence before investing further in appearance-independent architecture
changes — not as something to put on a roadmap.

---

## 2026-12-09 — Bright, Chen & Zelek (ACM MMSports 2023): flow-localized synthetic blur beat global blur augmentation for a near-identical problem (fast-limb blur in broadcast sport), with a concrete, portable recipe

**What it is:** "Mitigating Motion Blur for Robust 3D Baseball Player Pose
Modeling for Pitch Analysis," Jerrin Bright, Yuhao Chen, John Zelek
(University of Waterloo), ACM MMSports 2023 (6th International Workshop on
Multimedia Content Analysis in Sports). Problem framing: 30fps broadcast
baseball footage produces partial, localized motion blur on a fast-moving
limb (the pitching arm) during the delivery, which degrades existing pose
keypoint models trained mostly on sharp frames — the same "fast-moving part
of the frame blurs, sourcing representative blurred training examples is
itself the bottleneck" problem this project has with the clubhead, one
domain over (limb instead of club).

**URL:** https://arxiv.org/abs/2309.01010 (also
https://jerrinbright.github.io/uploads/pub/ACM%20MMSports23.pdf — slides —
and https://jerrinbright.github.io/uploads/pub/paper25_poster.pdf — poster;
extended in the author's 2024 Waterloo MASc thesis, "Robust 3D Human
Modeling for Baseball Sports Analytics," UWSpace).

**Verification caveat (same restriction as the Sayed & Brostow entry above):**
`arxiv.org`, `jerrinbright.github.io`, `uwspace.uwaterloo.ca`, and
`api.emergentmind.com` are all outside this sandbox's network allowlist —
every direct fetch attempt failed (`ENOTFOUND`). Only the built-in web-search
tool (server-side fetch, outside this sandbox) could reach the content. Two
independent search passes corroborated the same method description and
cited broadly consistent (though not identically phrased — see below)
improvement numbers, and the paper's existence, authors, and venue are
corroborated across four independent pages (arXiv, the authors' own slides
and poster, Papers with Code). No GitHub/code repository was found in
either search pass, and none is linked from the authors' own project
pages — treat this as a method to reimplement, not an artifact to pull in,
same epistemic status as Sayed & Brostow. **Minor inconsistency to flag:**
one search summary reported "an average improvement of 29.2%" across pose
estimators; a second, independently-run search summary reported "54.2%
loss reduction (2D) / 36.2% (3D)" from the abstract directly. These may be
the same result stated two different ways (an averaged headline number vs.
the two underlying per-task numbers it was averaged from) rather than a
contradiction, but neither summary was checked against the actual
abstract text by this run — read the real abstract before quoting a
specific percentage anywhere.

**Licence:** N/A — a method/result finding, not code or data (same as the
Sayed & Brostow entry). Nothing to mark usable or unusable commercially;
there is no artifact here to license.

**Which failure mode: motion blur, directly** — and it is a direct, concrete
answer to the open question the Albumentations entry (2026-12-08) left
unresolved. That entry flagged that whole-image kernel blur (Albumentations'
default `MotionBlur`) teaches "find a blur streak in an otherwise-blurred
frame," not the real target condition of "find a locally-blurred streak in
an otherwise-sharp frame," and proposed — as an untested idea of our own —
a localized crop/blur/paste wrapper as the fix. This paper is independent,
published evidence that the *localized* approach (flow-estimated blur,
applied only to the regions that are actually moving) measurably outperforms
naive/global blur on a near-identical fast-limb-blur problem one sport over.
It turns that earlier entry's speculative fix into a validated direction,
with an actual recipe: estimate motion flow between consecutive frames,
split each frame into patches, select the patches with the largest flow
magnitude, apply an oriented blur filter only to those patches. (The flow
estimator was reportedly chosen specifically for robustness to occlusion —
relevant here too, since a swinging club is frequently self-occluded by the
golfer's body and clothing, tying back to the camouflage finding as well as
blur.)

**Why it helps this model specifically:** this project already labels the
full blur streak per the labeling spec, but (per the task brief) the
measured box-elongation distribution shows that convention isn't producing
much genuinely elongated/blurred training signal in practice (median 1.60,
p90 3.01) — i.e. the training set is short on real blur examples. Rather
than waiting on sourcing genuinely blurred footage (the still-unfilled
indoor/low-light gap from the PiTrac entry), this method offers a way to
manufacture correctly-localized synthetic blur from the *existing*,
mostly-sharp labeled clubhead frames: compute optical flow for the clubhead
region specifically (its motion is large and fairly well-defined relative to
the rest of the frame, which is comparatively static), then apply an
oriented blur kernel only inside/around the labeled box, matched to the
locally estimated motion direction and magnitude — directly replacing the
cruder "blur the whole frame" or "blur the box crop independently of motion
direction" approaches previously considered. This is a strictly better
version of the fix already proposed in the Albumentations entry, now backed
by a published result rather than a guess, and it is buildable entirely from
data already on hand (no new footage required).

**Effort vs payoff:** Medium effort (no code to adapt — implementing
flow-estimation-plus-patch-selection-plus-oriented-blur from the method
description is a real coding task, more than the Albumentations wrapper
alone, though most of the pieces — an optical flow method, a directional
blur kernel — are standard library functions, not research-grade
engineering), plausibly meaningful payoff specifically because it is
*independently validated* on a structurally similar problem (fast, blurring
body part in broadcast sport video) rather than a one-off intuition. It does
not remove the need for real blurred footage from new shooting conditions
(indoor/simulator/low-light) — it only makes better synthetic use of the
sharp frames already labeled — so it should be scoped as a near-term,
build-from-existing-data experiment (train/eval A-B on the existing test
set) run in parallel with, not instead of, the still-open search for real
low-light/indoor footage.

---

## 2026-12-10 — SwingTrace (`nishsm/golf-club-tracking`): an independent YOLO club-head tracker that measured indoor detection and found the same blur-driven drop this project has never tested for

**What it is:** SwingTrace, an open-source "golf swing tracer" that fine-tunes
YOLO11m (same Ultralytics YOLO11 family as this project's YOLO11n, one size
up) to detect club shaft, club head, and hands from ordinary phone video, then
reconstructs the club-head path. The README publishes a per-video evaluation
table across different shooting conditions — indoor studio (face-on),
simulator bay, outdoor backlit, and four driving-range clips — which is, as
far as this log has found across every run so far, the only concrete,
published head-detection numbers for indoor/simulator-bay golf footage that
exist anywhere, commercial or research.

**URL:** https://github.com/nishsm/golf-club-tracking (repo is live, fetched
`README.md` and `pyproject.toml` directly via `raw.githubusercontent.com` —
not a search summary — in two separate passes that agree on the same figures
and fields). Model weights: https://huggingface.co/nishsm/golf-club-detection-swingtrace
(linked from the README; **not independently fetched** — `huggingface.co` is
outside this sandbox's allowed network domains, so the model card itself is
unverified, only its existence as cited from the repo).

**Licence — code (verified directly from `pyproject.toml`, fetched raw):**

> `license = { text = "AGPL-3.0" }`

**AGPL-3.0, following Ultralytics YOLO.** This is the same licensing
situation already flagged in the 2026-12-09 SAHI entry, now hit a second
time from a different angle: AGPL-3.0 does **not** forbid commercial use
outright, but it requires that any service built on this code (or on
Ultralytics' own YOLO11, which this project already depends on for YOLO11n)
either release its own source under an AGPL-compatible licence or hold a
paid Ultralytics Enterprise licence — a closed-source iOS app shipping this
code as-is would not be compliant under the free licence. **Do not vendor
SwingTrace's code into the product without resolving that, separately from
this entry.** The *training dataset* it credits — "golf-club-tracking by
club-head-tracking on Roboflow Universe" — is stated in the README as
**CC BY 4.0** (commercial use permitted with attribution), but this is
second-hand (the README's claim, not the dataset's own licence page) and
**not independently verified**: `universe.roboflow.com` is outside this
sandbox's allowed domains, same block hit on 2026-12-09 for a different
Roboflow set. Treat the dataset licence as plausible, not confirmed.

**Which failure mode: motion blur, directly** — and indirectly bears on the
open "indoor has never been measured" question from the brief's caveat.

**Why it helps this model specifically:** the brief states, as an explicit
caveat rather than a settled finding, that this project's only measured
failure data (the 3-clip camouflage test set) is well-lit, professionally
shot, fast-shutter footage that structurally cannot surface blur failures,
and that indoor/simulator-bay/low-light performance "has NEVER been
measured" here. SwingTrace is a different model (YOLO11m vs. YOLO11n),
different training data, and a different evaluation set — so its numbers
are *not* a measurement of this project's model — but it is independent,
external, same-task evidence that the brief's caveat is a real risk, not a
hypothetical one:

- Indoor studio (face-on): **48.4%** head-only detection.
- Simulator bay: **71.4%**.
- Outdoor, backlit: **77.2%**.
- Four driving-range clips: 37.8%–89.0% (wide spread even outdoors).

That is a ~29-point drop from the best outdoor clip to the indoor studio
clip, in a same-family YOLO club-head detector. The README attributes the
drop explicitly to blur: the head "turns into a blur and normal detectors
lose it" at the top of the backswing and at impact — the same two swing
phases this project's own motion-blur concern is about, not a lighting
artifact per se (the author separately notes a ceiling light gets
false-positived as a shaft indoors, which is a distinct, lighting-specific
confound worth remembering when reading the 48.4% figure — some of that
indoor gap could be confounded by the false-positive issue rather than pure
missed-detection, though 48.4% is a head-recall number, which the ceiling
light shouldn't directly inflate or deflate). This is the first evidence
found in four runs of this research log that indoor conditions plausibly
produce a large, blur-driven detection drop for this exact task family —
it does not replace actually measuring this project's own YOLO11n indoors
(the quarantined `indoor_test` set should still be fixed and re-measured,
which remains the single highest-value unresolved item this log keeps
circling), but it raises the odds that doing so is urgent rather than a
nice-to-have.

**Effort vs payoff:** Low effort to log (one repo, two independently
agreeing README fetches, one raw `pyproject.toml` fetch) and zero effort to
act on immediately — this is not a dataset or model to adopt, it's a data
point. The useful action it motivates is cheap and already identified
elsewhere in this project (unquarantine/re-shoot an indoor test set and
measure the real model against it), not something new to build. Payoff is
indirect: it doesn't fix anything by itself, but it is independent
corroboration that should raise the priority of indoor measurement over
further architecture or augmentation work until that measurement exists.
Do not cite the AGPL code or the unverified-licence Roboflow set as
something to pull into this project without resolving the licensing
questions above first.

---

## 2026-12-10 (second entry) — ZoomNeXt: a second, independently-sourced architecture for the camouflage problem, MIT-licensed with pretrained weights — but its own benchmark datasets are non-commercial

**What it is:** ZoomNeXt, "A Unified Collaborative Pyramid Network for
Camouflaged Object Detection" (TPAMI 2024, Youwei Pang et al.). It's a single
codebase that handles **both** image-only camouflaged object detection (COD)
and **video** COD with explicit multi-frame input (the video variant,
`videoPvtV2B5_ZoomNeXt`, is evaluated with "T=5" — a 5-frame temporal
window). This is a different research lineage than the TrackNetV3 entry
already in this log (2026-12-08): TrackNet comes from sports-object tracking
(badminton shuttlecock) and is motivated by tiny+fast+blurred objects;
ZoomNeXt comes from the dedicated "camouflaged object detection" subfield of
computer vision, motivated by appearance-based background-blending
(camouflage as the primary problem, not blur), with a separate temporal
extension bolted on for the video case. Two unrelated lineages converging on
the same idea (multi-frame/motion input helps when single-frame appearance
doesn't) is a bit of corroboration worth having on record, not a duplicate
of the TrackNet entry.

**URL:**
- Code: https://github.com/lartpang/ZoomNeXt — fetched directly, confirmed
  live today. 16 commits on `main`, no dated commits or releases visible in
  what was fetched, so recency of maintenance is not confirmed either way.
- Pretrained weights: linked from the README to a Google Drive folder — link
  present, **not independently downloaded/verified** this run.

**Licence — code, verified by fetching the raw `LICENSE` file directly
(`raw.githubusercontent.com/lartpang/ZoomNeXt/main/LICENSE`):**

> MIT License
>
> Copyright (c) 2022 Pang
>
> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software...

**MIT — commercial use of the code/architecture is plainly permitted.**

**Licence — the datasets it's trained/benchmarked on (checked separately,
because the code being MIT does not make the data it was designed around
usable):** COD10K, CAMO, CHAMELEON, NC4K (image COD) and MoCA-Mask, CAD
(video COD). Search results consistently describe COD10K as **CC BY-NC-SA**
("non-commercial purposes only," per the original authors' own stated
terms, corroborated by two independent third-party re-hosts on Hugging Face
that both flag it as a non-commercial derivative of the original SINet/
COD10K release). CAMO/CHAMELEON/MoCA-Mask/NC4K licences were **not**
individually re-verified this run, but given COD10K comes from the same
author group (Deng-Ping Fan et al.) and is consistently gated non-commercial
everywhere it's cited, treat the whole benchmark suite as presumptively
**non-commercial / research-only** unless proven otherwise per-dataset.
**Do not use any of these six datasets as training data for this project.**

**Which failure mode: camouflage, directly** — the video variant (motion
over a 5-frame window) is also a secondary, independent lead on separating
the camouflage case from the blur case, since appearance-blending and
motion-blur are different problems that happen to share "the single-frame
RGB image doesn't give a usable signal" as a symptom.

**Why it helps this model specifically:** the brief's camouflage evidence is
zero detections at confidence 0.05 on visually sharp, non-blurred frames —
i.e. the problem is genuinely appearance (dark clubhead vs. dark
clothing/foliage), not resolution or blur. That is exactly the problem COD
as a subfield studies, and ZoomNeXt is a second, independently-developed,
currently-maintained-enough, MIT-licensed, weights-available reference
implementation for it (on top of TrackNetV3, already logged) — meaning there
are now two unrelated, inspectable codebases to borrow architectural ideas
from (pyramid/zoom multi-scale feature fusion for the image case; an
explicit multi-frame temporal branch for the video case) rather than one.
It does not, however, hand this project any usable training *data* — its
whole benchmark suite is gated non-commercial, so the only legitimately
reusable thing here is the MIT-licensed code/architecture, not a dataset to
fine-tune on.

**Effort vs payoff:** Low effort to log (one repo, one LICENSE fetch, dataset
licence corroborated by search but not every dataset individually
re-checked). Payoff is architectural inspiration only, and uncertain until
someone actually reads the pyramid/zoom design and judges whether porting
any of it into a YOLO11n single-frame or small multi-frame variant is
tractable for on-device CoreML inference — this is a reference to study, not
a drop-in component, and (like the TrackNetV3 entry) it would need its own
spike to turn into anything concrete. The repo's actual maintenance
freshness is unconfirmed (no visible commit dates), so treat "actively
maintained" as unverified, unlike the other code-citing entries in this log
that could confirm a recent date.

---

## 2026-12-10 (third entry) — Albumentations' `OverlayElements` transform does bbox-only copy-paste compositing today; Ultralytics' own native `copy_paste` cannot, for this project's label format

**What it is:** A concrete, already-available implementation gap check for
"copy-paste" style synthesis (paste a real labelled object crop onto a new
background to manufacture more training diversity without new footage) —
prompted by checking whether this project could use it at all, given its
labels are plain horizontal bounding boxes (`labeling-spec.md`: "one box per
frame," no polygon/mask). Two things were checked directly against source,
not docs or search summaries:

1. **Ultralytics' own native `copy_paste` hyperparameter is a dead end for
   this label format.** Fetched `ultralytics/cfg/default.yaml` directly
   (`raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/default.yaml`):
   > `copy_paste: 0.0 # (float) copy-paste fraction of eligible objects (needs polygon labels)`
   > `copy_paste_mode: flip # (str) copy-paste strategy for polygon labels: flip or mixup`

   Off by default (`0.0`), and the inline comment states plainly it **needs
   polygon labels** — this project's labels are boxes, not polygons, so this
   existing, zero-code-change knob in the training library this project
   already depends on (per the 2026-12-08/09 Albumentations and SAHI
   entries) is not usable without first producing segmentation masks for
   every clubhead, which is a labeling-format change, not a config flip.

2. **Albumentations (already MIT-licensed per the 2026-12-08 entry in this
   log — not re-quoted here) has a transform that *does* work from boxes
   alone.** Fetched
   `raw.githubusercontent.com/albumentations-team/albumentations/main/albumentations/augmentations/mixing/transforms.py`
   directly. The current class is `OverlayElements` (`metadata_key:
   str = "overlay_metadata"`, `p: float = 0.5`): it overlays a supplied
   `image` onto the input at a given `bbox`, and **if no `mask` is supplied
   it falls back to treating the full rectangle as the pasted region** — i.e.
   it works from a horizontal bounding box alone, no polygon/segmentation
   mask required. **Naming discrepancy, flagged honestly:** an earlier
   web-search pass (not a source fetch) surfaced a seemingly different/older
   class name, `CopyAndPaste`, with an `hbb`-labeled bbox mode and a
   `copy_paste_metadata` key, from `albumentations.ai`'s own docs site —
   which this sandbox cannot reach to reconcile (same `albumentations.ai`
   network block noted in the 2026-12-08 entry). Treat `OverlayElements` as
   the verified-today class name on the `main` branch; `CopyAndPaste` may be
   a renamed/older/docs-site-only alias — re-check the installed package
   version's actual class name before writing code against either.

**Which failure mode: both, with camouflage as the primary fit.**

**Why it helps this model specifically:** For **camouflage** — this is a
direct, bbox-compatible way to manufacture more low-contrast training
examples without new footage: crop real labelled clubhead patches from
existing frames and composite them (via `OverlayElements`, or an equivalent
manual paste) onto chosen negative frames with dark clothing/dense-foliage
backgrounds, deliberately targeting the exact appearance condition the
brief's camouflage evidence describes (dark head against dark clothing/
foliage, zero detections at confidence 0.05). This increases background
diversity around the object cheaply, which is a different lever than
anything already in this log — the camouflage-side entries so far
(ZoomNeXt, TrackNetV3, SAHI) are all architecture/diagnostic ideas, not a
way to make more camouflage-like *training* examples from data already on
hand. For **motion blur** — this gives a concrete, already-implemented
compositing primitive for the *second half* of the idea the Bright et al.
(MMSports 2023) entry already endorsed but flagged as real engineering with
no code to adapt ("implementing flow-estimation-plus-patch-selection-plus-
oriented-blur... more than the Albumentations wrapper alone"): pre-blur a
cropped clubhead patch with a directional kernel, then use `OverlayElements`
to paste that already-blurred patch onto an otherwise-sharp background —
answering the compositing half of that recipe with a verified existing
primitive, while the flow-estimation/direction-matching half is still
unbuilt.

**Effort vs payoff:** Low-medium effort — `OverlayElements` is a real,
fetchable, present-on-`main` transform, not a paper to reimplement from
scratch, so the remaining work is a data pipeline (extract clubhead crops +
background frames, choose pairings, wire up the `overlay_metadata`) rather
than new augmentation code. Payoff is plausible but unproven here: this is a
compositing *mechanism*, not evidence that camouflage-composited training
examples actually improve camouflage recall — that would need an A/B
eval against the existing failing frames before trusting it, the same
caveat this log has applied to every other untested augmentation idea so
far. It does not touch the still-open, higher-priority indoor/low-light
measurement gap (SwingTrace entry, this run) — it is a cheap, parallel
experiment, not a substitute for it.

---

## 2026-12-10 (fourth entry) — RT-Focuser: a real-time, MIT-licensed, mobile-targeted deblur-as-preprocessing model — but its CoreML path and its weights live in two different, incomplete repos, and generic blur removal isn't shown to help detection

**What it is:** *RT-Focuser: A Real-Time Lightweight Model for Edge-side
Image Deblurring* (ICTA 2025; arXiv:2512.21975). A lightweight U-shaped
single-image motion-deblurring network (Lightweight Deblurring block +
Multi-Level Integrated Aggregation + Cross-source Fusion decoder refinement;
5.85M params, 15.76 GMACs) explicitly aimed at edge/mobile deployment
rather than server-side restoration. This is the first entry in this log
that reports a number for the project's actual deployment target (CoreML on
an iPhone) rather than an architecture with no mobile numbers at all.

**URLs (both fetched directly today):**
- Code (v1, has weights): https://github.com/ReaganWu/RT-Focuser — 29
  stars. README fetched via `raw.githubusercontent.com/ReaganWu/RT-Focuser/main/README.md`.
- Code (v2, has CoreML export script, no weights):
  https://github.com/ReaganWu/RT-Focuser-v2 — 1 star, clearly less mature.
- Paper: https://arxiv.org/abs/2512.21975 (not independently fetchable —
  `arxiv.org` is outside this sandbox's allowlist, same restriction every
  earlier arXiv-citing entry in this log has hit; benchmark numbers below
  come from the GitHub README, fetched directly, not the paper PDF).

**Licence — v1 repo, verified by fetching the raw `LICENSE` file directly**
(`raw.githubusercontent.com/ReaganWu/RT-Focuser/main/LICENSE`):

> MIT License
>
> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software...

**MIT — commercial use of the code and the in-repo pretrained weights is
permitted.** v2 is also stated MIT. The training data (GoPro_Large, Nah et
al. CVPR 2017) is **CC BY 4.0** per the dataset author's own page
(seungjunnah.github.io/Datasets/gopro) — permits commercial use with
attribution, relevant only if someone wants to retrain/fine-tune, not for
using the pretrained weights as-is.

**Important gap, found by checking the repos rather than trusting the
README's claims:** the v1 repo's README reports "iPhone 15 (A16 Bionic):
146.72 FPS, CoreML" and lists "Edge-Ready: CoreML" as a highlight, but
**v1 contains no CoreML export script or conversion steps at all** — only
`Inference_Image_ONNX.py` / `Inference_Video_ONNX.py` / `PTQ_Transfer_ONNX.py`.
The CoreML export code lives only in **v2**
(`rt_focuser_v2.py`, needs `coremltools`, flag `--skip-coreml` to disable) —
but v2's own README states plainly: *"Pretrained checkpoints ... are not
included in this repository yet,"* only an expected path
(`weights/rt-focuser-v2-gopro.pth`) with no download source. v1 does
include real, downloadable pretrained FP32 weights in-repo
(`Pretrained_Weights/GoPro_RT_Focuser_Standard_256.pth`, confirmed via
direct README fetch), so **no single repo today offers both a working
CoreML export path and usable weights** — getting from here to an actual
`.mlmodel` means either writing your own PyTorch→CoreML conversion for v1's
architecture (plausible — it's a plain CNN U-shape, no documented exotic
ops — but unverified by this run) or waiting on v2 to publish weights. The
146.72 FPS number itself is therefore the authors' claim, not something
this run could reproduce from the repo contents.

**Which failure mode: motion blur.** This does nothing for camouflage — a
visually sharp, low-contrast clubhead against dark clothing has nothing to
deblur.

**Why it matters for this model specifically, and why it's not a clear
win:** deblur-as-preprocessing is exactly category (2) of the brief's
rotation list, and this is a genuinely new find in that this project's
*own* on-device deployment path (CoreML on iPhone) is for once the thing
being measured, not inferred. But two things cut against acting on it
quickly. First, GoPro_Large is handheld-camera/driving-scene blur — mixed
camera-shake and object motion in outdoor/urban footage, not a small
object moving fast against a complex background; there's no evidence here
that a model trained on that distribution restores a blurred *golf
clubhead* usefully, and RT-Focuser's own reported quality (30.67 PSNR,
0.9005 SSIM on GoPro) is explicitly the *weakest* of the baselines it's
compared against in its own table (STSM 33.41/0.9512, MIMO-UNet
31.73/0.9500) — it traded quality for speed. Second, and more important:
the Sayed & Brostow entry already logged in this file on 2026-12-09 found
that for a closely analogous blur problem, **deblurring-as-preprocessing
was one of the weaker remedies they tested**, beaten by fixing how blurred
boxes get labeled. This entry doesn't contradict that finding — it adds a
second, independent reason to be skeptical of reaching for a deblur model
as the fix, on top of the one already in this log, rather than a reason to
prioritize it.

**Effort vs payoff:** Medium effort — the fastest real test is a narrow
spike, not an integration: pull the in-repo pretrained weights, run them
over a handful of this project's own known-blurred failing frames, and
look at whether clubhead edges firm up at all before spending the time to
build a CoreML export pipeline that doesn't exist yet anywhere today. Skip
straight to pipeline integration and the added latency (an extra
model pass ahead of YOLO11n, on top of 146 FPS being an unverified claim
for the combined pipeline) is being bought on spec. Payoff is speculative
and now has two independent reasons to discount it (domain mismatch to
GoPro's blur type; this project's own logged Sayed & Brostow finding) —
treat this as a cheap, low-priority experiment to maybe run, not a
recommended fix.

---

## 2026-12-11 — Ultralytics YOLO11's native OBB (oriented bounding box) task: a built-in, no-new-dependency way to test the "fix the blur-box geometry" hypothesis two papers in this log already point to

**Note on branch provenance:** a branch named `research/clubhead-2026-12-11`
already exists in this repo, but it was created directly from the old
`mvp/club-path-replay` base commit rather than from `research/clubhead-
2026-12-10`, so it is missing every prior entry in this log and its one
entry (GolfPose) duplicates the GolfPose entry already logged on
2026-12-08 above. This branch (`-corrected`) is built on top of
`research/clubhead-2026-12-10` instead, so the log stays append-only and
intact. Don't merge the broken `2026-12-11` branch; this one supersedes it.

**What it is:** `obb` is one of Ultralytics' built-in training/export tasks
for the exact YOLO11 family this project already depends on (YOLO11n,
confirmed by the SAHI and SwingTrace entries above). Instead of an
axis-aligned box (`x, y, w, h`), the label format is four corner points
per object (`class_index x1 y1 x2 y2 x3 y3 x4 y4`, normalized 0–1), and the
model internally regresses `xywhr` — center, width, height, **and a
rotation angle**. It is not a new architecture family to adopt or a paper
to reimplement; it's a model-config swap (`yolo11n-obb.yaml` instead of
`yolo11n.yaml`) inside the same CLI/codebase this project is already
built on.

**URL (all fetched/checked directly today, not from search summaries):**
- Model config: https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/models/11/yolo11-obb.yaml
  — confirmed present on `main`, an OBB-task YOLO11 variant across all five
  n/s/m/l/x scales.
- Label format / task docs:
  https://raw.githubusercontent.com/ultralytics/ultralytics/main/docs/en/tasks/obb.md
  — confirmed the `x1 y1 x2 y2 x3 y3 x4 y4` format described above.
  (`docs.ultralytics.com` itself is outside this sandbox's allowed network
  domains, same block earlier entries hit — used the raw doc source
  instead, which is the actual content, not a mirror.)
- Pretrained nano weights: confirmed **downloadable right now** —
  `curl -sIL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-obb.pt`
  returned `HTTP/1.1 200 OK`, `Content-Length: 5795654`, redirecting
  through `release-assets.githubusercontent.com` as a real binary
  download, not a dead link.
- DOTA dataset license page (for the question below):
  https://raw.githubusercontent.com/ultralytics/ultralytics/main/docs/en/datasets/obb/dota-v2.md

**Licence — two separate questions, and they point different ways:**
1. **The code/architecture** (`yolo11-obb.yaml`, the OBB head itself) is
   part of the Ultralytics `ultralytics` package, AGPL-3.0 — the exact same
   constraint already flagged twice in this log (2026-12-09 SAHI entry,
   2026-12-10 SwingTrace entry). Nothing new here: it's the same licence
   question this project already has to resolve for YOLO11n detect, not a
   new one introduced by using the OBB task specifically.
2. **The pretrained `yolo11n-obb.pt` weights are a different, new question**
   — they were trained on DOTAv1, whose licence this project has not
   checked before. Fetched the Ultralytics docs page verbatim: *"All images
   and associated annotations in the DOTAv1 dataset can be used for
   **academic purposes only**; **commercial use is prohibited**."*
   Ultralytics' own docs add their position that this restriction "applies
   to the source dataset rather than to pretrained or fine-tuned model
   weights" — but that is Ultralytics' self-serving interpretation, not a
   grant from DOTA's rights holder (Wuhan University's CAPTAIN lab), and a
   second independent reproduction of the DOTAv2 terms found via search
   goes further: "redistribution, modification, **or commercial use** of
   this dataset or any portion of it is strictly prohibited without
   explicit permission from the copyright holder." **Do not treat
   `yolo11n-obb.pt` as commercially clear to use as a fine-tuning starting
   checkpoint without resolving this** — it is a real open question, not a
   green light, unlike the COCO-pretrained YOLO11n detect weights this
   project presumably already starts from.

**Which failure mode: motion blur, directly.** This is the most concrete,
lowest-new-engineering candidate this log has found for the specific,
already-measured symptom in the brief: median labelled box elongation of
only 1.60 (p90 3.01) despite `docs/labeling-spec.md` instructing annotators
to box the full motion-blur streak. An axis-aligned box drawn tightly
around a *diagonal* streak must either include a large wedge of empty
background to fully contain it, or be under-drawn to keep the box tight —
exactly the ambiguity that would produce low measured elongation even when
annotators are trying to follow the "box the full streak" rule. A rotated
box removes that forced trade-off: it can be tight along the streak's own
axis and tight perpendicular to it at the same time, for any angle.

**Why it helps this model specifically:** this is the same underlying
insight as two entries already in this log — BlurBall (2026-12-08: label
blur as center + length + orientation, not a single streak bbox) and
Sayed & Brostow (2026-12-09: "custom label generation to resolve spatial
ambiguity in blurred boxes" was their single biggest lever, ahead of
deblurring or architecture changes). Both of those required either a
different sport's unlicensed dataset or a paper to reimplement from
scratch with no code. OBB is the same geometric idea (`xywhr` *is*
center + extent + orientation) already built, maintained, and
CoreML-exportable inside the exact training library and exact model
family (YOLO11n) this project already runs — so it's the first lead in
this log that lets the "fix the box geometry, not just the data volume"
hypothesis be tested without adopting new code or a new dependency.
Checked specifically for this project's CoreML/on-device deployment target
(fetched `ultralytics/engine/exporter.py` directly): OBB models **do**
export to CoreML today, with one real cost — CoreML's embedded NMS is
only wired up for `detect`/`segment`/`pose` tasks, so an OBB export forces
`nms=None` and NMS/box-selection has to happen in app code instead of
on-device CoreML. Given this project's labeling spec already enforces
"exactly one clubhead box per frame," per-frame top-1 confidence selection
(which a software selection step apparently already exists to do, per the
brief's "85.9% software selection ceiling") is a smaller lift than
general multi-object NMS would be — but it is still a real, non-zero
integration change, not a drop-in swap.

**Effort vs payoff:** Medium effort, concretely scoped, no new dependency.
The real cost is re-annotation, not code: existing axis-aligned boxes
can't be mechanically converted to oriented boxes (an axis-aligned box
carries no angle information to recover), so testing this means
re-labeling a *subset* of already-collected frames — specifically the
known-blurred ones — with an angle, training a `yolo11n-obb` variant
(initialized from random weights to sidestep the DOTA licence question
above, accepting slower convergence, rather than from `yolo11n-obb.pt`),
and A/B-ing box-fit/elongation and detection rate against the current
axis-aligned model on held-out blurred frames. That's a real spike (new
annotation tooling for angle, a second training run, Swift-side top-1
selection logic in place of CoreML NMS) — not a config flip — but it is
testable entirely on data already on hand, doesn't wait on the still-open
indoor/low-light footage gap, and directly tests a hypothesis two
independent outside sources already support rather than a novel guess.
Resolve the DOTA-weights licence question (or just train from scratch) as
a precondition, not an afterthought — don't let Ultralytics' own
self-interested reading of "source dataset vs. weights" substitute for an
actual legal answer if anyone later reaches for `yolo11n-obb.pt` directly.

---

## 2026-12-11 (second entry) — CaddieSet (CVPR 2025 workshop): MIT-licensed, but it's a CSV of derived features with zero imagery — verified dead end for this model, not a lead

**Area:** (a) commercial-licensable golf datasets, specifically checking a
brand-new (arXiv, Aug 2025) CVPR workshop release for the indoor/low-light
footage gap this log has flagged as unaddressed.

**What it is:** [CaddieSet](https://arxiv.org/abs/2508.20491) ("CaddieSet: A
Golf Swing Dataset with Human Joint Features and Ball Information", Jung et
al., CVPR 2025 CVSports workshop). Code/data repo:
[github.com/damilab/CaddieSet](https://github.com/damilab/CaddieSet)
— confirmed live and current today.

**Verified today:**
- **Licence, quoted verbatim** (fetched directly via
  `raw.githubusercontent.com/damilab/CaddieSet/main/LICENSE`): standard MIT,
  "Permission is hereby granted, free of charge, to any person obtaining a
  copy of this software and associated documentation files (the
  "Software"), to deal in the Software without restriction, including
  without limitation the rights to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Software..." —
  **commercial use permitted.**
- **Contents, verified by fetching the repo's `data/` listing directly:**
  the entire dataset is **one file, `data/CaddieSet.csv`**. No video, no
  images, no bounding boxes, no annotation files of any kind — confirmed by
  listing the folder, not inferred from the README. The CSV holds per-shot
  launch-monitor metrics (Distance, Carry, BallSpeed, spin axis, direction
  angle) plus ~22 named posture-feature columns (HIP-ROTATION,
  SPINE-ANGLE, WEIGHT-SHIFT, etc.) derived from a prior CV pose pipeline —
  the *outputs* of someone else's pose model, not frames or ground-truth
  boxes. 1,757 shots from 8 golfers, FACEON/DTL views, captured via an
  unspecified "camera-based launch monitor" (indoor/outdoor/lighting not
  stated anywhere in the README).

**Which failure mode:** Neither, in practice. It was checked against (a)
specifically for indoor/simulator footage, since launch-monitor capture
*sounds* indoor-bay-adjacent — but there is no footage to inherit, so it
cannot speak to camouflage or motion blur either.

**Why it doesn't help this model:** a clubhead detector needs images (or
video) with clubhead boxes. CaddieSet has neither — it's a tabular
biomechanics/ball-flight dataset, one level removed from any pixel data.
Even its permissive MIT licence is moot: there's nothing here to train on,
license status notwithstanding. This differs from the GolfPose entry
(2026-12-08) in this log, which does have real images via mocap-projected
keypoints behind an access gate — GolfPose is a real if-gated lead, this
is not a lead at all.

**Effort vs. payoff:** Low effort to rule out (one repo fetch, one file
listing), zero payoff. Logged specifically so a future run doesn't re-spend
time on this one — "CaddieSet" reads like a promising hit in a dataset
search and isn't.
