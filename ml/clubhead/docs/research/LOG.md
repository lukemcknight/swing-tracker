# Clubhead detector — research log

Append-only. One verified finding per entry. Entries are off-limits for
future runs to repeat — read this whole file before researching.

---

## 2026-12-05

**Note on repo state at the time of this run:** this scheduled research
task's brief assumes a YOLO11n/CoreML model with a measured 82%/77%/85.9%
detection ceiling, a `v1-failure-analysis.md`, and a `data-engine.md`. None
of those exist in this repo yet — the actual state at this commit
(`406f8cd`) is Phase 0 of `docs/superpowers/specs/2026-05-21-clubhead-detector-v2-design.md`:
a CreateML v6 baseline (30.4% detection rate on the 3-clip held-out test
set), YOLO11n training not yet run. The two co-equal failure modes named
in the brief (camouflage, motion blur) are consistent with what the design
spec *anticipates* (symptom 2 "missed frames / dropouts... especially the
fast, motion-blurred downswing"; symptom 4 "phantom detections... locks
onto... background clutter"), so the research direction below is still
applicable — it's just not yet grounded in the specific numbers the brief
cites. Flagging this rather than fabricating analysis against files that
don't exist.

**What it is:** *BlurBall: Joint Ball and Motion Blur Estimation for Table
Tennis Ball Tracking* (Gossard, Radovic, Ziegler, Zell — University of
Tübingen). A detector for a small, fast sports object (table-tennis ball)
that, instead of treating motion blur as noise to box tightly, jointly
regresses the object's **blur orientation and blur length** alongside its
position, and defines the object's true position as the **center of the
blur streak** rather than an arbitrary box corner. Accepted at a CVPR 2026
workshop (CVsports).

**URL:** https://arxiv.org/abs/2509.18387 (paper); project page
https://cogsys-tuebingen.github.io/blurball ; workshop supplemental
https://openaccess.thecvf.com/content/CVPR2026W/CVsports/supplemental/Gossard_BlurBall_Joint_Ball_CVPRW_2026_supplemental.pdf

**Licence:** Not stated anywhere I could find — no GitHub repo located for
the code, and the dataset is hosted on a University of Tübingen file
server, not a licensed repository or Roboflow-style page with terms. **Do
not treat the dataset or any code as commercially usable until the authors
publish explicit licence terms.** Verified only that the paper, project
page, and a CVPR 2026 workshop acceptance genuinely exist (cross-checked
across arXiv abstract, the project page, and the CVF supplemental PDF) —
did not verify a downloadable, licensed artifact.

**Failure mode addressed:** motion blur (primarily). Indirectly relevant to
the labeling convention question flagged in `labeling-spec.md` — this
model's own motion-blur rule ("box the full visible clubhead including its
motion-blur streak") is the same design choice BlurBall makes explicit and
then *exploits* rather than just tolerates.

**Why it matters for this model specifically:** our labeling spec already
boxes the full blur streak, but the detector itself only predicts a plain
box — it has no notion that a long, thin box *is* blur evidence rather than
an unusually-shaped clubhead. BlurBall's reframe — predict blur
orientation + length as explicit auxiliary outputs, define "position" as
the blur centroid — is a technique, not a dataset or weights, so it sidesteps
the licence problem entirely: it can be reimplemented on top of our own
YOLO11n + our own labeled frames without touching anything of theirs. The
natural fit is as an auxiliary regression head (or even just a derived
post-processing heuristic: box elongation above a threshold → report
centroid with a "blurred" flag) and would directly use the
box-elongation statistic already being tracked (median 1.60, p90 3.01) —
except inverted: instead of treating low elongation as the norm and worrying
that blurred examples are scarce in training data, this reframes elongation
itself as a *signal* the model should be taught to read, which doesn't
require having lots of real blurred examples to pay off — it mainly needs a
handful to validate the auxiliary head, far cheaper than the dataset
problem.

**Effort vs. payoff:** Medium effort, uncertain-but-plausible payoff. It is
not a drop-in — it requires a custom head on top of (or alongside)
Ultralytics YOLO11n's standard detection head, which is more invasive than
a config change, and the paper's reported gains are on table-tennis ball
tracking, not clubhead detection, so transfer is unproven. It does *not*
fix the camouflage failure mode at all and does *not* solve the
"indoor/blurred training data is scarce" problem — it only makes better use
of whatever blurred examples do exist, and still needs a small set of real
blurred clubhead frames to validate against. Worth a scoped spike once
Phase 1 YOLO training exists to modify, not worth blocking anything on now.

---

## 2026-12-05 (second run)

**Repo-state note (still applies):** same caveat as the entry above — this
run also found no `v1-failure-analysis.md`, `data-engine.md`, or YOLO11n
model in the repo yet. Treating the brief's two failure modes as the
anticipated *direction* (per the Phase 0 design spec), not as measured facts.

**Cross-day note:** this run can see (via `git log`/branches, not via
`LOG.md`, which always starts empty because every `research/clubhead-*`
branch forks fresh from `main`) that dozens of same-shaped research
branches already exist going back to August, none merged to `main`. Several
already cover close neighbors of what's below — e.g. a 2026-11-30 entry on
YOLOFT/XS-VID and a 2026-12-01 entry on CamSAM2, both temporal/motion
approaches to the camouflage side. Flagging this as a process issue
separately; it means `LOG.md`'s "off-limits, don't repeat" instruction only
works *within* a single day's chain, not across days, so cross-day
duplication is likely and this log cannot be trusted as a complete record
of what's already been considered.

**What it is:** *YOLOV* / *YOLOV++* — "YOLOV: Making Still Image Object
Detectors Great at Video Object Detection" (AAAI 2023) and its IJCV-2025
follow-up YOLOV++. A one-stage video object detector built on YOLOX: it
runs the normal per-frame detector to propose candidate regions, then a
Feature Aggregation Module re-scores/re-classifies each candidate using
the *features of the same region across nearby reference frames*, weighted
by how related each reference frame is to the current one.

**URL:** https://github.com/YuHengsss/YOLOV (code, weights, logs). Papers:
AAAI 2023 (arXiv 2208.09686, not independently re-fetchable from this
session — arxiv.org is not on this session's network allowlist) and
YOLOV++ (IJCV 2025, arXiv 2407.19650).

**Licence:** Verified directly — `LICENSE` file in the repo root
(`raw.githubusercontent.com/YuHengsss/YOLOV/master/LICENSE`) is the
**Apache License, Version 2.0**. Commercial use is permitted under
Apache-2.0 (attribution + notice-of-changes required; no copyleft). README
confirms the repo is actively maintained (update entries through Feb 2026,
IJCV acceptance Sep 2025) and ships code + pretrained weights, not just a
paper.

**Failure mode addressed:** primarily camouflage, secondarily motion blur.
It's a genuinely different mechanism from everything logged so far
(BlurBall above = single-frame auxiliary regression head; this = explicit
cross-frame feature re-scoring of existing candidates) and matches the
brief's call for "multi-frame and temporal methods... because motion is
what separates a moving clubhead from static foliage."

**Why it matters for this model specifically — and an important limit:**
the clubhead's camouflage failures are described as producing *zero*
candidates even at confidence 0.05 in the failing frame. YOLOV's FAM only
re-scores candidates that the per-frame detector already proposed in the
*current* frame — it does not generate new candidate regions from motion
alone, it just gives existing low-confidence candidates in the current
frame a second, temporally-informed score using neighboring frames'
features at that same location. So it would help a borderline case (some
non-zero signal in the current frame that's just under threshold) but would
**not** rescue a true zero-candidate frame by itself. It would help the
motion-blur regime more cleanly: a blurred frame usually still produces a
weak, mis-shaped candidate, and that's exactly where cross-frame
re-scoring should recover confidence. To actually fix the zero-candidate
camouflage case would need motion-based candidate *proposal* (e.g.
frame-differencing or optical flow to seed candidates where something
moved, independent of per-frame appearance) layered in front of this —
YOLOV itself doesn't do that.

**Effort vs. payoff:** High effort, moderate-plausible payoff, and a real
architecture mismatch to flag: YOLOV is built on YOLOX, not on
Ultralytics YOLO11n (the model this project is standardized on and the one
with a clean CoreML export path). Porting the Feature Aggregation Module
onto YOLO11n's head is a nontrivial reimplementation, not a drop-in
dependency, and on-device inference would need to feed multiple frames'
features into the CoreML graph instead of one — a meaningfully larger
on-device engineering lift than the current single-frame export. Given
that, this is worth reading closely as a design reference for a future
temporal-fusion milestone, but not worth attempting before Phase 1 (first
YOLO11n training run) exists, and even then it only closes part of the gap
(blur) — it needs to be paired with a motion-based proposal mechanism to
touch true zero-candidate camouflage frames.
