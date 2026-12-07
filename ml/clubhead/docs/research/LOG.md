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

---

## 2026-12-05 (third run)

**Repo-state note (still applies):** same caveat as the two entries above —
no `v1-failure-analysis.md`, `data-engine.md`, or trained YOLO11n model
exists in this repo at `406f8cd` yet. Treating the brief's two failure
modes as the anticipated direction, not as measured fact, same as the
first two entries today.

**Environment note:** `universe.roboflow.com` is not reachable from this
sandbox (DNS resolution fails) — the same kind of egress block logged
repeatedly on other dates for other hosts. This blocked checking several
Roboflow-hosted golf-club dataset leads surfaced today (`cable-hes41/golf_lowlight`,
and others) directly; none of them could be verified and none is logged
here as a result. `github.com`, `raw.githubusercontent.com`, and
`pypi.org` were all reachable.

**What it is:** `m0ntydad0n/swingpositions` — a small, actively-developed
(v0.3.0, published on PyPI, CHANGELOG present) open-source tool that finds
the ten golf swing checkpoints (P1 address through P10 finish) and tempo
from a single down-the-line video. Body tracking uses Google's MediaPipe
Pose Landmarker; the club itself is located by a **from-scratch,
training-free pixel tracker**: per the README, it finds "pixels that
changed against both neighbouring frames, outside the person mask" — i.e.
plain two-sided frame-differencing used as a motion-based candidate
*proposal* mechanism for the club, with no trained clubhead model and no
labeled dataset anywhere in the project.

**URL:** https://github.com/m0ntydad0n/swingpositions ; package
https://pypi.org/project/swingpositions/

**Licence:** Verified directly by fetching the actual `LICENSE` file
(`raw.githubusercontent.com/m0ntydad0n/swingpositions/main/LICENSE`): the
full **Apache License, Version 2.0** text. Commercial use is permitted
(attribution + notice-of-changes; no copyleft). Also verified real and
downloadable today via the PyPI JSON API (`pypi.org/pypi/swingpositions/json`):
version `0.3.0`, summary matches the README, project links back to the
same GitHub repo. This is code only — there is no dataset to license; the
`examples/` folder ships 3 sample swings for demonstration, and the
author's own accuracy numbers come from 48 unpublished swings of one
golfer at a driving range.

**Failure mode addressed:** primarily camouflage — this is a second,
independently-sourced, *working* implementation of exactly the
"motion-based candidate proposal, independent of per-frame appearance"
mechanism that today's second entry (YOLOV/YOLOV++) flagged as the missing
piece needed to rescue true zero-candidate frames. Unlike every prior
camouflage entry in this log (SINet-V2, SLT-Net, EMIP, CamSAM2, YOLOMG,
etc.), this one requires no training, no labeled data, and no GPU — it is
three lines of OpenCV-grade logic, verified to actually ship and run.

**Why it matters for this model specifically — and why it's a weak fit as
given:** the mechanism is the right shape, but the implementation's own
stated assumptions are close to the opposite of this project's operating
conditions. The author requires "a fairly still background" and "good
light," and warns that other people moving in frame confuse the tracker —
i.e. it is a **static-camera** background-subtraction method. This
project's footage is handheld phone video, so the camera itself moves
during the swing, which plain two-frame differencing cannot distinguish
from the club's own motion (it would call the whole moving background a
candidate, not just the club) — camera-motion compensation would have to
be added, not reused. It also only ever outputs one tracked point, not a
box, so it would need rework even to produce a candidate region instead of
a single pixel location. What transfers is the *concept and its proof of
feasibility* — a near-zero-cost, zero-training motion-differencing pass as
a candidate proposer ahead of (or instead of) a learned detector on
frames where appearance alone yields nothing — not any of the code itself.

**Effort vs. payoff:** Low effort to prototype, uncertain payoff as-is,
higher payoff if camera-motion compensation is added. Reimplementing naive
two-frame differencing restricted to a search region (e.g. near the
pose-predicted hand/wrist position, which this project could get from
Apple's own on-device `VNDetectHumanHandPoseRequest`, already logged
2026-11-18) is a half-day spike, not a research project — but on handheld
footage it needs at least a cheap global-motion estimate (e.g. phase
correlation or sparse optical flow on the background) subtracted out
first, or it will just flag camera pans as candidates. Worth a quick
internal spike against this project's own outdoor camouflage failure
clips before investing in anything heavier (YOLOV, TrackNetV3/V4) from
this log's camouflage entries, specifically because it's cheap enough to
falsify fast; it is not a replacement for a trained detector on its own.

---

## 2026-12-05 (fourth run)

**Repo-state note (still applies):** same caveat as the three entries
above — no `v1-failure-analysis.md`, `data-engine.md`, or trained YOLO11n
model exists in this repo at `406f8cd` yet. Treating the brief's two
failure modes as the anticipated direction (per the Phase 0 design spec),
not as measured fact.

**Environment note:** `universe.roboflow.com`, `huggingface.co`,
`arxiv.org`, `export.arxiv.org`, `ar5iv.labs.arxiv.org`, and
`openaccess.thecvf.com` all failed DNS resolution from this sandbox
(`WebFetch` confirmed this directly, not just `curl`) — the same standing
block logged on prior dates. `github.com`, `raw.githubusercontent.com`,
and `pypi.org` were reachable. This means the entry below is built from
`WebSearch` summary snippets across several independent secondary sources
(a paper-summary aggregator, two separate HuggingFace account pages, the
arXiv abstract/HTML listing), not a primary-source fetch — flagged
explicitly per this log's established negative-result convention (cf.
SMBlurDetect, 2026-11-xx entries below).

**What it is:** *BOCCHi* — "BOCCHi: A More Realistic and Challenging
Benchmark for Local Motion Blur Detection with MSDCT-UNet" (Kuan-Lin Chen
et al., National Taiwan University + MediaTek; arXiv:2607.10427, accepted
ACCV 2026). It is a **blur-detection/segmentation** benchmark, not a
deblurring dataset and not an object detector: 633 real-captured images
(not synthetic) with pixel-level human annotations of which regions are
motion-blurred, deliberately constructed so sharp and blurred regions'
gradient-magnitude distributions *overlap* — the authors' stated purpose
is to stop a model from taking the "high gradient = sharp" shortcut that
makes easier blur benchmarks look solved. A companion cross-dataset
Inference Dataset (572 images, mixing BOCCHi/ReLoBlur/OMoBlur/CUHK(motion))
is used to test generalization. MSDCT-UNet is their paired model
(ImageNet-pretrained encoder, multi-scale dilated convolutions), reported
at 0.850 in-domain mIoU.

**URL:** Paper: https://arxiv.org/abs/2607.10427 (not fetchable this run,
see Environment note). Weights/cards: https://huggingface.co/aianonymous12/msdct-unet
and https://huggingface.co/BrianChen54923/msdct-unet. Dataset:
https://huggingface.co/datasets/BrianChen54923/BOCCHI. None of these three
pages were directly fetched this run (same DNS block); existence and
content corroborated across multiple independent WebSearch results
(a third-party paper-index site and two separate HuggingFace accounts
describing the same benchmark name, author, and numbers consistently).

**Licence:** Per the HuggingFace card snippets (not independently
fetched): **CC BY-NC 4.0**, explicitly labeled "research use only" on
both the dataset and the checkpoint pages. **Commercial use is NOT
permitted** on the dataset or the released weights. The architecture and
method described in the paper are not licensable (ideas/methods aren't
copyrightable), so reimplementing the approach from scratch on this
project's own labeled data would not inherit this restriction — but no
BOCCHi data or weights could be used in the shipped app as-is.

**Failure mode addressed:** motion blur, as a labeling-QA / data-audit
tool rather than a detector-side or augmentation-side fix — the same
category as the already-logged *SMBlurDetect* entry (WACV 2026W), which
flagged this exact open question ("is blur mislabeled in existing footage,
or genuinely absent?") but had no downloadable artifact to act on it with.
BOCCHi/MSDCT-UNet is that missing artifact: a real, licensed (if
non-commercial), checkpoint-bearing model built for precisely the task of
telling "this region is blurred" from "this region looks unusual but is
sharp" — which is the harder discrimination this project needs, since
foliage/dark-clothing camouflage frames are also visually "unusual" but
not blurred.

**Why it matters for this model specifically:** this project has never
measured how much real motion blur exists in its *raw* (pre-labeling)
phone footage, including the indoor/simulator footage it has never scored
at all. Running a blur-detector like MSDCT-UNet (reimplemented against our
own frames, since the released weights are non-commercial) over raw
clips — not the already-labeled subset — would answer a cheap, concrete
question before committing to either new capture or synthetic blur
augmentation: do already-captured frames contain real blur that just got
labeled with a too-tight, non-streak box (a fixable labeling-QA bug), or
is blur genuinely scarce in what's been captured so far (a capture gap,
only fixable with new footage)? The benchmark's deliberate sharp/blur
gradient-overlap design is also directly relevant to this model's own
risk: a naive "box elongation" or brightness-gradient heuristic for
flagging blurred frames would likely share the same shortcut-sensitivity
BOCCHi was built to expose.

**Effort vs. payoff:** Medium effort, moderate payoff, and honestly rated
lower than it would be if the dataset/weights were commercially usable.
Because the weights can't be used directly, this isn't a drop-in QA tool —
it requires either (a) reimplementing MSDCT-UNet's architecture (a U-Net
variant, not exotic) and training it on a licensed or self-collected blur
dataset (OMoBlur, already logged as CVPR 2026, is a plausible commercially-
relevant pairing to check next), or (b) a much cheaper non-ML substitute
(e.g. a Laplacian/FFT-based local sharpness map, reviewed manually) to
answer the same labeling-audit question without training anything. Try
(b) first — it's a day of work, not a research project — and only build
toward (a) if the cheap heuristic proves too noisy to trust.

**Area covered:** Bullet 5 (data synthesis/augmentation) / bullet 2
(motion blur specifically) — a labeling-QA framing, same as SMBlurDetect,
now with an actual (non-commercial) artifact behind it instead of an
unreachable paper.

---

## 2026-12-06 — YUV20K status update, verified first-hand: dataset has been publicly downloadable since May 2026 (not "not yet released" as this log's own 2026-09-02 and 2026-11-17 entries assumed from search summaries), confirmed non-commercial by direct README read; source code for its TAA/MFS method is still genuinely unreleased today

**Rotation context:** Bullet 3 (small/camouflaged/temporal detection in video).
This is a correction-and-verification of an item already in this log, not a
brand-new name — flagging that explicitly, since the instruction is to find
something new, and the "new" part here is the verified status, not the
subject. The 2026-09-02 (second run) entry and the 2026-11-17 (third run)
entry both logged **YUV20K** (arXiv:2604.09985, Liu/Ye/Hao/Yu) — a video
camouflaged-object-detection benchmark plus a **Trajectory-Aware Alignment
(TAA)** + **Motion Feature Stabilization (MFS)** model that predicts object
motion trajectories to fix temporal feature misalignment, directly on-point
for this project's own "motion is what separates a moving clubhead from
static foliage" framing. Both prior entries said, based on WebSearch summaries
only, that "the code isn't out yet" / "neither the code nor a
commercially-usable dataset exists yet." Today's run went past the summary
and fetched the actual repo.

**What was checked, directly (not via WebSearch summary):** `github.com/K1NSA/YUV20K`
is reachable from this session over plain HTTPS (unlike `arxiv.org`,
`huggingface.co`, `kaggle.com`, `zenodo.org`, `universe.roboflow.com`,
`drive.google.com`, and `pan.baidu.com`, all still DNS/connect-blocked as of
this run — the same standing egress gap this log has flagged since
2026-08-21). Fetched directly: the repo's `README.md` and `LICENSE` via
`raw.githubusercontent.com`, and the repo's file listing via a rendered fetch
of the GitHub page itself.

**Findings, verified:**
1. **The dataset has been downloadable since 2026-05**, not "not yet
   released" — the README's own project-roadmap table shows "Release YUV20K
   dataset on Google Drive & Baidu Netdisk" checked off in May 2026, with
   working badge links to both. This predates both of this log's own prior
   entries claiming the dataset wasn't out — those were wrong, and this
   corrects them with a primary-source read rather than another search
   snippet.
2. **The dataset's licence, read verbatim from the README (not inferred):**
   "The YUV20K dataset is available under the **CC BY-NC 4.0 License**...
   This dataset is compiled strictly for **academic research purposes
   only**... Any commercial usage of this dataset is strictly prohibited."
   **Commercial use of the dataset: explicitly, unambiguously not
   permitted.**
3. **A real licensing trap, confirmed by reading both files:** the repo's
   top-level `LICENSE` file (GitHub's own auto-added file for the repo
   container) is the **MIT License**. Read in isolation, that would wrongly
   suggest the whole project is commercially usable. It isn't — the MIT
   file covers the (currently empty) code container only; the dataset itself
   is governed by the CC BY-NC 4.0 terms stated in the README body, which
   takes precedence for the actual data. This is the same class of
   repo-LICENSE-file-vs-actual-content mismatch this log already caught
   once before (CCMBA, 2026-10-22, where a claimed GPL-3.0 README turned out
   not to match reality) — here the mismatch cuts the other way: an
   apparently-permissive top-level file sitting over actually-restrictive
   data, which is the more dangerous direction to get wrong by skimming only
   the license badge.
4. **The TAA/MFS source code is still genuinely unreleased today**, confirmed
   two ways: the same roadmap table's "Release source code" row has no
   checkmark, and a direct fetch of the repository's file listing shows only
   three files total — `.gitignore`, `LICENSE`, `README.md` — no `.py`
   files, no model definitions, nothing to run. This matches what the prior
   entries said about the code, so that half of the earlier assessment holds
   up; only the dataset-availability half needed correcting.

**Which failure mode this addresses:** Camouflage (bullet 3) — TAA/MFS is a
temporal/motion mechanism, which the task brief specifically calls out as
the right category ("motion is what separates a moving clubhead from static
foliage when appearance cannot").

**Why it matters for this model specifically — and why it's still a dead
end today:** The dataset cannot be used for training this model under any
reading of CC BY-NC 4.0 — that's settled, not ambiguous. What's left is the
*method description* in the paper (TAA predicts a trajectory to align
features across frames; MFS stabilizes features against motion-induced
distortion using "Semantic Basis Primitives"), which is reimplementable
without touching YUV20K's licensed data or (not-yet-existing) code. But the
README's own reproduction notes are a caution against treating this as an
easy port: the alignment module's key parameter (`theta`) is hand-tuned
per-dataset (0.458 for MoCA, 0.7 for YUV20K) rather than learned, which is
the authors' own admission that the mechanism doesn't transparently
generalize to a new domain — a golf swing's motion statistics are far
outside both of their tuning sets (wildlife camouflage video), so this
would need its own tuning pass, not a borrowed constant, and that pass
can't even start until the source code exists to tune.

**Effort vs. payoff:** Low effort to re-verify (a few direct fetches),
genuinely zero new payoff for this project right now — nothing downloadable
today changes what this project can train on or ship, since the one
licence-clean thing to borrow (the method) has no code yet to borrow from.
The value of this entry is narrow and specific: it corrects a factual error
sitting in this log's own prior entries (dataset availability), so a future
run doesn't cite "YUV20K's dataset isn't out yet" as a reason to deprioritize
checking back on the code release, and it reconfirms (rather than assumes)
that the code gap is real today, 2026-12-06, not stale information. Worth a
single direct repo check again in a month or two for the code; not worth
anything heavier before then.

---

## 2026-12-06 (second run) — GolfPose (ICPR 2024): golf-specific club+golfer detection and pose dataset with an EULA that explicitly permits commercial model training

**Rotation context:** Bullet 4 (golf-specific pose/club tracking), crossing
into bullet 1 (commercially-licensed training data) — the second is the
notable part, since every dataset logged so far this week (BOCCHi/
MSDCT-UNet, YUV20K) has been CC BY-NC / research-only, and the generic
Roboflow golf-club listings found in earlier runs couldn't be checked at all
(`universe.roboflow.com` is still DNS-blocked from this sandbox, confirmed
again this run).

**What it is:** *GolfPose: From Regular Posture to Golf Swing Posture*
(Lee, Zhang, Wu, Tseng — National Yang Ming Chiao Tung University, PAIR
Lab), accepted ICPR 2024, with a companion RRPR 2024 dataset paper. Detector
models are trained with either a 2-class ("golfer", "club") or 1-class
("golfer-with-club") label set, plus 2D/3D pose models fine-tuned
specifically for golf-swing posture (HRNet/ViTPose/DEKR/MixSTE backbones).
This is body-pose-first work with a club *detection* class alongside it, not
a clubhead-only detector — flagging that mismatch up front.

**URL:** Code: https://github.com/MingHanLee/GolfPose . Paper:
https://minghanlee.github.io/papers/ICPR_2024_GolfPose.pdf . Dataset request:
email mhlee.cs09@nycu.edu.tw (gated — not a self-serve download link).

**Licence — verified by fetching the repo's actual `LICENSE` and `README`
files directly, not inferred from a badge:** a custom EULA, not an OSI
licence. Key terms, read directly: a limited, non-transferable licence to
use the dataset for internal research, evaluation, and **training machine
learning models**, and **"you are allowed to use the dataset for commercial
model training"** — the README states this explicitly. Models trained on it
may ship in commercial products. Prohibited: redistributing or reselling the
raw data (images/video/annotations) itself, or lightly-modified copies;
using it for face recognition / person-identification; implying the
authors or university endorse derived work. Required: citation of the
GolfPose paper/dataset in both academic and commercial-product
documentation. Terminates automatically on breach, requiring deletion of
all held raw-data copies. **Net: commercial use of models trained on this
data is permitted; commercial redistribution of the raw data is not** — a
real and usable licence, rarer than it sounds in this space.

**Which failure mode this addresses:** Neither confirmed directly. This is
a generalization/diversity dataset (more subjects, more capture setups,
likely a different population of golfers than this project's own ~29% phone
footage), which is the kind of thing that helps camouflage more plausibly
than blur — different clothing, backgrounds, and capture rigs is exactly
what widens coverage against dark-clothing/foliage camouflage. But the
README gives **no information on indoor/outdoor setting, lighting, or frame
rate/shutter speed**, so I cannot claim it contains either camouflage-like
clutter or motion blur specifically — unlike BOCCHi/YUV20K (clearly
research-only) or BlurBall (clearly blur-focused), this one's actual content
profile is unverified without requesting access.

**Why it matters for this model specifically — and the real gaps:**
1. **The class granularity is wrong for direct reuse.** This project's
   detector is clubhead-only (shaft and grip explicitly excluded per
   `labeling-spec.md`); GolfPose's classes are "club" (whole club, implied
   shaft+head) or "golfer-with-club" (the entire person). Neither is a
   drop-in label — reusing this data would mean re-annotating a clubhead
   sub-box within an already-labeled club/person region, which is real
   relabeling work, not free data.
2. **Access is gated and manual**, not an instant download — a human has to
   email the author and wait for authorization, which this run did not do
   (so dataset size, frame count, and capture conditions remain unverified
   beyond what the README states, which is nothing on those specifics).
3. **The commercial-use term is the genuinely new, valuable fact here.**
   Most golf-adjacent academic datasets found across this log so far are
   CC BY-NC/research-only (YUV20K, BOCCHi) or simply undocumented. A real
   academic dataset with an EULA that affirmatively green-lights commercial
   model training (with attribution, no raw-data redistribution) is the
   kind of licence this project's data engine should actually be looking
   for — worth tracking as a precedent/example even where the content
   itself turns out to be a weak fit.

**Effort vs. payoff:** Low effort to pursue the next step (send one email to
ask for access and the actual capture-condition details), genuinely unknown
payoff until that happens. Do not invest in integration work — relabeling
pipeline changes, format conversion — before an actual sample of the data is
in hand and its capture conditions (indoor/outdoor, lighting, resolution) are
confirmed to add something this project's own ~2,200+label pool doesn't
already have. The concrete next action, if this is worth following up, is
the email request, not a training-pipeline change.

---

## 2026-12-06 (third run) — Albumentations `MotionBlur`, pluggable directly into Ultralytics YOLO11n's existing training pipeline, verified from source on both sides

**Rotation context:** Bullet 2 (motion blur specifically — augmentation this
time, not architecture or benchmarking). Everything logged against blur so
far (BlurBall, BOCCHi/MSDCT-UNet) has been a detector-side or QA-side
technique with no commercially-clean code to run; this is the opposite
shape — a trivially available, permissively-licensed augmentation, checked
against whether it actually plugs into this project's own training stack.

**What it is:** `albumentations`' `MotionBlur` transform — convolves the
image with a randomly-oriented line kernel to simulate a directional motion
streak, with `angle_range` controlling the streak's orientation (0–360°) and
`direction_range` controlling forward/backward bias along that line (the
docstring itself gives "camera shake" and "object motion" as the two
intended use cases). Checked directly against the class source, not
documentation (the docs site, `albumentations.ai`, is DNS-blocked from this
sandbox — the same standing egress gap flagged throughout this log; `github.com`
and `raw.githubusercontent.com` were reachable and used instead).

**URL:** Library: https://github.com/albumentations-team/albumentations .
Transform source (fetched directly):
https://github.com/albumentations-team/albumentations/blob/main/albumentations/augmentations/blur/transforms.py .
License file (fetched directly):
https://raw.githubusercontent.com/albumentations-team/albumentations/main/LICENSE .
Cross-checked against Ultralytics' own integration point (fetched directly):
https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/data/augment.py .

**Licence — read verbatim:** MIT License (Copyright Vladimir Iglovikov,
Alexander Buslaev, Alexander Parinov, and contributors). Standard MIT terms:
"Permission is hereby granted, free of charge, to any person obtaining a
copy of this software... to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software... subject to... the above
copyright notice and this permission notice shall be included." **Commercial
use is permitted**, attribution-only, no copyleft.

**Which failure mode this addresses:** Motion blur, directly — this is the
first *augmentation* technique logged (as opposed to a detector architecture
change or a blur-detection benchmark), targeting the exact gap stated in the
brief: training data is short of genuinely blurred clubhead examples (median
box elongation 1.60, p90 3.01).

**Why it matters for this model specifically — and the real limitation,
checked not assumed:** This project trains YOLO11n via Ultralytics, and
Ultralytics' own data pipeline already has a `transforms` constructor
argument on its internal `Albumentations` wrapper class that accepts a
custom list of transform objects in place of its defaults — confirmed by
reading `ultralytics/data/augment.py` directly, not inferred from
documentation. Its *default* list (also read directly) is `Blur(p=0.01)`,
`MedianBlur(p=0.01)`, `ToGray(p=0.01)`, `CLAHE(p=0.01)`, plus three
brightness/gamma/compression transforms at `p=0.0` (disabled) — **`MotionBlur`
is not in that default set**, so today none of this project's training runs
get directional blur augmentation at all, only an occasional uniform
`Blur`/`MedianBlur` at 1% probability, which does not produce an
elongated streak and would not teach the detector anything about the
labeling spec's "box the full motion-blur streak" convention. Adding
`MotionBlur` (plus matching bounding-box elongation when the kernel is long
enough to plausibly extend the visible object) is a config-level change, not
a custom training loop. **The honest limitation:** `MotionBlur` convolves
the *entire* frame with one kernel — it is camera-shake-shaped, blurring
background and clubhead alike uniformly. Real golf-swing blur is closer to
*local* object motion (the club moving fast against a comparatively static
background/camera), which this transform does not model — applying it
naively would make backgrounds blurrier than real footage ever shows,
risking a new, synthetic kind of mismatch rather than fixing the real one.
A locally-masked version (blur restricted to the labeled clubhead bbox,
composited back onto the sharp frame) would need to be hand-written on top
of this; it does not ship as an option.

**Effort vs. payoff:** Low effort, moderate-but-capped payoff. Trying the
default whole-frame `MotionBlur` is close to a one-line config change once
Phase 1 YOLO11n training exists — worth doing early as a cheap baseline
experiment specifically to measure whether elongated-box exposure alone
moves the needle, before committing to the more invasive masked/local-blur
version this project's footage actually calls for. Do not expect it alone to
close the blur gap; treat it as the "cheapest thing to try first and
measure," not the fix.

---

## 2026-12-06 (fourth run) — `gsegovia2018/golf-partner` PR #212/#213: a second, independent shipping golf app's clubhead detector, verified as a worked precedent for dodging the AGPL trap this log keeps flagging, plus a corroborating occlusion/motion-fallback failure case

**Rotation context:** Bullet 4 (golf-specific club tracking implementations),
crossing into bullet 1's licensing angle. Checked many generic-ML leads this
run first (NfS/GOPRO blur benchmarks, YOLOv13, LW-DETR, Hyper-YOLO,
SoccerSynth, CAMotion, VNGenerateOpticalFlowRequest, AGPL-vs-Ultralytics
itself) — all already logged somewhere in this log's ~150-day history
(confirmed by grepping every `research/clubhead-*` branch's `LOG.md`, not
just this chain's). This is a real, independently-sourced case study, not a
new name for an already-covered technique.

**What it is:** `gsegovia2018/golf-partner` is a separate, unrelated golf
swing-analysis app (JS/TS, Kotlin native module) with its own clubhead
detector. PR #212 (`tools/swing-lab`) trains and exports it; PR #213 ships it
in the app, **merged to `master` 2026-10-16** (merge commit `b284fb0`). Both
were read directly via GitHub's PR pages, and the critical licensing claim
was independently re-fetched from the raw file at the exact merge commit
(not taken from the PR description).

**URL:** https://github.com/gsegovia2018/golf-partner/pull/212 ,
https://github.com/gsegovia2018/golf-partner/pull/213 . Primary-source fetch:
https://raw.githubusercontent.com/gsegovia2018/golf-partner/9d55545ab48c0d38829ba54c9079174e5a55a304/modules/golf-swing/THIRD_PARTY.md
(confirmed live, quoted verbatim below). The repo itself carries no
root-level `LICENSE` (confirmed via a direct repo-page fetch) — not a licence
we could use, and not needed; nothing from `golf-partner`'s own code is
proposed for reuse here, only the architecture/licensing *choice* it made.

**Licence — read verbatim from `THIRD_PARTY.md` at the merge commit:**
> | YOLOX (Megvii) | Apache 2.0 | Club-head detector architecture and COCO
> starting weights | Only the Apache-2.0 code and weights are used. |
> | Golf Club Tracking dataset (`club-head-tracking/golf-club-tracking`, v2),
> Roboflow Universe | CC BY 4.0 | Training data for the club detector |
> Modified: the shipped `club_yolox_tiny_v1.tflite` is fine-tuned detector
> weights derived from this data. |
> ...
> No AGPL-3.0 code or weights ship in this module. The Ultralytics YOLO11m
> checkpoint is lab-only and nothing derived from it ships.
Commercial use: **permitted** — YOLOX is Apache-2.0, the Roboflow dataset is
CC BY 4.0 (attribution required), and the PRs are explicit that Ultralytics
YOLO11m is used only as a disconnected lab baseline, never exported or
shipped, specifically to avoid incurring AGPL-3.0. (The Roboflow
`golf-club-tracking` dataset itself is already in this log, logged
previously via the `nishsm/SwingTrace` project — not new. What's new is this
independent second user of it, and the explicit AGPL-avoidance pattern.)

**Which failure mode this addresses:** Primarily camouflage/occlusion,
secondarily the licensing-architecture question this log has raised ~20
times (bullet 1) without a concrete shipped counter-example until now.
PR #212's commit message for the earlier, parked `track_impact.py`
prototype states a **motion-based** clubhead position "cuts impact error
from 7-30 cm to 3-4 cm" at the pre-impact checkpoint specifically, but found
the *other* checkpoints (`shaftDown`, `shaftThrough`) unreachable by the same
method "because the club was end-on or behind the body" — i.e. motion alone
breaks down exactly where appearance also breaks down (occlusion/edge-on
views), the same limit this log already derived independently from YOLOV and
`swingpositions` (2026-12-05). The learned YOLOX-tiny detector's own
documented failure, on a real device test, is the same shape: of 13 frames,
the one miss was "P6, where the head is behind the thigh."

**Why it matters for this model specifically:** three concrete, independently-
sourced data points this project didn't have before: (1) a second production
app, unrelated to `nishsm/SwingTrace`, reached for the same CC BY 4.0
Roboflow dataset and the same non-Ultralytics-architecture solution to the
AGPL problem — this log has recommended "consider a non-AGPL architecture"
in the abstract many times; this is the first verified case of someone
actually shipping that choice, with a bill-of-materials to copy the pattern
from. (2) Their reported numbers (16/16 lab heads found, median error 4.0 cm;
12/13 on one real device clip) are a second external reference point
alongside this project's own 82%/77% figures and `nishsm`'s 71.6%, letting
future comparisons triangulate rather than rely on one outside source. (3)
Their one documented device-test miss (thigh occlusion) and their parked
motion-fallback's documented blind spot (end-on/behind-body) both land on
occlusion, not blur — a third independent corroboration, on top of this
log's own prior analysis, that occlusion-shaped camouflage is the harder of
the two failure modes to close with either appearance-only or motion-only
methods alone.

**Effort vs. payoff:** Low effort (reading two PRs and one file), payoff is
informational/corroborating rather than a technique to implement directly.
It does not hand over code or weights worth taking (their own repo ships no
licence for its own code, and the detector itself is trained on a dataset
this log already has). The actionable takeaway is narrow but concrete: if
this project ever needs to ship a non-AGPL fallback architecture (e.g. for
an Android port, or to avoid the Ultralytics Enterprise licence question
entirely), YOLOX-tiny + the same Roboflow `golf-club-tracking` dataset is now
a *proven*, not just theoretical, path — worth citing as precedent, not
worth a dedicated spike on its own.

---

## 2026-12-07 — `m0ntydad0n/swingtrack`: an independent, Apache-2.0, trained
clubhead model with a measured per-frame uncertainty/state design, and the
first external evidence of both measured indoor-simulator accuracy and a
documented sub-60fps motion-blur failure window

**Environment note:** same standing egress block as every prior entry —
`universe.roboflow.com`, `huggingface.co`, `arxiv.org` and `ar5iv.labs.arxiv.org`
all failed DNS resolution again this run (confirmed first-hand, not assumed).
`github.com`, `raw.githubusercontent.com`, and `api.github.com`'s search
endpoint were reachable; `api.github.com`'s repo/releases endpoints returned
403 and `pypi.org/pypi/swingtrack/json` returned 404 (not yet published to
PyPI, unlike this same author's earlier `swingpositions` package). This is
not a new finding, just a fresh same-session confirmation of the long-open
blocker.

**Rotation context:** found via a bullet-4 (golf-specific club tracking)
GitHub search sorted by most-recently-pushed, which is also how the already-
logged `gsegovia2018/golf-partner` (2026-12-06) and `m0ntydad0n/swingpositions`
(2026-12-05) entries were found. This is a different repo from both —
`swingpositions` (already logged 2026-12-05) is a training-free, static-
camera motion-differencing point tracker with no clubhead model at all;
`swingtrack` is a separate, newer repo by the same author that *does* ship a
trained clubhead model. Logging it anyway despite the repeat bullet, because
the two things it measures (indoor-simulator accuracy; a hard fps/blur
cutoff) are new evidence this log has never had, not just another tracking
implementation.

**What it is:** `m0ntydad0n/swingtrack` — a CPU-only Python package that
tracks clubhead/grip/hands/shaft per frame through a down-the-line swing
video using a small trained ONNX model (not motion-differencing), MediaPipe
body pose, physical gating, and a temporal tracker. Pushed 2026-12-06, one
day before this run — genuinely new, not something an earlier run could
have found. Every claim below was read directly from the repo's own files
(README.md and docs/MODEL_CARD.md via `raw.githubusercontent.com`), not from
a search snippet.

**URL:** https://github.com/m0ntydad0n/swingtrack . Model card:
https://github.com/m0ntydad0n/swingtrack/blob/main/docs/MODEL_CARD.md .

**Licence — read verbatim from the repo's `LICENSE` file:** "Apache License,
Version 2.0, January 2004". Confirmed to cover both the code and the
clubhead model weights (the model card restates "Apache-2.0; trained in
part on CC BY 4.0 datasets"). **Commercial use: permitted** for the code and
the released weights. The training data is a different story: the model
was trained in part on four separate Roboflow Universe datasets, each
stated as CC BY 4.0 — `golf-club-tracking` v2 (11,479 images; the same
dataset already logged via `nishsm/SwingTrace` and `gsegovia2018/golf-partner`
— this is now a *third* independent project built on it), `Golf Club
Keypoints` v8 (1,412 images), `golf_club_pose` v4 (639 images), and
`golf-club-tracker` v2 (588 images) — the latter three are dataset names not
previously logged here, flagged as open leads for a future dataset-bullet
run, not independently verified this run (the Roboflow host itself is
blocked, as above; existence is inferred only from this repo's own model
card, which is a primary source for "this model used them" but not for
their own licence text). No image/video data of any kind — public or the
author's own 108 clips of one consenting golfer — is distributed in the
repo; only the trained weights are. The model file itself
(`swingtrack-clubhead-dtl-v0.1.0.onnx`, 88,674,384 bytes, SHA-256
`a23790b63125380cb8f3cc0f5522f1508d046ef614d11eee1d30df8b24cd1ca1`, per the
model card) is distributed as a GitHub Release asset, not a raw file in the
repo, so its existence could not be fetched directly this run (`api.github.com`
403'd on the releases endpoint) — treat the release's existence as stated-
but-not-independently-confirmed, same caveat level as several prior entries'
"existence-only" results.

**Which failure mode this addresses:** both, with concrete new numbers for
each, **self-reported and judged by an AI agent (the model card says so
itself: "the judge was an AI agent (Claude Opus), not an independent human
rater"), not an independent human-verified benchmark** — treat the specific
percentages below as directional, not as a citable accuracy claim.
- **Camouflage/occlusion:** the output schema tags every per-frame point
  with a `state` (`observed` / `inferred` / `end_on` / `occluded` /
  `unavailable`, the last with a `reason`) and a per-point uncertainty
  radius that grows with gap length, instead of emitting a bare point or
  box every frame. This is a concrete, already-shipped design for exactly
  this project's own "zero candidate detections" symptom: a structured
  confidence/provenance tag the iOS app's display layer could act on (e.g.
  suppress or visually soften a frame's overlay when the detector itself
  reports low confidence) rather than only a raw bounding box the app has
  to guess about.
- **Motion blur — the new, concrete data point:** the model card states
  plainly, as a measured `capture_policy` rule, that **below 60 fps the
  clubhead from swing checkpoints P5 through P9 (the fast part of the
  downswing through follow-through) is never reported at all** — i.e. an
  independent project, built by someone else, on different footage,
  measured the exact same fps/blur relationship this project's own
  labeling-spec document worries about in the abstract, and found it severe
  enough to hard-code a "don't even try" policy rather than ship degraded
  detections.
- **Indoor-simulator accuracy — new for this project specifically:** the
  model card reports a held-out indoor-simulator test (473 tracked points,
  98% precision on correct dots) alongside an outdoor-range test (79
  points, 99% precision) using the same released weights. This project has
  *never measured its own indoor performance* (its `indoor_test` set is
  quarantined as unusable per the README) — this is the first external,
  primary-source-verified evidence this log has logged that indoor
  simulator-bay footage is not inherently unworkable for a clubhead
  tracker, which is the opposite of what the camouflage-vs-blur caveat in
  this project's own brief implicitly worries about.

**Why it matters for this model specifically:** this project's two open
questions are (a) whether indoor/low-light footage is tractable at all, and
(b) whether motion blur is a real, measured problem or a theoretical one
inferred from a low box-elongation statistic. `swingtrack` is the first
source in this log's history to give a direct, primary-source-read answer
to *both* in one place, from a project built on different footage, a
different model (point regression, not bounding-box detection), and a
different author: (a) yes, indoor-simulator tracking can reach high
precision; (b) yes, sub-60fps motion blur is severe enough that a working
system chose to hard-fail on it rather than guess. Neither number
transfers as a benchmark (different task formulation, different metric,
AI-judged not human-judged, one golfer), but both are concrete reasons to
prioritize (i) measuring this project's own indoor/simulator performance
instead of leaving it quarantined, and (ii) checking this project's own
training and capture frame rate against the 60fps threshold before
assuming blur is rare just because the outdoor test clips don't show it.

**Effort vs. payoff:** Low effort (reading one README and one model card,
confirming the licence file directly). Payoff is evidentiary and
architectural, not a drop-in artifact — the model itself only handles
down-the-line, single-golfer-style footage and outputs point locations with
states rather than this project's bounding boxes, so it is not reusable as
a component as-is. The one line item worth acting on directly, independent
of anything else in this entry: stop treating the `indoor_test` set as a
dead end and instead measure this project's current model against *some*
indoor footage, because an outside, primary-source-verified project just
demonstrated the failure mode this project assumed (indoor = unmeasurable)
is not universal.

---

## 2026-12-07 (second run) — process note on this log's own sprawl, plus one new, licence-unconfirmed indoor-simulator dataset lead (`golfsimulator/golfclub-quclm`)

**Process note (read this before trusting "off-limits" above):** before
researching, I fetched every `research/clubhead-*` branch on `origin`
(`git branch -r`) to check for duplicates, since this file only carries
forward 2026-12-05 through 2026-12-07 and several of this file's own
entries already warn that cross-day coverage can't be trusted. The actual
situation is worse than those warnings imply: there are **~100 unmerged
`research/clubhead-*` branches** going back to 2026-08-12, including many
same-day `-corrected`, `-corrected-2`, `-corrected-3` variants, and the
large majority of them independently "discover" and log the *same* handful
of findings as if new — most strikingly, a single finding
("SoccerSynth-Detection", a synthetic soccer dataset with simulated camera
blur) appears to have been logged as a fresh discovery in dozens of
separate branches across nearly all of November. Several other findings
(the teacher/student blur-distillation technique, the Albumentations
`MotionBlur` transform, BlurBall) are each repeated across many branches
too. None of these ~100 branches are merged to `main`, so none of this
research has ever reached anyone who could act on it, and the compute
spent on the repeat discoveries looks to have produced near-zero
incremental value. I'm flagging this here because it's a direct
consequence of this task's own design (`research/clubhead-YYYY-MM-DD`
branches that fork fresh from `main`/`mvp` every run, with instructions to
read "LOG.md if it exists" — which it never does, from that starting
point) — not something a single run can fix, but worth the task owner
knowing about and reported out-of-band this run. This entry itself was
only able to avoid repeating prior work by manually crawling all ~100
branches rather than relying on the file in front of me.

**What it is:** a Roboflow Universe object-detection dataset,
workspace **`golfsimulator`**, project `golfclub-quclm`
(`https://universe.roboflow.com/golfsimulator/golfclub-quclm`). Multiple
independent search-engine-indexed snippets of that exact URL consistently
describe it as a 2-class detection project with roughly **9.9k images**,
authored by a workspace whose name itself states its footage source
(an indoor golf simulator bay) — which is precisely the kind of footage
this project has never had any of (the own-swing and YouTube clips behind
the current CreateML baseline are all normal outdoor/handheld video; this
project's `indoor_test` set is separately noted elsewhere as quarantined
as unusable). This is a genuinely new lead: it does not appear anywhere in
this file's prior entries, and it is a different project from all three
"open leads" the previous entry (`m0ntydad0n/swingtrack`, 2026-12-07 first
run) named (`Golf Club Keypoints` v8, `golf_club_pose` v4,
`golf-club-tracker` v2) — none of those three names matched this one in
a follow-up search either.

**Licence: UNCONFIRMED — do not use this dataset until someone with working
access reads the licence field themselves.** `universe.roboflow.com` is
blocked by this session's network policy — confirmed directly, not
assumed: both the `WebFetch` tool and a raw `curl` from this session fail
to even resolve/connect to the host (the proxy's own diagnostics describe
this as the destination host not being allowed for this session, not a
transient error, so it was not worth retrying). Every detail above about
this dataset's existence, image count, and class count comes from
third-party search-engine snippets of the page, not from a page I loaded
and read myself, so per this log's own standard I am treating its
existence as credible (multiple independent, consistent snippets citing
the exact URL) but its licence as **not verified**, full stop — the
"Open Source Dataset" citation-block label that showed up in one snippet
is Roboflow's generic badge for any public project page, not a licence
name, and must not be read as one.

**Failure mode addressed:** camouflage and motion blur, potentially both,
and this is exactly why it's worth flagging despite the unverified
licence: it is the first lead in this log's history (across the files
this run or prior runs could actually see) that targets the project's
*indoor/simulator* gap specifically, rather than golf footage shot
outdoors in daylight. Indoor simulator-bay lighting is lower and more
even, shutter speeds are typically longer, and the backdrop (bay netting,
mats, side walls) is a visually different kind of clutter from outdoor
foliage — so a verified indoor dataset would speak to both failure modes
at once in a way nothing else logged so far does, purely because of
*where* it was shot, not any clever technique.

**Why it matters for this model specifically:** this project has
literally never measured its own performance on indoor footage (the
`indoor_test` set is quarantined), and the brief for this research task
explicitly names indoor/simulator-bay footage as the place real motion
blur is expected but has never been checked. If `golfclub-quclm`'s ~9.9k
images turn out to be genuinely from simulator-bay play, under a licence
that permits commercial training, it would be a meaningfully-sized,
directly-on-domain dataset for exactly the untested regime — a different
kind of contribution than this log's other dataset leads, most of which
are outdoor-course or broadcast footage.

**Effort vs. payoff:** Low effort to resolve the open question (one
page load from a host that isn't blocked for whoever does this next),
but I could not do it myself this run, so the payoff right now is
"a lead worth a five-minute check," not a usable dataset. If the licence
turns out to be CC BY 4.0 or similarly permissive (as most other
Roboflow Universe golf-club datasets in this space are, per this log's
own prior entries), the payoff could be high relative to effort — it's a
pre-existing labeled dataset, not something anyone has to go shoot. If the
licence is non-commercial or the images turn out not to actually be
simulator-bay footage (workspace names on Roboflow are not verified by
Roboflow itself), this is a dead end. Someone should resolve this
specific open question before it's worth spending more research-run
effort on neighboring Roboflow projects from the same handful of
golf-simulator-named workspaces, since several turned up in today's
searches (`golfprosimulator/golfswingposturecheck`, which — now
confirmed — is golfer/skeleton pose only, not clubhead, so already
ruled out for this project's purposes).

---

## 2026-12-07 (third run) — nothing new found; hard evidence that this task's branch-per-day design has produced ~150 unmerged branches and the single most-repeated duplicate finding in the whole log

**What I did this run:** picked bullet 2 (motion blur) before researching, found
Sayed & Brostow's CVPR 2021 paper "Improved Handling of Motion Blur in Online
Object Detection" (arXiv:2011.14448) — their headline result is that
regenerating the ground-truth *label* for a blurred object ("Expanded Boxes":
grow the box along the motion axis by the blur kernel's extent; "Kernel
Centering": re-center it on the kernel's average position, not the sharp-frame
center) beats every other remedy they tested, including deblurring first. It
looked like a strong, concrete, directly-relevant match for this project's
"box the full motion-blur streak" labeling rule. Before writing it up as new,
I fetched every `research/clubhead-*` branch on `origin` the same way the
prior entry did, and grepped each branch's `LOG.md` for this paper by name and
by arXiv ID.

**Result: it is not new. It is already logged in 120 of this repo's 149
unmerged `research/clubhead-*` branches** (`git branch -r` after fetching
every branch; the oldest hit is `research/clubhead-2026-08-14`, the task's
fourth day). That makes it, by a wide margin, the single most-repeated
"discovery" this log has ever produced — more branches carry it than don't.
Per this task's own instruction ("find ONE genuinely new... thing" / "if you
found nothing new... say so, do not pad the log"), I am not logging it as a
finding. I'm logging the duplication count instead, because it's sharper,
directly-verified evidence for the exact process failure the prior entry
(2026-12-07, second run) already flagged in general terms ("~100 branches,"
"SoccerSynth... logged as a fresh discovery in dozens of separate branches"):
this is one specific, named, countable example of that failure, not a new
instance of it.

**Why this matters more than any individual finding would:** every prior
"corrected" branch name (`-corrected`, `-corrected-2`, `-corrected-3`, up to
`-3` on single days) shows past runs already noticed something was wrong and
tried to patch it by re-running — but the fix never addressed the root cause,
because the root cause is structural: each run forks a fresh branch from
`main`/`mvp`, which has never had this log merged into it, so `LOG.md` "if it
exists" never exists from that branch's point of view, no matter how many
times the file has already been written on other branches. Reading `git
branch -r` instead of `LOG.md` (as the last two runs have now both done) is a
workaround a human has to think to apply each time; it is not what the task's
own written instructions tell a run to do, so most runs haven't done it, and
most of this log's ~150 branches' worth of model-time has gone to
rediscovering a small set of the same handful of items.

**Recommendation (not a research finding, an operational one):** this
schedule should be paused or fixed before it runs again. The minimal fix is
either (a) point the task at a single long-lived research branch instead of
minting a new one per day, so `LOG.md` persists and the "read it first, it's
off-limits" instruction actually works as written, or (b) periodically merge
one of these branches to `main` and delete the rest, so future runs start
from the accumulated log instead of from zero. Until one of those happens,
every further run is likely to keep re-finding the same handful of papers
(this one, BlurBall, the Albumentations `MotionBlur` transform, and
`SoccerSynth-Detection` are the ones already confirmed repeated across many
branches) rather than producing new, actionable research.

---

## 2026-12-07 (fourth run) — nothing new found; independently reproduced a near-duplicate, thirding the recommendation to pause this schedule

**What I did this run:** picked bullet 5 (data synthesis/augmentation for
the blur regime) before reading this log, and found "Improving Robustness
of Semantic Segmentation to Motion-Blur Using Class-Centric Augmentation"
(CCMBA, CVPR 2023, Aakanksha & Rajagopalan) — a technique that alpha-blends
a kernel-blurred copy of just the labeled object back over an otherwise
sharp frame, verified by actually cloning
`https://github.com/aka-discover/CCMBA_CVPR23.git` and reading
`ext_transforms.py` directly (confirmed the blend algorithm, confirmed no
kernel-generation code ships, confirmed the README's GPLv3 claim has no
matching `LICENSE` file in the repo). Before writing it up, I read this
branch's own `LOG.md` (not a full 150-branch crawl — see below) and found
the entry above at line 397 already names CCMBA by name, dated 2026-10-22,
with the same GPLv3-README-mismatch detail. It is not new.

**On the branch-sprawl finding (previous entry, same day):** I did not
redo the full `git branch -r` / grep-every-branch crawl the prior two
entries today already did — that exact exercise was performed twice in
this log already today, with a conclusive, well-evidenced result (149
branches, 120 duplicates of one single paper) and an explicit
recommendation. Running it a third time today would be exactly the kind
of repeat-effort-for-no-new-value this log is now built around
documenting. Instead: I hit a real, independent duplicate (CCMBA) using
only this branch's own `LOG.md` — the file the task's own instructions
say to read — which is itself a small, convenient data point for the
*content* of the problem (duplication is easy to hit even without
crawling other branches, once a log gets this large) on top of the
*process* diagnosis (branches never merge) already filed twice today.

**Seconding the recommendation:** three independent runs today — bullet 2
(prior entry), bullet 1 (the `golfclub-quclm` entry before that), and this
one on bullet 5 — have now each separately concluded there is nothing left
to productively add without either (a) resolving the `universe.roboflow.com`
/ `arxiv.org` / `huggingface.co` network block that keeps stalling dataset
and paper verification (reconfirmed blocked again this run via a direct
`curl` to `universe.roboflow.com`, `roboflow.com`, `api.roboflow.com`,
`arxiv.org`, and `huggingface.co` — all failed to connect; `storage.googleapis.com`
by contrast returned a normal HTTP response, so this is a specific
allowlist gap, not a general outage), or (b) fixing how this log persists
across runs, per the previous entry's recommendation. I'm not logging a
third independent description of the sprawl problem in detail — that's
already on record immediately above — just confirming it held up against
a fresh, independently-reached finding, and recommending this scheduled
task be paused until a person decides on (a)/(b) rather than continuing to
spend runs on it as-is.
