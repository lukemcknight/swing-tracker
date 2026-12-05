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
