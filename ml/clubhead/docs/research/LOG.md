# Clubhead detector research log

One verified finding per entry. Off-limits once logged — do not repeat. Each
entry: date, what it is, URL, licence verbatim where possible + commercial
verdict, which failure mode it addresses (camouflage / motion blur / both),
why it matters for *this* model, and an honest effort-vs-payoff call.

---

## 2026-11-30 — "golf-club-tracking" dataset (Roboflow Universe) + swingtrace reference implementation

**What it is:** A Roboflow Universe object-detection dataset, workspace
`club-head-tracking`, project `golf-club-tracking`
(`https://universe.roboflow.com/club-head-tracking/golf-club-tracking`),
with three classes: `club shaft`, `club head`, `hands`. It is the training
data behind a public downstream project, **swingtrace**
(`https://github.com/nishsm/golf-club-tracking`), which fine-tunes YOLO11m on
exactly this dataset and publishes a matching model card on Hugging Face
(`nishsm/golf-club-detection-swingtrace`).

**Verification status — read this before acting on it:** This session's
network policy blocks `universe.roboflow.com` and `huggingface.co` outright
(DNS does not resolve for either host in this container), so **the license
field on the Roboflow project page itself could not be loaded or confirmed
directly in this run.** What *was* independently fetched and confirmed:
the `nishsm/golf-club-tracking` GitHub README, read directly (not secondhand),
which states the dataset's license as **"CC BY 4.0."** The Hugging Face model
card is reported (via a subagent, not independently fetched this run) to
state the same license. Two citations agree, but neither is the primary
source. CC BY 4.0, if accurate, permits commercial use with attribution — but
Roboflow Universe re-uploads have a known failure mode of mislabeling
originally non-commercial datasets as CC BY (seen in a Roboflow community
complaint during this research), so **do not train on this without someone
opening the Roboflow URL directly and confirming the license badge on the
page itself.** That's a 30-second human check this session could not do.

**Which failure mode:** Both, and it's a good match for each.
- *Motion blur*: the README explicitly names this model's exact symptom —
  "[the head] turns into a blur and normal detectors lose it" at top-of-backswing
  and impact, i.e. the same blur-driven dropout this repo's own evidence
  gaps at (near-square training boxes, no genuine blur examples) predicts.
- *Camouflage / untested domains*: swingtrace's own held-out test set (7
  phone videos, 3,018 frames) explicitly includes an **indoor studio, face-on**
  clip and a **simulator bay** clip, plus 4 range clips and one outdoor
  backlit clip — i.e. real coverage of exactly the indoor/simulator/low-light
  conditions this repo's indoor_test set was quarantined for and has never
  measured. (Caveat: those 7 clips are swingtrace's *held-out test* videos,
  not confirmed to be part of the *training* dataset itself — the Roboflow
  dataset's own frame count, split, and lighting breakdown are unconfirmed
  for the same network-access reason as the license.)

**Reported numbers (swingtrace, for context, not a guarantee of transfer):**
club-head detected directly in 71.6% of frames across the 7 unseen videos;
head-or-shaft in 93.4%. Validation set: precision 0.930, recall 0.849,
mAP@50 0.918 — author's own caveat: "I treat that number as an upper bound,
not a headline." These numbers are for YOLO11m on swingtrace's own split, not
evidence about this repo's YOLO11n or its own test clips.

**Why it matters for this model specifically:** It's the first dataset found
so far that (a) targets the same object (golf clubhead) under phone-camera
conditions, (b) has a third party already documenting the same blur-dropout
failure this repo's own evidence points at but can't directly observe (the
3-clip outdoor test set has no blur), and (c) is plausibly licensed for
commercial reuse, unlike GolfDB (ruled out: code is CC BY-NC, non-commercial)
and unlike CaddieSet (ruled out: MIT-licensed repo, but it only contains a CSV
of derived shot metrics, no actual image/video files — useless for
retraining a detector despite the permissive license).

**Effort vs. payoff:** Low effort to confirm (open one URL, read one license
badge), but gated on a human doing that — this session cannot. If the license
holds up, payoff is moderate-to-high: it's additive training data for exactly
the two failure modes this repo cares about, from a source that already
proves the blur problem is real on phone footage, not hypothetical. If the
license does NOT hold up on inspection, this entry is void and should not be
acted on. Recommended next step: a human opens
`https://universe.roboflow.com/club-head-tracking/golf-club-tracking`,
confirms the license badge and image/frame count, and only then considers
pulling the raw dataset (not the AGPL-3.0-licensed swingtrace code/weights,
which are copyleft and a separate, bad fit for a closed commercial app — only
the underlying Roboflow dataset is of interest).
