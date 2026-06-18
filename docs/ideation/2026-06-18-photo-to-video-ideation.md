---
date: 2026-06-18
topic: photo-to-video-pipeline
focus: how to best solve this problem (AutoHDR automated photo-to-video)
mode: repo-grounded
---

# Ideation: How to best build the AutoHDR photo-to-video pipeline

## Grounding Context (Codebase + Research)

Greenfield Python repo (stub `main.py`, empty `pyproject.toml`, the spec PDF). The problem
(from `auto_hdr_img_to_video.pdf`): let a top real-estate videographer capture their editing
**style** once (camera movements, shot types, image grade, shot order, song, cuts-to-music,
effects), then **automatically reproduce** that style on a new property's photoshoot — output
must look pro-shot (NOT AI) and adhere closely to the creator's style. Reference workflow:
edited photo → cinematic image-to-image edit (Gemini / "Nano Banana") → image-to-video clip
(Kling / Luma / Hailuo) → assemble in order, cut to song. Judged on systems engineering,
creative problem solving, and consistent professional output.

Key research findings:
- Models differ in control surface: Luma Ray3 (3D volumetric, start+end-frame conditioning,
  best interior geometry), MiniMax Hailuo I2V-01-Director (machine-parseable `[camera]` bracket
  syntax), Kling 2.6/3.0 (motion brush + static brush, widest API), Runway Gen-4.5. Avoid Sora
  (API deprecating 2026).
- Gemini 2.5 Flash Image ("Nano Banana"): $0.039/img, chained edits, grade-reference fusion.
- Style-as-data prior art: EDL (Premiere/Resolve interop), Shotstack JSON ("the JSON IS the
  revisable project file"), CapCut templates (capture once, replay), LLM→EDL pattern.
- Music sync: librosa/aubio/madmom beat detection; pros cut every 2–4 beats.
- Why AI video looks fake: spatial drift, lighting flicker, texture warping on fast motion,
  cross-clip geometry inconsistency. Fixes: slow moves only, 3–5s clips, geometry pinning,
  same start-frame per room, LUT normalization. **2.5D depth-map parallax can fake camera
  motion with zero generative drift and no video model.**
- White space: existing tools (Reel-E, VideoTour.ai) do AI camera moves + beat-sync but NONE
  capture a per-creator style as a portable, replayable artifact.

## Topic Axes
1. Style capture (how a creator authors/encodes their style)
2. Style spec (the portable replayable representation format)
3. Shot generation (per-photo grade + image→video movement)
4. Edit assembly (sequencing, beat-sync, transitions, render, revision)
5. Quality + orchestration (indistinguishable-from-pro realism, systems/cost/zero→one)

## Ranked Ideas

### 1. StyleSpec IR — the portable, executable edit spec (keystone)
**Description:** One versioned JSON schema describing a creator's style as data: ordered shot
slots (room-type → camera-move → duration-in-beats → grade ref → transition), beat-cut policy,
song, grade LUT. Capture writes it, generation consumes it, assembly renders it. Also the save
file, diff target, regeneration seed, and future marketplace SKU.
**Axis:** Style spec
**Basis:** `external:` Shotstack "the JSON IS the project file"; EDL interop; CapCut templates; LLM→EDL.
**Rationale:** Every compounding move (model swap, caching, marketplace, revision) becomes a
read/write against one stable surface — the keystone that makes everything else cheap.
**Downsides:** Schema design upfront; risk of over-engineering before generation needs are known.
**Confidence:** 90% · **Complexity:** Medium · **Status:** Explored

### 2. Capture-by-demonstration — reverse-engineer style from an existing reel
**Description:** Creator hands over one finished reel + source photos; system extracts the
StyleSpec automatically (shot-boundary detection, optical-flow camera classification, LUT
extraction, librosa beat detection, shot order). Creator just approves.
**Axis:** Style capture
**Basis:** `reasoned:` creators express style by making reels, not describing them — the artifact
is ground truth. `external:` librosa/optical-flow/cut-detection recover these signals from one MP4.
**Rationale:** Removes the biggest adoption barrier; makes onboarding a new creator a pipeline,
enabling the "library of styles" vision.
**Downsides:** Reverse-engineering moves from pixels is the riskiest assumption; may need guided fallback.
**Confidence:** 70% · **Complexity:** High · **Status:** Unexplored

### 3. Semantic shot-to-room router — replay a style on a structurally different house
**Description:** Classifier tags each photo (kitchen/living/primary/bath/exterior/aerial/detail);
style is keyed by room semantics, not photo order, so it maps onto any property. Unmatched rooms
substitute or skip; ratios scale to photo count and song length.
**Axis:** Shot generation
**Basis:** `reasoned:` photo count/room mix never match between shoots, so positional mapping fails
by construction; semantic slotting is what makes "same angles, different house" hold.
**Rationale:** The robustness gap separating a one-house demo from a real product.
**Downsides:** Classifier accuracy bounds the system; open-plan/ambiguous rooms need handling.
**Confidence:** 80% · **Complexity:** Medium · **Status:** Unexplored

### 4. Tiered, capability-routed render backends — 2.5D parallax as realism-safe default
**Description:** Uniform `render_shot(spec, start_frame)` adapter per backend (2.5D, Hailuo, Kling,
Luma) with capability profiles. Most slow real-estate moves render via depth-map 2.5D over the
still (zero generative drift); reserve expensive I2V for hero/reveal shots.
**Axis:** Shot generation
**Basis:** `external:` models differ (Hailuo brackets, Luma 3D frames, Kling brush); drift/warping
is the #1 AI tell. `reasoned:` a depth-map dolly can't hallucinate geometry and is ~20–50× cheaper.
**Rationale:** Attacks the realism gate and cost/latency at once; adapter de-risks model churn.
**Downsides:** 2.5D can't do true reveals/occlusion; adapter abstraction adds overhead.
**Confidence:** 75% · **Complexity:** Medium-High · **Status:** Unexplored

### 5. Beat-grid-first master timeline — the song is the skeleton
**Description:** Compute the song's beat grid first (librosa), build an empty timeline of slots
(cut every 2–4 beats), then generate shots to fill each slot. Inverts generate-then-trim.
**Axis:** Edit assembly
**Basis:** `external:` beat-sync at 2–4 beats/cut established; librosa returns beat timestamps.
`reasoned:` deriving durations from the grid makes every cut musically intentional by construction.
**Rationale:** Beat-locked cutting is half of what makes a reel feel pro; assembly becomes mechanical.
**Downsides:** Fixed-length outputs must reconcile with slots; song swap re-times everything.
**Confidence:** 80% · **Complexity:** Low-Medium · **Status:** Unexplored

### 6. Generate-N-and-select behind an automated "is-this-AI?" critic gate
**Description:** Fire several variants per slot; a VLM critic catches generative tells; only
passing clips reach assembly, failures auto-regenerate or fall back to 2.5D. No human in loop.
**Axis:** Quality + orchestration
**Basis:** `reasoned:` AI video fails stochastically, so N draws + filter beats one careful draw;
"survives an AI-detector" is a measurable target.
**Rationale:** Direct mechanism for the "consistent professional output" judging axis.
**Downsides:** Critic reliability is itself open; fan-out multiplies cost.
**Confidence:** 65% · **Complexity:** Medium-High · **Status:** Unexplored

### 7. Content-addressed deterministic render DAG — incremental & cacheable
**Description:** Job as a DAG of steps, each node keyed by hash(inputs+params+model+seed); re-runs
recompute only changed nodes; tweaking one shot re-renders one clip. Seeds pinned in StyleSpec.
**Axis:** Quality + orchestration
**Basis:** `reasoned:` Make/Bazel/dbt incremental builds applied to a generative pipeline.
`external:` determinism + pinned seeds is also a "pro, not AI" reproducibility lever.
**Rationale:** Turns a 10-min $5 render into a 5-second free re-assemble; substrate for #6 and revision.
**Downsides:** Cache-key design fiddly; API non-determinism limits clip-level memoization.
**Confidence:** 80% · **Complexity:** Medium · **Status:** Unexplored

## Selected Direction: Reduced-Scope Base Case (brainstorm seed)

Per user direction, scope is collapsed to the **minimal end-to-end slice that most fully solves
the base case**: a single property's edited photos → one **pre-defined, hand-authored style** →
a finished, beat-synced video that looks pro-shot and recognizably follows that style. No creator
capture UI, no marketplace, no revision editor, no scale concerns.

- **In scope:** minimal hand-authored StyleSpec (#1) · lightweight room classifier for slotting
  (#3) · render via 2.5D parallax default + selective I2V for hero shots (#4) · beat-grid
  assembly to a fixed song (#5).
- **Deferred:** capture-by-demonstration (#2), AI-detector critic gate (#6), render DAG (#7),
  marketplace/forking.

## Rejection Summary

| # | Idea | Reason Rejected |
|---|------|-----------------|
| 1 | Marketplace / forkable signed spec | Folded into #1 (future-vision layer of same artifact) |
| 2 | Figma component-instance / compiler StyleIR / MIDI-score analogy | Duplicate #1 framing |
| 3 | Choreography/Laban camera notation | Duplicates #4 motion vocabulary |
| 4 | Grade-baked-into-photo + start/end-frame pinning | Folded into #4 |
| 5 | Recipe-ratio scaling | Folded into #3 |
| 6 | "Transition is the unit of style" | Brainstorm-level refinement of #1/#2, not standalone |
| 7 | Continuous-correction loop / critic-writes-back-to-spec | Brainstorm variant of #2/#6, post-MVP |
| 8 | $1000 single-shot doctrine / ship-in-1-hour concurrency | Compose into #6/#7, not standalone |
| 9 | Capture from CapCut/Premiere project file | Narrower duplicate of #2 |
