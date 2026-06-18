---
date: 2026-06-18
topic: photo-to-video-base-case
---

# Reference-Matched Photo-to-Video Pipeline (Base Case)

## Summary

Build a fully-automated Python pipeline that takes one property's edited photos plus a
hand-authored StyleSpec — transcribed by watching one specific reference reel — and produces a
finished, beat-synced video that reproduces that reel's motion and pacing on the new house,
convincing in a side-by-side comparison. Smooth linear camera moves render deterministically via
2.5D depth-parallax; only movements needing parallax-occlusion or organic motion call an
image-to-video model.

## Problem Frame

Real-estate photography companies can shoot stills but struggle to produce video at the level of
top videographers, who have rare creative vision and years of training. AutoHDR's bet is that a
top videographer's *style* — their movements, pacing, grade, shot order, and song — can be
captured once and replayed automatically on any property, so a novice's photoshoot comes back
looking like the expert shot and edited it.

The full product spans creator-side capture, a style library, and a web revision editor. None of
that proves the core bet. The bet is proven only if a generated video, run on a *different* house
than the reference, reads as the *same style* beside the original. This base case isolates that
single question and nothing else: can we reproduce one creator's reel on new photos well enough
that a viewer sees one style, not an AI imitation.

## Key Decisions

- **Reference-matched, not style-from-scratch.** Success is judged by playing the generated video
  beside one specific reference reel and seeing the same style on a different house. This is a
  higher bar than authoring an arbitrary house style, but it is the bar that convinces — and it
  gives an objective target to measure motion and pacing against.

- **Motion and pacing is the fidelity priority.** Of the style dimensions (movement, grade, shot
  order, song/cut-timing), the camera-movement vocabulary and the rhythm of cuts landing on the
  beat are what make or break "same style." Effort concentrates there. Color grade and exact
  shot-selection are held to "good enough," not perfection.

- **Manual style capture.** The StyleSpec is hand-authored by a human watching the reference reel
  and transcribing its shots, movements, cut timing, grade intent, and song. Automated
  reverse-engineering of a reel is explicitly out of scope for the base case.

- **Movement-type routing across two render engines.** Each movement in the StyleSpec is tagged
  with a type. Smooth linear moves (dolly, truck, crane, push-in, slow pan) render via
  deterministic 2.5D depth-parallax over the still. Movements that need genuine parallax-occlusion
  or organic motion (true orbit, reveal, fire/water, sky hyperlapse) call an image-to-video model.
  Renderer choice is a property of the movement, not the shot. The router falls back to 2.5D if
  I2V is unavailable, so the pipeline degrades gracefully to deterministic-only.

- **Pacing is anchored to the reference edit.** The reference reel's cut structure fixes the shot
  count and per-shot durations; the song's beat grid sets where cuts land. The new property's
  photos are slotted into those fixed-duration slots rather than the edit being re-derived per
  property.

## Actors

- A1. **Style author (human, one-time, offline).** Watches the reference reel and writes the
  StyleSpec by hand. Not a runtime actor — produces an input artifact.
- A2. **The pipeline (automated).** Consumes a photo set + a StyleSpec and emits a finished video
  with no human in the loop.

## Key Flows

- F1. Style authoring (manual, upstream)
  - **Trigger:** A1 selects a reference reel to reproduce.
  - **Steps:** Watch the reel; transcribe its ordered shots (room/subject type, movement type,
    duration), the grade intent, and the song; record the beat-cut structure. Output is one
    StyleSpec.
  - **Outcome:** A StyleSpec that fully describes the target style as data.
  - **Covered by:** R1, R2

- F2. Automated generation (the pipeline)
  - **Trigger:** A2 is given a property photo folder and a StyleSpec.
  - **Steps:** Classify each input photo by room/subject type; slot photos into the StyleSpec's
    ordered shots, substituting or repeating when a needed room is absent; apply the reference
    grade to each slotted photo (image-edit stage); render each shot's motion via the routed engine
    (2.5D or I2V); compute the song's beat grid; assemble clips into the fixed-duration slots with
    cuts on the beat; mux the song; export one video.
  - **Outcome:** A finished, beat-synced video in the reference's style on the new house.
  - **Covered by:** R3, R4, R5, R6, R7, R8

## Requirements

**Style capture (input contract)**

- R1. A StyleSpec is a structured, hand-authored artifact that describes an ordered list of shots,
  each carrying at minimum: a room/subject type, a movement type, a duration, and a grade
  reference; plus a song and the beat-cut policy (which beats cuts land on).
- R2. Movement types in the StyleSpec are drawn from a fixed, named vocabulary, and each type
  declares which render engine handles it (2.5D vs I2V).

**Photo slotting**

- R3. Each input photo is classified by room/subject type (e.g. exterior, entry, living, kitchen,
  primary, bath, detail).
- R4. Photos are mapped onto the StyleSpec's ordered shots by room/subject type, preserving the
  reference's shot order. When the property lacks a room a shot expects, the slot is filled by a
  substitute photo or a repeat rather than left empty; the video never has a visible gap.

**Shot generation**

- R5. Each slotted photo is graded toward the reference look before motion is applied.
- R6. Each shot's motion is produced by the engine its movement type routes to: deterministic 2.5D
  depth-parallax for smooth linear moves, an image-to-video model for movements needing
  parallax-occlusion or organic motion.
- R7. 2.5D and I2V clips are visually reconciled — matched grade, aspect ratio, and motion
  character — so a cut between a 2.5D clip and an I2V clip does not reveal which engine produced
  which.

**Assembly**

- R8. Clips are assembled in the StyleSpec's shot order into the reference's fixed per-shot
  durations, cut to the song's beat grid per the beat-cut policy, with the song muxed into a
  single exported video.

## Acceptance Examples

- AE1. **Covers R4.** Given a StyleSpec whose 7th shot expects a "home office" and the new property
  has no office, when the pipeline runs, then the 7th slot is filled by a substitute or repeated
  shot and the final video has the same shot count and pacing as the reference — no blank or
  dropped slot.
- AE2. **Covers R6, R7.** Given a sequence that cuts from a 2.5D dolly-in to an I2V orbit, when the
  two clips play back to back, then a viewer cannot tell the engine changed from grade, aspect, or
  motion character alone.
- AE3. **Covers R8.** Given the reference reel's song, when the generated video plays beside the
  reference, then cuts land on the same beats at the same moments and the overall pacing matches.

## Success Criteria

- Played side-by-side with the reference reel on a different house, a viewer reads the two as the
  same style — driven primarily by matching motion vocabulary and beat-locked pacing.
- No shot reads as obviously AI-generated (no warping, morphing, or geometry drift); the 2.5D
  default and selective I2V exist to hold this line.
- The pipeline runs end-to-end from a photo folder to an exported video with no human intervention
  after the StyleSpec is supplied.

## Scope Boundaries

### Deferred for later
- Automated style capture — reverse-engineering a StyleSpec from a finished reel.
- An automated "is-this-AI?" critic / quality gate that regenerates failing clips.
- Content-addressed, incremental render caching (the deterministic render DAG).
- A web-based revision editor for post-generation tweaks.

### Outside this base case's identity
- A style library / marketplace and style forking — the base case proves one style, not a catalog.
- Multi-style or per-property style authoring at scale.

## Dependencies / Assumptions

- The target reference reel is "Ski House Style | By JT Visuals" (named in the spec). Sourcing the
  reel and its song is a prerequisite; using the actual song carries a rights caveat for any use
  beyond the hackathon demo.
- The new property's photos come from the 12 provided test photoshoots.
- I2V API access and budget are available; if they lapse, the movement router falls back to
  2.5D-only (R6) and the pipeline still produces a complete video.
- A depth-estimation model adequate for 2.5D parallax on interior photos is available.

## Outstanding Questions

### Deferred to planning
- Which depth-estimation model and which I2V model(s) to use, and the exact StyleSpec file shape.
- Whether hero (I2V) shots are pre-rendered ahead of a live demo to avoid latency, or generated
  on the fly.

## Sources / Research

- Spec: `auto_hdr_img_to_video.pdf` (problem definition, prompt starter kit, UI mockups).
- Ideation: `docs/ideation/2026-06-18-photo-to-video-ideation.md` (ranked ideas, research grounding,
  rejected alternatives).
- Research highlights carried from ideation: 2.5D depth-parallax avoids generative drift and is
  ~20–50× cheaper than I2V; I2V control surfaces differ by model (Hailuo `[camera]` brackets, Luma
  start+end-frame conditioning, Kling motion brush); librosa for beat detection; pros cut every
  2–4 beats; cross-clip geometry inconsistency and fast-motion warping are the top "looks-AI" tells.
