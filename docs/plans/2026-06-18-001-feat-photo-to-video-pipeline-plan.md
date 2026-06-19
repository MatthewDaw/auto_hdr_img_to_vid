---
title: "feat: Reference-matched photo-to-video pipeline (base case)"
status: completed
date: 2026-06-18
type: feat
origin: docs/brainstorms/2026-06-18-photo-to-video-base-case-requirements.md
---

# feat: Reference-Matched Photo-to-Video Pipeline (Base Case)

## Summary

Build a fully-automated Python pipeline that takes one property's edited photos plus a
hand-authored StyleSpec — transcribed from the "Ski House Style | By JT Visuals" reel — and emits a
finished, beat-synced video that reproduces that reel's motion and pacing on the new house. Smooth
linear camera moves render deterministically via a depth-warp (2.5D) engine; movements needing
parallax-occlusion or organic motion route to an image-to-video model. The pipeline runs end to end
with no human in the loop after the StyleSpec is supplied.

---

## Problem Frame

Photography companies can shoot stills but struggle to produce expert-level video. AutoHDR's bet is
that a top videographer's *style* — movements, pacing, grade, shot order, song — can be captured
once and replayed automatically on any property. The full product spans creator capture, a style
library, and a web editor; none of that proves the core bet. This plan isolates the single proving
question: can a generated video, run on a *different* house than the reference, read as the same
style beside the original (see origin: `docs/brainstorms/2026-06-18-photo-to-video-base-case-requirements.md`).

The hard parts are (1) reproducing a *motion signature* without the AI-video "tells" (warping,
drift, morphing) and (2) cutting to the reference's beat grid so pacing matches. The design answers
both by defaulting to a deterministic depth-warp renderer that cannot hallucinate geometry, anchoring
durations to the reference edit, and reserving stochastic I2V only where motion genuinely needs it.

---

## Requirements Traceability

Carried from the origin requirements doc. R-IDs map to implementation units below.

- R1. StyleSpec is a structured, hand-authored artifact: ordered shots (room/subject type, movement
  type, duration, grade reference), song, beat-cut policy. → U1, U2
- R2. Movement types come from a fixed named vocabulary; each declares its render engine. → U1, U5
- R3. Each input photo is classified by room/subject type. → U3
- R4. Photos map onto the StyleSpec's ordered shots by room type, preserving order; missing rooms
  are substituted or repeated, never left as a gap. → U4
- R5. Each slotted photo is graded toward the reference look before motion. → U6
- R6. Each shot's motion is produced by its routed engine (2.5D vs I2V). → U5, U7, U8
- R7. 2.5D and I2V clips are visually reconciled (grade, aspect, fps, motion character) so cuts
  don't betray the engine. → U9
- R8. Clips assemble in shot order at the reference's per-shot durations, cut to the beat grid, song
  muxed, single video exported. → U10, U11
- R1–R8 (integration). End-to-end orchestration of all stages. → U12

Acceptance Examples: AE1 (gap-fill substitution) → U4; AE2 (engine-seam invisibility) → carried into
U7, U8, and U9 (it covers both engine production, R6, and reconciliation, R7); AE3 (beat-aligned
pacing) → U11.

---

## Key Technical Decisions

- **Custom depth-warp (2.5D) renderer over the 3d-ken-burns repo.** Use Depth Anything V2
  (`depth-anything/Depth-Anything-V2-Large-hf` via `transformers`) for monocular depth, then a
  numpy/OpenCV **backward-mapping** loop (`cv2.remap` on depth-scaled source-lookup coordinates +
  `cv2.inpaint` hole-fill) to synthesize camera motion. Commit to backward-mapping, not
  forward-splatting/DIBR — the two are incompatible (`cv2.remap` asks "where does each destination
  pixel come from", forward-splat asks "where does each source pixel go"), and backward-mapping is
  the correct, simpler fit for the capped 2–5% parallax range. The canonical 3d-ken-burns
  implementation depends on CUDA custom ops and a dated depth net; building the warp loop ourselves
  gives control over camera paths and avoids a GPU-custom-op dependency. Relative depth is sufficient
  for camera motion; apply gamma compression (`depth ** 0.5`) before using depth as displacement so
  the foreground doesn't over-move.

- **Validate the 2.5D motion bet before building the full pipeline (go/no-go).** The load-bearing
  assumption is that capped depth-warp reads as real camera motion, not as a Ken Burns photo
  slideshow, in a side-by-side against the JT reel. This is gated by U0, a throwaway spike that must
  pass before U1–U12 proceed. If it fails, shift more movement types to I2V or relax the success
  criterion — do not discover this at U7.

- **"Reads as the same style" is operationalized as a forced-choice human eval.** 3–5 viewers watch
  the generated reel beside the reference and answer "which feels like the same videographer";
  passing is ≥4 of 5 choosing "same style" (motion + pacing weighted). This replaces the deferred
  automated critic for the base case so the success criterion is verdictable.

- **Parallax is capped and geometry-aware.** Camera translation stays at 2–5% of image width;
  beyond ~8% disocclusion holes outgrow what inpainting can plausibly fill. Glass, mirrors, and
  sheer curtains are masked out of the warp (depth estimation fails on them); near-flat wall regions
  get a synthetic depth gradient so they parallax instead of smearing. This is where "looks pro, not
  AI" is won.

- **Grading via stateless Gemini calls.** Use `google-genai` with model `gemini-2.5-flash-image`
  (GA per current research; re-confirm the exact model id and image-output support against the live
  API doc at implementation), `response_modalities=["TEXT","IMAGE"]`, single-pass per photo (not a
  chat chain). "Stateless" means no conversational drift, not bit-determinism — output still varies
  per call, so a cheap post-grade sanity check (mean luminance/chroma within ~2σ of the grade
  reference) guards against gross failures before the image feeds the renderer. A grade-reference
  image from the StyleSpec conditions the look. ~$0.039/image.

- **One I2V backend behind a renderer interface.** Hero shots call fal.ai Kling
  (`fal-ai/kling-video/v2.1/pro/image-to-video`) via `fal-client`, async submit/poll, with a public
  image URL (upload first). A `Renderer` protocol (`render_shot(shot, start_frame_path) -> clip_path`)
  has two implementations (depth-warp, fal-Kling); adding Luma/Hailuo later is a new implementation,
  not a refactor. I2V is treated as a slow async job (~2–4 min/clip). Kling v2.1 camera control is
  **prompt-text only** (no structured camera-path parameter), so I2V movement fidelity is best-effort
  and non-deterministic — the router prefers I2V only where its organic motion is worth that
  imprecision, and to avoid jarring engine-character cuts it clusters I2V shots rather than
  alternating them with depth-warp shots.

- **Pacing anchored to the reference edit; beat grid from librosa.** The StyleSpec carries the
  reference's per-shot durations and the song. `librosa.beat.beat_track(units='time')` yields the
  beat grid; cut points snap to every N beats. Apply a ~−40ms offset (known librosa late-beat bias).
  Each generated clip is trimmed to `round(duration*fps)/fps` for clean frame boundaries.

- **Seam-matching is a dedicated stage — with honest limits.** All clips are normalized to a common
  resolution/aspect/fps before assembly, and a shared `.cube` LUT is applied to every clip. Grade and
  aspect/fps reconciliation are reliable; **motion character is not** — a blend/blur cannot give a
  depth-warp clip the spatially-varying organic motion of an I2V clip. So seam invisibility is pursued
  primarily by *sequencing* (cluster I2V shots, avoid alternating engines at cuts), with LUT + a
  light motion-blur approximation on depth-warp clips as secondary polish. The LUT is bootstrapped:
  the pipeline runs with an identity (pass-through) LUT until U7/U8 have produced real clips to grade
  against, and treats a missing LUT as a warning, not a hard failure. Assembly uses ffmpeg `xfade`/
  `concat` — no MoviePy dependency.

---

## High-Level Technical Design

```mermaid
flowchart TB
  SS[StyleSpec JSON\nshots, durations, song, grade ref] --> SLOT
  PHOTOS[Property photos] --> CLS[U3 Room classifier]
  CLS --> SLOT[U4 Shot slotting\nmap rooms to shots, fill gaps]
  SS --> SLOT
  SLOT --> GRADE[U6 Gemini grade\nper slotted photo]
  GRADE --> ROUTE{U5 Movement router\nby movement type}
  ROUTE -->|linear/smooth| DW[U7 Depth-warp 2.5D engine]
  ROUTE -->|occlusion/organic| I2V[U8 fal-Kling I2V engine]
  DW --> NORM[U9 Seam-match\nnormalize fps/aspect + LUT + motion blur]
  I2V --> NORM
  SS --> BEAT[U10 Beat grid\nlibrosa]
  NORM --> ASM[U11 Assembly\nxfade to beat grid + mux song]
  BEAT --> ASM
  ASM --> OUT[final mp4]
```

The StyleSpec is the spine: it feeds slotting, grading, routing, and the beat grid. The two render
engines converge at the seam-match stage so assembly sees uniform clips.

---

## Output Structure

```text
auto_hdr_img_to_vid/
  pyproject.toml                  # add dependencies
  src/autohdr_v2v/
    __init__.py
    stylespec.py                  # U1  StyleSpec schema + loader/validator
    movements.py                  # U2  movement vocabulary + engine mapping
    classify.py                   # U3  room/subject classifier
    slotting.py                   # U4  map photos to shots, gap-fill
    grade.py                      # U6  Gemini grading
    render/
      __init__.py
      base.py                     # U5  Renderer protocol + router
      depth_warp.py               # U7  2.5D depth-warp engine
      i2v_fal.py                  # U8  fal.ai/Kling hero-shot engine
    seam.py                       # U9  normalize + LUT + motion-blur match
    beatgrid.py                   # U10 librosa beat grid
    assemble.py                   # U11 xfade assembly + audio mux
    pipeline.py                   # U12 end-to-end orchestrator + CLI
  styles/
    jt-ski-house.json             # hand-authored StyleSpec (prerequisite, not code)
    jt-ski-house.cube             # shared grade LUT
  tests/
    ...                           # mirrors src module layout
```

The per-unit `**Files:**` lists are authoritative; the implementer may adjust layout if a better
shape emerges.

---

## Implementation Units

### U0. Motion-bet validation spike (go/no-go, throwaway)
**Goal:** Prove (or disprove) that capped depth-warp reads as real camera motion, not a Ken Burns
slideshow, before the full pipeline is built.
**Requirements:** gates R6 and the Success Criteria
**Dependencies:** none (uses one still + the reference reel)
**Files:** `spikes/motion_bet/` (throwaway; not part of the shipped package)
**Approach:** Pick one interior still and the matching movement from the JT reel (e.g. a dolly-in).
Run Depth Anything V2 + a minimal backward-mapping warp at 2–5% parallax to produce a ~5s clip.
Put it side-by-side with the reel clip and run the forced-choice eval (3–5 viewers). Also eyeball the
beat grid (U10's approach) against the song to confirm `beat_track` finds usable beats on this track.
**Execution note:** This is a spike — optimize for answering the question fast, not for reusable code.
**Test scenarios:** Test expectation: none — this is a validation spike, judged by the human eval and
a beat-grid sanity listen, not automated tests.
**Verification:** Go decision recorded: viewers cannot reliably distinguish the depth-warp motion
from the reel's at the parallax cap (and the song yields a sane beat grid). On no-go, the plan is
revised (more I2V, or a relaxed criterion) before U1 starts.

### U1. StyleSpec schema and loader
**Goal:** Define the StyleSpec data model and a validated loader.
**Requirements:** R1, R2
**Dependencies:** none
**Files:** `src/autohdr_v2v/stylespec.py`, `tests/test_stylespec.py`
**Approach:** A dataclass/pydantic model: ordered list of shots (each with `room_type`,
`movement_type`, `duration_s`, optional `grade_ref`), plus `song_path`, `beat_cut_every_n`, and a
top-level `grade_ref`. Loader parses JSON, validates movement types against the U2 vocabulary, and
fails loudly on unknown room/movement types or non-positive durations.
**Patterns to follow:** none (greenfield); keep schema minimal and JSON-first.
**Test scenarios:**
- Happy path: a well-formed StyleSpec JSON loads into the model with all fields populated.
- Edge: empty shot list raises a validation error.
- Error: unknown `movement_type` not in the vocabulary raises a clear error naming the bad value.
- Error: negative or zero `duration_s` rejected.
**Verification:** Loading `styles/jt-ski-house.json` returns a populated, validated StyleSpec.

### U2. Movement vocabulary and engine mapping
**Goal:** Enumerate the fixed movement vocabulary and which render engine each routes to.
**Requirements:** R2
**Dependencies:** none
**Files:** `src/autohdr_v2v/movements.py`, `tests/test_movements.py`
**Approach:** An enum/registry of movements (dolly_in, dolly_out, truck_left, truck_right, crane_up,
crane_down, push_in, slow_pan → depth-warp; orbit, reveal, fire_water, sky_hyperlapse → I2V). Each
entry carries only its **engine tag** (satisfying R2). Depth-warp camera-path parameters live in
`depth_warp.py` (U7) and I2V prompt templates live in `i2v_fal.py` (U8), keyed by movement type —
the vocabulary stays a stable lookup while the engine internals (tuned visually) stay local to each
renderer.
**Patterns to follow:** none.
**Test scenarios:**
- Happy path: each movement resolves to exactly one engine tag.
- Error: looking up an undefined movement raises.
**Verification:** The vocabulary covers every `movement_type` used in `styles/jt-ski-house.json`.

### U3. Room/subject classifier
**Goal:** Classify each input photo by room/subject type.
**Requirements:** R3
**Dependencies:** none
**Files:** `src/autohdr_v2v/classify.py`, `tests/test_classify.py`
**Approach:** Zero-shot image classification (CLIP-style, or a Gemini vision call) over a fixed label
set: exterior, entry, living, kitchen, dining, primary_bed, bath, office, detail, aerial. Return the
top label plus confidence per photo. Keep the label set aligned with StyleSpec `room_type` values.
**Patterns to follow:** mirror the Gemini client setup from U6 if using Gemini for classification.
**Test scenarios:**
- Happy path: a kitchen photo classifies as `kitchen` above a confidence floor.
- Edge: an ambiguous open-plan photo returns a top label without crashing; confidence is surfaced.
- Integration: classifying a folder of the 12 test-shoot photos yields a label per photo.
**Verification:** Running the classifier over a test photoshoot produces a room label for every image.

### U4. Shot slotting and gap-fill
**Goal:** Map classified photos onto the StyleSpec's ordered shots, preserving order and filling gaps.
**Requirements:** R4
**Dependencies:** U1, U3
**Files:** `src/autohdr_v2v/slotting.py`, `tests/test_slotting.py`
**Approach:** For each shot in order, pick the best-matching unused photo by room type (highest
confidence). When no photo matches a shot's room type, substitute the nearest-category photo or repeat
an already-used one per a deterministic fallback order; never leave a slot empty. Output an ordered
list of (shot, photo) bindings equal in length to the StyleSpec shot list.
**Patterns to follow:** none.
**Test scenarios:**
- Covers AE1. Happy path: a property with all expected rooms binds each shot to a distinct photo.
- Covers AE1. Edge: StyleSpec expects an `office` the property lacks → slot is filled by substitute or
  repeat; output length still equals shot count, no empty slot.
- Edge: more photos than shots → extra photos are unused, no error.
- Edge: fewer photos than shots → repeats fill remaining slots deterministically.
**Verification:** Binding count always equals StyleSpec shot count; no slot is None.

### U5. Renderer interface and movement router
**Goal:** Define the render contract and route each shot to its engine.
**Requirements:** R2, R6
**Dependencies:** U2, U6
**Files:** `src/autohdr_v2v/render/base.py`, `tests/test_render_base.py`
**Approach:** A `Renderer` protocol with `render_shot(shot, start_frame_path) -> clip_path` (the
`start_frame_path` is a U6-graded image). A router
reads the movement's engine tag (U2) and dispatches to the depth-warp (U7) or I2V (U8) renderer. The
router falls back to depth-warp when I2V is unavailable (no key/budget) so the pipeline still produces
a complete video (degraded but whole).
**Patterns to follow:** none.
**Test scenarios:**
- Happy path: a `dolly_in` shot routes to the depth-warp renderer; an `orbit` shot routes to I2V.
- Error/fallback: with I2V disabled, an `orbit` shot falls back to depth-warp and still returns a clip.
- Integration: router invokes the correct renderer's `render_shot` with the graded start frame.
**Verification:** Every movement in the vocabulary resolves to a callable renderer via the router.

### U6. Gemini grading stage
**Goal:** Grade each slotted photo toward the reference look before motion.
**Requirements:** R5
**Dependencies:** U1, U4
**Files:** `src/autohdr_v2v/grade.py`, `tests/test_grade.py`
**Approach:** `google-genai` client, model `gemini-2.5-flash-image`,
`response_modalities=["TEXT","IMAGE"]`, single stateless call per photo. Prompt encodes the
reference grade intent (and optionally fuses the StyleSpec `grade_ref` image). Extract `inline_data`,
save the graded image. Mock the client in tests.
**Patterns to follow:** Gemini SDK image-edit shape from research (`generate_content` with image +
text parts).
**Test scenarios:**
- Happy path (mocked): a photo + grade prompt returns an edited image that is saved to disk.
- Error: missing `response_modalities` config is treated as a setup bug (assert it's set).
- Error: API error surfaces with a clear message; the photo is not silently dropped.
- Edge: a grade-reference image, when present, is included in the request payload.
**Verification:** Grading a slotted photo produces a graded image file.

### U7. Depth-warp (2.5D) render engine
**Goal:** Synthesize smooth camera motion from a single still via depth-based reprojection.
**Requirements:** R6
**Dependencies:** U5
**Files:** `src/autohdr_v2v/render/depth_warp.py`, `tests/test_depth_warp.py`
**Approach:** Estimate depth with Depth Anything V2; normalize and gamma-compress (`depth ** 0.5`).
For each frame along the movement's camera path (path params live here in `depth_warp.py`, keyed by
movement type), build **backward-mapping** lookup coordinates (each destination pixel samples a
depth-scaled source location), apply with `cv2.remap`, dilate the disocclusion mask, inpaint holes
(`cv2.INPAINT_TELEA`), and write frames to a clip. Cap translation at 2–5% width. Mask glass/mirror
regions and inject a synthetic gradient on near-flat walls. Render at a fixed fps (24).
**Execution note:** Build the warp loop against a single still + a `dolly_in` path first; verify
visually before adding other movement paths. Cache depth maps to disk keyed by image hash; on CPU use
the Small Depth Anything variant for iteration (Large depth inference can be 30–120s/image on CPU and
will otherwise dominate latency).
**Technical design (directional, not spec — backward mapping):**
```python
# per frame t in [0,1]:
#   tx, scale = path(t)                 # from this engine's movement params
#   disp = (depth_g * tx * W)           # depth-scaled displacement
#   mapx = base_x - disp; mapy = base_y # SOURCE-lookup coords (backward map)
#   warped = cv2.remap(img, mapx, mapy, INTER_LINEAR)
#   holes  = dilate(disocclusion_mask)  # trailing-edge holes
#   frame  = cv2.inpaint(warped, holes, 3, INPAINT_TELEA)
```
**Patterns to follow:** Depth Anything V2 `transformers` inference; depth-image-based-rendering via
backward mapping (not forward-splat — see Key Technical Decisions).
**Test scenarios:**
- Covers AE2 (engine production side). Happy path: a still + `dolly_in` produces an N-frame clip at
  the requested duration and fps.
- Edge: a near-flat wall image does not produce a degenerate (frozen/smeared) clip — variance check.
- Edge: translation never exceeds the configured parallax cap.
- Error: an unreadable image path raises a clear error.
- Integration: depth model loads and runs on a real test photo within the engine.
**Verification:** Each depth-warp movement yields a smooth clip of the correct duration with no
obvious tearing at the parallax cap.

### U8. fal.ai/Kling I2V hero-shot engine
**Goal:** Generate hero-shot clips for occlusion/organic movements via image-to-video.
**Requirements:** R6
**Dependencies:** U5
**Files:** `src/autohdr_v2v/render/i2v_fal.py`, `tests/test_i2v_fal.py`
**Approach:** Upload the graded start frame (`fal_client.upload_file`), submit to
`fal-ai/kling-video/v2.1/pro/image-to-video` with a camera-control prompt (from the movement's prompt
template), `duration`, `aspect_ratio`, and a negative prompt (`blur, distort, shaky`). Poll until
COMPLETED, download the clip. Treat as a slow async job. Mock the fal client in tests.
**Patterns to follow:** fal-client submit/status/result async pattern from research.
**Test scenarios:**
- Covers AE2 (engine production side). Happy path (mocked): submit → poll COMPLETED → download yields
  a clip file.
- Error: API failure or timeout surfaces clearly and lets the router fall back (U5).
- Edge: local start-frame path is uploaded to a public URL before submission.
- Edge: negative prompt and duration are passed through to the request.
**Verification:** A hero shot returns a downloaded clip (or cleanly signals failure for fallback).

### U9. Seam-matching stage
**Goal:** Reconcile depth-warp and I2V clips so cuts don't reveal the engine.
**Requirements:** R7
**Dependencies:** U7, U8
**Files:** `src/autohdr_v2v/seam.py`, `tests/test_seam.py`
**Approach:** Normalize every clip to a common resolution/aspect/fps (ffmpeg scale+pad+fps) before
assembly. Apply a shared `.cube` LUT (`lut3d` filter) to all clips; **default to an identity LUT** so
the stage is exercisable before a real graded LUT exists (the real LUT is created from U7/U8 output —
see Risks), and treat a missing LUT as a pass-through warning, not a hard failure. Add a cheap
motion-blur approximation to depth-warp clips (`minterpolate`+`tblend`) as secondary polish. Motion
character cannot be fully equalized here (see Risks) — seam invisibility relies primarily on U11
sequencing clusters, not this stage.
**Patterns to follow:** ffmpeg `lut3d`, `scale/pad/fps` normalize, `minterpolate` blur from research.
**Test scenarios:**
- Covers AE2 (reconciliation side). Happy path: a depth-warp clip and an I2V clip emerge at identical
  resolution, aspect, and fps after normalization.
- Edge: when input already matches target spec, the stage stream-copies (no re-encode) — or, if
  re-encoded, PSNR vs input exceeds 40 dB.
- Edge: the LUT is applied to every clip (none skipped); a missing LUT yields a pass-through warning.
**Verification:** Side-by-side, a cut from a depth-warp clip to an I2V clip shows no resolution, fps,
or grade jump (motion-character parity is best-effort, not guaranteed).

### U10. Beat grid
**Goal:** Compute the song's cut grid from its beats.
**Requirements:** R8
**Dependencies:** U1
**Files:** `src/autohdr_v2v/beatgrid.py`, `tests/test_beatgrid.py`
**Approach:** `librosa.beat.beat_track(y, sr, units='time')` → beat times; apply a ~−40ms offset;
derive cut times every `beat_cut_every_n` beats; expose per-slot durations snapped to frame
boundaries (`round(d*fps)/fps`). The −40ms offset is a starting heuristic, not a constant — U0
confirms the grid is sane on the actual song; if the track has variable tempo, revisit detection.
**Patterns to follow:** librosa beat_track usage from research.
**Test scenarios:**
- Happy path: a song yields a monotonic increasing list of beat times and a cut grid every N beats.
- Edge: cut durations are frame-aligned (multiples of 1/fps).
- Edge: the global offset shifts all beats consistently.
- Error: an unreadable audio path raises clearly.
**Verification:** The cut grid spans the song and matches the StyleSpec shot count (or is reconciled
against it in U11).

### U11. Assembly and audio mux
**Goal:** Assemble clips in order to the beat grid and mux the song into a final mp4.
**Requirements:** R8
**Dependencies:** U9, U10
**Files:** `src/autohdr_v2v/assemble.py`, `tests/test_assemble.py`
**Approach:** Trim each normalized clip to its beat-grid slot duration, then concatenate in shot
order. Default to **hard cuts** (concat demuxer) so beat alignment is exact; use `xfade` only where
the StyleSpec calls for a crossfade, with an explicit `duration` (in frames) subtracted from the
adjoining slots and offsets accumulated at 4+ decimal precision. Mux the song (`-c:a aac -shortest`).
Sequence so I2V clips cluster rather than alternate with depth-warp clips (seam mitigation). Reconcile
shot count vs cut-grid length: if the song yields more/fewer slots than shots, clamp to the StyleSpec
shot count and trim/extend the final segment.
**Patterns to follow:** ffmpeg `xfade` chain + audio mux from research.
**Test scenarios:**
- Covers AE3. Happy path: clips assemble so cut boundaries land on the beat grid; output plays start
  to finish with the song.
- Edge: clip shorter than its slot is handled (hold last frame or adjust) without a black gap.
- Edge: xfade offsets accumulate without drift across all shots (frame-accurate total duration).
- Error: a missing clip in the sequence raises rather than producing a truncated video.
**Verification:** The exported mp4 has the song, cuts on the beats, and the StyleSpec's shot count.

### U12. End-to-end orchestrator and CLI
**Goal:** Wire all stages into one command: photos folder + StyleSpec → final mp4.
**Requirements:** R1–R8 (integration)
**Dependencies:** U1, U2, U3, U4, U5, U6, U7, U8, U9, U10, U11 (orchestrates every prior unit)
**Files:** `src/autohdr_v2v/pipeline.py`, `tests/test_pipeline.py`
**Approach:** A CLI (`argparse`) taking `--photos`, `--style`, `--out`. Orchestrate: load StyleSpec →
classify → slot → grade → render (routed, with I2V as async jobs gathered before assembly) →
seam-match → beat grid → assemble → export. Surface progress per stage. Write intermediate artifacts
to a working dir for inspection/debugging.
**Execution note:** Build with all render calls mocked first to prove orchestration, then enable real
engines.
**Test scenarios:**
- Integration (mocked engines): photos + StyleSpec runs end to end and writes an mp4 path.
- Edge: I2V disabled → pipeline completes via depth-warp fallback and still writes an mp4.
- Error: a missing StyleSpec or empty photos folder fails fast with a clear message.
**Verification:** `python -m autohdr_v2v.pipeline --photos <shoot> --style styles/jt-ski-house.json
--out out.mp4` produces a finished video.

---

## Dependencies / Prerequisites

- Python ≥3.12 (already set). Add: `transformers`, `torch`, `opencv-python`, `numpy`, `pillow`,
  `google-genai`, `fal-client`, `librosa`, `requests`; system `ffmpeg`/`ffprobe`. (No MoviePy —
  assembly is ffmpeg-only.)
- `GOOGLE_API_KEY` and `FAL_KEY` in env, loaded from a `.env` excluded via `.gitignore`; ship a
  `.env.example` with placeholders. Add `.env` and the working/artifact dir to `.gitignore` before
  the first commit so keys and third-party-processed imagery never enter source control.
- A GPU is preferable for Depth Anything V2 Large; the Small variant runs acceptably on CPU for
  iteration.
- **Sprint-0 manual prerequisites (not code, but on the critical path):** transcribe the JT Visuals
  ski-house reel into `styles/jt-ski-house.json` (frame-accurate cut points, per-shot durations,
  movement types mapped onto the U2 vocabulary, song + beat-cut policy, grade intent), obtain the
  reel's song file, and — only after U7/U8 produce first real clips — grade a `.cube` LUT against a
  Kling reference frame (until then U9 runs on an identity LUT). Before locking the U2 vocabulary,
  confirm every move in the reel maps to a vocabulary entry. **Confirm at least one of the 12 test
  photoshoots covers ~80%+ of the StyleSpec's rooms distinctly** — otherwise gap-fill repetition will
  undermine the side-by-side regardless of render quality.

---

## Risks & Mitigations

- **Depth-warp doesn't clear the "pro, not AI" bar on complex rooms.** Mitigation: parallax caps,
  glass/wall handling (U7), and routing genuinely hard motions to I2V (U5/U8). Fallback: lean more
  shots toward I2V if depth-warp quality is insufficient.
- **I2V latency/cost or seam mismatch.** Mitigation: async jobs gathered before assembly; pre-render
  hero shots ahead of any live demo; the U9 LUT/normalize stage is the seam defense. Router fallback
  keeps the pipeline whole if I2V is unavailable.
- **Beat-grid vs shot-count mismatch.** Mitigation: explicit reconciliation in U11 (clamp to shot
  count); librosa late-beat offset applied in U10.
- **Depth model on flat walls / reflective surfaces.** Mitigation: variance check + synthetic
  gradient + masking in U7.
- **2.5D↔I2V seam is a motion-character gap, not just grade.** A blur/LUT cannot give depth-warp the
  organic, spatially-varying motion of I2V. Mitigation: sequence I2V shots in clusters (U11) so
  engine-character changes don't land at cuts; AE2's "motion character" claim is best-effort, not
  guaranteed. Accepted as known quality debt for the base case.
- **Room-mix mismatch on the test property.** A house with a very different room set than the ski
  house forces gap-fill repeats that read as a stretched photo set. Mitigation: verify test-data room
  coverage in sprint-0 (above); bound repeats (no shot used more than once where avoidable).
- **Data exposure to third parties.** Property photos go to the Gemini API, and graded start-frames
  are uploaded to a public fal.ai URL for Kling. Assumption for the base case: demo-only, non-client
  imagery, standard developer API terms (which may permit provider retention/training). Before any
  client-facing use: confirm API tier terms + data-processing addenda, delete fal uploads post-render,
  keep the debug/working dir local-only.
- **Song rights.** The reference reel's song is for the hackathon demo only; any distribution or
  commercial use needs a sync license. `StyleSpec.song_path` accepts a royalty-free substitute for
  non-demo runs.

---

## Scope Boundaries

### Deferred for later (from origin)
- Automated style capture (reverse-engineering a StyleSpec from a reel).
- Automated "is-this-AI?" critic/quality gate with regeneration.
- Content-addressed incremental render caching.
- Web-based revision editor.

### Outside this base case's identity (from origin)
- Style library / marketplace and style forking.
- Multi-style or per-property authoring at scale.

### Deferred to Follow-Up Work (plan-local)
- Abstracting Luma/Hailuo I2V backends behind the renderer interface (only Kling is built now).
- BeatNet/madmom downbeat detection (librosa cut grid is sufficient for v1).
- GPU/throughput optimization and caching of depth maps across re-runs.

---

## Open Questions

### Deferred to planning/implementation
- Exact depth-warp camera-path parameters per movement (tuned visually during U7).
- Whether room classification uses CLIP zero-shot or a Gemini vision call (decide in U3 by accuracy
  on the test shoots).
- Whether hero (I2V) shots are pre-rendered before a live demo or generated on the fly.

---

## Sources & Research

- Origin requirements: `docs/brainstorms/2026-06-18-photo-to-video-base-case-requirements.md`
- Ideation + landscape research: `docs/ideation/2026-06-18-photo-to-video-ideation.md`
- Spec: `auto_hdr_img_to_video.pdf`
- Implementation-guidance research (load-bearing for KTDs): Depth Anything V2 (`transformers`),
  3D Ken Burns / DIBR technique, Gemini `gemini-2.5-flash-image` via `google-genai`, fal.ai Kling
  image-to-video via `fal-client`, `librosa.beat.beat_track`, ffmpeg `xfade`/`lut3d` assembly and
  seam-matching. Key pitfalls carried into KTDs: relative-depth gamma compression, 2–5% parallax cap,
  disocclusion inpainting, mandatory `response_modalities`, public-URL upload for I2V, librosa
  −40ms beat offset, fps/aspect normalization before xfade.
