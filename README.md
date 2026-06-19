# AutoHDR — Automated Photo-to-Video

Reproduce a professional real-estate videographer's **style** on a new property's
photos. A creator's reel is transcribed once into a portable `StyleSpec`
(camera movements, shot order, durations, song, grade). The pipeline then replays
that style on any property's photoshoot — fully automated, no human in the loop —
emitting a finished, beat-synced, graded video.

Smooth linear camera moves render deterministically via a **2.5D depth-warp**
engine (no generative drift); movements needing genuine parallax-occlusion or
organic motion (orbit, reveal) route to an **image-to-video** model.

## Pipeline

```
photos + StyleSpec
  -> classify (room type)        # Gemini vision
  -> slot photos onto shots      # by room type, gap-fill, never empty
  -> grade each frame            # Gemini 2.5 Flash Image (cinematic editorial look)
  -> render each shot            # router: depth-warp (2.5D) | Kling I2V (hero shots)
  -> seam-match                  # normalize fps/aspect, LUT, motion-blur
  -> beat grid                   # librosa tempo/beat detection
  -> assemble                    # cut to beats, motion-matched transitions, mux song
  -> final .mp4
```

The `StyleSpec` is the spine: capture writes it, generation consumes it, assembly
renders it. Each movement declares its render engine; the router falls back to
depth-warp when I2V is unavailable, so the pipeline always produces a complete video.

## Layout

```
src/autohdr_v2v/
  stylespec.py      # StyleSpec schema + validating loader
  movements.py      # movement vocabulary -> render-engine mapping
  classify.py       # room/subject classifier (Gemini vision)
  slotting.py       # map photos onto ordered shots, gap-fill
  grade.py          # cinematic grading (Gemini 2.5 Flash Image)
  render/
    base.py         # Renderer protocol + movement router (+ I2V fallback)
    depth_warp.py   # deterministic 2.5D depth-warp engine (Depth Anything V2)
    i2v_fal.py      # fal.ai / Kling image-to-video hero shots
  seam.py           # normalize + LUT + motion-blur (ffmpeg)
  beatgrid.py       # librosa beat grid
  assemble.py       # trim, transitions, concat, audio mux (ffmpeg)
  pipeline.py       # end-to-end orchestrator + CLI
tests/              # 112 tests; heavy deps mocked (no GPU/keys needed to run)
styles/             # example StyleSpecs (jt-ski-house.json, smoke.json)
docs/               # brainstorm requirements, plan, ideation
```

## Setup

```bash
uv pip install -e .          # transformers, torch, opencv, librosa, google-genai, fal-client
# system ffmpeg/ffprobe required (or point the modules at a bundled binary)
```

Environment (`.env`, gitignored):

```
GOOGLE_API_KEY=...   # Gemini (classify + grade) — requires a billed project for image output
FAL_KEY=...          # fal.ai / Kling (I2V hero shots) — requires account credits
```

Depth Anything V2 downloads from HuggingFace on first use (no key).

## Usage

```bash
autohdr-v2v --photos path/to/photoshoot --style styles/jt-ski-house.json \
            --out reel.mp4 --crossfade 0.4
# --no-i2v   depth-warp only (no image-to-video, no FAL_KEY needed)
# --lut x.cube   grade-matching LUT for the depth-warp/I2V seam
```

## Authoring a StyleSpec

A `StyleSpec` is hand-authored by transcribing a reference reel: shot order, each
shot's room type + movement (from the vocabulary in `movements.py`) + duration,
the song, and a grade-reference image. See `styles/jt-ski-house.json`.

> Note: the example `jt-ski-house.json` references a song and grade frame derived
> from a copyrighted reel — those are not committed. Supply your own beat-clear
> track and a grade-reference frame for non-demo runs.

## Notes & limits

- Thin foreground structures (furniture legs) on **lateral** moves can shear in
  2.5D — prefer **axial** moves (dolly/push) for such shots, or route to I2V.
- Beat detection works best on tracks with a clear pulse.
- The reference-style match is evaluated by a forced-choice human eval
  (does the output read as the same videographer's style?).
```
