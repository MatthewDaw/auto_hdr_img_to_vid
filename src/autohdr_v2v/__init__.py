"""AutoHDR photo-to-video pipeline (base case).

Reproduce a hand-authored video style (transcribed from a reference reel) on a
new property's photos. Smooth linear camera moves render via a deterministic
2.5D depth-warp engine; movements needing parallax-occlusion or organic motion
route to an image-to-video model.
"""

__version__ = "0.1.0"
