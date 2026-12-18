"""Floor for too-dark furniture base colours (web high mode).

The viewer shows base colour x the Combined light (baked on white materials). A base colour far below a real
black fabric made the whole piece a flat black shape: 해강 2026-12-05, a black fabric sofa (texture mean 0.024
linear) and its chairs showed neither the fabric nor any shading.

lift() raises the material's colour factor so the mean base colour reaches FLOOR (linear luminance). The hue
and, for a texture, its pattern stay (one gain for the whole material, the uploaded texture is not edited).
Colours at or above FLOOR are not changed.
"""
import numpy as np

FLOOR = 0.05                  # linear luminance: a real black fabric is about 0.04-0.05
MAX_GAIN = 20.0
LUMA = np.array([.2126, .7152, .0722])


def lift(factor, mean=None, top=None, floor=FLOOR):
    """Colour factor raised to the floor (a new list), or the factor itself when it is bright enough.

    mean: the texture's mean linear RGB (None: a plain colour, the factor is the colour)
    top:  the texture's bright end (99th percentile of its largest channel, linear); the gain keeps it <= 1
          so a light logo or stitch on a dark texture does not burn out."""
    f = np.asarray(factor, np.float64)
    colour = f * (np.asarray(mean, np.float64) if mean is not None else 1.0)
    y = float(colour @ LUMA)
    if floor <= 0 or y >= floor:
        return list(factor)
    if mean is None and y <= 1e-6:
        return [floor] * 3                     # plain black: neutral grey at the floor
    gain = floor / max(y, 1e-6)
    peak = float(f.max()) * (top if top is not None and mean is not None else 1.0)
    gain = min(gain, MAX_GAIN, 1.0 / peak if peak > 1e-6 else MAX_GAIN)
    if gain <= 1.0:
        return list(factor)
    return [round(float(x) * gain, 4) for x in f]
