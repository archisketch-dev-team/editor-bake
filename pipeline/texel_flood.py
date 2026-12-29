"""Grow lightmap borders one texel at a time in place."""

import numpy as np


def grow_neighbours(values, known, iterations):
    """Average the four neighbours of newly reached texels, with wrapped edges."""
    height, width = known.shape
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for _ in range(iterations):
        adjacent = np.roll(known, 1, axis=0)
        adjacent |= np.roll(known, -1, axis=0)
        adjacent |= np.roll(known, 1, axis=1)
        adjacent |= np.roll(known, -1, axis=1)
        rows, cols = np.nonzero(adjacent & ~known)
        if not rows.size:
            break

        totals = np.zeros((rows.size, values.shape[2]), dtype=values.dtype)
        counts = np.zeros(rows.size, dtype=np.float32)
        for dy, dx in shifts:
            source_rows = (rows - dy) % height if dy else rows
            source_cols = (cols - dx) % width if dx else cols
            written = known[source_rows, source_cols]
            totals += values[source_rows, source_cols] * written[:, None]
            counts += written
        values[rows, cols] = totals / counts[:, None]
        known[rows, cols] = True
