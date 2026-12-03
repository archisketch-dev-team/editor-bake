"""Remove bright bleed near furniture lightmap island borders."""
import numpy as np
from scipy.ndimage import distance_transform_cdt


def repair_bright_rims(rgb, ids):
    """Replace isolated bright rims with nearby interior light from the same island."""
    height, width = ids.shape
    inside = np.zeros_like(ids, dtype=bool)
    center = ids[1:-1, 1:-1]
    inside[1:-1, 1:-1] = ((center >= 0) & (center == ids[:-2, 1:-1])
                           & (center == ids[2:, 1:-1]) & (center == ids[1:-1, :-2])
                           & (center == ids[1:-1, 2:]))
    # A 16-texel interior starts past the Cycles bake margin and near-edge blur.
    core = distance_transform_cdt(inside, metric='taxicab') >= 16
    if not core.any():
        return 0
    rim = (ids >= 0) & ~core
    next_to_rim = np.zeros_like(core)
    next_to_rim[:, 1:] |= rim[:, :-1]
    next_to_rim[:, :-1] |= rim[:, 1:]
    next_to_rim[1:, :] |= rim[:-1, :]
    next_to_rim[:-1, :] |= rim[1:, :]
    frontier = np.flatnonzero(core & next_to_rim)
    labels = ids.ravel()
    source = np.full(labels.size, -1, dtype=np.int32)
    source[core.ravel()] = np.flatnonzero(core)
    values = rgb.reshape(-1, 3)
    offsets = np.array([-1, 1, -width, width], dtype=np.intp)
    luminance = np.array([.2126, .7152, .0722], dtype=np.float32)
    repaired = 0
    # Follow each island in four directions, stopping before the opposite side of narrow parts.
    for _ in range(24):
        if not frontier.size:
            break
        neighbours = frontier[:, None] + offsets
        valid = (neighbours >= 0) & (neighbours < height * width)
        valid[:, 0] &= frontier % width != 0
        valid[:, 1] &= frontier % width != width - 1
        rows, directions = np.nonzero(valid)
        targets = neighbours[rows, directions]
        parents = frontier[rows]
        keep = (labels[targets] == labels[parents]) & (source[targets] == -1)
        targets, parents = targets[keep], parents[keep]
        _, first = np.unique(targets, return_index=True)
        first.sort()
        frontier = targets[first]
        source[frontier] = source[parents[first]]
        ref = values[source[frontier]]
        current = values[frontier]
        ratio = (current @ luminance) / np.maximum(ref @ luminance, .025)
        # Preserve ordinary illumination and dark seams. Blend only strong bright outliers.
        select = np.isfinite(ratio) & (ratio > 3.0)
        weight = np.minimum((ratio[select] - 3.0) / .4, 1.0)[:, None]
        values[frontier[select]] = (1 - weight) * current[select] + weight * ref[select]
        repaired += int(select.sum())
    return repaired
