import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
base_floor = importlib.import_module('base_floor')


def lum(c):
    return float(np.asarray(c) @ base_floor.LUMA)


def test_dark_fabric_texture_reaches_the_floor():
    # 해강 sofa: black fabric texture, mean 0.024 linear, brightest texels 0.028
    mean = [0.024, 0.0246, 0.0252]
    lifted = base_floor.lift([1, 1, 1], mean, top=0.0284)
    assert lum(np.multiply(lifted, mean)) == pytest.approx(base_floor.FLOOR, rel=1e-3)
    assert lifted[0] == lifted[1] == lifted[2]          # one gain: the pattern and the hue stay


def test_bright_colours_are_not_changed():
    assert base_floor.lift([1, 1, 1], [0.69, 0.49, 0.29], top=0.77) == [1, 1, 1]
    assert base_floor.lift([0.2, 0.3, 0.4]) == [0.2, 0.3, 0.4]


def test_dark_plain_colour_keeps_its_hue():
    lifted = base_floor.lift([0.03, 0.01, 0.01])
    assert lum(lifted) == pytest.approx(base_floor.FLOOR, rel=1e-3)
    assert lifted[0] / lifted[1] == pytest.approx(3.0, rel=1e-3)


def test_plain_black_becomes_floor_grey():
    assert base_floor.lift([0, 0, 0]) == [base_floor.FLOOR] * 3


def test_light_detail_on_a_dark_texture_does_not_burn_out():
    # mostly black texture with a white logo: the gain stops where the logo reaches 1
    lifted = base_floor.lift([1, 1, 1], [0.01, 0.01, 0.01], top=0.5)
    assert lifted == [2.0, 2.0, 2.0]


def test_plain_colour_never_goes_above_one():
    lifted = base_floor.lift([0.0, 0.0, 0.6])         # deep blue, luminance 0.043
    assert max(lifted) <= 1.0
