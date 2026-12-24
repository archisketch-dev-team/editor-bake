"""Bake quality knobs shared by space_lm.py / furn_lm.py (one place, env driven).

LM_PRESET = fast | balanced | quality (see PRESETS); single LM_* variables override it.
Without LM_PRESET and overrides nothing changes (old behaviour: adaptive off, the
scene's own bounces / clamp / light threshold, LM_SAMPLES / LM_SHADOW_SAMPLES /
LM_AO_SAMPLES as before).

Pass families:  light (DIFFUSE direct+indirect, light / light_b)
                direct (DIFFUSE direct: shadow, shadowns, *_b)
                ao (EMIT with AO node: aoedge / aoboth)
"""
import json
import os

# Filled from the measured sweep (sweep_report.json); see the report for the numbers.
PRESETS = {}
_P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bake_presets.json')
if os.path.exists(_P):
    PRESETS = json.load(open(_P))

FAMILY = {'light': 'light', 'light_b': 'light',
          'shadow': 'direct', 'shadowns': 'direct', 'shadow_b': 'direct', 'shadowns_b': 'direct',
          'aoedge': 'ao', 'aoboth': 'ao', 'ao': 'ao', 'ao_b': 'ao'}


def cfg():
    c = dict(PRESETS.get(os.environ.get('LM_PRESET', ''), {}))
    for k, env, cast in (('spp_light', 'LM_SPP_LIGHT', int), ('spp_direct', 'LM_SPP_DIRECT', int),
                         ('spp_ao', 'LM_SPP_AO', int), ('adaptive', 'LM_ADAPTIVE', int),
                         ('adaptive_threshold', 'LM_ADAPTIVE_THRESHOLD', float),
                         ('adaptive_min', 'LM_ADAPTIVE_MIN', int),
                         ('light_threshold', 'LM_LIGHT_THRESHOLD', float),
                         ('clamp_indirect', 'LM_CLAMP_INDIRECT', float),
                         ('diffuse_bounces', 'LM_DIFFUSE_BOUNCES', int), ('max_bounces', 'LM_MAX_BOUNCES', int),
                         ('glossy_bounces', 'LM_GLOSSY_BOUNCES', int),
                         ('transmission_bounces', 'LM_TRANSMISSION_BOUNCES', int),
                         ('blur_light', 'LM_BLUR_LIGHT', int), ('blur_shadow', 'LM_BLUR_SHADOW', int)):
        if os.environ.get(env) not in (None, ''):
            c[k] = cast(os.environ[env])
    return c


def apply(scene, report):
    """Scene-wide Cycles settings; call once after the bake scene is open."""
    c, cy = cfg(), scene.cycles
    if 'adaptive' in c:
        cy.use_adaptive_sampling = bool(c['adaptive'])
        cy.adaptive_threshold = c.get('adaptive_threshold', 0.01)
        cy.adaptive_min_samples = c.get('adaptive_min', 0)
    if 'light_threshold' in c:
        cy.light_sampling_threshold = c['light_threshold']
    if 'clamp_indirect' in c:
        cy.sample_clamp_indirect = c['clamp_indirect']
    for k in ('diffuse_bounces', 'max_bounces', 'glossy_bounces', 'transmission_bounces'):
        if k in c:
            setattr(cy, k, c[k])
    report['quality'] = {'preset': os.environ.get('LM_PRESET', ''), **c,
                         'scene': {k: getattr(cy, k) for k in ('use_adaptive_sampling', 'adaptive_threshold',
                                                               'adaptive_min_samples', 'light_sampling_threshold',
                                                               'sample_clamp_indirect', 'max_bounces',
                                                               'diffuse_bounces', 'glossy_bounces')}}


def spp(name, default):
    return cfg().get('spp_' + FAMILY.get(name, ''), default)


def only(names):
    o = os.environ.get('LM_ONLY_PASSES')
    return [n for n in names if n in o.split(',')] if o else list(names)


def denoise_on(name=''):
    """OIDN per pass. Not on AO: measured on the space (512-spp reference), raw AO at 12 spp
    had RMSE 0.005 and denoised 0.0084 (128 spp: 0.0015 vs 0.0068) - the AO node already
    traces 16 rays per sample, and OIDN only smeared it across UV island borders."""
    if os.environ.get('LM_NO_DENOISE', '0') == '1':
        return False
    if FAMILY.get(name) == 'ao' and os.environ.get('LM_DENOISE_AO', '0') != '1':
        return False
    return True
