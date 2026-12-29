"""Base colour of a material whose colour socket is a node chain, not one plain texture.

Uploaded product finishes feed Base Color through Hue/Saturation, Mix (multiply / add / dodge / colour),
Color Ramp, Fresnel / Layer Weight and RGB nodes on top of one or two textures (Leather-Black-Patches,
Coloured-Fabric, Fabric-White on X9nDHZ04EEAD945E3324912, 2026-11-26). The web high mode reads only one
texture x a constant factor, so these exported the unused socket default (0.02-0.03) and showed black.

evaluate(socket) runs the chain on the texture pixels (at most TEX_MAX px) in scene linear and returns
  ('image', bpy image (sRGB, caller removes it), mapping) when a texture is involved,
  ('const', [r, g, b]) when the chain has no texture,
  None for anything it cannot evaluate (unsupported node, rotated or non-repeating mappings).
Textures with different mappings (x2 mask under a x3 fabric) are combined in UV space over the shortest
period they all repeat in (output mapping scale 1/P, at most 2 x TEX_MAX px).
View-dependent factors (Fresnel, Layer Weight) become their cosine-weighted hemisphere average.
Formulas follow Cycles svm_mix / svm_hsv / svm_fresnel.
"""
import bpy
import numpy as np

LUMA = np.array([.2126, .7152, .0722], np.float32)
_MU = ((np.arange(256) + .5) / 256).astype(np.float64)      # cos(view, normal), cosine weighted
_W = _MU / _MU.sum()


class Unsupported(Exception):
    pass


def srgb_to_linear(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def fresnel_dielectric_cos(cosi, eta):
    c = np.abs(cosi)
    g = eta * eta - 1 + c * c
    out = np.ones_like(c)
    ok = g > 0
    g = np.sqrt(np.where(ok, g, 0))
    a = (g - c) / (g + c)
    b = (c * (g + c) - 1) / (c * (g - c) + 1)
    return np.where(ok, .5 * a * a * (1 + b * b), out)


def fresnel_average(ior):
    return float((fresnel_dielectric_cos(_MU, max(ior, 1e-5)) * _W).sum())


def layer_weight_average(blend, output):
    if output == 'Fresnel':
        eta = max(1 - blend, 1e-5)
        return float((fresnel_dielectric_cos(_MU, 1 / eta) * _W).sum())
    facing = _MU
    if blend != .5:
        b = min(max(blend, 0), 1 - 1e-5)
        facing = facing ** (2 * b if b < .5 else .5 / (1 - b))
    return float(((1 - facing) * _W).sum())


def rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = np.max(rgb, -1)
    delta = v - np.min(rgb, -1)
    s = np.where(v != 0, delta / np.where(v != 0, v, 1), 0)
    d = np.where(delta != 0, delta, 1)
    rc, gc, bc = (v - r) / d, (v - g) / d, (v - b) / d
    h = np.where(r == v, bc - gc, np.where(g == v, 2 + rc - bc, 4 + gc - rc)) / 6
    h = np.where(s != 0, h % 1, 0)
    return np.stack([h, s, v], -1)


def hsv_to_rgb(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    h6 = (h % 1) * 6
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros(hsv.shape, hsv.dtype)
    for k, (a, b, c) in enumerate(table):
        m = i == k
        out[..., 0] = np.where(m, a, out[..., 0])
        out[..., 1] = np.where(m, b, out[..., 1])
        out[..., 2] = np.where(m, c, out[..., 2])
    return np.where((s == 0)[..., None], v[..., None], out)


def as_color(v):
    return np.repeat(v, 3, -1) if v.shape[-1] == 1 else v[..., :3]


def as_float(v):
    return (v[..., :3] @ LUMA)[..., None] if v.shape[-1] >= 3 else v


def mix_color(blend, t, a, b):
    """Cycles svm_mix for colour a, b and factor t (all broadcastable)."""
    if blend == 'MIX':
        return a * (1 - t) + b * t
    if blend == 'ADD':
        return a + t * b
    if blend == 'MULTIPLY':
        return a * (1 - t + t * b)
    if blend == 'SUBTRACT':
        return a - t * b
    if blend == 'SCREEN':
        return 1 - (1 - t + t * (1 - b)) * (1 - a)
    if blend == 'DIVIDE':
        return np.where(b != 0, (1 - t) * a + t * a / np.where(b != 0, b, 1), a)
    if blend == 'DIFFERENCE':
        return a * (1 - t) + np.abs(a - b) * t
    if blend == 'DARKEN':
        return a * (1 - t) + np.minimum(a, b) * t
    if blend == 'LIGHTEN':
        return a * (1 - t) + np.maximum(a, b) * t
    if blend == 'OVERLAY':
        return np.where(a < .5, a * (1 - t + 2 * t * b), 1 - (1 - t + 2 * t * (1 - b)) * (1 - a))
    if blend == 'DODGE':
        tmp = 1 - t * b
        q = a / np.where(tmp > 0, tmp, 1)
        return np.where(a != 0, np.where(tmp <= 0, 1, np.minimum(q, 1)), a)
    if blend == 'BURN':
        tmp = 1 - t + t * b
        q = 1 - (1 - a) / np.where(tmp > 0, tmp, 1)
        return np.where(tmp <= 0, 0, np.clip(q, 0, 1))
    if blend == 'LINEAR_LIGHT':
        return a + t * (2 * b - 1)
    if blend == 'SOFT_LIGHT':
        scr = 1 - (1 - b) * (1 - a)
        return (1 - t) * a + t * ((1 - a) * b * a + a * scr)
    if blend in ('HUE', 'SATURATION', 'VALUE', 'COLOR'):
        shape = np.broadcast(a, b, t).shape
        a, b, t = (np.broadcast_to(x, shape) for x in (a, b, t))
        ha, hb = rgb_to_hsv(a), rgb_to_hsv(b)
        hsv = ha.copy()
        if blend == 'HUE':
            ok = hb[..., 1] != 0
            hsv[..., 0] = np.where(ok, hb[..., 0], ha[..., 0])
        elif blend == 'SATURATION':
            ok = ha[..., 1] != 0
            hsv[..., 1] = np.where(ok, ha[..., 1] * (1 - t[..., 0]) + t[..., 0] * hb[..., 1], ha[..., 1])
            return hsv_to_rgb(hsv)
        elif blend == 'VALUE':
            hsv[..., 2] = ha[..., 2] * (1 - t[..., 0]) + t[..., 0] * hb[..., 2]
            return hsv_to_rgb(hsv)
        else:
            ok = hb[..., 1] != 0
            hsv[..., 0] = np.where(ok, hb[..., 0], ha[..., 0])
            hsv[..., 1] = np.where(ok, hb[..., 1], ha[..., 1])
        return np.where(ok[..., None], a * (1 - t) + hsv_to_rgb(hsv) * t, a)
    raise Unsupported(f'mix {blend}')


def _vector_mapping(node):
    """Mapping dict of an image node fed by UV (through reroutes / one POINT Mapping), else Unsupported."""
    s = node.inputs['Vector']
    mp = None
    while s.is_linked:
        n = s.links[0].from_node
        if n.type == 'REROUTE':
            s = n.inputs[0]
        elif n.type == 'MAPPING' and mp is None and n.vector_type == 'POINT' \
                and not any(n.inputs[k].is_linked for k in ('Location', 'Rotation', 'Scale')):
            mp = {k.lower(): [round(v, 6) for v in n.inputs[k].default_value] for k in ('Location', 'Rotation', 'Scale')}
            s = n.inputs['Vector']
        elif n.type == 'TEX_COORD' and s.links[0].from_socket.name == 'UV':
            break
        else:
            raise Unsupported('texture coordinates')
    if node.extension != 'REPEAT':
        raise Unsupported('texture extension')
    return mp


def _period(mappings):
    """UV period P (1..4) over which every mapping repeats a whole number of times, or None."""
    for mp in mappings:
        if mp and any(abs(r) > 1e-6 for r in mp['rotation']):
            return None
    scales = [(mp['scale'][0], mp['scale'][1]) if mp else (1.0, 1.0) for mp in mappings]
    for p in (1, 2, 3, 4):
        if all(abs(x * p - round(x * p)) < 1e-3 and abs(y * p - round(y * p)) < 1e-3 for x, y in scales):
            return p
    return None


def _images(sock, seen, out):
    for link in sock.links:
        n = link.from_node
        if n.as_pointer() in seen:
            continue
        seen.add(n.as_pointer())
        if n.type == 'TEX_IMAGE':
            out.append(n)
            continue
        for s in n.inputs:
            if s.is_linked:
                _images(s, seen, out)


class Evaluator:
    """texture mode: every texture has the same mapping -> the result is in texture space (keeps the mapping).
    uv mode: mappings differ (Velvet mask x2 under a fabric x3) -> the result is in UV space over a period P,
    each texture sampled with its own mapping (bilinear, repeat), and the output mapping is scale 1/P."""

    def __init__(self, socket, tex_max, *other_sockets):
        self.tex_max = tex_max
        self.memo = {}
        nodes = []
        seen = set()
        for s in (socket, *other_sockets):
            _images(s, seen, nodes)
        maps = [_vector_mapping(n) for n in nodes]
        self.size = None
        self.uv = None
        if not nodes:
            self.mapping = None
        elif all(m == maps[0] for m in maps):
            self.mapping = maps[0]
            if other_sockets:
                sizes = [n.image.size[:] for n in nodes if n.image and n.image.size[0]]
                if sizes:
                    w, h = np.max(sizes, axis=0)
                    scale = min(1, tex_max / max(w, h))
                    self.size = (max(1, int(w * scale)), max(1, int(h * scale)))
        else:
            p = _period(maps)
            if p is None:
                raise Unsupported('textures with different mappings')
            r = min(2 * tex_max, 2048)
            self.size = (r, r)
            g = (np.arange(r, dtype=np.float32) + .5) / r * p
            self.uv = np.meshgrid(g, g)          # u along columns, v along rows (bpy rows start at v = 0)
            self.mapping = {'location': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0], 'scale': [1 / p, 1 / p, 1.0]}

    def pixels(self, img, w, h):
        c = img.copy()
        if tuple(c.size) != (w, h):
            c.scale(w, h)
        px = np.empty(w * h * 4, np.float32)
        c.pixels.foreach_get(px)
        bpy.data.images.remove(c)
        img.buffers_free()
        return px.reshape(h, w, 4)

    def image(self, node, out_name):
        img = node.image
        if img is None or not img.size[0]:
            raise Unsupported('image missing')
        k = min(1.0, self.tex_max / max(img.size))
        tw, th = max(1, int(img.size[0] * k)), max(1, int(img.size[1] * k))
        if self.uv is None:
            if self.size is None:
                self.size = (tw, th)
            px = self.pixels(img, *self.size)
        else:
            tex = self.pixels(img, tw, th)
            mp = _vector_mapping(node) or {'location': [0, 0, 0], 'scale': [1, 1, 1]}
            x = (self.uv[0] * mp['scale'][0] + mp['location'][0]) % 1 * tw - .5
            y = (self.uv[1] * mp['scale'][1] + mp['location'][1]) % 1 * th - .5
            x0, y0 = np.floor(x), np.floor(y)
            fx, fy = (x - x0)[..., None], (y - y0)[..., None]
            x0, y0 = x0.astype(np.int64) % tw, y0.astype(np.int64) % th
            x1, y1 = (x0 + 1) % tw, (y0 + 1) % th
            px = ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
                  + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)
        rgb = px[..., :3]
        if not img.is_float and img.colorspace_settings.name == 'sRGB':
            rgb = srgb_to_linear(rgb)
        return px[..., 3:4] if out_name == 'Alpha' else rgb

    def socket(self, sock):
        if not sock.is_linked:
            v = sock.default_value
            v = np.array(list(v)[:3] if hasattr(v, '__len__') else [v], np.float32)
            return v.reshape(1, 1, -1)
        link = sock.links[0]
        return self.output(link.from_node, link.from_socket)

    def inp(self, node, *names):
        for n in names:
            s = next((s for s in node.inputs if s.enabled and (s.identifier == n or s.name == n)), None)
            if s is not None:
                return self.socket(s)
        raise Unsupported(f'{node.type} input {names}')

    def output(self, node, out):
        key = (node.as_pointer(), out.identifier)
        if key not in self.memo:
            self.memo[key] = self._output(node, out)
        return self.memo[key]

    def _output(self, node, out):
        t = node.type
        if t == 'REROUTE':
            return self.socket(node.inputs[0])
        if t == 'TEX_IMAGE':
            return self.image(node, out.name)
        if t == 'SEPRGB' or (t == 'SEPARATE_COLOR' and node.mode == 'RGB'):
            channel = list(node.outputs).index(out)
            if channel < 3:
                return as_color(self.socket(node.inputs[0]))[..., channel:channel + 1]
        if t == 'ATTRIBUTE':
            # The glTF importer multiplies a mesh COLOR_0 into Base Color (Attribute -> Mix MULTIPLY). The web
            # material has no vertex colour, so read it as white: the result is the material's own colour factor
            # (dev eP2KVvaCQby1g1DKysxBsw 2026-12-14, car COLOR_0 all 1.0, black plastic / chrome came out grey 0.8).
            return np.ones((1, 1, 3 if out.type == 'RGBA' else 1), np.float32)
        if t in ('RGB', 'VALUE'):
            v = out.default_value
            return np.array(list(v)[:3] if hasattr(v, '__len__') else [v], np.float32).reshape(1, 1, -1)
        if t == 'HUE_SAT':
            col = as_color(self.inp(node, 'Color'))
            hue, sat, val, fac = (as_float(self.inp(node, n)) for n in ('Hue', 'Saturation', 'Value', 'Fac'))
            hsv = rgb_to_hsv(np.broadcast_to(col, np.broadcast(col, hue).shape).copy())
            hsv[..., 0] = (hsv[..., 0] + hue[..., 0] + .5) % 1
            hsv[..., 1] = np.clip(hsv[..., 1] * sat[..., 0], 0, 1)
            hsv[..., 2] = hsv[..., 2] * val[..., 0]
            return np.maximum(fac * hsv_to_rgb(hsv) + (1 - fac) * col, 0)
        if t == 'MIX':
            if node.data_type == 'FLOAT':
                f = self.inp(node, 'Factor_Float')
                f = np.clip(f, 0, 1) if node.clamp_factor else f
                a, b = self.inp(node, 'A_Float'), self.inp(node, 'B_Float')
                return a * (1 - f) + b * f
            if node.data_type != 'RGBA':
                raise Unsupported(f'mix {node.data_type}')
            if node.factor_mode == 'NON_UNIFORM':
                f = as_color(self.inp(node, 'Factor_Vector'))
            else:
                f = as_float(self.inp(node, 'Factor_Float'))
            f = np.clip(f, 0, 1) if node.clamp_factor else f
            r = mix_color(node.blend_type, f, as_color(self.inp(node, 'A_Color')), as_color(self.inp(node, 'B_Color')))
            return np.clip(r, 0, 1) if node.clamp_result else r
        if t == 'MIX_RGB':
            f = np.clip(as_float(self.inp(node, 'Fac')), 0, 1)
            r = mix_color(node.blend_type, f, as_color(self.inp(node, 'Color1')), as_color(self.inp(node, 'Color2')))
            return np.clip(r, 0, 1) if node.use_clamp else r
        if t == 'VALTORGB':
            fac = np.clip(as_float(self.inp(node, 'Fac')), 0, 1)
            xs = np.linspace(0, 1, 1024)
            lut = np.array([node.color_ramp.evaluate(float(x)) for x in xs], np.float32)
            if out.name == 'Alpha':
                return np.interp(fac, xs, lut[:, 3]).astype(np.float32)
            return np.concatenate([np.interp(fac, xs, lut[:, c]) for c in range(3)], -1).astype(np.float32)
        if t == 'FRESNEL':
            if node.inputs['IOR'].is_linked or node.inputs['Normal'].is_linked:
                raise Unsupported('fresnel inputs')
            return np.full((1, 1, 1), fresnel_average(node.inputs['IOR'].default_value), np.float32)
        if t == 'LAYER_WEIGHT':
            if node.inputs['Blend'].is_linked or node.inputs['Normal'].is_linked:
                raise Unsupported('layer weight inputs')
            return np.full((1, 1, 1), layer_weight_average(node.inputs['Blend'].default_value, out.name), np.float32)
        if t == 'RGBTOBW':
            return as_float(as_color(self.inp(node, 'Color')))
        if t == 'INVERT':
            fac, col = as_float(self.inp(node, 'Fac')), as_color(self.inp(node, 'Color'))
            return col * (1 - fac) + (1 - col) * fac
        if t == 'GAMMA':
            col, g = as_color(self.inp(node, 'Color')), as_float(self.inp(node, 'Gamma'))
            return np.where(col > 0, np.power(np.maximum(col, 0), g), col)
        if t == 'BRIGHTCONTRAST':
            col = as_color(self.inp(node, 'Color'))
            bright, contrast = as_float(self.inp(node, 'Bright')), as_float(self.inp(node, 'Contrast'))
            return np.maximum((1 + contrast) * col + bright - contrast * .5, 0)
        if t == 'MATH':
            a, b = as_float(self.inp(node, 'Value')), as_float(self.socket(node.inputs[1]))
            ops = {'ADD': lambda: a + b, 'SUBTRACT': lambda: a - b, 'MULTIPLY': lambda: a * b,
                   'DIVIDE': lambda: np.where(b != 0, a / np.where(b != 0, b, 1), 0),
                   'POWER': lambda: np.where(a > 0, np.power(np.maximum(a, 0), b), 0),
                   'MINIMUM': lambda: np.minimum(a, b), 'MAXIMUM': lambda: np.maximum(a, b)}
            if node.operation not in ops:
                raise Unsupported(f'math {node.operation}')
            r = ops[node.operation]()
            return np.clip(r, 0, 1) if node.use_clamp else r
        raise Unsupported(t)


def metallic_roughness(rough, metal, name, tex_max):
    """Pack scalar inputs in the viewer's data texture, including their channel selection and factors."""
    ev = Evaluator(rough, tex_max, metal)
    r, m = (np.clip(as_float(ev.socket(s)), 0, 1) for s in (rough, metal))
    if ev.size is None:
        return float(r.item()), float(m.item()), None, None
    w, h = ev.size
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., 1:2], rgba[..., 2:3] = r, m
    img = bpy.data.images.new(f'{name}__metallic_roughness', w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return .5, 0., img, ev.mapping


def evaluate(socket, name, tex_max):
    try:
        ev = Evaluator(socket, tex_max)
        col = as_color(ev.socket(socket)).astype(np.float32)
    except Unsupported as e:
        print(f'[color_eval] {name}: not evaluated ({e})')
        return None
    if ev.size is None:
        return 'const', [round(float(x), 4) for x in np.clip(col.reshape(-1, 3)[0], 0, 1)]
    w, h = ev.size
    col = np.broadcast_to(col, (h, w, 3))
    rgba = np.concatenate([linear_to_srgb(col), np.ones((h, w, 1), np.float32)], -1).astype(np.float32)
    img = bpy.data.images.new(f'{name}__basecolor', w, h, alpha=True)
    img.colorspace_settings.name = 'sRGB'
    img.pixels.foreach_set(rgba.ravel())
    img.pack()      # a generated image without packed data comes back black from img.copy() (save_tex)
    print(f'[color_eval] {name}: evaluated {w}x{h}, mean sRGB {np.round(rgba[..., :3].mean((0, 1)), 3).tolist()}')
    return 'image', img, ev.mapping
