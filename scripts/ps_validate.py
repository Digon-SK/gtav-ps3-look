"""Render a pass (VS+PS) and its PC original on the real D3D11 device with identical
constants, textures and vertices, and summarise each render target, to catch catastrophic
ports (black, NaN/Inf, wildly different brightness). PS3 and PC shading legitimately
differ, so only gross differences are meaningful.

render(vs_blob, ps_blob, pc_vs_blob, pc_ps_blob) -> list of per-target (mean_rgb, mean_a, bad)
"""
import ctypes
import math
import struct

import dxbc
import vs_validate as V

W = H = 16
FMT_RGBA16F = 10
FMT_RGBA8 = 28
BIND_SRV, BIND_RT = 0x8, 0x20


class Tex2DDesc(ctypes.Structure):
    _fields_ = [("Width", ctypes.c_uint), ("Height", ctypes.c_uint), ("MipLevels", ctypes.c_uint),
                ("ArraySize", ctypes.c_uint), ("Format", ctypes.c_uint), ("SampleCount", ctypes.c_uint),
                ("SampleQuality", ctypes.c_uint), ("Usage", ctypes.c_uint), ("BindFlags", ctypes.c_uint),
                ("CPUAccessFlags", ctypes.c_uint), ("MiscFlags", ctypes.c_uint)]


class SamplerDesc(ctypes.Structure):
    _fields_ = [("Filter", ctypes.c_uint), ("AddressU", ctypes.c_uint), ("AddressV", ctypes.c_uint),
                ("AddressW", ctypes.c_uint), ("MipLODBias", ctypes.c_float), ("MaxAnisotropy", ctypes.c_uint),
                ("ComparisonFunc", ctypes.c_uint), ("BorderColor", ctypes.c_float * 4),
                ("MinLOD", ctypes.c_float), ("MaxLOD", ctypes.c_float)]


class Viewport(ctypes.Structure):
    _fields_ = [("TopLeftX", ctypes.c_float), ("TopLeftY", ctypes.c_float), ("Width", ctypes.c_float),
                ("Height", ctypes.c_float), ("MinDepth", ctypes.c_float), ("MaxDepth", ctypes.c_float)]


_cache = {}


def _tex(fmt, data=None, rt=False, usage=0, cpu=0, bind=None):
    dev, _ = V._init()
    d = Tex2DDesc(W, H, 1, 1, fmt, 1, 0, usage, BIND_RT if rt else (bind if bind is not None else BIND_SRV),
                  cpu, 0)
    out = ctypes.c_void_p()
    if data is not None:
        raw = ctypes.create_string_buffer(data, len(data))
        sd = V.SubData(ctypes.cast(raw, ctypes.c_void_p), len(data) // H, 0)
        hr = V._vt(dev, 5, ctypes.POINTER(Tex2DDesc), ctypes.POINTER(V.SubData),
                   ctypes.POINTER(ctypes.c_void_p))(dev, ctypes.byref(d), ctypes.byref(sd), ctypes.byref(out))
    else:
        hr = V._vt(dev, 5, ctypes.POINTER(Tex2DDesc), ctypes.c_void_p,
                   ctypes.POINTER(ctypes.c_void_p))(dev, ctypes.byref(d), None, ctypes.byref(out))
    if hr < 0:
        raise OSError(f"CreateTexture2D 0x{hr & 0xFFFFFFFF:08X}")
    return out.value


def _view(idx, res):
    dev, _ = V._init()
    out = ctypes.c_void_p()
    if V._vt(dev, idx, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
            dev, res, None, ctypes.byref(out)) < 0:
        raise OSError("Create view")
    return out.value


def _shared():
    if not _cache:
        dev, _ = V._init()
        grey = bytes([128, 128, 128, 160]) * (W * H)
        t = _tex(FMT_RGBA8, grey)
        _cache["srv"] = _view(7, t)
        for name, cmp_ in (("samp", 0), ("cmp", 1)):
            sd = SamplerDesc(0x15 if not cmp_ else 0x95, 3, 3, 3, 0.0, 1, 4 if cmp_ else 0,
                             (ctypes.c_float * 4)(0, 0, 0, 0), 0.0, 3.4e38)
            out = ctypes.c_void_p()
            if V._vt(dev, 23, ctypes.POINTER(SamplerDesc), ctypes.POINTER(ctypes.c_void_p))(
                    dev, ctypes.byref(sd), ctypes.byref(out)) < 0:
                raise OSError("CreateSamplerState")
            _cache[name] = out.value
    return _cache


# values meaning "a normal, fully visible object" (0.5 would mean half faded)
# material parameter defaults of the effect being checked (name -> raw u32 list),
# set with set_material_defaults(); the engine uses these unless a drawable overrides them
MATERIAL_DEFAULTS = {}


def set_material_defaults(fx):
    MATERIAL_DEFAULTS.clear()
    for v in list(getattr(fx, "vars1", []) or []) + list(getattr(fx, "vars2", []) or []):
        if v.values:
            MATERIAL_DEFAULTS[v.name] = list(v.values)


NEUTRAL = {"globalFade": (1.0, 1.0, 1.0, 1.0)}
# single components with the value they have for an ordinary, fully visible entity
# (globalScalars.x = entity fade/alpha)
NEUTRAL_COMPONENTS = {"globalScalars": {0: 1.0}}


VARIED_ATTRS = False
RANDOM_SALT = 0
RANDOM_CB = None     # random.Random -> fill floats with random values instead of 0.5


def _cb_data(cb):
    """Plausible constants: matrices identity, everything else 0.5 (or random)."""
    n = (cb.size + 15) // 16 * 4
    if RANDOM_CB is not None:
        r = __import__("random").Random(__import__("zlib").crc32(cb.name.encode()) ^ RANDOM_SALT)
        buf = bytearray(b"".join(struct.pack("<f", r.uniform(0.05, 1.0)) for _ in range(n)))
    else:
        buf = bytearray(struct.pack("<f", 0.5) * n)
    for v in cb.vars:
        if v.cls in (2, 3):
            n = max(v.elements, 1)
            regs = (v.rows if v.cls == 2 else v.cols)
            for e in range(n):
                for r in range(regs):
                    o = v.offset + (e * regs + r) * 16
                    if o + 16 <= len(buf):
                        buf[o:o + 16] = struct.pack("<4f", *[1.0 if r == k else 0.0 for k in range(4)])
        elif v.name in NEUTRAL:
            vals = NEUTRAL[v.name]
            buf[v.offset:v.offset + 4 * len(vals)] = struct.pack(f"<{len(vals)}f", *vals)
        elif v.name in MATERIAL_DEFAULTS:
            # the value the game actually uses for this material parameter
            raw = MATERIAL_DEFAULTS[v.name]
            k = min(len(raw), max(0, (len(buf) - v.offset) // 4), v.size // 4)
            buf[v.offset:v.offset + 4 * k] = b"".join(struct.pack("<I", u) for u in raw[:k])
        elif v.vtype in (2, 19, 1):                 # int / uint / bool -> 1
            for k in range(0, v.size, 4):
                if v.offset + k + 4 <= len(buf):
                    buf[v.offset + k:v.offset + k + 4] = struct.pack("<I", 1)
    for v in cb.vars:
        for comp, val in NEUTRAL_COMPONENTS.get(v.name, {}).items():
            o = v.offset + 4 * comp
            if o + 4 <= len(buf):
                buf[o:o + 4] = struct.pack("<f", val)
    return bytes(buf)


def _draw(vs_blob, ps_blob, layout, vb, cbs_vs, cbs_ps, n_rt):
    dev, ctx = V._init()
    sh = _shared()
    held = []
    try:
        vs, ps = ctypes.c_void_p(), ctypes.c_void_p()
        if V._vt(dev, 12, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
                dev, vs_blob, len(vs_blob), None, ctypes.byref(vs)) < 0:
            raise OSError("CreateVertexShader")
        held.append(vs.value)
        if V._vt(dev, 15, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
                dev, ps_blob, len(ps_blob), None, ctypes.byref(ps)) < 0:
            raise OSError("CreatePixelShader")
        held.append(ps.value)
        il = ctypes.c_void_p()
        arr = (V.InputElem * len(layout))(*layout)
        if V._vt(dev, 11, ctypes.POINTER(V.InputElem), ctypes.c_uint, ctypes.c_char_p, ctypes.c_size_t,
                 ctypes.POINTER(ctypes.c_void_p))(dev, arr, len(layout), vs_blob, len(vs_blob),
                                                  ctypes.byref(il)) < 0:
            raise OSError("CreateInputLayout")
        held.append(il.value)
        rts, rtvs, stgs = [], [], []
        for _ in range(n_rt):
            t = _tex(FMT_RGBA16F, rt=True)
            rts.append(t)
            rtvs.append(_view(9, t))
            stgs.append(_tex(FMT_RGBA16F, usage=3, cpu=0x20000, bind=0))
        held += rts + rtvs + stgs
        clear = (ctypes.c_float * 4)(0, 0, 0, 0)
        for r in rtvs:
            V._vt(ctx, 50, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), res=None)(ctx, r, clear)
        rarr = (ctypes.c_void_p * n_rt)(*rtvs)
        V._vt(ctx, 33, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, res=None)(
            ctx, n_rt, rarr, None)
        vp = Viewport(0, 0, W, H, 0, 1)
        V._vt(ctx, 44, ctypes.c_uint, ctypes.POINTER(Viewport), res=None)(ctx, 1, ctypes.byref(vp))
        V._vt(ctx, 17, ctypes.c_void_p, res=None)(ctx, il.value)
        vbp = ctypes.c_void_p(vb)
        st, off = ctypes.c_uint(16 * len(layout)), ctypes.c_uint(0)
        V._vt(ctx, 18, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p),
              ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), res=None)(
            ctx, 0, 1, ctypes.byref(vbp), ctypes.byref(st), ctypes.byref(off))
        V._vt(ctx, 24, ctypes.c_uint, res=None)(ctx, 4)              # triangle list
        for setter, cbs in ((7, cbs_vs), (16, cbs_ps)):
            for slot, b in cbs.items():
                p = ctypes.c_void_p(b)
                V._vt(ctx, setter, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), res=None)(
                    ctx, slot, 1, ctypes.byref(p))
        srvs = (ctypes.c_void_p * 16)(*[_slot_srvs.get(i, sh["srv"]) for i in range(16)])
        for setter in (8, 25):                                       # PS / VS resources
            V._vt(ctx, setter, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), res=None)(
                ctx, 0, 16, srvs)
        samps = (ctypes.c_void_p * 16)(*([sh["samp"]] * 16))
        for setter in (10, 26):
            V._vt(ctx, setter, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), res=None)(
                ctx, 0, 16, samps)
        refl = dxbc.parse(ps_blob)
        for b in refl.bindings:
            if b.type == "sampler" and b.flags & 2:
                p = ctypes.c_void_p(sh["cmp"])
                V._vt(ctx, 10, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), res=None)(
                    ctx, b.slot, 1, ctypes.byref(p))
        V._vt(ctx, 11, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, vs.value, None, 0)
        V._vt(ctx, 9, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, ps.value, None, 0)
        V._vt(ctx, 23, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, None, None, 0)
        V._vt(ctx, 13, ctypes.c_uint, ctypes.c_uint, res=None)(ctx, 3, 0)
        out = []
        for t, s in zip(rts, stgs):
            V._vt(ctx, 47, ctypes.c_void_p, ctypes.c_void_p, res=None)(ctx, s, t)
            m = V.Mapped()
            if V._vt(ctx, 14, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                     ctypes.POINTER(V.Mapped))(ctx, s, 0, 1, 0, ctypes.byref(m)) < 0:
                raise OSError("Map")
            px = []
            for y in range(H):
                row = ctypes.string_at(m.pData + y * m.RowPitch, W * 8)
                px += [struct.unpack_from("<4e", row, 8 * x) for x in range(W)]
            V._vt(ctx, 15, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, s, 0)
            out.append(px)
        nul = (ctypes.c_void_p * 8)()
        V._vt(ctx, 33, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, res=None)(
            ctx, 8, nul, None)
        return out
    finally:
        for p in held:
            V._release(p)


def _summary(px):
    vals = [p for p in px if any(c != 0 for c in p)]
    bad = sum(1 for p in px for c in p if c != c or abs(c) == math.inf)
    if not vals:
        return (0.0, 0.0, bad, 0)
    rgb = sum(sum(abs(c) for c in p[:3]) / 3 for p in vals if all(c == c for c in p)) / len(vals)
    a = sum(abs(p[3]) for p in vals if p[3] == p[3]) / len(vals)
    return (rgb, a, bad, len(vals))


def compare(pc_vs, pc_ps, new_vs, new_ps):
    """Per render target: (pc_summary, new_summary)."""
    return [(_summary(x), _summary(y)) for x, y in _compare_raw(pc_vs, pc_ps, new_vs, new_ps)]


def _compare_raw(pc_vs, pc_ps, new_vs, new_ps):
    refl = dxbc.parse(pc_vs)
    layout = []
    for e in refl.inputs:
        if e.semantic.upper().startswith("SV_"):
            continue
        layout.append(V.InputElem(e.semantic.encode(), e.index, V.DXGI_R32G32B32A32_FLOAT, 0,
                                  16 * len(layout), 0, 0))
    if not layout:
        raise OSError("no vertex inputs")
    tri = [(-0.9, -0.9), (-0.9, 3.0), (3.0, -0.9)]
    verts = []
    for x, y in tri:
        for e in layout:
            n = e.SemanticName.upper()
            if n == b"POSITION":
                verts.append(struct.pack("<4f", x, y, 0.5, 1.0))
            elif n == b"NORMAL":
                verts.append(struct.pack("<4f", 0.0, 0.0, 1.0, 0.0))
            elif n == b"BLENDWEIGHT":
                verts.append(struct.pack("<4f", 1.0, 0.0, 0.0, 0.0))
            elif n == b"BLENDINDICES":
                verts.append(struct.pack("<4f", 0.0, 0.0, 0.0, 0.0))
            elif VARIED_ATTRS:
                # distinct values per channel and vertex so channel mix-ups show up
                k = len(verts)
                verts.append(struct.pack("<4f", *[0.1 + 0.8 * (((k * 7 + c * 3) % 11) / 10.0) for c in range(4)]))
            else:
                verts.append(struct.pack("<4f", 0.5, 0.5, 0.5, 1.0))
    vb = V._buffer(len(b"".join(verts)), V.BIND_VB, data=b"".join(verts))
    n_rt = max(1, len([o for o in dxbc.parse(pc_ps).outputs if o.semantic.upper() == "SV_TARGET"]))
    bufs = []
    try:
        def cbs(blob):
            out = {}
            for cb in dxbc.parse(blob).cbuffers:
                b = V._buffer(max(16, cb.size), V.BIND_CB, data=_cb_data(cb))
                bufs.append(b)
                out[cb.slot] = b
            return out
        def cbs_as(blob, ref):
            # the engine fills each slot with the PC program's layout: give the new
            # program the same contents per slot (sized for whichever is larger)
            refd = {cb.slot: cb for cb in dxbc.parse(ref).cbuffers}
            out = {}
            for cb in dxbc.parse(blob).cbuffers:
                src = refd.get(cb.slot, cb)
                size = max(16, cb.size, src.size)
                data = _cb_data(src)
                b = V._buffer(size, V.BIND_CB, data=data + bytes(max(0, size - len(data))))
                bufs.append(b)
                out[cb.slot] = b
            return out
        a = _draw(pc_vs, pc_ps, layout, vb, cbs(pc_vs), cbs(pc_ps), n_rt)
        b = _draw(new_vs, new_ps, layout, vb, cbs_as(new_vs, pc_vs), cbs_as(new_ps, pc_ps), n_rt)
    finally:
        V._release(vb)
        for x in bufs:
            V._release(x)
    return list(zip(a, b))


def verdict(res):
    """None when plausible, else a reason."""
    for i, ((prgb, pa, pbad, pn), (nrgb, na, nbad, nn)) in enumerate(res):
        if nbad and not pbad:
            return f"target {i}: NaN/Inf"
        if prgb > 0.02 and nrgb < prgb / 8:
            return f"target {i}: much darker than PC ({nrgb:.3g} vs {prgb:.3g})"
        if nrgb > 0.02 and nrgb > 8 * max(prgb, 0.02):
            return f"target {i}: much brighter than PC ({nrgb:.3g} vs {prgb:.3g})"
        if pn and not nn:
            return f"target {i}: draws nothing"
    return None


# ---------------------------------------------------------------- varied inputs --
FMT_R32F, FMT_RG8UI = 41, 50


def _varied_srvs(ps_blob, seed):
    """One random texture per PC pixel-shader texture slot, typed like the PC binding:
    uint -> stencil-like bits, *depth* -> float depth, else RGBA8 noise."""
    import random
    rnd = random.Random(seed)
    out = {}
    for b in dxbc.parse(ps_blob).bindings:
        if b.type != "texture" or b.dim != "Texture2D":
            continue
        if b.ret == 4:
            data = b"".join(bytes([0, rnd.choice((0, 8, 0x80, 0x88, 3, 0x40))]) for _ in range(W * H))
            t = _tex(FMT_RG8UI, data)
        elif "depth" in b.name.lower():
            data = b"".join(struct.pack("<f", rnd.uniform(0.0005, 0.999)) for _ in range(W * H))
            t = _tex(FMT_R32F, data)
        else:
            data = bytes(rnd.randrange(256) for _ in range(W * H * 4))
            t = _tex(FMT_RGBA8, data)
        out[b.slot] = (t, _view(7, t))
    return out


def compare_pixels(pc_vs, pc_ps, new_vs, new_ps, seed=3):
    """Per-pixel comparison with varied textures. Returns per target
    (max_abs_diff, mean_abs_diff, pc_mean, fraction of pixels off by > 10% of pc range)."""
    dev, ctx = V._init()
    srvs = _varied_srvs(pc_ps, seed)
    old = _cache.get("srv")
    try:
        _shared()
        base = _cache["srv"]
        # bind per-slot textures by temporarily replacing the shared view per slot
        global _slot_srvs
        _slot_srvs = {s: v for s, (_t, v) in srvs.items()}
        res = _compare_raw(pc_vs, pc_ps, new_vs, new_ps)
    finally:
        _slot_srvs = {}
        for t, v in srvs.values():
            V._release(v)
            V._release(t)
    out = []
    for a, b in res:
        diffs = [abs(x - y) for pa, pb in zip(a, b) for x, y in zip(pa[:3], pb[:3]) if x == x and y == y]
        pcv = [abs(x) for pa in a for x in pa[:3] if x == x]
        rng = max(pcv) if pcv else 0
        bad = sum(1 for d in diffs if d > 0.1 * max(rng, 1e-3)) / max(1, len(diffs))
        out.append((max(diffs) if diffs else 0, sum(diffs) / max(1, len(diffs)),
                    sum(pcv) / max(1, len(pcv)), bad))
    return out


_slot_srvs = {}


PIXEL_TEX = ("GBuffer", "Deferred", "HDR", "Bloom")


def needs_pixel_check(pc_ps):
    # every pass: material passes write emissive/GBuffer values that can blow up too
    return True


def pixel_verdict(pc_vs, pc_ps, new_vs, new_ps, seeds=(1, 2, 3, 4, 5, 6, 9, 10, 11), limit=2.0, mean_tol=0.25):
    """Varied textures/constants/attributes over several seeds. Rejects (returns a reason)
    when the PS3 program blows up above PC (some pixel brighter by > limit x the PC mean
    level: a wrong encoding), gives NaN/Inf, or shifts the average by > mean_tol (missing
    data). Softer highlights than PC (PS3's own lighting model) are accepted."""
    global RANDOM_CB, VARIED_ATTRS, RANDOM_SALT
    old = (RANDOM_CB, VARIED_ATTRS, RANDOM_SALT)
    RANDOM_CB, VARIED_ATTRS = True, True
    drew = False
    try:
        for s in seeds:
            RANDOM_SALT = 0 if s <= 3 else s * 7919
            global _slot_srvs
            srvs = _varied_srvs(pc_ps, s)
            _slot_srvs = {k: v for k, (_t, v) in srvs.items()}
            try:
                res = _compare_raw(pc_vs, pc_ps, new_vs, new_ps)
            finally:
                _slot_srvs = {}
                for t, v in srvs.values():
                    V._release(v)
                    V._release(t)
            for t, (a, b) in enumerate(res):
                pcv = [x for pa in a for x in pa[:3]]
                nv = [y for pb in b for y in pb[:3]]
                drew = drew or any(x != 0 for pa in a for x in pa[:4])
                if any(y != y or abs(y) == float("inf") for y in nv):
                    return f"target {t}: NaN/Inf (seed {s})"
                level = max(sum(abs(x) for x in pcv) / max(1, len(pcv)), 0.25)
                up = max((y - x for x, y in zip(pcv, nv)), default=0)
                if up > limit * level:
                    return f"target {t}: up to {up:.3g} brighter than PC (PC level {level:.3g}, seed {s})"
                mpc = sum(pcv) / max(1, len(pcv))
                mnew = sum(nv) / max(1, len(nv))
                if abs(mnew - mpc) > mean_tol * max(abs(mpc), 0.25):
                    return f"target {t}: average {mnew:.3g} vs PC {mpc:.3g} (seed {s})"
    finally:
        RANDOM_CB, VARIED_ATTRS, RANDOM_SALT = old
    if not drew:
        # PC draws nothing with the test data (geometry off screen, everything
        # discarded): nothing was compared, so nothing is verified
        return "not verifiable: the PC pass draws nothing with the test data"
    return None


# ------------------------------------------------------------- synthetic VS --
def synth_vs(ps_blob):
    """A vertex shader built from the pixel shader's input signature: full-screen
    triangle, and every PS input fed a different smooth gradient of the (varied)
    vertex data. Lets a pixel shader be tested on its own, whatever its real VS does
    (wind, billboards, skinning...). Returns the compiled VS or raises OSError."""
    import d3dc
    ins = dxbc.parse(ps_blob).inputs
    fields, assigns = [], []
    for k, e in enumerate(ins):
        comps = [c for c in range(4) if e.mask >> c & 1]
        n = len(comps)
        t = {"float": "float", "uint": "uint", "sint": "int"}[e.comp]
        ty = t if n == 1 else f"{t}{n}"
        su = e.semantic.upper()
        if su == "SV_POSITION":
            fields.append(f"  float4 f{k} : SV_Position;")
            assigns.append(f"  o.f{k} = float4(IN.pos.xy, 0.5, 1.0);")
            continue
        if su.startswith("SV_"):
            continue                      # system-generated (front face, sample index...)
        fields.append(f"  {'nointerpolation ' if t != 'float' else ''}{ty} f{k} : {e.semantic}{e.index};")
        sw = "xyzw"[:n]
        # distinct per element: rotate and scale the varied attribute
        expr = f"(IN.att.{'yzwx'[k % 4] + 'zwxy'[k % 4] + 'wxyz'[k % 4] + 'xyzw'[k % 4]} * {1.0 + 0.37 * k:.2f} " \
               f"+ {0.11 * k:.2f} * IN.pos.xyxy).{sw}"
        if t == "float":
            assigns.append(f"  o.f{k} = {expr};")
        else:
            assigns.append(f"  o.f{k} = ({ty})(abs({expr}) * 4.0);")
    src = "\n".join(["struct VIn { float4 pos : POSITION0; float4 att : TEXCOORD7; };",
                     "struct VOut {"] + fields + ["};", "VOut main(VIn IN) {", "  VOut o = (VOut)0;"]
                    + assigns + ["  return o;", "}"])
    try:
        vs = d3dc.compile_hlsl(src, "vs_4_0", "synth_vs")
    except Exception as ex:  # noqa: BLE001
        raise OSError(f"synthetic VS: {ex}")
    key = lambda e: (e.semantic.upper(), e.index, e.register, e.mask)   # noqa: E731
    want = {key(e) for e in ins if not e.semantic.upper().startswith("SV_") or e.semantic.upper() == "SV_POSITION"}
    if not want <= {key(e) for e in dxbc.parse(vs).outputs}:
        raise OSError("synthetic VS: packing differs from the PS inputs")
    return vs
