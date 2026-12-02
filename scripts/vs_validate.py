"""Run a ported vertex shader and its PC original on the real D3D11 device with identical
constants and vertices (stream-output of SV_Position) and compare the clip positions.

compare(pc_blob, new_blob, seed) -> (max_abs_err, n_finite) or raises OSError
"""
import ctypes
import random
import struct

import dxbc

_d3d11 = ctypes.WinDLL("d3d11.dll")
_state = {}

DXGI_R32G32B32A32_FLOAT = 2
BIND_VB, BIND_CB, BIND_SO = 0x1, 0x4, 0x10
USAGE_DEFAULT, USAGE_STAGING = 0, 3
CPU_READ = 0x20000
MAP_READ = 1
NVERT = 8


class BufferDesc(ctypes.Structure):
    _fields_ = [("ByteWidth", ctypes.c_uint), ("Usage", ctypes.c_uint), ("BindFlags", ctypes.c_uint),
                ("CPUAccessFlags", ctypes.c_uint), ("MiscFlags", ctypes.c_uint),
                ("StructureByteStride", ctypes.c_uint)]


class SubData(ctypes.Structure):
    _fields_ = [("pSysMem", ctypes.c_void_p), ("SysMemPitch", ctypes.c_uint),
                ("SysMemSlicePitch", ctypes.c_uint)]


class InputElem(ctypes.Structure):
    _fields_ = [("SemanticName", ctypes.c_char_p), ("SemanticIndex", ctypes.c_uint),
                ("Format", ctypes.c_uint), ("InputSlot", ctypes.c_uint),
                ("AlignedByteOffset", ctypes.c_uint), ("InputSlotClass", ctypes.c_uint),
                ("InstanceDataStepRate", ctypes.c_uint)]


class SODecl(ctypes.Structure):
    _fields_ = [("Stream", ctypes.c_uint), ("SemanticName", ctypes.c_char_p),
                ("SemanticIndex", ctypes.c_uint), ("StartComponent", ctypes.c_ubyte),
                ("ComponentCount", ctypes.c_ubyte), ("OutputSlot", ctypes.c_ubyte)]


class Mapped(ctypes.Structure):
    _fields_ = [("pData", ctypes.c_void_p), ("RowPitch", ctypes.c_uint), ("DepthPitch", ctypes.c_uint)]


def _vt(ptr, i, *argtypes, res=ctypes.c_long):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(res, ctypes.c_void_p, *argtypes)(vtbl[i])


def _init():
    if not _state:
        dev, ctx, fl = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint()
        hr = _d3d11.D3D11CreateDevice(None, 1, None, 0, None, 0, 7, ctypes.byref(dev),
                                      ctypes.byref(fl), ctypes.byref(ctx))
        if hr < 0:
            raise OSError("D3D11CreateDevice")
        _state.update(dev=dev.value, ctx=ctx.value)
    return _state["dev"], _state["ctx"]


def _release(p):
    if p:
        _vt(p, 2, res=ctypes.c_ulong)(p)


def _buffer(size, bind, usage=USAGE_DEFAULT, cpu=0, data=None):
    dev, _ = _init()
    d = BufferDesc((size + 15) // 16 * 16, usage, bind, cpu, 0, 0)
    out = ctypes.c_void_p()
    if data is not None:
        raw = ctypes.create_string_buffer(bytes(data) + b"\0" * (d.ByteWidth - len(data)), d.ByteWidth)
        sd = SubData(ctypes.cast(raw, ctypes.c_void_p), 0, 0)
        hr = _vt(dev, 3, ctypes.POINTER(BufferDesc), ctypes.POINTER(SubData),
                 ctypes.POINTER(ctypes.c_void_p))(dev, ctypes.byref(d), ctypes.byref(sd), ctypes.byref(out))
    else:
        hr = _vt(dev, 3, ctypes.POINTER(BufferDesc), ctypes.c_void_p,
                 ctypes.POINTER(ctypes.c_void_p))(dev, ctypes.byref(d), None, ctypes.byref(out))
    if hr < 0:
        raise OSError(f"CreateBuffer 0x{hr & 0xFFFFFFFF:08X}")
    return out.value


def _cb_data(cb, rnd):
    """Zero constants (so optional effects such as wind cancel out on both sides) except
    matrices, which get a fixed random well-conditioned value."""
    buf = bytearray((cb.size + 15) // 16 * 16)
    for v in cb.vars:
        if v.cls in (2, 3):                      # matrix (arrays too)
            n = max(v.elements, 1)
            regs = (v.rows if v.cls == 2 else v.cols) * n
            for r in range(regs):
                vals = [rnd.uniform(-1, 1) + (2.0 if (r % 4) == k else 0.0) for k in range(4)]
                o = v.offset + r * 16
                if o + 16 <= len(buf):
                    buf[o:o + 16] = struct.pack("<4f", *vals)
    return bytes(buf)


def _run(blob, layout, vb, cbs):
    dev, ctx = _init()
    held = []
    try:
        vs = ctypes.c_void_p()
        if _vt(dev, 12, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
               ctypes.POINTER(ctypes.c_void_p))(dev, blob, len(blob), None, ctypes.byref(vs)) < 0:
            raise OSError("CreateVertexShader")
        held.append(vs.value)
        il = ctypes.c_void_p()
        arr = (InputElem * len(layout))(*layout)
        if _vt(dev, 11, ctypes.POINTER(InputElem), ctypes.c_uint, ctypes.c_char_p, ctypes.c_size_t,
               ctypes.POINTER(ctypes.c_void_p))(dev, arr, len(layout), blob, len(blob), ctypes.byref(il)) < 0:
            raise OSError("CreateInputLayout")
        held.append(il.value)
        so = SODecl(0, b"SV_POSITION", 0, 0, 4, 0)
        stride = ctypes.c_uint(16)
        gs = ctypes.c_void_p()
        if _vt(dev, 14, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(SODecl), ctypes.c_uint,
               ctypes.POINTER(ctypes.c_uint), ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
               ctypes.POINTER(ctypes.c_void_p))(dev, blob, len(blob), ctypes.byref(so), 1,
                                                ctypes.byref(stride), 1, 0xFFFFFFFF, None,
                                                ctypes.byref(gs)) < 0:
            raise OSError("CreateGeometryShaderWithStreamOutput")
        held.append(gs.value)
        sob = _buffer(16 * NVERT, BIND_SO)
        stg = _buffer(16 * NVERT, 0, USAGE_STAGING, CPU_READ)
        held += [sob, stg]
        _vt(ctx, 17, ctypes.c_void_p, res=None)(ctx, il.value)
        vbp = ctypes.c_void_p(vb)
        st = ctypes.c_uint(16 * len(layout))
        off = ctypes.c_uint(0)
        _vt(ctx, 18, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), res=None)(
            ctx, 0, 1, ctypes.byref(vbp), ctypes.byref(st), ctypes.byref(off))
        _vt(ctx, 24, ctypes.c_uint, res=None)(ctx, 1)                       # point list
        for slot, b in cbs.items():
            p = ctypes.c_void_p(b)
            _vt(ctx, 7, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), res=None)(
                ctx, slot, 1, ctypes.byref(p))
        _vt(ctx, 11, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, vs.value, None, 0)
        _vt(ctx, 23, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, gs.value, None, 0)
        _vt(ctx, 9, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, None, None, 0)
        sop = ctypes.c_void_p(sob)
        z = ctypes.c_uint(0)
        _vt(ctx, 37, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
            res=None)(ctx, 1, ctypes.byref(sop), ctypes.byref(z))
        _vt(ctx, 13, ctypes.c_uint, ctypes.c_uint, res=None)(ctx, NVERT, 0)
        nul = ctypes.c_void_p(None)
        _vt(ctx, 37, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
            res=None)(ctx, 1, ctypes.byref(nul), ctypes.byref(z))
        _vt(ctx, 23, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, None, None, 0)
        _vt(ctx, 47, ctypes.c_void_p, ctypes.c_void_p, res=None)(ctx, stg, sob)
        m = Mapped()
        if _vt(ctx, 14, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
               ctypes.POINTER(Mapped))(ctx, stg, 0, MAP_READ, 0, ctypes.byref(m)) < 0:
            raise OSError("Map")
        data = ctypes.string_at(m.pData, 16 * NVERT)
        _vt(ctx, 15, ctypes.c_void_p, ctypes.c_uint, res=None)(ctx, stg, 0)
        return [struct.unpack_from("<4f", data, 16 * i) for i in range(NVERT)]
    finally:
        for p in held:
            _release(p)


def compare(pc_blob, new_blob, seed=1):
    pc = dxbc.parse(pc_blob)
    rnd = random.Random(seed)
    layout, names = [], []
    for i, e in enumerate(pc.inputs):
        if e.semantic.upper().startswith("SV_"):
            continue
        nm = e.semantic.encode()
        names.append(nm)
        layout.append(InputElem(nm, e.index, DXGI_R32G32B32A32_FLOAT, 0, 16 * len(layout), 0, 0))
    if not layout:
        raise OSError("no vertex inputs")
    vdata = b"".join(struct.pack("<4f", *[rnd.uniform(0.05, 0.95) for _ in range(4)])
                     for _ in range(NVERT * len(layout)))
    vb = _buffer(len(vdata), BIND_VB, data=vdata)
    cbs = {}
    try:
        for cb in pc.cbuffers:
            cbs[cb.slot] = _buffer(max(16, cb.size), BIND_CB, data=_cb_data(cb, rnd))
        a = _run(pc_blob, layout, vb, cbs)
        b = _run(new_blob, layout, vb, cbs)
    finally:
        _release(vb)
        for p in cbs.values():
            _release(p)
    err, n = 0.0, 0
    for pa, pb in zip(a, b):
        for x, y in zip(pa, pb):
            if x != x and y != y:
                continue
            if x != x or y != y or abs(x) == float("inf") or abs(y) == float("inf"):
                return float("inf"), n
            scale = max(1.0, abs(x))
            err = max(err, abs(x - y) / scale)
            n += 1
    return err, n
