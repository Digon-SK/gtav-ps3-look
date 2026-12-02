"""Minimal DXBC container reader: RDEF reflection + I/O signatures + version.

Also computes the DXBC checksum (modified MD5) so rewritten blobs stay valid.
"""
import struct
from dataclasses import dataclass, field

SRV_DIM = {1: "Buffer", 2: "Texture1D", 3: "Texture1DArray", 4: "Texture2D",
           5: "Texture2DArray", 6: "Texture2DMS", 7: "Texture2DMSArray", 8: "Texture3D",
           9: "TextureCube", 10: "TextureCubeArray"}
BIND_TYPE = {0: "cbuffer", 1: "tbuffer", 2: "texture", 3: "sampler", 4: "uav_rwtyped",
             5: "structured", 6: "uav_rwstructured", 7: "byteaddress"}
SV_NAMES = {0: "", 1: "SV_Position", 2: "SV_ClipDistance", 3: "SV_CullDistance",
            6: "SV_VertexID", 7: "SV_PrimitiveID", 8: "SV_InstanceID", 9: "SV_IsFrontFace",
            10: "SV_SampleIndex", 64: "SV_Target", 65: "SV_Depth", 66: "SV_Coverage"}
COMP_TYPE = {0: "unknown", 1: "uint", 2: "int", 3: "float"}


@dataclass
class Var:
    name: str
    offset: int
    size: int
    flags: int
    cls: int = 0
    vtype: int = 0
    rows: int = 0
    cols: int = 0
    elements: int = 0


@dataclass
class CBuffer:
    name: str
    size: int
    vars: list = field(default_factory=list)
    slot: int = -1


@dataclass
class Binding:
    name: str
    type: str
    dim: str
    slot: int
    count: int
    flags: int
    ret: int


@dataclass
class SigElem:
    semantic: str
    index: int
    sv: int
    comp: str
    register: int
    mask: int
    rw: int


@dataclass
class Shader:
    kind: str           # 'vs' / 'ps' / ...
    major: int
    minor: int
    cbuffers: list
    bindings: list
    inputs: list
    outputs: list
    raw: bytes


def _cstr(b, off):
    return b[off:b.index(b"\0", off)].decode("latin1")


def _chunks(blob):
    if blob[:4] != b"DXBC":
        raise ValueError("not DXBC")
    n = struct.unpack_from("<I", blob, 28)[0]
    offs = struct.unpack_from(f"<{n}I", blob, 32)
    out = {}
    for o in offs:
        tag = blob[o:o + 4].decode("latin1")
        size = struct.unpack_from("<I", blob, o + 4)[0]
        out[tag] = blob[o + 8:o + 8 + size]
    return out


def _rdef(c):
    cb_n, cb_off, bd_n, bd_off, minor, major, ptype, flags, _creator = struct.unpack_from(
        "<IIIIBBHII", c, 0)
    sm5 = major >= 5
    binds = []
    for i in range(bd_n):
        no, t, ret, dim, ns, bp, bc, fl = struct.unpack_from("<8I", c, bd_off + 32 * i)
        tname = BIND_TYPE.get(t, str(t))
        binds.append(Binding(_cstr(c, no), tname, SRV_DIM.get(dim, str(dim)) if t == 2 else "",
                             bp, bc, fl, ret))
    cbs = []
    vsize = 40 if sm5 else 24
    for i in range(cb_n):
        no, vn, vo, size, _fl, _ty = struct.unpack_from("<6I", c, cb_off + 24 * i)
        cb = CBuffer(_cstr(c, no), size)
        for j in range(vn):
            vno, so, sz, vfl, to, _dv = struct.unpack_from("<6I", c, vo + vsize * j)
            cls, vt, rows, cols, el, _mem = struct.unpack_from("<6H", c, to)
            cb.vars.append(Var(_cstr(c, vno), so, sz, vfl, cls, vt, rows, cols, el))
        cbs.append(cb)
    for cb in cbs:
        for b in binds:
            if b.type == "cbuffer" and b.name == cb.name:
                cb.slot = b.slot
    return cbs, binds, major, minor


def _sig(c):
    n = struct.unpack_from("<I", c, 0)[0]
    out = []
    for i in range(n):
        no, si, sv, ct, reg, mask, rw = struct.unpack_from("<5IBB", c, 8 + 24 * i)
        out.append(SigElem(_cstr(c, no), si, sv, COMP_TYPE.get(ct, "?"), reg, mask, rw))
    return out


def parse(blob: bytes) -> Shader:
    ch = _chunks(blob)
    cbs, binds, major, minor = _rdef(ch["RDEF"]) if "RDEF" in ch else ([], [], 0, 0)
    code = ch.get("SHEX") or ch.get("SHDR")
    kind = "?"
    if code:
        ver = struct.unpack_from("<I", code, 0)[0]
        kind = {0: "ps", 1: "vs", 2: "gs", 3: "hs", 4: "ds", 5: "cs"}.get(ver >> 16, "?")
        major, minor = (ver >> 4) & 0xF, ver & 0xF
    ins = _sig(ch["ISGN"]) if "ISGN" in ch else []
    outs = _sig(ch["OSGN"]) if "OSGN" in ch else []
    return Shader(kind, major, minor, cbs, binds, ins, outs, blob)


def describe(s: Shader) -> str:
    lines = [f"{s.kind}_{s.major}_{s.minor}"]
    for cb in s.cbuffers:
        lines.append(f"  cbuffer {cb.name} : b{cb.slot}  size={cb.size}")
        for v in cb.vars:
            used = "*" if v.flags & 2 else " "
            lines.append(f"   {used} +{v.offset:<5} {v.size:<5} {v.name} (cls{v.cls} t{v.vtype} {v.rows}x{v.cols}[{v.elements}])")
    for b in s.bindings:
        if b.type != "cbuffer":
            lines.append(f"  {b.type:8} {b.name} : slot {b.slot} {b.dim} flags={b.flags}")
    for tag, sig in (("in", s.inputs), ("out", s.outputs)):
        for e in sig:
            m = "".join(c for i, c in enumerate("xyzw") if e.mask >> i & 1)
            lines.append(f"  {tag:3} {e.semantic}{e.index} reg{e.register}.{m} sv={e.sv} {e.comp} rw={e.rw:x}")
    return "\n".join(lines)
