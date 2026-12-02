"""Parser for GTA V PS3 RAGE effect files (.cgx, magic 'rgxe').

Layout (reverse-engineered from the PS3 disc build):

  char[4]  'rgxe'
  u32le    vertex type
  u8       n_presets      { str name; u8 type; u32le value }       e.g. __rage_drawbucket
  6 program groups (VS, PS, CS, DS, GS, HS - only VS/PS are non-empty on PS3):
    u8 count
    program { str name; u8 n_vars; str vars[n]; u32le code_len; u8 code[code_len];
              if code_len:
                VS: u32be n_instr; u8 meta[4]; u8 n_lit; u16le lit_reg[n]; f32be lit[n][4]
                PS: u8 fp_info[24] (CgBinaryFragmentProgram-like, 0xCC padded)
                    u8 n_words; u8 pad;
                    { u8 reg; u8 n; u16le offset[n] } ...   (uniform patch table) }
  u8 n_globals  param ...
  u8 n_locals   param ...
  u8 n_techniques { str name; u8 n_passes;
                    pass { u8 vs, ps, cs, ds, gs, hs; u8 n_states; (u32le state, u32le value)[n] } }

  param { u8 type; u8 array_count; u8 register; u8 group; str name; str semantic;
          u8 n_annotations { str name; u8 type; value };
          u8 n_values; u32 values[n] }     (float defaults or sampler state pairs)

Strings are u8 length (including NUL) followed by the bytes.
"""
import json
import struct
import sys
from dataclasses import asdict, dataclass, field


class Reader:
    def __init__(self, b):
        self.b, self.p = b, 0

    def u8(self):
        v = self.b[self.p]
        self.p += 1
        return v

    def u16le(self):
        v = struct.unpack_from("<H", self.b, self.p)[0]
        self.p += 2
        return v

    def u32le(self):
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def u32be(self):
        v = struct.unpack_from(">I", self.b, self.p)[0]
        self.p += 4
        return v

    def take(self, n):
        if self.p + n > len(self.b):
            raise EOFError(f"read {n} at 0x{self.p:X} past end 0x{len(self.b):X}")
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def str(self):
        n = self.u8()
        v = self.take(n)
        return v[:-1].decode("latin1") if n else ""


PARAM_TYPES = {0: "none", 1: "int", 2: "float", 3: "float2", 4: "float3", 5: "float4",
               6: "sampler", 7: "bool", 8: "float3x4", 9: "float4x4", 10: "string",
               11: "int2", 12: "int3", 13: "int4"}


@dataclass
class Program:
    name: str
    vars: list
    code: bytes = b""
    n_instr: int = 0
    vs_meta: bytes = b""
    literals: list = field(default_factory=list)   # VS: [(reg, (x,y,z,w))]
    fp_info: bytes = b""
    patches: list = field(default_factory=list)    # PS: [(reg, [byte offsets])]
    patch_pad: int = 0


@dataclass
class Annotation:
    name: str
    type: int
    value: object


@dataclass
class Param:
    type: int
    count: int
    register: int
    group: int
    name: str
    semantic: str
    annotations: list
    values: list          # raw u32 values

    @property
    def type_name(self):
        return PARAM_TYPES.get(self.type, f"t{self.type}")

    def floats(self):
        return [struct.unpack("<f", struct.pack("<I", v))[0] for v in self.values]


@dataclass
class Pass:
    vs: int
    ps: int
    others: list
    states: list          # [(state, value)]


@dataclass
class Technique:
    name: str
    passes: list


@dataclass
class Effect:
    vertex_type: int
    presets: list
    vs: list
    ps: list
    globals: list
    locals: list
    techniques: list


def _program(r, kind):
    name = r.str()
    vars_ = [r.str() for _ in range(r.u8())]
    n = r.u32le()
    p = Program(name, vars_, r.take(n))
    if not n:
        return p
    if kind == "vs":
        p.n_instr = r.u32be()
        p.vs_meta = r.take(4)
        nl = r.u8()
        regs = [r.u16le() for _ in range(nl)]
        vals = [struct.unpack(">4f", r.take(16)) for _ in range(nl)]
        p.literals = list(zip(regs, vals))
    else:
        p.fp_info = r.take(24)
        words = r.u8()
        p.patch_pad = r.u8()
        used = 0
        while used < words:
            reg, k = r.u8(), r.u8()
            offs = [r.u16le() for _ in range(k)]
            p.patches.append((reg, offs))
            used += 1 + k
        if used != words:
            raise ValueError(f"{name}: patch table overrun {used}/{words}")
    return p


def _annotation(r):
    name = r.str()
    t = r.u8()
    if t == 0:
        v = r.u32le()
    elif t == 1:
        v = struct.unpack("<f", r.take(4))[0]
    elif t == 2:
        v = r.str()
    else:
        raise ValueError(f"annotation {name}: unknown type {t} at 0x{r.p:X}")
    return Annotation(name, t, v)


def _param(r):
    t, cnt, reg, grp = r.u8(), r.u8(), r.u8(), r.u8()
    name, sem = r.str(), r.str()
    anns = [_annotation(r) for _ in range(r.u8())]
    vals = [r.u32le() for _ in range(r.u8())]
    return Param(t, cnt, reg, grp, name, sem, anns, vals)


def parse(b: bytes) -> Effect:
    r = Reader(b)
    if r.take(4) != b"rgxe":
        raise ValueError("not an rgxe effect")
    vt = r.u32le()
    presets = [(r.str(), r.u8(), r.u32le()) for _ in range(r.u8())]
    groups = []
    for kind in ("vs", "ps", "cs", "ds", "gs", "hs"):
        groups.append([_program(r, kind) for _ in range(r.u8())])
    if any(groups[2:]):
        raise ValueError("unexpected CS/DS/GS/HS programs")
    glob = [_param(r) for _ in range(r.u8())]
    loc = [_param(r) for _ in range(r.u8())]
    techs = []
    for _ in range(r.u8()):
        tname = r.str()
        passes = []
        for _ in range(r.u8()):
            idx = [r.u8() for _ in range(6)]
            states = [(r.u32le(), r.u32le()) for _ in range(r.u8())]
            passes.append(Pass(idx[0], idx[1], idx[2:], states))
        techs.append(Technique(tname, passes))
    if r.p != len(b):
        raise ValueError(f"trailing data: stopped at 0x{r.p:X} of 0x{len(b):X}")
    return Effect(vt, presets, groups[0], groups[1], glob, loc, techs)


def to_json(e: Effect) -> str:
    def enc(o):
        if isinstance(o, bytes):
            return o.hex()
        raise TypeError(type(o))
    d = asdict(e)
    for g in ("vs", "ps"):
        for p in d[g]:
            p["code_len"] = len(p.pop("code"))
    return json.dumps(d, default=enc, indent=1)


if __name__ == "__main__":
    import os
    target = sys.argv[1]
    files = ([os.path.join(target, f) for f in sorted(os.listdir(target)) if f.endswith(".cgx")]
             if os.path.isdir(target) else [target])
    ok = 0
    for fn in files:
        try:
            e = parse(open(fn, "rb").read())
            ok += 1
            if len(files) == 1:
                print(to_json(e))
        except Exception as ex:  # noqa: BLE001
            print(ascii(f"FAIL {os.path.basename(fn)}: {type(ex).__name__}: {ex}"))
    print(f"parsed {ok}/{len(files)}", file=sys.stderr)
