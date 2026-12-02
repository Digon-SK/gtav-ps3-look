"""Read / write GTA V PC (win32_40_final) .fxc effect files.

Port of CodeWalker's FxcFile.cs (MIT). `write(parse(b)) == b` is checked by
`python -I fxc_pc.py <dir>` so programs can be swapped safely.
"""
import struct
import sys
from dataclasses import dataclass, field


class R:
    def __init__(self, b):
        self.b, self.p = b, 0

    def u8(self):
        v = self.b[self.p]
        self.p += 1
        return v

    def u16(self):
        v = struct.unpack_from("<H", self.b, self.p)[0]
        self.p += 2
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def take(self, n):
        v = self.b[self.p:self.p + n]
        if len(v) != n:
            raise EOFError(f"short read at 0x{self.p:X}")
        self.p += n
        return v

    def str(self):
        n = self.u8()
        return self.take(n)[:-1].decode("latin1") if n else ""


class W:
    def __init__(self):
        self.parts = []

    def u8(self, v):
        self.parts.append(bytes([v]))

    def u16(self, v):
        self.parts.append(struct.pack("<H", v))

    def u32(self, v):
        self.parts.append(struct.pack("<I", v))

    def raw(self, b):
        self.parts.append(b)

    def str(self, s):
        if s is None:
            self.u8(0)
            return
        b = s.encode("latin1")
        self.u8(len(b) + 1)
        self.raw(b + b"\0")

    def bytes(self):
        return b"".join(self.parts)


@dataclass
class Program:
    name: str
    vars: list
    buffers: list                 # [(name, slot)]
    code: bytes
    ver: tuple = (0, 0)
    offset_by1: bool = False


@dataclass
class Group:
    offset_by1: bool
    name: str
    unk1: int
    unk2: int
    unk3: int
    programs: list


@dataclass
class CBuf:
    size: int
    slots: tuple                  # VS, PS, CS, DS, GS, HS
    name: str


@dataclass
class Variable:
    type: int
    count: int
    slot: int
    group: int
    name: str
    name2: str
    offset: int
    variant: int
    unused0: int
    unused1: int
    cbuffer_hash: int
    params: list
    values: list                  # raw u32


@dataclass
class Pass:
    idx: list                     # vs, ps, cs, ds, gs, hs
    states: list


@dataclass
class Technique:
    name: str
    passes: list


@dataclass
class Fxc:
    vertex_type: int
    presets: list
    groups: list
    cb1: list
    vars1: list
    cb2: list
    vars2: list
    techniques: list
    tail: bytes = b""


def _program(r, gi):
    by1 = False
    name = r.str()
    if name == "":
        name, by1 = r.str(), True
    vars_ = [r.str() for _ in range(r.u8())]
    bufs = [(r.str(), r.u16()) for _ in range(r.u8())]
    if gi == 4:
        r.u8()
    n = r.u32()
    code, ver = b"", (0, 0)
    if n:
        code = r.take(n)
        if gi in (0, 1, 4):
            ver = (r.u8(), r.u8())
    return Program(name, vars_, bufs, code, ver, by1)


def _param(r):
    name = r.str()
    t = r.u8()
    if t == 0:
        v = r.u32()
    elif t == 1:
        v = struct.unpack("<f", r.take(4))[0]
    else:
        v = r.str()
    return (name, t, v)


def _var(r):
    t, cnt, slot, grp = r.u8(), r.u8(), r.u8(), r.u8()
    n1, n2 = r.str(), r.str()
    off, var, u0, u1 = r.u8(), r.u8(), r.u8(), r.u8()
    cbh = r.u32()
    params = [_param(r) for _ in range(r.u8())]
    vals = [r.u32() for _ in range(r.u8())]
    return Variable(t, cnt, slot, grp, n1, n2, off, var, u0, u1, cbh, params, vals)


def _cbuf(r):
    size = r.u32()
    slots = tuple(r.u16() for _ in range(6))
    return CBuf(size, slots, r.str())


def parse(b: bytes) -> Fxc:
    r = R(b)
    if r.take(4) != b"rgxe":
        raise ValueError("not rgxe")
    vt = r.u32()
    presets = [(r.str(), r.u8(), r.u32()) for _ in range(r.u8())]
    groups = []
    for gi in range(6):
        by1 = False
        cnt = r.u8()
        if cnt == 0:
            cnt, by1 = r.u8(), True
        gname, u1, u2, u3 = r.str(), r.u8(), r.u8(), r.u32()
        progs = [_program(r, gi) for _ in range(max(0, cnt - 1))]
        groups.append(Group(by1, gname, u1, u2, u3, progs))
    cb1 = [_cbuf(r) for _ in range(r.u8())]
    v1 = [_var(r) for _ in range(r.u8())]
    cb2 = [_cbuf(r) for _ in range(r.u8())]
    v2 = [_var(r) for _ in range(r.u8())]
    techs = []
    for _ in range(r.u8()):
        name = r.str()
        passes = []
        for _ in range(r.u8()):
            idx = [r.u8() for _ in range(6)]
            st = [(r.u32(), r.u32()) for _ in range(r.u8())]
            passes.append(Pass(idx, st))
        techs.append(Technique(name, passes))
    return Fxc(vt, presets, groups, cb1, v1, cb2, v2, techs, b[r.p:])


def write(f: Fxc) -> bytes:
    w = W()
    w.raw(b"rgxe")
    w.u32(f.vertex_type)
    w.u8(len(f.presets))
    for n, t, v in f.presets:
        w.str(n); w.u8(t); w.u32(v)
    for gi, g in enumerate(f.groups):
        if g.offset_by1:
            w.u8(0)
        w.u8(len(g.programs) + 1)
        w.str(g.name); w.u8(g.unk1); w.u8(g.unk2); w.u32(g.unk3)
        for p in g.programs:
            if p.offset_by1:
                w.u8(0)
            w.str(p.name)
            w.u8(len(p.vars))
            for v in p.vars:
                w.str(v)
            w.u8(len(p.buffers))
            for n, s in p.buffers:
                w.str(n); w.u16(s)
            if gi == 4:
                w.u8(0)
            w.u32(len(p.code))
            if p.code:
                w.raw(p.code)
                if gi in (0, 1, 4):
                    w.u8(p.ver[0]); w.u8(p.ver[1])
    for cbs, vs in ((f.cb1, f.vars1), (f.cb2, f.vars2)):
        w.u8(len(cbs))
        for c in cbs:
            w.u32(c.size)
            for s in c.slots:
                w.u16(s)
            w.str(c.name)
        w.u8(len(vs))
        for v in vs:
            for x in (v.type, v.count, v.slot, v.group):
                w.u8(x)
            w.str(v.name); w.str(v.name2)
            for x in (v.offset, v.variant, v.unused0, v.unused1):
                w.u8(x)
            w.u32(v.cbuffer_hash)
            w.u8(len(v.params))
            for n, t, val in v.params:
                w.str(n); w.u8(t)
                if t == 0:
                    w.u32(val)
                elif t == 1:
                    w.raw(struct.pack("<f", val))
                else:
                    w.str(val)
            w.u8(len(v.values))
            for x in v.values:
                w.u32(x)
    w.u8(len(f.techniques))
    for t in f.techniques:
        w.str(t.name)
        w.u8(len(t.passes))
        for p in t.passes:
            for x in p.idx:
                w.u8(x)
            w.u8(len(p.states))
            for a, b_ in p.states:
                w.u32(a); w.u32(b_)
    w.raw(f.tail)
    return w.bytes()


if __name__ == "__main__":
    import os
    d = sys.argv[1]
    ok = bad = 0
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".fxc"):
            continue
        b = open(os.path.join(d, fn), "rb").read()
        try:
            f = parse(b)
            if f.tail:
                raise ValueError(f"{len(f.tail)} trailing bytes")
            if write(f) != b:
                raise ValueError("round-trip mismatch")
            ok += 1
        except Exception as ex:  # noqa: BLE001
            bad += 1
            print(ascii(f"FAIL {fn}: {type(ex).__name__}: {ex}"))
    print(f"round-trip ok={ok} bad={bad}")
