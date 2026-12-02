"""Exploratory parser for PS3 RAGE .cgx (rgxe) files - used to pin down the format.

Usage: python -I cgx_explore.py <file_or_dir> [--dump-tail N]
"""
import os
import struct
import sys


class R:
    def __init__(self, b):
        self.b, self.p = b, 0

    def u8(self):
        v = self.b[self.p]; self.p += 1; return v

    def u32le(self):
        v = struct.unpack_from("<I", self.b, self.p)[0]; self.p += 4; return v

    def u32be(self):
        v = struct.unpack_from(">I", self.b, self.p)[0]; self.p += 4; return v

    def s(self):
        n = self.u8()
        v = self.b[self.p:self.p + n - 1].decode("latin1") if n else ""
        self.p += n; return v

    def take(self, n):
        v = self.b[self.p:self.p + n]; self.p += n; return v


def parse_programs(r, kind):
    progs = []
    n = r.u8()
    for _ in range(n):
        name = r.s()
        nv = r.u8()
        vars_ = [r.s() for _ in range(nv)]
        ln = r.u32le()
        code = r.take(ln)
        meta = {}
        if ln:
            if kind == "vs":
                meta["icount"] = r.u32be()
                meta["m"] = r.take(4).hex()
                nc = r.u8()
                regs = [struct.unpack("<H", r.take(2))[0] for _ in range(nc)]
                vals = [struct.unpack(">4f", r.take(16)) for _ in range(nc)]
                meta["consts"] = list(zip(regs, vals))
            else:
                meta["fp"] = r.take(24).hex()
                n = r.u8()
                meta["tab"] = r.take(2 * n + 1).hex(" ")
        progs.append((name, vars_, code, meta))
    return progs


def parse(b, tail=0):
    r = R(b)
    assert r.take(4) == b"rgxe"
    vtype = r.u32le()
    ext = [(r.s(), r.u8(), r.u32le()) for _ in range(r.u8())]
    vs = parse_programs(r, "vs")
    ps = parse_programs(r, "ps")
    others = [r.u8() for _ in range(4)]  # CS, DS, GS, HS groups
    assert others == [0, 0, 0, 0], others
    rest = b[r.p:r.p + tail] if tail else b""
    return vtype, vs, ps, r.p, rest


def main():
    target = sys.argv[1]
    tail = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--dump-tail" else 0
    files = [os.path.join(target, f) for f in sorted(os.listdir(target))] if os.path.isdir(target) else [target]
    ok = bad = 0
    for fn in files:
        b = open(fn, "rb").read()
        try:
            vt, vs, ps, pos, rest = parse(b, tail)
            ok += 1
            if tail:
                print(f"{os.path.basename(fn)} vs={len(vs)} ps={len(ps)} @0x{pos:X}/{len(b):X}: {rest.hex(' ')}")
        except Exception as ex:  # noqa: BLE001
            bad += 1
            print(f"FAIL {os.path.basename(fn)}: {type(ex).__name__} {ex}")
    print(f"ok={ok} bad={bad}")


if __name__ == "__main__":
    main()
