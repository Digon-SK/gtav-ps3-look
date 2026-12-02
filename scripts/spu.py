"""Cell SPU disassembler + interpreter (subset large enough for data-processing jobs).

Registers are 128-bit, stored as 16-byte big-endian bytearrays. Local store is
256 KiB. The interpreter stops on `stop`, on return to the sentinel address,
on an unimplemented opcode (raises SpuUnimplemented) or after max_steps.
"""
import struct

M32 = 0xFFFFFFFF

# ------------------------------------------------------------------ tables --
RR = {0x000: "stop", 0x001: "lnop", 0x002: "sync", 0x003: "dsync", 0x00c: "mfspr", 0x00d: "rdch",
      0x00f: "rchcnt", 0x040: "sf", 0x041: "or", 0x042: "bg", 0x048: "sfh", 0x049: "nor", 0x053: "absdb",
      0x058: "rot", 0x059: "rotm", 0x05a: "rotma", 0x05b: "shl", 0x05c: "roth", 0x05d: "rothm",
      0x05e: "rotmah", 0x05f: "shlh", 0x078: "roti", 0x079: "rotmi", 0x07a: "rotmai", 0x07b: "shli",
      0x07c: "rothi", 0x07d: "rothmi", 0x07e: "rotmahi", 0x07f: "shlhi", 0x0c0: "a", 0x0c1: "and",
      0x0c2: "cg", 0x0c8: "ah", 0x0c9: "nand", 0x0d3: "avgb", 0x10c: "mtspr", 0x10d: "wrch",
      0x128: "biz", 0x129: "binz", 0x12a: "bihz", 0x12b: "bihnz", 0x140: "stopd", 0x144: "stqx",
      0x1a8: "bi", 0x1a9: "bisl", 0x1aa: "iret", 0x1ab: "bisled", 0x1ac: "hbr", 0x1b0: "gb", 0x1b1: "gbh",
      0x1b2: "gbb", 0x1b4: "fsm", 0x1b5: "fsmh", 0x1b6: "fsmb", 0x1b8: "frest", 0x1b9: "frsqest",
      0x1c4: "lqx", 0x1cc: "rotqbybi", 0x1cd: "rotqmbybi", 0x1cf: "shlqbybi", 0x1d4: "cbx", 0x1d5: "chx",
      0x1d6: "cwx", 0x1d7: "cdx", 0x1d8: "rotqbi", 0x1d9: "rotqmbi", 0x1db: "shlqbi", 0x1dc: "rotqby",
      0x1dd: "rotqmby", 0x1df: "shlqby", 0x1f0: "orx", 0x1f4: "cbd", 0x1f5: "chd", 0x1f6: "cwd",
      0x1f7: "cdd", 0x1f8: "rotqbii", 0x1f9: "rotqmbii", 0x1fb: "shlqbii", 0x1fc: "rotqbyi",
      0x1fd: "rotqmbyi", 0x1ff: "shlqbyi", 0x201: "nop", 0x240: "cgt", 0x241: "xor", 0x248: "cgth",
      0x249: "eqv", 0x250: "cgtb", 0x253: "sumb", 0x258: "hgt", 0x2a5: "clz", 0x2a6: "xswd",
      0x2ae: "xshw", 0x2b4: "cntb", 0x2b6: "xsbh", 0x2c0: "clgt", 0x2c1: "andc", 0x2c2: "fcgt",
      0x2c3: "dfcgt", 0x2c4: "fa", 0x2c5: "fs", 0x2c6: "fm", 0x2c8: "clgth", 0x2c9: "orc",
      0x2ca: "fcmgt", 0x2cb: "dfcmgt", 0x2cc: "dfa", 0x2cd: "dfs", 0x2ce: "dfm", 0x2d0: "clgtb",
      0x2d8: "hlgt", 0x340: "addx", 0x341: "sfx", 0x342: "cgx", 0x343: "bgx", 0x346: "mpyhha",
      0x34e: "mpyhhau", 0x35c: "dfma", 0x35d: "dfms", 0x35e: "dfnms", 0x35f: "dfnma", 0x398: "fscrrd",
      0x3b8: "fesd", 0x3b9: "frds", 0x3ba: "fscrwr", 0x3bf: "dftsv", 0x3c0: "ceq", 0x3c2: "fceq",
      0x3c3: "dfceq", 0x3c4: "mpy", 0x3c5: "mpyh", 0x3c6: "mpyhh", 0x3c7: "mpys", 0x3c8: "ceqh",
      0x3ca: "fcmeq", 0x3cb: "dfcmeq", 0x3cc: "mpyu", 0x3ce: "mpyhhu", 0x3d0: "ceqb", 0x3d4: "fi",
      0x3d8: "heq"}
RI7 = {"roti", "rotmi", "rotmai", "shli", "rothi", "rothmi", "rotmahi", "shlhi", "rotqbii", "rotqmbii",
       "shlqbii", "rotqbyi", "rotqmbyi", "shlqbyi", "cbd", "chd", "cwd", "cdd"}
RI8 = {0x1d8: "cflts", 0x1d9: "cfltu", 0x1da: "csflt", 0x1db: "cuflt"}
RI10 = {0x74: "mpyi", 0x75: "mpyui", 0x4c: "cgti", 0x4d: "cgthi", 0x4e: "cgtbi", 0x4f: "hgti",
        0x5c: "clgti", 0x5d: "clgthi", 0x5e: "clgtbi", 0x5f: "hlgti", 0x7c: "ceqi", 0x7d: "ceqhi",
        0x7e: "ceqbi", 0x7f: "heqi", 0x16: "andbi", 0x15: "andhi", 0x14: "andi", 0x06: "orbi",
        0x05: "orhi", 0x04: "ori", 0x0d: "sfhi", 0x0c: "sfi", 0x1d: "ahi", 0x1c: "ai", 0x46: "xorbi",
        0x45: "xorhi", 0x44: "xori", 0x34: "lqd", 0x24: "stqd"}
RI16 = {0x040: "brz", 0x041: "stqa", 0x042: "brnz", 0x044: "brhz", 0x046: "brhnz", 0x047: "stqr",
        0x060: "bra", 0x061: "lqa", 0x062: "brasl", 0x064: "br", 0x065: "fsmbi", 0x066: "brsl",
        0x067: "lqr", 0x081: "il", 0x082: "ilhu", 0x083: "ilh", 0x0c1: "iohl"}
RI18 = {0x21: "ila", 0x08: "hbra", 0x09: "hbrr"}
RRR = {0x8: "selb", 0xb: "shufb", 0xc: "mpya", 0xd: "fnms", 0xe: "fma", 0xf: "fms"}


def sext(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def decode(w):
    """-> (name, fields dict)"""
    op4 = w >> 28
    if op4 in RRR:
        return RRR[op4], {"rt": (w >> 21) & 0x7F, "rb": (w >> 14) & 0x7F, "ra": (w >> 7) & 0x7F, "rc": w & 0x7F}
    op7 = w >> 25
    if op7 in RI18:
        return RI18[op7], {"i18": (w >> 7) & 0x3FFFF, "rt": w & 0x7F}
    op8 = w >> 24
    if op8 in RI10:
        return RI10[op8], {"i10": sext(w >> 14, 10), "ra": (w >> 7) & 0x7F, "rt": w & 0x7F}
    op9 = w >> 23
    if op9 in RI16:
        return RI16[op9], {"i16": (w >> 7) & 0xFFFF, "rt": w & 0x7F}
    op10 = w >> 22
    if op10 in RI8:
        return RI8[op10], {"i8": (w >> 14) & 0xFF, "ra": (w >> 7) & 0x7F, "rt": w & 0x7F}
    op11 = w >> 21
    if op11 in RR:
        n = RR[op11]
        f = {"rb": (w >> 14) & 0x7F, "ra": (w >> 7) & 0x7F, "rt": w & 0x7F}
        if n in RI7:
            f["i7"] = sext(w >> 14, 7)
        return n, f
    return None, {}


def disasm(w, pc=0):
    n, f = decode(w)
    if n is None:
        return f".long 0x{w:08x}"
    if "i16" in f:
        if n.startswith("br") or n in ("lqr", "stqr"):
            return f"{n} r{f['rt']}, 0x{(pc + (sext(f['i16'], 16) << 2)) & 0x3FFFF:x}"
        if n in ("bra", "brasl", "lqa", "stqa"):
            return f"{n} r{f['rt']}, 0x{(sext(f['i16'], 16) << 2) & 0x3FFFF:x}"
        return f"{n} r{f['rt']}, 0x{f['i16']:x}"
    if "i18" in f:
        return f"{n} r{f['rt']}, 0x{f['i18']:x}"
    if "i10" in f:
        return f"{n} r{f['rt']}, r{f['ra']}, {f['i10']}"
    if "i8" in f:
        return f"{n} r{f['rt']}, r{f['ra']}, {f['i8']}"
    if "i7" in f:
        return f"{n} r{f['rt']}, r{f['ra']}, {f['i7']}"
    if "rc" in f:
        return f"{n} r{f['rt']}, r{f['ra']}, r{f['rb']}, r{f['rc']}"
    return f"{n} r{f['rt']}, r{f['ra']}, r{f['rb']}"


# ------------------------------------------------------------- interpreter --
class SpuUnimplemented(Exception):
    pass


class SpuStop(Exception):
    pass


def _u32s(b):
    return list(struct.unpack(">4I", b))


def _p32(v):
    return struct.pack(">4I", *[x & M32 for x in v])


def _u16s(b):
    return list(struct.unpack(">8H", b))


def _p16(v):
    return struct.pack(">8H", *[x & 0xFFFF for x in v])


def _s32(x):
    x &= M32
    return x - (1 << 32) if x >> 31 else x


def _s16(x):
    x &= 0xFFFF
    return x - 0x10000 if x >> 15 else x


def _f(x):
    return struct.unpack(">f", struct.pack(">I", x & M32))[0]


def _fi(v):
    try:
        return struct.unpack(">I", struct.pack(">f", v))[0]
    except OverflowError:
        return 0x7F7FFFFF if v > 0 else 0xFF7FFFFF


class Spu:
    RET_SENTINEL = 0x3FFF0

    def __init__(self, ls=None):
        self.ls = bytearray(ls or bytes(0x40000))
        self.r = [bytearray(16) for _ in range(128)]
        self.pc = 0
        self.steps = 0
        self.trace = None

    # register helpers
    def w(self, i):
        return _u32s(self.r[i])

    def set_w(self, i, vals):
        self.r[i][:] = _p32(vals)

    def pref(self, i):
        return struct.unpack(">I", self.r[i][:4])[0]

    def set_pref(self, i, v):
        self.r[i][:] = _p32([v, 0, 0, 0])

    def lq(self, addr):
        a = addr & 0x3FFF0
        return bytes(self.ls[a:a + 16])

    def sq(self, addr, b):
        a = addr & 0x3FFF0
        self.ls[a:a + 16] = b

    def call(self, entry, args=(), sp=0x3FF00, max_steps=5_000_000):
        for i, v in enumerate(args):
            self.set_pref(3 + i, v)
        self.set_pref(0, self.RET_SENTINEL)
        self.set_w(1, [sp, 0x1000, 0, 0])
        self.pc = entry
        self.steps = 0
        while self.steps < max_steps:
            if self.pc == self.RET_SENTINEL:
                return self.pref(3)
            self.step()
        raise TimeoutError("max steps")

    def step(self):
        pc = self.pc
        w = struct.unpack(">I", self.ls[pc:pc + 4])[0]
        n, f = decode(w)
        self.steps += 1
        if self.trace:
            self.trace(pc, w, n, f)
        npc = (pc + 4) & 0x3FFFF
        r = self.r
        rt, ra, rb = f.get("rt"), f.get("ra"), f.get("rb")
        if n is None:
            raise SpuUnimplemented(f"undecodable 0x{w:08x} at 0x{pc:x}")
        # ---------------- branches
        if n in ("br", "brsl"):
            tgt = (pc + (sext(f["i16"], 16) << 2)) & 0x3FFFF
            if n == "brsl":
                self.set_pref(rt, npc)
            npc = tgt
        elif n in ("bra", "brasl"):
            tgt = (sext(f["i16"], 16) << 2) & 0x3FFFF
            if n == "brasl":
                self.set_pref(rt, npc)
            npc = tgt
        elif n in ("brz", "brnz", "brhz", "brhnz"):
            v = self.pref(rt)
            if n in ("brhz", "brhnz"):
                v = (v >> 16) & 0xFFFF
            if (v == 0) == (n in ("brz", "brhz")):
                npc = (pc + (sext(f["i16"], 16) << 2)) & 0x3FFFF
        elif n in ("bi", "bisl", "biz", "binz", "bihz", "bihnz"):
            tgt = self.pref(ra) & 0x3FFFC
            if n == "bi":
                npc = tgt
            elif n == "bisl":
                self.set_pref(rt, npc)
                npc = tgt
            else:
                v = self.pref(rt)
                if n in ("bihz", "bihnz"):
                    v = (v >> 16) & 0xFFFF
                if (v == 0) == (n in ("biz", "bihz")):
                    npc = tgt
        elif n in ("hbr", "hbra", "hbrr", "lnop", "nop", "sync", "dsync", "fscrwr"):
            pass
        elif n in ("stop", "stopd"):
            raise SpuStop(f"stop at 0x{pc:x}")
        # ---------------- loads / stores
        elif n == "lqd":
            r[rt][:] = self.lq(self.pref(ra) + (f["i10"] << 4))
        elif n == "stqd":
            self.sq(self.pref(ra) + (f["i10"] << 4), bytes(r[rt]))
        elif n == "lqx":
            r[rt][:] = self.lq(self.pref(ra) + self.pref(rb))
        elif n == "stqx":
            self.sq(self.pref(ra) + self.pref(rb), bytes(r[rt]))
        elif n == "lqa":
            r[rt][:] = self.lq(sext(f["i16"], 16) << 2)
        elif n == "stqa":
            self.sq(sext(f["i16"], 16) << 2, bytes(r[rt]))
        elif n == "lqr":
            r[rt][:] = self.lq(pc + (sext(f["i16"], 16) << 2))
        elif n == "stqr":
            self.sq(pc + (sext(f["i16"], 16) << 2), bytes(r[rt]))
        # ---------------- immediates
        elif n == "il":
            v = sext(f["i16"], 16)
            self.set_w(rt, [v] * 4)
        elif n == "ilh":
            self.r[rt][:] = _p16([f["i16"]] * 8)
        elif n == "ilhu":
            self.set_w(rt, [f["i16"] << 16] * 4)
        elif n == "iohl":
            self.set_w(rt, [x | f["i16"] for x in self.w(rt)])
        elif n == "ila":
            self.set_w(rt, [f["i18"]] * 4)
        elif n == "fsmbi":
            i = f["i16"]
            r[rt][:] = bytes(0xFF if (i >> (15 - k)) & 1 else 0 for k in range(16))
        # ---------------- shuffles / masks
        elif n == "shufb":
            a, b, c = bytes(r[ra]), bytes(r[rb]), bytes(r[f["rc"]])
            out = bytearray(16)
            for k in range(16):
                s = c[k]
                if s & 0x80:
                    out[k] = 0x00 if (s & 0xC0) == 0x80 else (0xFF if (s & 0xE0) == 0xC0 else 0x80)
                else:
                    out[k] = (a + b)[s & 0x1F]
            r[rt][:] = out
        elif n == "selb":
            a, b, c = r[ra], r[rb], r[f["rc"]]
            r[rt][:] = bytes((a[k] & ~c[k] | b[k] & c[k]) & 0xFF for k in range(16))
        elif n in ("cbd", "chd", "cwd", "cdd", "cbx", "chx", "cwx", "cdx"):
            base = self.pref(ra) + (f["i7"] if n in ("cbd", "chd", "cwd", "cdd") else self.pref(rb))
            m = bytearray(range(0x10, 0x20))
            if n[1] == "b":
                m[base & 15] = 0x03
            elif n[1] == "h":
                o = base & 14
                m[o:o + 2] = b"\x02\x03"
            elif n[1] == "w":
                o = base & 12
                m[o:o + 4] = b"\x00\x01\x02\x03"
            else:
                o = base & 8
                m[o:o + 8] = bytes(range(8))
            r[rt][:] = m
        elif n in ("fsm", "fsmh", "fsmb"):
            v = self.pref(ra)
            if n == "fsm":
                bits = v & 0xF
                r[rt][:] = b"".join((b"\xff" * 4 if (bits >> (3 - k)) & 1 else b"\0" * 4) for k in range(4))
            elif n == "fsmh":
                bits = v & 0xFF
                r[rt][:] = b"".join((b"\xff" * 2 if (bits >> (7 - k)) & 1 else b"\0" * 2) for k in range(8))
            else:
                bits = v & 0xFFFF
                r[rt][:] = bytes(0xFF if (bits >> (15 - k)) & 1 else 0 for k in range(16))
        elif n in ("gb", "gbh", "gbb"):
            if n == "gb":
                v = 0
                for x in self.w(ra):
                    v = (v << 1) | (x & 1)
            elif n == "gbh":
                v = 0
                for x in _u16s(r[ra]):
                    v = (v << 1) | (x & 1)
            else:
                v = 0
                for x in r[ra]:
                    v = (v << 1) | (x & 1)
            self.set_w(rt, [v, 0, 0, 0])
        # ---------------- quadword rotates / shifts
        elif n in ("rotqby", "rotqbyi", "rotqbybi", "shlqby", "shlqbyi", "shlqbybi",
                   "rotqmby", "rotqmbyi", "rotqmbybi"):
            if n.endswith("bi") and n not in ("rotqbyi", "shlqbyi", "rotqmbyi"):
                s = (self.pref(rb) >> 3)
            elif n.endswith("i"):
                s = f["i7"]
            else:
                s = self.pref(rb)
            a = bytes(r[ra])
            if n.startswith("rotqby"):
                s &= 15
                r[rt][:] = a[s:] + a[:s]
            elif n.startswith("shlqby"):
                s &= 31
                r[rt][:] = (a + bytes(16))[s:s + 16] if s < 16 else bytes(16)
            else:
                s = (-s) & 31
                r[rt][:] = (bytes(16) + a)[16 - s:32 - s] if s < 16 else bytes(16)
        elif n in ("rotqbi", "rotqbii", "shlqbi", "shlqbii", "rotqmbi", "rotqmbii"):
            s = f["i7"] if n.endswith("ii") else self.pref(rb)
            v = int.from_bytes(r[ra], "big")
            if n.startswith("rotqbi"):
                s &= 7
                v = ((v << s) | (v >> (128 - s))) & ((1 << 128) - 1)
            elif n.startswith("shlqbi"):
                s &= 7
                v = (v << s) & ((1 << 128) - 1)
            else:
                s = (-s) & 7
                v >>= s
            r[rt][:] = v.to_bytes(16, "big")
        elif n == "orx":
            v = 0
            for x in self.w(ra):
                v |= x
            self.set_w(rt, [v, 0, 0, 0])
        # ---------------- word ALU
        else:
            self._alu(n, f, rt, ra, rb)
        self.pc = npc

    def _alu(self, n, f, rt, ra, rb):
        A = self.w(ra) if ra is not None else None
        B = self.w(rb) if rb is not None else None
        i10 = f.get("i10")
        i7 = f.get("i7")
        out = None
        H = None
        if n == "a":
            out = [x + y for x, y in zip(A, B)]
        elif n == "ai":
            out = [x + i10 for x in A]
        elif n == "sf":
            out = [y - x for x, y in zip(A, B)]
        elif n == "sfi":
            out = [i10 - x for x in A]
        elif n == "ah":
            H = [x + y for x, y in zip(_u16s(self.r[ra]), _u16s(self.r[rb]))]
        elif n == "ahi":
            H = [x + i10 for x in _u16s(self.r[ra])]
        elif n == "sfh":
            H = [y - x for x, y in zip(_u16s(self.r[ra]), _u16s(self.r[rb]))]
        elif n == "sfhi":
            H = [i10 - x for x in _u16s(self.r[ra])]
        elif n == "cg":
            out = [1 if x + y > M32 else 0 for x, y in zip(A, B)]
        elif n == "bg":
            out = [1 if y >= x else 0 for x, y in zip(A, B)]
        elif n == "addx":
            T = self.w(rt)
            out = [x + y + (t & 1) for x, y, t in zip(A, B, T)]
        elif n == "sfx":
            T = self.w(rt)
            out = [y - x - (0 if t & 1 else 1) for x, y, t in zip(A, B, T)]
        elif n in ("and", "or", "xor", "nand", "nor", "andc", "orc", "eqv"):
            fn = {"and": lambda x, y: x & y, "or": lambda x, y: x | y, "xor": lambda x, y: x ^ y,
                  "nand": lambda x, y: ~(x & y), "nor": lambda x, y: ~(x | y), "andc": lambda x, y: x & ~y,
                  "orc": lambda x, y: x | ~y, "eqv": lambda x, y: ~(x ^ y)}[n]
            out = [fn(x, y) for x, y in zip(A, B)]
        elif n in ("andi", "ori", "xori"):
            fn = {"andi": lambda x: x & (i10 & M32), "ori": lambda x: x | (i10 & M32),
                  "xori": lambda x: x ^ (i10 & M32)}[n]
            out = [fn(x) for x in A]
        elif n in ("andhi", "orhi", "xorhi"):
            v = i10 & 0xFFFF
            fn = {"andhi": lambda x: x & v, "orhi": lambda x: x | v, "xorhi": lambda x: x ^ v}[n]
            H = [fn(x) for x in _u16s(self.r[ra])]
        elif n in ("andbi", "orbi", "xorbi"):
            v = i10 & 0xFF
            fn = {"andbi": lambda x: x & v, "orbi": lambda x: x | v, "xorbi": lambda x: x ^ v}[n]
            self.r[rt][:] = bytes(fn(x) for x in self.r[ra])
            return
        elif n in ("ceq", "cgt", "clgt"):
            fn = {"ceq": lambda x, y: x == y, "cgt": lambda x, y: _s32(x) > _s32(y),
                  "clgt": lambda x, y: x > y}[n]
            out = [M32 if fn(x, y) else 0 for x, y in zip(A, B)]
        elif n in ("ceqi", "cgti", "clgti"):
            fn = {"ceqi": lambda x: x == (i10 & M32), "cgti": lambda x: _s32(x) > i10,
                  "clgti": lambda x: x > (i10 & M32)}[n]
            out = [M32 if fn(x) else 0 for x in A]
        elif n in ("ceqh", "cgth", "clgth", "ceqhi", "cgthi", "clgthi"):
            a16 = _u16s(self.r[ra])
            b16 = _u16s(self.r[rb]) if n in ("ceqh", "cgth", "clgth") else [i10 & 0xFFFF] * 8
            fn = {"ceq": lambda x, y: x == y, "cgt": lambda x, y: _s16(x) > _s16(y),
                  "clg": lambda x, y: x > y}[n[:3]]
            H = [0xFFFF if fn(x, y) else 0 for x, y in zip(a16, b16)]
        elif n in ("ceqb", "cgtb", "clgtb", "ceqbi", "cgtbi", "clgtbi"):
            a8 = list(self.r[ra])
            b8 = list(self.r[rb]) if n in ("ceqb", "cgtb", "clgtb") else [i10 & 0xFF] * 16
            sb = lambda x: x - 256 if x > 127 else x
            fn = {"ceq": lambda x, y: x == y, "cgt": lambda x, y: sb(x) > sb(y),
                  "clg": lambda x, y: x > y}[n[:3]]
            self.r[rt][:] = bytes(0xFF if fn(x, y) else 0 for x, y in zip(a8, b8))
            return
        elif n in ("shl", "shli"):
            out = [(x << ((y if n == "shl" else i7) & 0x3F)) if ((y if n == "shl" else i7) & 0x3F) < 32 else 0
                   for x, y in zip(A, B if n == "shl" else A)]
        elif n in ("rot", "roti"):
            out = []
            for x, y in zip(A, B if n == "rot" else A):
                s = (y if n == "rot" else i7) & 31
                out.append(((x << s) | (x >> (32 - s))) if s else x)
        elif n in ("rotm", "rotmi", "rotma", "rotmai"):
            out = []
            for x, y in zip(A, B if n in ("rotm", "rotma") else A):
                s = (-(y if n in ("rotm", "rotma") else i7)) & 63
                if n.startswith("rotma"):
                    out.append(_s32(x) >> min(s, 31))
                else:
                    out.append(x >> s if s < 32 else 0)
        elif n in ("shlh", "shlhi", "roth", "rothi", "rothm", "rothmi", "rotmah", "rotmahi"):
            a16 = _u16s(self.r[ra])
            b16 = _u16s(self.r[rb]) if n in ("shlh", "roth", "rothm", "rotmah") else [i7 & 0xFFFF] * 8
            H = []
            for x, y in zip(a16, b16):
                if n.startswith("shlh"):
                    s = y & 0x1F
                    H.append(x << s if s < 16 else 0)
                elif n.startswith("rothm"):
                    s = (-y) & 0x1F
                    H.append(x >> s if s < 16 else 0)
                elif n.startswith("rotmah"):
                    s = (-y) & 0x1F
                    H.append(_s16(x) >> min(s, 15))
                else:
                    s = y & 15
                    H.append(((x << s) | (x >> (16 - s))) & 0xFFFF)
        elif n == "clz":
            out = [32 - x.bit_length() for x in A]
        elif n == "cntb":
            self.r[rt][:] = bytes(bin(x).count("1") for x in self.r[ra])
            return
        elif n == "xsbh":
            H = [_s16(((x & 0xFF) ^ 0x80) - 0x80) for x in _u16s(self.r[ra])]
        elif n == "xshw":
            out = [_s16(x & 0xFFFF) for x in A]
        elif n == "xswd":
            out = []
            for k in (1, 3):
                v = _s32(A[k])
                out += [(v >> 32) & M32, v & M32]
        elif n in ("mpy", "mpyu", "mpyh", "mpyhh", "mpyhhu", "mpys", "mpyi", "mpyui", "mpya"):
            if n == "mpyi":
                out = [_s16(x) * i10 for x in A]
            elif n == "mpyui":
                out = [(x & 0xFFFF) * (i10 & 0xFFFF) for x in A]
            elif n == "mpy":
                out = [_s16(x) * _s16(y) for x, y in zip(A, B)]
            elif n == "mpyu":
                out = [(x & 0xFFFF) * (y & 0xFFFF) for x, y in zip(A, B)]
            elif n == "mpyh":
                out = [((x >> 16) * (y & 0xFFFF)) << 16 for x, y in zip(A, B)]
            elif n == "mpyhh":
                out = [_s16(x >> 16) * _s16(y >> 16) for x, y in zip(A, B)]
            elif n == "mpyhhu":
                out = [(x >> 16) * (y >> 16) for x, y in zip(A, B)]
            elif n == "mpys":
                out = [(_s16(x) * _s16(y)) >> 16 for x, y in zip(A, B)]
            elif n == "mpya":
                C = self.w(f["rc"])
                out = [_s16(x) * _s16(y) + c for x, y, c in zip(A, B, C)]
        elif n in ("fa", "fs", "fm", "fma", "fms", "fnms"):
            fa = [_f(x) for x in A]
            fb = [_f(x) for x in B]
            if n == "fa":
                out = [_fi(x + y) for x, y in zip(fa, fb)]
            elif n == "fs":
                out = [_fi(x - y) for x, y in zip(fa, fb)]
            elif n == "fm":
                out = [_fi(x * y) for x, y in zip(fa, fb)]
            else:
                fc = [_f(x) for x in self.w(f["rc"])]
                if n == "fma":
                    out = [_fi(x * y + c) for x, y, c in zip(fa, fb, fc)]
                elif n == "fms":
                    out = [_fi(x * y - c) for x, y, c in zip(fa, fb, fc)]
                else:
                    out = [_fi(c - x * y) for x, y, c in zip(fa, fb, fc)]
        elif n in ("fcgt", "fceq", "fcmgt", "fcmeq"):
            fa = [_f(x) for x in A]
            fb = [_f(x) for x in B]
            if n.startswith("fcm"):
                fa, fb = [abs(x) for x in fa], [abs(x) for x in fb]
            out = [M32 if (x > y if "gt" in n else x == y) else 0 for x, y in zip(fa, fb)]
        elif n in ("frest", "frsqest"):
            out = [_fi(1.0 / _f(x)) if _f(x) else 0x7F7FFFFF for x in A] if n == "frest" else \
                  [_fi(abs(_f(x)) ** -0.5) if _f(x) else 0x7F7FFFFF for x in A]
        elif n == "fi":
            out = B
        elif n in ("csflt", "cuflt", "cflts", "cfltu"):
            sc = f["i8"]
            if n in ("csflt", "cuflt"):
                div = 2.0 ** (155 - sc)
                out = [_fi((_s32(x) if n == "csflt" else x) / div) for x in A]
            else:
                mul = 2.0 ** (173 - sc)
                out = []
                for x in A:
                    v = _f(x) * mul
                    if n == "cflts":
                        v = max(-2**31, min(2**31 - 1, int(v)))
                    else:
                        v = max(0, min(M32, int(v)))
                    out.append(v)
        elif n == "sumb":
            out = []
            a8, b8 = list(self.r[ra]), list(self.r[rb])
            for k in range(4):
                out.append(((sum(b8[4 * k:4 * k + 4]) & 0xFFFF) << 16) | (sum(a8[4 * k:4 * k + 4]) & 0xFFFF))
        elif n == "absdb":
            self.r[rt][:] = bytes(abs(x - y) for x, y in zip(self.r[ra], self.r[rb]))
            return
        elif n == "avgb":
            self.r[rt][:] = bytes((x + y + 1) >> 1 for x, y in zip(self.r[ra], self.r[rb]))
            return
        elif n in ("rdch", "rchcnt", "wrch", "mfspr", "mtspr", "fscrrd"):
            # channels: report as empty / always ready
            if n in ("rdch", "rchcnt", "mfspr", "fscrrd"):
                out = [1 if n == "rchcnt" else 0, 0, 0, 0]
            else:
                return
        else:
            raise SpuUnimplemented(f"{n} at 0x{self.pc:x}")
        if H is not None:
            self.r[rt][:] = _p16(H)
        else:
            self.set_w(rt, out)
