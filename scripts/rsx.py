"""Decoders for RSX (NV47) vertex and fragment program microcode.

Bitfield layouts follow the public nv40 documentation / RPCS3 decompiler.
Both decoders produce a list of `Insn` objects with plain-Python operands,
which `hlsl_gen.py` turns into HLSL.

Vertex program: 4 big-endian u32 words per instruction.
Fragment program: 4 u32 words per slot, each big-endian with its 16-bit
halves swapped; an instruction that reads a constant is followed by one
16-byte literal slot (same halfword swap).
"""
import struct
from dataclasses import dataclass, field

SWZ = "xyzw"

# ------------------------------------------------------------------ vertex --
VEC_OPS = {0: "NOP", 1: "MOV", 2: "MUL", 3: "ADD", 4: "MAD", 5: "DP3", 6: "DPH", 7: "DP4",
           8: "DST", 9: "MIN", 10: "MAX", 11: "SLT", 12: "SGE", 13: "ARL", 14: "FRC",
           15: "FLR", 16: "SEQ", 17: "SFL", 18: "SGT", 19: "SLE", 20: "SNE", 21: "STR",
           22: "SSG", 25: "TXL"}
SCA_OPS = {0: "NOP", 1: "MOV", 2: "RCP", 3: "RCC", 4: "RSQ", 5: "EXP", 6: "LOG", 7: "LIT",
           8: "BRA", 9: "BRI", 10: "CAL", 11: "CLI", 12: "RET", 13: "LG2", 14: "EX2",
           15: "SIN", 16: "COS", 17: "BRB", 18: "CLB", 19: "PSH", 20: "POP"}
# operands each vector op reads (src slots)
VEC_SRCS = {"MOV": (0,), "MUL": (0, 1), "ADD": (0, 2), "MAD": (0, 1, 2), "DP3": (0, 1),
            "DPH": (0, 1), "DP4": (0, 1), "DST": (0, 1), "MIN": (0, 1), "MAX": (0, 1),
            "SLT": (0, 1), "SGE": (0, 1), "ARL": (0,), "FRC": (0,), "FLR": (0,),
            "SEQ": (0, 1), "SFL": (), "SGT": (0, 1), "SLE": (0, 1), "SNE": (0, 1),
            "STR": (), "SSG": (0,), "TXL": (0,)}
COND = {0: "FL", 1: "LT", 2: "EQ", 3: "LE", 4: "GT", 5: "NE", 6: "GE", 7: "TR"}


@dataclass
class Src:
    kind: str            # 'r' temp, 'v' input attr, 'c' constant, 'lit' literal (FP)
    index: int
    swizzle: str
    neg: bool = False
    abs: bool = False
    rel: str = ""        # VP relative addressing: e.g. "a0.x"
    value: tuple = ()    # FP literal value
    half: bool = False   # FP: H register


@dataclass
class Dst:
    kind: str            # 'r', 'o', 'a' (address), 'cc' (condition only)
    index: int
    mask: str
    half: bool = False


@dataclass
class Insn:
    op: str
    dst: Dst
    srcs: list
    sat: bool = False
    tex: int = -1
    cond: tuple = None       # (test, cc_index, swizzle) or None
    set_cc: int = -1         # which CC register is updated, -1 none
    scale: int = 0           # FP result scale exponent (x2=1, x4=2, x8=3, /2=-1...)
    end: bool = False
    pc: int = 0
    extra: dict = field(default_factory=dict)


def _bits(v, lo, n):
    return (v >> lo) & ((1 << n) - 1)


def _vp_src(raw, d0, d1, d3, slot):
    rt = _bits(raw, 0, 2)
    sw = "".join(SWZ[_bits(raw, s, 2)] for s in (14, 12, 10, 8))
    neg = bool(_bits(raw, 16, 1))
    ab = bool(_bits(d0, 21 + slot, 1))
    if rt == 1:
        return Src("r", _bits(raw, 2, 6), sw, neg, ab)
    if rt == 2:
        rel = ""
        if _bits(d0, 27, 1):  # index_input (relative input addressing)
            rel = f"a{_bits(d0, 24, 1)}.{SWZ[_bits(d0, 0, 2)]}"
        return Src("v", _bits(d1, 8, 4), sw, neg, ab, rel)
    if rt == 3:
        rel = f"a{_bits(d0, 24, 1)}.{SWZ[_bits(d0, 0, 2)]}" if _bits(d3, 1, 1) else ""
        return Src("c", _bits(d1, 12, 10), sw, neg, ab, rel)
    return Src("r", 0, sw, neg, ab)  # rt==0: undefined/unused


def decode_vp(code: bytes):
    out = []
    n = len(code) // 16
    for pc in range(n):
        d0, d1, d2, d3 = struct.unpack_from(">4I", code, pc * 16)
        src0 = _bits(d2, 23, 9) | (_bits(d1, 0, 8) << 9)
        src1 = _bits(d2, 6, 17)
        src2 = _bits(d3, 21, 11) | (_bits(d2, 0, 6) << 11)
        srcs = [_vp_src(s, d0, d1, d3, i) for i, s in enumerate((src0, src1, src2))]
        vop = VEC_OPS.get(_bits(d1, 22, 5), f"VEC{_bits(d1, 22, 5)}")
        sop = SCA_OPS.get(_bits(d1, 27, 5), f"SCA{_bits(d1, 27, 5)}")
        cond = None
        if _bits(d0, 13, 1):
            csw = "".join(SWZ[_bits(d0, s, 2)] for s in (8, 6, 4, 2))
            cond = (COND[_bits(d0, 10, 3)], _bits(d0, 25, 1), csw)
        set_cc = _bits(d0, 25, 1) if (_bits(d0, 14, 1) or _bits(d0, 29, 1)) else -1
        sat = bool(_bits(d0, 26, 1))
        end = bool(_bits(d3, 0, 1))
        dst_out = _bits(d3, 2, 5)
        vmask = "".join(c for c, b in zip(SWZ, (16, 15, 14, 13)) if _bits(d3, b, 1))
        smask = "".join(c for c, b in zip(SWZ, (20, 19, 18, 17)) if _bits(d3, b, 1))

        if vop != "NOP":
            if vop == "ARL":
                dst = Dst("a", _bits(d0, 24, 1), vmask)
            elif _bits(d0, 30, 1):
                dst = Dst("o", dst_out, vmask) if dst_out != 0x1F else Dst("cc", 0, vmask)
            else:
                t = _bits(d0, 15, 6)
                dst = Dst("r", t, vmask) if t != 0x3F else Dst("cc", 0, vmask)
            ins = Insn(vop, dst, [srcs[i] for i in VEC_SRCS.get(vop, (0, 1, 2))], sat,
                       _bits(d2, 8, 2) if vop == "TXL" else -1, cond, set_cc, end=end, pc=pc)
            out.append(ins)
        if sop != "NOP":
            t = _bits(d3, 7, 6)
            if sop in ("BRA", "BRI", "CAL", "CLI", "RET", "BRB", "CLB", "PSH", "POP"):
                tgt = (_bits(d2, 0, 6) << 3) | _bits(d3, 29, 3)
                ins = Insn(sop, Dst("cc", 0, ""), [], cond=cond, pc=pc, end=end,
                           extra={"target": tgt, "brb_index": _bits(d3, 23, 5),
                                  "brb_true": bool(_bits(d3, 28, 1))})
            else:
                dst = Dst("r", t, smask) if t != 0x3F else (
                    Dst("o", dst_out, smask) if dst_out != 0x1F else Dst("cc", 0, smask))
                s2 = srcs[2]
                ins = Insn(sop, dst, [s2], sat, cond=cond, set_cc=set_cc, end=end, pc=pc)
                ins.extra["sca"] = True
            out.append(ins)
        if vop == "NOP" and sop == "NOP":
            out.append(Insn("NOP", Dst("cc", 0, ""), [], end=end, pc=pc))
        if end:
            break
    return out


# ---------------------------------------------------------------- fragment --
FP_OPS = {0x00: "NOP", 0x01: "MOV", 0x02: "MUL", 0x03: "ADD", 0x04: "MAD", 0x05: "DP3",
          0x06: "DP4", 0x07: "DST", 0x08: "MIN", 0x09: "MAX", 0x0A: "SLT", 0x0B: "SGE",
          0x0C: "SLE", 0x0D: "SGT", 0x0E: "SNE", 0x0F: "SEQ", 0x10: "FRC", 0x11: "FLR",
          0x12: "KIL", 0x13: "PK4", 0x14: "UP4", 0x15: "DDX", 0x16: "DDY", 0x17: "TEX",
          0x18: "TXP", 0x19: "TXD", 0x1A: "RCP", 0x1B: "RSQ", 0x1C: "EX2", 0x1D: "LG2",
          0x1E: "LIT", 0x1F: "LRP", 0x20: "STR", 0x21: "SFL", 0x22: "COS", 0x23: "SIN",
          0x24: "PK2", 0x25: "UP2", 0x26: "POW", 0x27: "PKB", 0x28: "UPB", 0x29: "PK16",
          0x2A: "UP16", 0x2B: "BEM", 0x2C: "PKG", 0x2D: "UPG", 0x2E: "DP2A", 0x2F: "TXL",
          0x31: "TXB", 0x33: "TEXBEM", 0x34: "TXPBEM", 0x35: "BEMLUM", 0x36: "REFL",
          0x37: "TIMESWTEX", 0x38: "DP2", 0x39: "NRM", 0x3A: "DIV", 0x3B: "DIVSQ",
          0x3C: "LIF", 0x3D: "FENCT", 0x3E: "FENCB"}
FP_BRANCH = {0x40: "BRK", 0x41: "CAL", 0x42: "IFE", 0x43: "LOOP", 0x44: "REP", 0x45: "RET"}
FP_NSRC = {"NOP": 0, "MOV": 1, "MUL": 2, "ADD": 2, "MAD": 3, "DP3": 2, "DP4": 2, "DST": 2,
           "MIN": 2, "MAX": 2, "SLT": 2, "SGE": 2, "SLE": 2, "SGT": 2, "SNE": 2, "SEQ": 2,
           "FRC": 1, "FLR": 1, "KIL": 0, "PK4": 1, "UP4": 1, "DDX": 1, "DDY": 1, "TEX": 1,
           "TXP": 1, "TXD": 3, "RCP": 1, "RSQ": 1, "EX2": 1, "LG2": 1, "LIT": 1, "LRP": 3,
           "STR": 0, "SFL": 0, "COS": 1, "SIN": 1, "PK2": 1, "UP2": 1, "POW": 2, "PKB": 1,
           "UPB": 1, "PK16": 1, "UP16": 1, "PKG": 1, "UPG": 1, "DP2A": 3, "TXL": 2, "TXB": 2,
           "REFL": 2, "DP2": 2, "NRM": 1, "DIV": 2, "DIVSQ": 2, "LIF": 1,
           "FENCT": 0, "FENCB": 0}
FP_SCALE = {0: 0, 1: 1, 2: 2, 3: 3, 5: -1, 6: -2, 7: -3}


def _sw16(v):
    return ((v >> 16) | (v << 16)) & 0xFFFFFFFF


def _fp_words(code, slot):
    return [_sw16(w) for w in struct.unpack_from(">4I", code, slot * 16)]


def _fp_src(raw, attr, lit, abs_bit):
    rt = _bits(raw, 0, 2)
    sw = "".join(SWZ[_bits(raw, s, 2)] for s in (9, 11, 13, 15))
    neg = bool(_bits(raw, 17, 1))
    half = bool(_bits(raw, 8, 1))
    if rt == 0:
        return Src("r", _bits(raw, 2, 6), sw, neg, abs_bit, half=half)
    if rt == 1:
        return Src("v", attr, sw, neg, abs_bit)
    if rt == 2:
        return Src("lit", 0, sw, neg, abs_bit, value=lit)
    return Src("r", 0, sw, neg, abs_bit)


def decode_fp(code: bytes):
    out = []
    n = len(code) // 16
    slot = 0
    while slot < n:
        w = _fp_words(code, slot)
        dst, s0, s1, s2 = w
        types = (_bits(s0, 0, 2), _bits(s1, 0, 2), _bits(s2, 0, 2))
        lit = ()
        lit_slot = -1
        if 2 in types and slot + 1 < n:
            lit_slot = slot + 1
            lw = _fp_words(code, lit_slot)
            lit = struct.unpack("<4f", struct.pack("<4I", *lw))
        op_id = _bits(dst, 24, 6) | (0x40 if _bits(s1, 31, 1) else 0)
        op = FP_BRANCH.get(op_id) or FP_OPS.get(op_id & 0x3F, f"OP{op_id:02X}")
        attr = _bits(dst, 13, 4)
        abs0, abs1, abs2 = bool(_bits(s0, 29, 1)), bool(_bits(s1, 18, 1)), bool(_bits(s2, 18, 1))
        srcs = [_fp_src(s0, attr, lit, abs0), _fp_src(s1, attr, lit, abs1),
                _fp_src(s2, attr, lit, abs2)]
        mask = "".join(c for c, b in zip(SWZ, (9, 10, 11, 12)) if _bits(dst, b, 1))
        no_dest = bool(_bits(dst, 30, 1))
        d = Dst("cc" if no_dest else "r", _bits(dst, 1, 6), mask, half=bool(_bits(dst, 7, 1)))
        cond = None
        csw = "".join(SWZ[_bits(s0, s, 2)] for s in (21, 23, 25, 27))
        lt, eq, gt = _bits(s0, 18, 1), _bits(s0, 19, 1), _bits(s0, 20, 1)
        test = {(0, 0, 0): "FL", (1, 0, 0): "LT", (0, 1, 0): "EQ", (1, 1, 0): "LE",
                (0, 0, 1): "GT", (1, 0, 1): "NE", (0, 1, 1): "GE", (1, 1, 1): "TR"}[(lt, eq, gt)]
        if test != "TR":
            cond = (test, _bits(s0, 31, 1), csw)
        ins = Insn(op, d, srcs[:FP_NSRC.get(op, 3)], bool(_bits(dst, 31, 1)), _bits(dst, 17, 4),
                   cond, _bits(s0, 30, 1) if _bits(dst, 8, 1) else -1,
                   FP_SCALE.get(_bits(s1, 28, 3), 0), bool(_bits(dst, 0, 1)), slot)
        ins.extra["bx2"] = bool(_bits(dst, 21, 1))
        ins.extra["prec"] = _bits(dst, 22, 2)
        ins.extra["lit_slot"] = lit_slot
        if op in FP_BRANCH.values():
            ins.extra.update(raw=(dst, s0, s1, s2))
        out.append(ins)
        slot = lit_slot + 1 if lit_slot >= 0 else slot + 1
        if ins.end:
            break
    return out


# ------------------------------------------------------------- disassembly --
def fmt_src(s: Src):
    if s.kind == "lit":
        base = "{" + ", ".join(f"{v:g}" for v in s.value) + "}"
    else:
        base = f"{'h' if s.half else s.kind}{s.index}"
        if s.rel:
            base = f"{s.kind}[{s.rel}+{s.index}]"
    if s.swizzle != "xyzw":
        base += "." + s.swizzle
    if s.abs:
        base = f"|{base}|"
    return ("-" if s.neg else "") + base


def fmt_insn(i: Insn):
    d = i.dst
    dn = "cc" if d.kind == "cc" else f"{'h' if d.half else d.kind}{d.index}"
    if d.mask and d.mask != "xyzw":
        dn += "." + d.mask
    s = f"{i.pc:3d}: {i.op}{'_SAT' if i.sat else ''} {dn}"
    if i.srcs:
        s += ", " + ", ".join(fmt_src(x) for x in i.srcs)
    if i.tex >= 0 and i.op in ("TEX", "TXP", "TXL", "TXB", "TXD"):
        s += f", tex{i.tex}"
    if i.cond:
        s += f"  ({i.cond[0]} cc{i.cond[1]}.{i.cond[2]})"
    if i.set_cc >= 0:
        s += f"  [set cc{i.set_cc}]"
    if i.end:
        s += "  END"
    return s


if __name__ == "__main__":
    import sys
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    import cgx
    e = cgx.parse(open(sys.argv[1], "rb").read())
    want = sys.argv[2] if len(sys.argv) > 2 else None
    for kind, progs, dec in (("VS", e.vs, decode_vp), ("PS", e.ps, decode_fp)):
        for p in progs:
            if not p.code or (want and p.name != want):
                continue
            print(f"== {kind} {p.name}  vars={p.vars}")
            if kind == "VS":
                print(f"   literals={p.literals}")
            else:
                print(f"   patches={p.patches} fp_info={p.fp_info.hex()}")
            for ins in dec(p.code):
                print("   " + fmt_insn(ins))
