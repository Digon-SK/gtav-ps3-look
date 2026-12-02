"""Decompile a PC SM4/SM5 pixel shader (DXBC) into equivalent HLSL.

The output keeps every register binding (cbN, tN, sN) and the input/output signature of
the original, and translates each instruction 1:1 with its exact semantics (registers
hold raw 32-bit values; integer ops reinterpret them). Recompiled, the result must
render pixel-identical to the original; that is the base for PC shaders edited to
reproduce the PS3 look.

    hlsl = decompile_ps(blob)          # raises Unsupported on anything not handled
"""
import re
import struct

import d3dc
import dxbc


class Unsupported(Exception):
    pass


SW = "xyzw"
INTERP = {"linear": "", "linear centroid": "centroid ", "linear noperspective": "noperspective ",
          "linear noperspective centroid": "noperspective centroid ", "constant": "nointerpolation ",
          "linear sample": "sample ", "linear noperspective sample": "noperspective sample "}
TEX_DIM = {"texture1d": ("Texture1D", 1), "texture2d": ("Texture2D", 2), "texture2darray": ("Texture2DArray", 3),
           "texture3d": ("Texture3D", 3), "texturecube": ("TextureCube", 3), "texture2dms": ("Texture2DMS", 2),
           "texturecubearray": ("TextureCubeArray", 4), "texture1darray": ("Texture1DArray", 2)}
LOAD_DIM = {"Texture1D": 2, "Texture2D": 3, "Texture2DArray": 4, "Texture3D": 4, "Texture2DMS": 2,
            "Texture1DArray": 3}

FLOAT_OPS = {"add", "mul", "mad", "div", "min", "max", "frc", "rsq", "sqrt", "log", "exp", "round_ni",
             "round_pi", "round_z", "round_ne", "dp2", "dp3", "dp4", "rcp", "deriv_rtx", "deriv_rty",
             "deriv_rtx_coarse", "deriv_rty_coarse", "deriv_rtx_fine", "deriv_rty_fine", "lt", "ge", "eq",
             "ne", "sincos", "ftoi", "ftou", "f32tof16"}
INT_OPS = {"iadd", "imul", "ishl", "ishr", "ushr", "and", "or", "xor", "not", "ineg", "ieq", "ine", "ilt",
           "ige", "ult", "uge", "imax", "imin", "umax", "umin", "itof", "utof", "imad", "umad", "udiv",
           "countbits", "bfrev", "f16tof32", "ubfe", "ibfe", "bfi"}
UNSIGNED = {"ushr", "and", "or", "xor", "not", "ult", "uge", "umax", "umin", "utof", "umad", "udiv",
            "countbits", "bfrev", "f16tof32", "ubfe", "bfi"}


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def lit_values(body):
    return [x.strip() for x in body.split(",")]


def lit_bits(v):
    if v.lower().startswith("0x") or v.lower().startswith("-0x"):
        return int(v, 16) & 0xFFFFFFFF
    if re.fullmatch(r"-?\d+", v):
        return int(v) & 0xFFFFFFFF
    f = float(v.replace("#INF", "inf").replace("#IND", "nan"))
    return struct.unpack("<I", struct.pack("<f", f))[0]


def fmt_float_bits(b):
    f = struct.unpack("<f", struct.pack("<I", b))[0]
    if f != f or abs(f) == float("inf") or (b & 0x7F800000) == 0 and b & 0x7FFFFF:
        return f"asfloat(0x{b:08x}u)"
    r = repr(f)
    if "e" not in r and "." not in r:
        r += ".0"
    return f"({r})"


class Gen:
    def __init__(self, blob):
        self.blob = blob
        self.refl = dxbc.parse(blob)
        # hex literals: exact bits (the default listing rounds them to 6 decimals)
        self.asm = d3dc.disassemble(blob, 0x80).replace("\r", "").replace("\x00", "").split("\n")
        self.decl = []
        self.tex = {}          # slot -> (hlsl type, coord dims, return kind)
        self.samplers = {}
        self.cbs = {}
        self.icb = None
        self.xtemps = {}
        self.ntemps = 0
        self.inputs = []       # (register, interpolation)
        self.body = []
        self.indent = 1
        self.used_out = set()
        self.depth_out = None

    # ---------------------------------------------------------------- operands --
    def index_expr(self, idx):
        idx = idx.strip()
        m = re.fullmatch(r"(\w+)\.([xyzw]) \+ (\d+)", idx)
        if m:
            reg = self.reg_raw(m.group(1)) + "." + m.group(2)
            return f"asint({reg}) + {m.group(3)}"
        if re.fullmatch(r"\d+", idx):
            return idx
        raise Unsupported(f"index {idx}")

    def reg_raw(self, name):
        if re.fullmatch(r"[rvo]\d+", name):
            return name
        raise Unsupported(f"register {name}")

    def src(self, tok, kind, lanes=4):
        """HLSL float4 (or int4/uint4 for kind 'i'/'u') expression for a source operand,
        swizzled to dest positions. kind: f (float), i, u, b (raw bits as float)."""
        tok = tok.strip()
        neg = tok.startswith("-")
        if neg:
            tok = tok[1:]
        absv = tok.startswith("|") and tok.endswith("|")
        if absv:
            tok = tok[1:-1]
        m = re.fullmatch(r"l\((.*)\)", tok)
        if m:
            vals = lit_values(m.group(1))
            if len(vals) == 1:
                vals = vals * 4
            bits = [lit_bits(v) for v in vals]
            if kind in ("i", "u"):
                t = "int4" if kind == "i" else "uint4"
                e = f"{t}(" + ", ".join(str(b - (1 << 32) if kind == "i" and b >= 1 << 31 else b) +
                                        ("" if kind == "i" else "u") for b in bits) + ")"
            else:
                e = "float4(" + ", ".join(fmt_float_bits(b) for b in bits) + ")"
            base = e
        else:
            m = re.fullmatch(r"([a-z]+)(\d*)(\[(.+?)\])?(\[(.+?)\])?(\.([xyzw]+))?", tok)
            if not m:
                raise Unsupported(f"operand {tok}")
            kindr, num, _a, i1, _b, i2, _c, swz = m.groups()
            if kindr in ("r", "v", "o"):
                base = f"{kindr}{num}"
                if kindr == "o":
                    raise Unsupported("reading an output")
            elif kindr == "cb":
                self.cbs.setdefault(int(num), 0)
                base = f"cb{num}[{self.index_expr(i1)}]"
            elif kindr == "icb":
                base = f"asfloat(icb[{self.index_expr(i1)}])"
            elif kindr == "x":
                base = f"x{num}[{self.index_expr(i1)}]"
            elif kindr == "vcoverage":
                base = "asfloat(uint4(IN_cov, 0, 0, 0))"
            else:
                raise Unsupported(f"operand kind {kindr}")
            if swz:
                if len(swz) == 1:
                    swz = swz * 4
                base = f"{base}.{swz}"
            if kind == "i":
                base = f"asint({base})"
            elif kind == "u":
                base = f"asuint({base})"
        if absv:
            base = f"abs({base})"
        if neg:
            base = f"(-{base})"
        return base

    def dest(self, tok):
        """(register expr, mask)"""
        tok = tok.strip()
        if tok == "null":
            return None, ""
        m = re.fullmatch(r"([a-z]+)(\d*)(\[(.+?)\])?(\.([xyzw]+))?", tok)
        if not m:
            raise Unsupported(f"dest {tok}")
        kindr, num, _a, i1, _c, mask = m.groups()
        if kindr == "oDepth":
            raise Unsupported("oDepth")
        if kindr in ("r", "o"):
            if kindr == "o":
                self.used_out.add(int(num))
            return f"{kindr}{num}", mask or "xyzw"
        if kindr == "x":
            return f"x{num}[{self.index_expr(i1)}]", mask or "xyzw"
        if tok.startswith("oDepth"):
            self.depth_out = True
            return "oDepth", "x"
        raise Unsupported(f"dest kind {kindr}")

    def assign(self, dst, mask, expr, sat=False, kind="f"):
        if dst is None:
            return
        if kind in ("i", "u"):
            expr = f"asfloat({expr})"
        if sat:
            expr = f"saturate({expr})"
        if dst == "oDepth":
            self.emit(f"oDepth = ({expr}).x;")
            return
        self.emit(f"{dst}.{mask} = ({expr}).{mask};")

    def emit(self, s):
        self.body.append("  " * self.indent + s)

    # -------------------------------------------------------------- resources --
    def tex_ref(self, tok):
        m = re.fullmatch(r"t(\d+)(\.([xyzw]+))?", tok.strip())
        if not m:
            raise Unsupported(f"texture operand {tok}")
        slot = int(m.group(1))
        if slot not in self.tex:
            raise Unsupported(f"undeclared t{slot}")
        return slot, (m.group(3) or "xyzw")

    def res_result(self, slot, call, swz):
        kind = self.tex[slot][2]
        e = f"({call}).{swz}"
        return f"asfloat({e})" if kind in ("uint", "sint") else e

    # ----------------------------------------------------------------- decls --
    def parse_decl(self, line):
        l = line.strip()
        m = re.match(r"dcl_constantbuffer CB(\d+)\[(\d+)\]", l)
        if m:
            self.cbs[int(m.group(1))] = int(m.group(2))
            return
        m = re.match(r"dcl_sampler s(\d+), mode_(\w+)", l)
        if m:
            self.samplers[int(m.group(1))] = "SamplerComparisonState" if m.group(2) == "comparison" else "SamplerState"
            return
        m = re.match(r"dcl_resource_(\w+)(?:\s*\(\d+\))? \((\w+),\w+,\w+,\w+\) t(\d+)", l)
        if m:
            dim = TEX_DIM.get(m.group(1))
            if dim is None:
                raise Unsupported(f"resource {m.group(1)}")
            self.tex[int(m.group(3))] = (dim[0], dim[1], m.group(2))
            return
        m = re.match(r"dcl_input_ps(?:_siv|_sgv)? ([\w ]*?) ?v(\d+)\.(\w+)", l)
        if m:
            self.inputs.append((int(m.group(2)), m.group(1).strip()))
            return
        m = re.match(r"dcl_input_ps_s[gi]v v(\d+)\.(\w+), (\w+)", l)
        if m:
            self.inputs.append((int(m.group(1)), "constant"))
            return
        if re.match(r"dcl_input(_sgv|_siv)? v\d+", l):
            return                         # vertex inputs: taken from the signature
        m = re.match(r"dcl_temps (\d+)", l)
        if m:
            self.ntemps = int(m.group(1))
            return
        m = re.match(r"dcl_indexableTemp x(\d+)\[(\d+)\], (\d+)", l)
        if m:
            self.xtemps[int(m.group(1))] = int(m.group(2))
            return
        if l.startswith(("dcl_output", "dcl_globalFlags", "dcl_input vCoverage")):
            if "oDepth" in l:
                self.depth_out = True
            return
        raise Unsupported(f"declaration {l}")

    def parse_icb(self, text):
        rows = re.findall(r"\{\s*([^{}]+?)\s*\}", text)
        self.icb = [[lit_bits(v) for v in lit_values(r)] for r in rows]

    # ------------------------------------------------------------ instruction --
    def instr(self, line):
        l = line.strip()
        if not l or l.startswith("//"):
            return
        m = re.match(r"(\w+)(\([^)]*\))*(\([^)]*\))?\s*(.*)$", l)
        op = m.group(1)
        rest = l[len(op):]
        rest = re.sub(r"^(\([^)]*\))+", "", rest).strip()
        ops = split_top(rest) if rest else []
        sat = op.endswith("_sat")
        if sat:
            op = op[:-4]
        e = self.emit
        if op in ("if_nz", "if_z"):
            c = self.src(ops[0], "u")
            e(f"if (({c}).x {'!=' if op == 'if_nz' else '=='} 0u) {{")
            self.indent += 1
            return
        if op == "else":
            self.indent -= 1
            e("} else {")
            self.indent += 1
            return
        if op in ("endif", "endloop", "endswitch"):
            self.indent -= 1
            e("}")
            return
        if op == "loop":
            e("[loop] while (true) {")
            self.indent += 1
            return
        if op == "break":
            e("break;")
            return
        if op == "continue":
            e("continue;")
            return
        if op in ("breakc_nz", "breakc_z", "continuec_nz", "continuec_z", "retc_nz", "retc_z",
                  "discard_nz", "discard_z"):
            c = self.src(ops[0], "u")
            what = {"breakc": "break;", "continuec": "continue;", "retc": "return finish();",
                    "discard": "discard;"}[op.rsplit("_", 1)[0]]
            e(f"if (({c}).x {'!=' if op.endswith('_nz') else '=='} 0u) {what}")
            return
        if op == "ret":
            e("return finish();")
            return
        if op == "switch":
            e(f"switch (({self.src(ops[0], 'i')}).x) {{")
            self.indent += 1
            return
        if op == "case":
            e(f"case {int(lit_bits(re.fullmatch(r'l\((.*)\)', ops[0]).group(1)))}:")
            return
        if op == "default":
            e("default:")
            return

        if op in ("sample", "sample_l", "sample_b", "sample_d", "sample_c", "sample_c_lz", "sample_indexable",
                  "sample_l_indexable", "sample_c_lz_indexable", "sample_c_indexable"):
            op = op.replace("_indexable", "")
            dst, mask = self.dest(ops[0])
            slot, swz = self.tex_ref(ops[2])
            sm = re.fullmatch(r"s(\d+)", ops[3]).group(1)
            ttype, dims, _k = self.tex[slot]
            co = f"({self.src(ops[1], 'f')}).{SW[:dims]}"
            T, S = f"t{slot}", f"s{sm}"
            if op == "sample":
                call = f"{T}.Sample({S}, {co})"
            elif op == "sample_l":
                call = f"{T}.SampleLevel({S}, {co}, ({self.src(ops[4], 'f')}).x)"
            elif op == "sample_b":
                call = f"{T}.SampleBias({S}, {co}, ({self.src(ops[4], 'f')}).x)"
            elif op == "sample_d":
                gd = SW[:min(dims, 3) if ttype != "TextureCube" else 3]
                call = f"{T}.SampleGrad({S}, {co}, ({self.src(ops[4], 'f')}).{gd}, ({self.src(ops[5], 'f')}).{gd})"
            elif op == "sample_c":
                call = f"{T}.SampleCmp({S}, {co}, ({self.src(ops[4], 'f')}).x).xxxx"
            else:
                call = f"{T}.SampleCmpLevelZero({S}, {co}, ({self.src(ops[4], 'f')}).x).xxxx"
            self.assign(dst, mask, self.res_result(slot, call, swz), sat)
            return
        if op in ("ld", "ld_indexable"):
            dst, mask = self.dest(ops[0])
            slot, swz = self.tex_ref(ops[2])
            ttype = self.tex[slot][0]
            n = LOAD_DIM.get(ttype)
            if n is None:
                raise Unsupported(f"ld on {ttype}")
            c = self.src(ops[1], "i")
            if ttype == "Texture2D":
                ce = f"int3(({c}).x, ({c}).y, ({c}).w)"
            elif ttype == "Texture1D":
                ce = f"int2(({c}).x, ({c}).w)"
            else:
                ce = f"({c}).{SW[:n]}"
            self.assign(dst, mask, self.res_result(slot, f"t{slot}.Load({ce})", swz), sat)
            return
        if op == "ld_ms":
            dst, mask = self.dest(ops[0])
            slot, swz = self.tex_ref(ops[2])
            c = self.src(ops[1], "i")
            si = self.src(ops[3], "i")
            self.assign(dst, mask, self.res_result(slot, f"t{slot}.Load(({c}).xy, ({si}).x)", swz), sat)
            return

        # ---- arithmetic
        if op in ("mov", "movc", "swapc"):
            dst, mask = self.dest(ops[0])
            if op == "mov":
                ex = self.src(ops[1], "b")
            elif op == "movc":
                c = self.src(ops[1], "u")
                ex = f"select_bits({c} != 0u, {self.src(ops[2], 'b')}, {self.src(ops[3], 'b')})"
            else:
                raise Unsupported("swapc")
            self.assign(dst, mask, ex, sat)
            return
        if op == "sincos":
            d1, m1 = self.dest(ops[0])
            d2, m2 = self.dest(ops[1])
            a = self.src(ops[2], "f")
            self.assign(d1, m1, f"sin({a})")
            self.assign(d2, m2, f"cos({a})")
            return
        if op in ("imul", "udiv"):
            dhi, mhi = self.dest(ops[0])
            dlo, mlo = self.dest(ops[1])
            k = "u" if op == "udiv" else "i"
            a, b = self.src(ops[2], k), self.src(ops[3], k)
            if op == "imul":
                if dhi is not None:
                    raise Unsupported("imul hi")
                self.assign(dlo, mlo, f"({a} * {b})", kind="i")
            else:
                self.assign(dhi, mhi, f"({a} / {b})", kind="u")
                self.assign(dlo, mlo, f"({a} % {b})", kind="u")
            return
        dst, mask = self.dest(ops[0])
        if op in FLOAT_OPS:
            s = [self.src(x, "f") for x in ops[1:]]
            f = {
                "add": lambda: f"({s[0]} + {s[1]})", "mul": lambda: f"({s[0]} * {s[1]})",
                "mad": lambda: f"mad({s[0]}, {s[1]}, {s[2]})", "div": lambda: f"({s[0]} / {s[1]})",
                "min": lambda: f"min({s[0]}, {s[1]})", "max": lambda: f"max({s[0]}, {s[1]})",
                "frc": lambda: f"frac({s[0]})", "rsq": lambda: f"rsqrt({s[0]})", "sqrt": lambda: f"sqrt({s[0]})",
                "log": lambda: f"log2({s[0]})", "exp": lambda: f"exp2({s[0]})", "round_ni": lambda: f"floor({s[0]})",
                "round_pi": lambda: f"ceil({s[0]})", "round_z": lambda: f"trunc({s[0]})",
                "round_ne": lambda: f"round({s[0]})", "rcp": lambda: f"rcp({s[0]})",
                "dp2": lambda: f"dot(({s[0]}).xy, ({s[1]}).xy).xxxx",
                "dp3": lambda: f"dot(({s[0]}).xyz, ({s[1]}).xyz).xxxx",
                "dp4": lambda: f"dot({s[0]}, {s[1]}).xxxx",
                "deriv_rtx": lambda: f"ddx({s[0]})", "deriv_rty": lambda: f"ddy({s[0]})",
                "deriv_rtx_coarse": lambda: f"ddx_coarse({s[0]})", "deriv_rty_coarse": lambda: f"ddy_coarse({s[0]})",
                "deriv_rtx_fine": lambda: f"ddx_fine({s[0]})", "deriv_rty_fine": lambda: f"ddy_fine({s[0]})",
                "lt": lambda: f"mask_bits({s[0]} < {s[1]})", "ge": lambda: f"mask_bits({s[0]} >= {s[1]})",
                "eq": lambda: f"mask_bits({s[0]} == {s[1]})", "ne": lambda: f"mask_bits({s[0]} != {s[1]})",
                "ftoi": lambda: f"asfloat((int4){s[0]})", "ftou": lambda: f"asfloat((uint4){s[0]})",
                "f32tof16": lambda: f"asfloat(f32tof16({s[0]}))",
            }[op]()
            self.assign(dst, mask, f, sat)
            return
        if op in INT_OPS:
            k = "u" if op in UNSIGNED else "i"
            if op in ("itof", "utof"):
                a = self.src(ops[1], k)
                self.assign(dst, mask, f"(float4){a}", sat)
                return
            if op == "f16tof32":
                self.assign(dst, mask, f"f16tof32({self.src(ops[1], 'u')})", sat)
                return
            s = [self.src(x, k) for x in ops[1:]]
            f = {
                "iadd": lambda: f"({s[0]} + {s[1]})", "ishl": lambda: f"({s[0]} << ({s[1]} & 31))",
                "ishr": lambda: f"({s[0]} >> ({s[1]} & 31))", "ushr": lambda: f"({s[0]} >> ({s[1]} & 31u))",
                "and": lambda: f"({s[0]} & {s[1]})", "or": lambda: f"({s[0]} | {s[1]})",
                "xor": lambda: f"({s[0]} ^ {s[1]})", "not": lambda: f"(~{s[0]})", "ineg": lambda: f"(-{s[0]})",
                "ieq": lambda: f"(int4)mask_u({s[0]} == {s[1]})", "ine": lambda: f"(int4)mask_u({s[0]} != {s[1]})",
                "ilt": lambda: f"(int4)mask_u({s[0]} < {s[1]})", "ige": lambda: f"(int4)mask_u({s[0]} >= {s[1]})",
                "ult": lambda: f"mask_u({s[0]} < {s[1]})", "uge": lambda: f"mask_u({s[0]} >= {s[1]})",
                "imax": lambda: f"max({s[0]}, {s[1]})", "imin": lambda: f"min({s[0]}, {s[1]})",
                "umax": lambda: f"max({s[0]}, {s[1]})", "umin": lambda: f"min({s[0]}, {s[1]})",
                "imad": lambda: f"({s[0]} * {s[1]} + {s[2]})", "umad": lambda: f"({s[0]} * {s[1]} + {s[2]})",
                "countbits": lambda: f"countbits({s[0]})", "bfrev": lambda: f"reversebits({s[0]})",
            }.get(op)
            if f is None:
                raise Unsupported(f"op {op}")
            self.assign(dst, mask, f(), sat, kind=k)
            return
        raise Unsupported(f"op {op}")

    # ------------------------------------------------------------------- main --
    def build(self):
        lines = self.asm
        start = next(i for i, l in enumerate(lines) if re.match(r"[pv]s_\d_\d", l.strip()))
        self.profile = lines[start].strip()
        self.stage = self.profile[:2]
        i = start + 1
        code = []
        while i < len(lines):
            l = lines[i]
            s = l.strip()
            if s.startswith("dcl_immediateConstantBuffer"):
                txt = s
                while "}" not in txt or txt.count("{") != txt.count("}"):
                    i += 1
                    txt += lines[i]
                self.parse_icb(txt[txt.index("{") + 1:txt.rindex("}")])
            elif s.startswith("dcl_"):
                self.parse_decl(s)
            elif s and not s.startswith("//"):
                code.append(s)
            i += 1
        for c in code:
            self.instr(c)
        return self.assemble()

    def assemble(self):
        if getattr(self, "stage", "ps") == "vs":
            return self.assemble_vs()
        r = self.refl
        out = ["// decompiled from PC DXBC",
               "float4 mask_bits(bool4 c) { return asfloat(c ? 0xFFFFFFFFu : 0u); }",
               "uint4 mask_u(bool4 c) { return c ? 0xFFFFFFFFu : 0u; }",
               "float4 select_bits(bool4 c, float4 a, float4 b) { return c ? a : b; }"]
        cb_names = {c.slot: c.name for c in r.cbuffers if hasattr(c, "slot")}
        for slot, size in sorted(self.cbs.items()):
            if not size:
                raise Unsupported(f"cb{slot} size")
            name = cb_names.get(slot, f"CB{slot}")
            out.append(f"cbuffer {name} : register(b{slot}) {{ float4 cb{slot}[{size}]; }}")
        for slot, (t, _d, k) in sorted(self.tex.items()):
            et = {"float": "float4", "uint": "uint4", "sint": "int4", "unorm": "float4", "snorm": "float4"}[k]
            out.append(f"{t}<{et}> t{slot} : register(t{slot});")
        for slot, t in sorted(self.samplers.items()):
            out.append(f"{t} s{slot} : register(s{slot});")
        if self.icb:
            rows = ", ".join("uint4(" + ", ".join(f"0x{v:08x}u" for v in row) + ")" for row in self.icb)
            out.append(f"static const uint4 icb[{len(self.icb)}] = {{ {rows} }};")
        interp = dict(self.inputs)
        # inputs: one field per signature element, in signature order
        fields, fill = [], []
        for k, el in enumerate(r.inputs):
            comps = [c for c in range(4) if el.mask >> c & 1]
            n = len(comps)
            t = {"float": "float", "uint": "uint", "sint": "int"}[el.comp]
            ty = t if n == 1 else f"{t}{n}"
            sem = el.semantic if el.semantic.upper().startswith("SV_") else f"{el.semantic}{el.index}"
            if el.semantic.upper().startswith("SV_") and el.semantic.upper() not in ("SV_POSITION",):
                if el.semantic.upper() == "SV_ISFRONTFACE":
                    ty = "bool"
                sem = el.semantic
            im = INTERP.get(interp.get(el.register, "linear"), "") if el.comp == "float" else "nointerpolation "
            if el.semantic.upper() == "SV_POSITION":
                im = INTERP.get(interp.get(el.register, "linear noperspective"), "")
            fields.append(f"  {im}{ty} f{k} : {sem};")
            dstc = "".join(SW[c] for c in comps)
            if ty == "bool":
                fill.append(f"  v{el.register}.{dstc} = asfloat(IN.f{k} ? 0xFFFFFFFFu : 0u);")
            elif t == "float":
                fill.append(f"  v{el.register}.{dstc} = IN.f{k};")
            else:
                fill.append(f"  v{el.register}.{dstc} = asfloat(IN.f{k});")
        out.append("struct PSIn {")
        out += fields
        out.append("};")
        outs = []
        for el in r.outputs:
            if el.semantic.upper() == "SV_TARGET":
                outs.append(f"  float4 o{el.register} : SV_Target{el.index};")
            elif el.semantic.upper() == "SV_DEPTH":
                outs.append("  float oDepth : SV_Depth;")
            else:
                raise Unsupported(f"output {el.semantic}")
        out.append("struct PSOut {")
        out += outs
        out.append("};")
        nreg = max([el.register for el in r.inputs] + [-1]) + 1
        nout = max([el.register for el in r.outputs if el.semantic.upper() == "SV_TARGET"] + [-1]) + 1
        out.append("static float4 " + ", ".join([f"v{i} = 0" for i in range(max(nreg, 1))]) + ";")
        if self.ntemps:
            out.append("static float4 " + ", ".join(f"r{i} = 0" for i in range(self.ntemps)) + ";")
        for x, n in self.xtemps.items():
            out.append(f"static float4 x{x}[{n}];")
        out.append("static float4 " + ", ".join(f"o{i} = 0" for i in range(max(nout, 1))) + ";")
        if self.depth_out:
            out.append("static float oDepth = 0;")
        fin = ["PSOut finish() {", "  PSOut OUT;"]
        for el in r.outputs:
            if el.semantic.upper() == "SV_TARGET":
                fin.append(f"  OUT.o{el.register} = o{el.register};")
            elif el.semantic.upper() == "SV_DEPTH":
                fin.append("  OUT.oDepth = oDepth;")
        fin += ["  return OUT;", "}"]
        out += fin
        out.append("PSOut main(PSIn IN) {")
        out += fill
        out += self.body
        if not self.body or "return finish();" not in self.body[-1]:
            out.append("  return finish();")
        out.append("}")
        return "\n".join(out)


def _assemble_vs(self):
    r = self.refl
    out = ["// decompiled from PC DXBC (vertex shader)",
           "float4 mask_bits(bool4 c) { return asfloat(c ? 0xFFFFFFFFu : 0u); }",
           "uint4 mask_u(bool4 c) { return c ? 0xFFFFFFFFu : 0u; }",
           "float4 select_bits(bool4 c, float4 a, float4 b) { return c ? a : b; }"]
    cb_names = {c.slot: c.name for c in r.cbuffers if hasattr(c, "slot")}
    for slot, size in sorted(self.cbs.items()):
        if not size:
            raise Unsupported(f"cb{slot} size")
        out.append(f"cbuffer {cb_names.get(slot, f'CB{slot}')} : register(b{slot}) {{ float4 cb{slot}[{size}]; }}")
    for slot, (t, _d, k) in sorted(self.tex.items()):
        et = {"float": "float4", "uint": "uint4", "sint": "int4", "unorm": "float4", "snorm": "float4"}[k]
        out.append(f"{t}<{et}> t{slot} : register(t{slot});")
    for slot, t in sorted(self.samplers.items()):
        out.append(f"{t} s{slot} : register(s{slot});")
    if self.icb:
        rows = ", ".join("uint4(" + ", ".join(f"0x{v:08x}u" for v in row) + ")" for row in self.icb)
        out.append(f"static const uint4 icb[{len(self.icb)}] = {{ {rows} }};")

    def field(el, k):
        comps = [c for c in range(4) if el.mask >> c & 1]
        t = {"float": "float", "uint": "uint", "sint": "int"}[el.comp]
        ty = t if len(comps) == 1 else f"{t}{len(comps)}"
        su = el.semantic.upper()
        sem = el.semantic if su.startswith("SV_") else f"{el.semantic}{el.index}"
        return comps, t, ty, sem

    fields, fill = [], []
    for k, el in enumerate(r.inputs):
        comps, t, ty, sem = field(el, k)
        fields.append(f"  {ty} f{k} : {sem};")
        dst = "".join(SW[c] for c in comps)
        fill.append(f"  v{el.register}.{dst} = {'IN.f%d' % k if t == 'float' else 'asfloat(IN.f%d)' % k};")
    out += ["struct VSIn {"] + fields + ["};"]
    ofields, fin = [], ["VSOut finish() {", "  VSOut OUT;"]
    for k, el in enumerate(r.outputs):
        comps, t, ty, sem = field(el, k)
        ofields.append(f"  {ty} f{k} : {sem};")
        src = f"o{el.register}." + "".join(SW[c] for c in comps)
        fin.append(f"  OUT.f{k} = {src if t == 'float' else f'as{t}({src})'};")
    fin += ["  return OUT;", "}"]
    out += ["struct VSOut {"] + ofields + ["};"]
    nreg = max([el.register for el in r.inputs] + [0]) + 1
    nout = max([el.register for el in r.outputs] + [0]) + 1
    out.append("static float4 " + ", ".join(f"v{i} = 0" for i in range(nreg)) + ";")
    if self.ntemps:
        out.append("static float4 " + ", ".join(f"r{i} = 0" for i in range(self.ntemps)) + ";")
    for x, n in self.xtemps.items():
        out.append(f"static float4 x{x}[{n}];")
    out.append("static float4 " + ", ".join(f"o{i} = 0" for i in range(nout)) + ";")
    out += fin
    out.append("VSOut main(VSIn IN) {")
    out += fill
    out += self.body
    if not self.body or "return finish();" not in self.body[-1]:
        out.append("  return finish();")
    out.append("}")
    return "\n".join(out)


Gen.assemble_vs = _assemble_vs


def decompile(blob):
    """Pixel or vertex shader."""
    return Gen(blob).build()


def decompile_ps(blob):
    return Gen(blob).build()


# compile flags for decompiled code: IEEE strictness + no optimisation, so the 1:1
# translation is kept as written (the original is already optimised); bit-exact output
EXACT_FLAGS = (1 << 13) | (1 << 2)


def compile_exact(src, blob, name="decompiled"):
    return d3dc.compile_hlsl(src, profile_of(blob), name, flags=EXACT_FLAGS)


def profile_of(blob):
    s = dxbc.parse(blob)
    first = next(l.strip() for l in d3dc.disassemble(blob).replace("\x00", "").split("\n")
                 if re.match(r"\s*[pv]s_\d_\d", l))
    return f"{first[:2]}_{s.major}_{s.minor}"


def signature_matches(orig, new):
    a, b = dxbc.parse(orig), dxbc.parse(new)
    key = lambda e: (e.semantic.upper(), e.index, e.register, e.mask, e.comp)   # noqa: E731
    return [key(e) for e in a.inputs] == [key(e) for e in b.inputs] and \
        [key(e) for e in a.outputs] == [key(e) for e in b.outputs]
