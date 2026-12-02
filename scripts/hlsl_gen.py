"""Translate decoded RSX vertex/fragment programs into HLSL (SM4) that plugs
into the PC version of the same RAGE effect.

Binding model
-------------
* Constants: every RSX constant register is resolved to the PS3 effect
  parameter that owns it (by register range), then to the PC variable with
  the same name. The PC cbuffer is declared as a raw float4 array at the PC
  slot, so memory layout matches what the engine uploads.
* Textures/samplers: RSX texture unit -> PS3 sampler param with that register
  -> PC texture + sampler of the same name (slot, dimension, comparison).
* VS inputs: RSX attribute index -> D3D semantic (Cg vp40 convention).
* VS->PS interface: canonical struct (SV_Position, COLOR0/1, TEXCOORD0-9) used
  by every generated program, so generated VS/PS always link with each other.
"""
import re
import struct
from dataclasses import dataclass, field

import rsx

ATTR_SEMANTIC = {0: "POSITION0", 1: "BLENDWEIGHT0", 2: "NORMAL0", 3: "COLOR0", 4: "COLOR1",
                 5: "FOG0", 6: "PSIZE0", 7: "BLENDINDICES0",
                 8: "TEXCOORD0", 9: "TEXCOORD1", 10: "TEXCOORD2", 11: "TEXCOORD3",
                 12: "TEXCOORD4", 13: "TEXCOORD5", 14: "TANGENT0", 15: "BINORMAL0"}
# PC sometimes declares tangent/binormal as TEXCOORD6/7 - accept both
ATTR_ALT = {14: "TEXCOORD6", 15: "TEXCOORD7"}

# canonical VS output / PS input
IFACE = [("pos", "SV_Position"), ("col0", "COLOR0"), ("col1", "COLOR1")] + \
        [(f"tc{i}", f"TEXCOORD{i}") for i in range(10)]
VP_OUT = {0: "pos", 1: "col0", 2: "col1", 3: "col0", 4: "col1"}
VP_OUT.update({7 + i: f"tc{i}" for i in range(9)})
# RSX has 16 vertex outputs: TEXCOORD9 lives in o6 (the point-size register)
VP_OUT[6] = "tc9"
FP_IN = {1: "col0", 2: "col1"}
FP_IN.update({4 + i: f"tc{i}" for i in range(10)})

PARAM_REGS = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 7: 1, 8: 3, 9: 4, 11: 1, 12: 1, 13: 1}


class GenError(Exception):
    pass


@dataclass
class PcVar:
    name: str
    cbuf: str
    slot: int         # cbuffer register (b#) for this stage
    offset: int       # bytes
    size: int
    vtype: int = 3    # D3D_SHADER_VARIABLE_TYPE (1 bool, 2 int, 3 float, 19 uint)
    cls: int = 1      # 0 scalar 1 vector 2 matrix(row_major) 3 matrix(column_major) 5 struct
    rows: int = 1
    cols: int = 4
    elements: int = 0


@dataclass
class PcTex:
    name: str
    tslot: int
    sslot: int
    dim: str
    compare: bool
    comps: int = 4


@dataclass
class Binding:
    """Everything the generator needs to know about the PC side of a program."""
    stage: str                                   # 'vs' / 'ps'
    vars: dict                                   # name -> PcVar
    cbuf_sizes: dict                             # (name, slot) -> size bytes
    textures: dict                               # name -> PcTex
    cbuf_vars: dict = field(default_factory=dict)  # (name, slot) -> [PcVar] full layout
    inputs: list = field(default_factory=list)   # PC ISGN (VS only)
    outputs: list = field(default_factory=list)  # PC OSGN (PS only)
    pc_code: bytes = b""                         # original PC bytecode (strict mode)


def _f(v):
    if v != v:
        return "0.0"
    if v in (float("inf"), float("-inf")):
        return "3.4e38" if v > 0 else "-3.4e38"
    s = repr(float(v))
    return s if ("e" in s or "." in s) else s + ".0"


HLSL_RESERVED = {"linear", "point", "line", "triangle", "sample", "texture", "sampler", "matrix",
                  "vector", "string", "pass", "technique", "compile", "in", "out", "inout", "uniform",
                  "precise", "shared", "groupshared", "centroid", "nointerpolation", "noperspective",
                  "IN", "OUT", "main", "register", "packoffset", "half", "double", "dword", "min", "max"}


def ident(name):
    return f"_v_{name}" if name in HLSL_RESERVED else name


def _pad4(e, n):
    if n >= 4:
        return f"float4({e})"
    return f"float4({e}, {', '.join(['0'] * (4 - n))})"


def _vec(vals):
    return "float4(" + ", ".join(_f(x) for x in vals) + ")"


# same render target / texture under another name on PC
SAMPLER_ALIASES = {"MirrorReflectionSampler": ["ReflectionSampler"]}


class Gen:
    def __init__(self, effect, binding: Binding):
        self.e, self.b = effect, binding
        self.params = list(effect.globals) + list(effect.locals)
        self.warn = []
        self.used_cb = {}          # (name, slot) -> max float4 index + 1
        self.used_tex = {}         # unit -> PcTex
        self.temps = set()
        self.half = set()
        self.cc_used = set()
        self.addr_used = False
        self.body = []
        self.ntmp = 0
        self.depth_rgb8 = False
        self.rt_adapt = set()
        self.lit_tables = {}
        self.prog_vars = set()
        self.extra_decls = set()
        self.virtual_tex = set()
        self.filmic = False
        self.used_vars = set()

    # ---------------------------------------------------------- constants --
    def param_for_reg(self, reg, kind_filter=None):
        # PS3 assigns constant registers per program, so parameters of one effect overlap;
        # resolve only among the parameters this program declares (fall back to all)
        best = self._param_for_reg(reg, self.prog_vars) if self.prog_vars else None
        return best if best is not None else self._param_for_reg(reg, None)

    def _param_for_reg(self, reg, only):
        best = None
        for p in self.params:
            if only is not None and p.name not in only:
                continue
            if p.type in (6, 7):  # samplers and bools live in their own register files
                continue
            n = PARAM_REGS.get(p.type, 1) * max(1, p.count)
            if p.register <= reg < p.register + n:
                if best is None or p.register > best.register:
                    best = p
        return best

    # Every PC variable is declared in HLSL exactly as in the PC reflection
    # (name, type, packoffset); RSX registers are read through the variable.
    def _mark(self, v):
        key = (v.cbuf, v.slot)
        self.used_cb[key] = max(self.used_cb.get(key, 0), 1)
        self.used_vars.add((v.cbuf, v.slot, v.name))

    def reg_expr(self, v, k, rel=""):
        """float4 holding PC variable `v`'s k-th constant register (k may be offset by `rel`)."""
        self._mark(v)
        n = ident(v.name)
        el = v.elements
        if v.cls in (0, 1):                                   # scalar / vector
            width = max(1, v.cols)
            if el:
                if not rel and k >= el:
                    raise GenError(f"'{v.name}' register {k} beyond PC array[{el}]")
                idx = f"clamp({k} + {rel}, 0, {el - 1})" if rel else str(k)
                e = f"{n}[{idx}]"
            else:
                if rel or k:
                    raise GenError(f"'{v.name}' register {k} beyond PC {v.name}")
                e = n
            return _pad4(e, width)
        if v.cls in (2, 3):     # D3D_SVC_MATRIX_ROWS (2, row_major) / _COLUMNS (3, column_major)
            per = v.rows if v.cls == 2 else v.cols
            veclen = v.cols if v.cls == 2 else v.rows
            if el or rel:
                if not rel and k >= per * max(el, 1):
                    raise GenError(f"'{v.name}' register {k} beyond PC matrix data")
                i = f"({k} + {rel})" if rel else str(k)
                m = f"{n}[clamp({i} / {per}, 0, {max(el, 1) - 1})]" if el else n
                sub = f"({i} % {per})"
            else:
                if k >= per:
                    raise GenError(f"'{v.name}' register {k} beyond PC matrix")
                m, sub = n, str(k)
            e = f"{m}[{sub}]" if v.cls == 2 else f"transpose({m})[{sub}]"
            return _pad4(e, veclen)
        raise GenError(f"'{v.name}': unsupported PC variable class {v.cls}")

    def light_soa(self, name):
        """PS3 forward lights are SoA (gLight0PosX = x of lights 0..3); PC is AoS."""
        if not name.startswith(("gLight0", "gLight1")):
            return None
        grp = int(name[6])
        field_ = name[7:]
        table = {"PosX": ("gLightPositionAndInvDistSqr", "x"), "PosY": ("gLightPositionAndInvDistSqr", "y"),
                 "PosZ": ("gLightPositionAndInvDistSqr", "z"), "InvDistSqr": ("gLightPositionAndInvDistSqr", "w"),
                 "DirX": ("gLightDirectionAndFalloffExponent", "x"),
                 "DirY": ("gLightDirectionAndFalloffExponent", "y"),
                 "DirZ": ("gLightDirectionAndFalloffExponent", "z"),
                 "FalloffExponent": ("gLightDirectionAndFalloffExponent", "w"),
                 "ColR": ("gLightColourAndCapsuleExtent", "x"), "ColG": ("gLightColourAndCapsuleExtent", "y"),
                 "ColB": ("gLightColourAndCapsuleExtent", "z"),
                 "CapsuleExtent": ("gLightColourAndCapsuleExtent", "w"),
                 "ConeScale": ("gLightConeScale", ""), "ConeOffset": ("gLightConeOffset", "")}
        if field_ not in table:
            return None
        pcname, comp = table[field_]
        v = self.b.vars.get(pcname)
        if v is None or not v.elements:
            return None
        self._mark(v)
        nl = self.b.vars.get("gNumForwardLights")
        parts = []
        for c in range(4):
            li = grp * 4 + c
            if li >= v.elements:
                return None
            e = f"{ident(pcname)}[{li}]" + (f".{comp}" if comp else "")
            if field_ in ("ColR", "ColG", "ColB") and nl is not None:
                self._mark(nl)
                e = f"({e} * ({li}.0 < float({ident(nl.name)}) ? 1.0 : 0.0))"
            parts.append(e)
        return "float4(" + ", ".join(parts) + ")"

    def const_ref(self, reg, rel=""):
        """Return (float4 expr, 0) for RSX constant register `reg`."""
        p = self.param_for_reg(reg)
        if p is None:
            raise GenError(f"c{reg} is not owned by any PS3 parameter")
        k = reg - p.register
        if p.name in ("Filmic0", "Filmic1") and not rel and self.filmic_ok():
            self.filmic = True
            return f"(_{p.name})", 0
        v = self.b.vars.get(p.name)
        if v is None:
            soa = self.light_soa(p.name) if not rel else None
            if soa:
                return f"({soa})", 0
            vals = p.floats()[4 * k:4 * k + 4] if p.values else []
            if len(vals) == 4 and not rel:
                self.warn.append(f"'{p.name}' missing on PC, using PS3 default")
                return _vec(vals), 0
            raise GenError(f"'{p.name}' has no PC equivalent (c{reg})")
        if rel:
            self.addr_used = True
        return f"({self.reg_expr(v, k, rel)})", 0

    FILMIC_SRC = ("BrightTonemapParams0", "BrightTonemapParams1", "DarkTonemapParams0",
                  "DarkTonemapParams1", "TonemapParams")

    def filmic_ok(self):
        return self.b.stage == "ps" and all(n in self.b.vars for n in self.FILMIC_SRC)

    def filmic_lines(self):
        """PS3 feeds its Hable curve pre-combined constants (Filmic0 = A, B, 1/f(W);
        Filmic1 = C*B, D*E, D*F, E/F). PC never sets them: it blends bright/dark A..F,W by
        the adapted luminance (TEXCOORD9.x here, from the VS) exactly like the PC shader.
        Rebuild the PS3 constants from those values."""
        for n in self.FILMIC_SRC:
            self._mark(self.b.vars[n])
        return [
            "float _tmb = saturate(IN.tc9.x * TonemapParams.x + TonemapParams.y);",
            "float4 _P0 = lerp(BrightTonemapParams0, DarkTonemapParams0, _tmb);",
            "float4 _P1 = lerp(BrightTonemapParams1, DarkTonemapParams1, _tmb);",
            "float _fnum = _P1.z * (_P0.x * _P1.z + _P0.z * _P0.y) + _P0.w * _P1.x;",
            "float _fden = _P1.z * (_P0.x * _P1.z + _P0.y) + _P0.w * _P1.y;",
            "float _fws = 1.0 / (_fnum / _fden - _P1.x / _P1.y);",
            "float4 _Filmic0 = float4(_P0.x, _P0.y, _fws, 0.0);",
            "float4 _Filmic1 = float4(_P0.z * _P0.y, _P0.w * _P1.x, _P0.w * _P1.y, _P1.x / _P1.y);",
        ]

    def bool_const(self, index, want_true):
        """RSX boolean constant b[index] (BRB branches) -> PC bool variable."""
        for p in self.params:
            if p.type == 7 and p.register == index:
                v = self.b.vars.get(p.name)
                if v is None:
                    # not bound by this PC program: use the PS3 default (false when unset)
                    dv = bool(p.values and any(p.values))
                    self.warn.append(f"bool '{p.name}' missing on PC, using PS3 default {dv}")
                    return "true" if dv == want_true else "false"
                self._mark(v)
                val = f"({ident(v.name)} != 0)"
                return val if want_true else f"(!{val})"
        raise GenError(f"bool constant b{index} has no PC variable")

    # ------------------------------------------------------------ operands --
    @staticmethod
    def _shift_swz(swz, shift):
        if not shift:
            return swz
        out = ""
        for c in swz:
            i = "xyzw".index(c) + shift
            out += "xyzw"[min(i, 3)]
        return out

    def src(self, s: rsx.Src, vp: bool, literals=None, lit_uniform=None):
        shift = 0
        if s.kind == "r":
            name = f"{'h' if s.half else 'r'}{s.index}"
            (self.half if s.half else self.temps).add(s.index)
        elif s.kind == "v":
            if vp:
                name = f"IN.v{s.index}"
                if s.rel:
                    raise GenError("relative input addressing")
            else:
                name = self.fp_input(s.index)
        elif s.kind == "c":
            lit = literals.get(s.index) if literals else None
            if lit is not None and not s.rel:
                name = _vec(lit)
            elif lit is not None:
                # relative read into the literal block: a lookup table of compiler constants
                lo = hi = s.index
                while lo - 1 in literals:
                    lo -= 1
                while hi + 1 in literals:
                    hi += 1
                self.lit_tables[lo] = [literals[r] for r in range(lo, hi + 1)]
                a, comp = s.rel.split(".")
                self.addr_used = True
                name = f"_lit{lo}[clamp({a}.{comp} + {s.index - lo}, 0, {hi - lo})]"
            else:
                rel = ""
                if s.rel:
                    a, comp = s.rel.split(".")
                    rel = f"{a}.{comp}"
                name, shift = self.const_ref(s.index, rel)
        elif s.kind == "lit":
            if lit_uniform is not None:
                name, shift = lit_uniform
            else:
                name = _vec(s.value)
        else:
            raise GenError(f"src kind {s.kind}")
        e = f"{name}.{self._shift_swz(s.swizzle, shift)}"
        if s.abs:
            e = f"abs({e})"
        if s.neg:
            e = f"(-{e})"
        return e

    def fp_input(self, attr):
        if attr == 0:
            return "IN.pos"
        if attr == 14:
            return "float4(IN_face ? 1.0 : -1.0, 0, 0, 0)"
        n = FP_IN.get(attr)
        if not n:
            raise GenError(f"fragment input attr {attr}")
        return f"IN.{n}"

    # -------------------------------------------------------------- writes --
    def emit_write(self, dst: rsx.Dst, expr, ins: rsx.Insn, vp: bool):
        mask = dst.mask or "xyzw"
        if dst.kind == "cc" and ins.set_cc < 0:
            return
        self.ntmp += 1
        res = f"_t{self.ntmp}"
        val = expr
        if ins.scale:
            val = f"({val}) * {_f(2.0 ** ins.scale)}"
        if ins.sat:
            val = f"saturate({val})"
        self.body.append(f"float4 {res} = {val};")
        if ins.set_cc >= 0:
            self.cc_used.add(ins.set_cc)
            self.body.append(f"cc{ins.set_cc}.{mask} = {res}.{mask};")
        if dst.kind == "cc":
            return
        if dst.kind == "r":
            tgt = f"{'h' if dst.half else 'r'}{dst.index}"
            (self.half if dst.half else self.temps).add(dst.index)
        elif dst.kind == "o":
            o = VP_OUT.get(dst.index)
            if o is None:
                self.warn.append(f"output o{dst.index} dropped")
                return
            tgt = f"OUT.{o}"
        elif dst.kind == "a":
            self.addr_used = True
            m = mask
            self.body.append(f"a{dst.index}.{m} = int4(floor({res})).{m};")
            return
        else:
            raise GenError(f"dst kind {dst.kind}")
        if ins.cond and ins.cond[0] != "TR":
            test, ci, csw = ins.cond
            self.cc_used.add(ci)
            if test == "FL":
                return
            ccs = "".join(csw["xyzw".index(c)] for c in mask)
            op = {"LT": "<", "EQ": "==", "LE": "<=", "GT": ">", "NE": "!=", "GE": ">="}[test]
            self.body.append(f"{tgt}.{mask} = (cc{ci}.{ccs} {op} 0) ? {res}.{mask} : {tgt}.{mask};")
        else:
            self.body.append(f"{tgt}.{mask} = {res}.{mask};")

    # ------------------------------------------------------------ textures --
    def tex_for_unit(self, unit, prog_vars):
        for p in self.params:
            if p.type == 6 and p.register == unit and (not prog_vars or p.name in prog_vars):
                t = self.b.textures.get(p.name)
                for alt in SAMPLER_ALIASES.get(p.name, []) + [p.name + "Global", p.name.replace("Global", "")]:
                    if t is None and alt != p.name:
                        t = self.b.textures.get(alt)
                if t is None and "depth" in p.name.lower() and _pc_stencil_tex(self.b):
                    # depth view the PC program does not bind; usable only if the PS3 code
                    # reads nothing but its alpha (the stencil byte), which PC does provide.
                    # Not declared: adapt_rt_formats must replace the sample (else no compile).
                    self.virtual_tex.add(p.name)
                    return PcTex(p.name, -1, -1, "Texture2D", False, 4)
                if t is None:
                    raise GenError(f"sampler '{p.name}' missing on PC")
                self.used_tex[unit] = t
                return t
        for p in self.params:
            if p.type == 6 and p.register == unit:
                t = self.b.textures.get(p.name)
                if t:
                    self.used_tex[unit] = t
                    return t
        raise GenError(f"no sampler for texture unit {unit}")

    def tex_expr(self, op, unit, coord, extra, prog_vars):
        t = self.tex_for_unit(unit, prog_vars)
        T, S = f"T_{t.name}", f"S_{t.name}"
        dims = {"Texture1D": "x", "Texture2D": "xy", "Texture3D": "xyz", "TextureCube": "xyz",
                "Texture2DArray": "xyz"}.get(t.dim, "xy")
        c = f"({coord})"
        if op == "TXP":
            c = f"({coord} / ({coord}).w)"
        if t.compare:
            ref = {"xy": "z", "xyz": "w"}.get(dims, "z")
            return f"{T}.SampleCmpLevelZero({S}, {c}.{dims}, {c}.{ref}).xxxx"
        if op in ("TEX", "TXP"):
            e = f"{T}.Sample({S}, {c}.{dims})" if self.b.stage == "ps" else \
                f"{T}.SampleLevel({S}, {c}.{dims}, 0)"
        elif op == "TXL":
            lod = extra[0] if extra else f"{c}.w"
            e = f"{T}.SampleLevel({S}, {c}.{dims}, ({lod}).x)"
        elif op == "TXB":
            e = f"{T}.SampleBias({S}, {c}.{dims}, ({c}).w)"
        elif op == "TXD":
            e = f"{T}.SampleGrad({S}, {c}.{dims}, ({extra[0]}).{dims}, ({extra[1]}).{dims})"
        else:
            raise GenError(f"texture op {op}")
        if t.comps == 1:
            # single-channel PC texture: replicate like PS3 L8/A8; rebuild the
            # PS3 depth-through-ARGB8 trick when the program decodes it
            e = f"_depth_as_rgb8(({e}).x)" if self.depth_rgb8 else f"(({e}).xxxx)"
        elif t.comps == 2:
            e = f"(({e}).xyyy)"
        return e


# ------------------------------------------------------------- op tables --
def vec_expr(op, a):
    """Vector-unit / fragment ALU ops. `a` = list of operand expressions."""
    if op == "MOV":
        return a[0]
    if op == "MUL":
        return f"{a[0]} * {a[1]}"
    if op == "ADD":
        return f"{a[0]} + {a[1]}"
    if op == "MAD":
        return f"{a[0]} * {a[1]} + {a[2]}"
    if op == "DP3":
        return f"dot(({a[0]}).xyz, ({a[1]}).xyz).xxxx"
    if op == "DP4":
        return f"dot({a[0]}, {a[1]}).xxxx"
    if op == "DP2":
        return f"dot(({a[0]}).xy, ({a[1]}).xy).xxxx"
    if op == "DP2A":
        return f"(dot(({a[0]}).xy, ({a[1]}).xy) + ({a[2]}).x).xxxx"
    if op == "DPH":
        return f"(dot(({a[0]}).xyz, ({a[1]}).xyz) + ({a[1]}).w).xxxx"
    if op == "DST":
        return f"float4(1.0, ({a[0]}).y * ({a[1]}).y, ({a[0]}).z, ({a[1]}).w)"
    if op == "MIN":
        return f"min({a[0]}, {a[1]})"
    if op == "MAX":
        return f"max({a[0]}, {a[1]})"
    cmp = {"SLT": "<", "SGE": ">=", "SLE": "<=", "SGT": ">", "SNE": "!=", "SEQ": "=="}
    if op in cmp:
        return f"float4(({a[0]}) {cmp[op]} ({a[1]}))"
    if op == "FRC":
        return f"frac({a[0]})"
    if op == "FLR":
        return f"floor({a[0]})"
    if op == "SFL":
        return "float4(0,0,0,0)"
    if op == "STR":
        return "float4(1,1,1,1)"
    if op == "SSG":
        return f"sign({a[0]})"
    if op == "ARL":
        return a[0]
    if op == "LRP":
        return f"lerp({a[2]}, {a[1]}, {a[0]})"
    if op == "NRM":
        return f"float4(normalize(({a[0]}).xyz), 0.0)"
    if op == "DIV":
        return f"{a[0]} / ({a[1]}).x"
    if op == "DIVSQ":
        return f"{a[0]} * rsqrt(({a[1]}).x)"
    if op == "POW":
        return f"pow(abs(({a[0]}).x), ({a[1]}).x).xxxx"
    if op == "REFL":
        return f"float4(reflect(-({a[0]}).xyz, ({a[1]}).xyz), 0)"
    if op == "DDX":
        return f"ddx({a[0]})"
    if op == "DDY":
        return f"ddy({a[0]})"
    return sca_expr(op, a[0]) if op in SCA else None


SCA = {"RCP", "RCC", "RSQ", "EX2", "LG2", "EXP", "LOG", "SIN", "COS", "LIT", "LIF"}


def sca_expr(op, s):
    x = f"({s}).x"
    if op == "RCP":
        return f"rcp({x}).xxxx"
    if op == "RCC":
        return f"clamp(rcp({x}), 5.42101e-20, 1.884467e19).xxxx"
    if op == "RSQ":
        return f"rsqrt(abs({x})).xxxx"
    if op == "EX2":
        return f"exp2({x}).xxxx"
    if op == "LG2":
        return f"log2(abs({x})).xxxx"
    if op == "EXP":
        return f"float4(exp2(floor({x})), frac({x}), exp2({x}), 1.0)"
    if op == "LOG":
        return f"float4(floor(log2(abs({x}))), abs({x}) / exp2(floor(log2(abs({x})))), log2(abs({x})), 1.0)"
    if op == "SIN":
        return f"sin({x}).xxxx"
    if op == "COS":
        return f"cos({x}).xxxx"
    if op in ("LIT", "LIF"):
        return (f"float4(1.0, max(({s}).x, 0.0), (({s}).x > 0.0) ? exp2(clamp(({s}).w, -128.0, 128.0) * "
                f"log2(max(({s}).y, 1e-20))) : 0.0, 1.0)")
    if op == "MOV":
        return f"({s}).xxxx"
    return None


# ------------------------------------------------------------ vertex prog --
def gen_vs(gen: Gen, prog):
    ins = rsx.decode_vp(prog.code)
    literals = dict(prog.literals)
    by_pc = {}
    for i in ins:
        by_pc.setdefault(i.pc, []).append(i)
    targets = sorted({i.extra["target"] for i in ins if i.op in ("BRA", "BRI", "BRB")})
    if any(i.op in ("CAL", "CLI", "RET", "CLB", "PSH", "POP", "BRA") for i in ins):
        raise GenError("VP subroutines/unconditional branches not supported")
    needed_inputs = set()
    backward = False
    blocks = []                      # list of (start_pc, [lines])
    cur_start, cur = 0, []
    sv = gen.body
    for pc in sorted(by_pc):
        if pc in targets and cur is not None and pc != cur_start:
            blocks.append((cur_start, gen.body))
            gen.body = []
            cur_start = pc
        group = by_pc[pc]
        for i in group:
            for s in i.srcs:
                if s.kind == "v":
                    needed_inputs.add(s.index)
        # evaluate all sources first (vec and sca read before either writes)
        pend = []
        for i in group:
            if i.op == "NOP":
                continue
            if i.op in ("BRI", "BRB"):
                pend.append((i, None))
                continue
            a = [gen.src(s, True, literals) for s in i.srcs]
            if i.op == "TXL":
                e = gen.tex_expr("TXL", i.tex, a[0], [f"{a[0]}.w"], prog.vars)
            elif i.extra.get("sca"):
                e = sca_expr(i.op, a[0])
            else:
                e = vec_expr(i.op, a)
            if e is None:
                raise GenError(f"VP op {i.op}")
            tmp = f"_s{pc}_{len(pend)}"
            gen.body.append(f"float4 {tmp} = {e};")
            pend.append((i, tmp))
        for i, tmp in pend:
            if tmp is None:
                tgt = i.extra["target"]
                if i.op == "BRI":
                    test, ci, csw = i.cond or ("TR", 0, "xxxx")
                    gen.cc_used.add(ci)
                    op = {"LT": "<", "EQ": "==", "LE": "<=", "GT": ">", "NE": "!=", "GE": ">=",
                          "TR": None, "FL": None}[test]
                    c = "true" if test == "TR" else ("false" if test == "FL" else
                                                    f"(cc{ci}.{csw[0]} {op} 0)")
                else:
                    c = gen.bool_const(i.extra["brb_index"], i.extra["brb_true"])
                gen.body.append(f"if ({c}) {{ _nx = {tgt}; break; }}")
                if tgt <= pc:
                    backward = True
                continue
            gen.emit_write(i.dst, tmp, i, True)
    blocks.append((cur_start, gen.body))
    gen.body = sv
    if len(blocks) == 1:
        code = blocks[0][1]
    elif not backward:
        # forward-only branches: structured code, no loop. `_skip` is the pc control
        # jumps to; a block runs when its start is >= _skip, a taken branch skips the
        # rest of its block.
        code = ["uint _skip = 0;"]
        for start, lines in blocks:
            code.append(f"if (_skip <= {start}) {{")
            depth = 1
            for l in lines:
                if l.startswith("if (") and l.endswith("break; }"):
                    cond, tgt = l[3:].split(") { _nx = ")
                    tgt = tgt.split(";")[0]
                    code.append("  " * depth + f"if ({cond[1:]}) {{ _skip = {tgt}; }}")
                    code.append("  " * depth + f"if (_skip <= {start}) {{")
                    depth += 1
                else:
                    code.append("  " * depth + l)
            code += ["  " * d + "}" for d in range(depth - 1, -1, -1)]
    else:
        # basic-block dispatcher; `break` inside a case leaves the switch and
        # the loop re-dispatches on _pc
        code = ["uint _pc = 0; uint _nx = 0; bool _run = true;",
                "[loop] for (int _guard = 0; _guard < 4096 && _run; ++_guard) {",
                "[forcecase] switch (_pc) {"]
        for n, (start, lines) in enumerate(blocks):
            nxt = blocks[n + 1][0] if n + 1 < len(blocks) else None
            code.append(f"case {start}: {{")
            code += ["  " + l for l in lines]
            code.append(f"  _nx = {nxt}; break; }}" if nxt is not None else "  _run = false; break; }")
        code += ["default: _run = false; break;", "}", "_pc = _nx;", "}"]
    return code, needed_inputs


# ---------------------------------------------------------- fragment prog --
def gen_ps(gen: Gen, prog):
    ins = rsx.decode_fp(prog.code)
    for i in ins:
        for s in i.srcs:
            if s.kind == "lit" and len(s.value) == 4 and abs(s.value[0] - 0.00390625) < 1e-7                     and abs(s.value[1] - 1.52587890625e-05) < 1e-9:
                gen.depth_rgb8 = True
    patched = {}
    for reg, offs in prog.patches:
        for o in offs:
            patched[o] = reg
    lines = []
    indent = [0]
    stack = []           # pending ('else'/'end', slot)
    stack_end = []

    def put(l):
        lines.append("  " * indent[0] + l)

    for i in ins:
        while stack and stack[-1][1] <= i.pc:
            kind, at = stack.pop()
            if kind == "else":
                indent[0] -= 1
                put("} else {")
                indent[0] += 1
                stack.append(("end", stack_end.pop()))
            else:
                indent[0] -= 1
                put("}")
        if i.op in ("NOP", "FENCT", "FENCB"):
            continue
        lit_u = None
        ls = i.extra.get("lit_slot", -1)
        if ls >= 0 and ls * 16 in patched:
            lit_u = gen.const_ref(patched[ls * 16])
        if i.op == "IFE":
            raw = i.extra["raw"]
            else_off = raw[2] & 0x7FFFFFFF
            end_off = raw[3] & 0x7FFFFFFF
            test, ci, csw = i.cond or ("TR", 0, "xxxx")
            gen.cc_used.add(ci)
            op = {"LT": "<", "EQ": "==", "LE": "<=", "GT": ">", "NE": "!=", "GE": ">="}.get(test)
            c = "true" if test == "TR" else ("false" if test == "FL" else f"(cc{ci}.{csw[0]} {op} 0)")
            put(f"if ({c}) {{")
            indent[0] += 1
            e_slot, n_slot = else_off // 4, end_off // 4
            if e_slot != n_slot:
                stack.append(("else", e_slot))
                stack_end.append(n_slot)
            else:
                stack.append(("end", n_slot))
            continue
        if i.op in ("LOOP", "REP", "BRK", "CAL", "RET"):
            raise GenError(f"FP flow op {i.op} not supported yet")
        sv, gen.body = gen.body, []
        if i.op == "KIL":
            test, ci, csw = i.cond or ("TR", 0, "xxxx")
            if test == "TR":
                gen.body.append("discard;")
            else:
                gen.cc_used.add(ci)
                op = {"LT": "<", "EQ": "==", "LE": "<=", "GT": ">", "NE": "!=", "GE": ">="}[test]
                gen.body.append(f"if (any(cc{ci}.{csw} {op} 0)) discard;")
        else:
            a = [gen.src(s, False, None, lit_u) for s in i.srcs]
            if i.op in ("TEX", "TXP", "TXL", "TXB", "TXD"):
                e = gen.tex_expr(i.op, i.tex, a[0], a[1:], None)
                if i.extra.get("bx2"):
                    e = f"({e}) * 2.0 - 1.0"
            elif i.op in ("UP4", "UPB", "UP2", "UP16", "PK4", "PKB", "PK2", "PK16", "UPG", "PKG"):
                e = pack_expr(i.op, a[0])
            else:
                e = vec_expr(i.op, a)
            if e is None:
                raise GenError(f"FP op {i.op}")
            gen.emit_write(i.dst, e, i, False)
        for l in gen.body:
            put(l)
        gen.body = sv
    while stack:
        stack.pop()
        indent[0] -= 1
        put("}")
    return lines


def pack_expr(op, a):
    x = f"asuint(({a}).x)"
    if op in ("UPB", "UP4"):
        f = f"float4(({x} >> 0) & 255, ({x} >> 8) & 255, ({x} >> 16) & 255, ({x} >> 24) & 255)"
        return f"{f} / 255.0" if op == "UPB" else f"{f} / 127.0 - 1.0"
    if op in ("PKB", "PK4"):
        if op == "PKB":
            q = f"uint4(round(saturate({a}) * 255.0))"
        else:
            q = f"uint4(round(clamp({a}, -1.0, 1.0) * 127.0 + 127.0))"
        return f"asfloat({q}.x | ({q}.y << 8) | ({q}.z << 16) | ({q}.w << 24)).xxxx"
    if op == "UP16":
        return f"float4(_h2f({x} & 0xFFFF), _h2f({x} >> 16), 0, 0)"
    if op == "PK16":
        return f"asfloat(_f2h(({a}).x) | (_f2h(({a}).y) << 16)).xxxx"
    raise GenError(f"pack op {op}")


DEPTH_HELPER = """
float4 _depth_as_rgb8(float d) {
  // PS3 reads D24S8 depth through an ARGB8 view and rebuilds it as
  // r/256 + g/65536 + b/2^24; feed it the PC depth in that encoding.
  uint t = (uint)(saturate(d) * 16777215.0);
  return float4((t >> 16) & 255, (t >> 8) & 255, t & 255, 255) / 255.0;
}
"""

HALF_HELPERS = """
float _h2f(uint h) {
  uint s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v = (e == 0) ? (m / 1024.0) * exp2(-14.0) : (1.0 + m / 1024.0) * exp2(float(e) - 15.0);
  return s ? -v : v;
}
uint _f2h(float f) {
  uint u = asuint(f), s = (u >> 16) & 0x8000;
  int e = int((u >> 23) & 255) - 112;
  uint m = (u >> 13) & 1023;
  if (e <= 0) return s;
  if (e >= 31) return s | 0x7C00;
  return s | (uint(e) << 10) | m;
}
"""


# -------------------------------------------------------------- assembly --
SVT = {1: "bool", 2: "int", 3: "float", 19: "uint"}


def _decl_var(v, name):
    base = SVT.get(v.vtype)
    if base is None:
        return None
    if v.cls == 0:
        t = base
    elif v.cls == 1:
        t = f"{base}{v.cols}"
    elif v.cls in (2, 3):
        t = ("row_major " if v.cls == 2 else "column_major ") + f"{base}{v.rows}x{v.cols}"
    else:
        return None
    arr = f"[{v.elements}]" if v.elements else ""
    comp = (v.offset % 16) // 4
    po = f"c{v.offset // 16}" + ("." + "xyzw"[comp] if comp else "")
    return f"  {t} {name}{arr} : packoffset({po});"


def _var_bytes(v):
    if v.cls in (2, 3):
        per = v.rows if v.cls == 2 else v.cols
        n = max(v.elements, 1) * per
        return v.offset, v.offset + n * 16 - (16 - 4 * (v.cols if v.cls == 2 else v.rows))
    width = 4 * max(1, v.cols)
    if v.elements:
        return v.offset, v.offset + (v.elements - 1) * 16 + width
    return v.offset, v.offset + width


def _decls(gen: Gen, stage):
    out = []
    declared = set()
    for (name, slot) in sorted(gen.used_cb, key=lambda x: x[1]):
        lines = []
        occupied = []
        allv = gen.b.cbuf_vars.get((name, slot), [])
        used = [v for v in allv if (name, slot, v.name) in gen.used_vars]
        rest = [v for v in allv if (name, slot, v.name) not in gen.used_vars]
        for v in used + rest:
            lo, hi = _var_bytes(v)
            if any(lo < b and a < hi for a, b in occupied):
                if v in used:
                    raise GenError(f"cbuffer {name}: '{v.name}' overlaps another variable")
                continue
            nm = ident(v.name)
            if nm in declared:
                if v in used:
                    raise GenError(f"variable '{v.name}' declared in two cbuffers")
                nm = f"_dup{slot}_{v.name}"
            d = _decl_var(v, nm)
            if d is None:
                if v in used:
                    raise GenError(f"'{v.name}' has an unsupported type")
                continue          # struct / exotic member: leave a hole (offsets are explicit)
            occupied.append((lo, hi))
            declared.add(nm)
            lines.append(d)
        out.append(f"cbuffer {name} : register(b{slot}) {{")
        out += lines or ["  float4 _unused : packoffset(c0);"]
        out.append("}")
    seen = set()
    for t in gen.used_tex.values():
        if t.name in seen:
            continue
        seen.add(t.name)
        out.append(f"{t.dim} T_{t.name} : register(t{t.tslot});")
        st = "SamplerComparisonState" if t.compare else "SamplerState"
        out.append(f"{st} S_{t.name} : register(s{t.sslot});")
    return out


def _locals(gen: Gen):
    out = []
    for n in sorted(gen.temps):
        out.append(f"float4 r{n} = 0;")
    for n in sorted(gen.half):
        out.append(f"float4 h{n} = 0;")
    for n in sorted(gen.cc_used):
        out.append(f"float4 cc{n} = 0;")
    if gen.addr_used:
        out.append("int4 a0 = 0; int4 a1 = 0;")
    return out


RT_HELPERS = """
float4 _enc_sqrt32(float4 c) {
  // PS3 stores the water reflection as sqrt(c / 32) in RGB8 and decodes x*x*32; PC
  // renders it linear in float. Hand the PS3 code the encoded value.
  return float4(sqrt(max(c.rgb, 0) / 32.0), c.a);
}
float4 _enc_depth24s(float d, uint stencil) {
  uint t = (uint)(saturate(1.0 - d) * 16777215.0);
  return float4((t >> 16) & 255, (t >> 8) & 255, t & 255, stencil & 255) / 255.0;
}
float4 _enc_depth24(float d) {
  // PS3 reads D24S8 through an ARGB8 view and rebuilds r*255/256 + g*255/65536 + b*255/2^24;
  // PC depth is reversed float (1 = near): convert to standard depth and pack 24 bits.
  uint t = (uint)(saturate(1.0 - d) * 16777215.0);
  return float4((t >> 16) & 255, (t >> 8) & 255, t & 255, 255) / 255.0;
}
"""

_SAMPLE_RE = re.compile(r"^float4 (_t\d+) = (T_(\w+)\.Sample\w*\(.*\));$")


def adapt_rt_formats(gen, body):
    """Re-encode PC render targets into the PS3 formats the PS3 code decodes."""
    out = list(body)
    for i, l in enumerate(body):
        m = _SAMPLE_RE.match(l.strip())
        if not m:
            continue
        tmp, expr, tex = m.groups()
        nxt = body[i + 1].strip() if i + 1 < len(body) else ""
        dst = re.match(r"^(\w+)\.\w+ = " + tmp + r"\.\w+;$", nxt)
        if not dst:
            continue
        reg = dst.group(1)
        window = "\n".join(body[i + 2:i + 8])
        ind = l[:len(l) - len(l.lstrip())]
        if tex == "BloomSampler" and gen.filmic:
            # PC keeps bloom exposure-applied and divides it back (x 1/exposure) in the
            # composite; PS3 keeps it pre-exposure. Feed the PS3 composite the PC bloom in
            # PS3 space: x 1/exposure, which the PS3 composite VS passes in TEXCOORD0.w.
            sl = gen.b.textures.get("SSLRSampler")
            if sl is None:
                # this PC composite variant has no light rays: no PS3 light rays either
                out[i] = f"{ind}float4 {tmp} = float4(({expr}).xyz * IN.tc0.www, 0.0);"
                gen.rt_adapt.add("bloom")
                continue
            gen.used_tex["_sslr"] = sl
            uv = re.search(r"\.Sample\w*\(S_\w+, (.*)\)$", expr).group(1)
            # PS3 packs the sun light rays in bloom alpha (uses a^8); PC keeps them in
            # SSLRSampler.x (also ^8). Feed PS3 the PC light-ray source there.
            out[i] = (f"{ind}float4 {tmp} = float4(({expr}).xyz * IN.tc0.www, "
                      f"T_{sl.name}.Sample(S_{sl.name}, ({uv}).xy).x);")
            gen.rt_adapt.add("bloom")
        elif tex == "ReflectionSampler":
            # the engine reflection map: PS3 keeps it as sqrt(c/32) in RGB8 and decodes
            # x*x*32 (sometimes split as x*x*4 ... *8); PC renders it linear in float
            out[i] = f"{ind}float4 {tmp} = _enc_sqrt32({expr});"
            gen.rt_adapt.add("reflection")
        elif tex in gen.virtual_tex:
            # only the stencil byte (alpha of the PS3 ARGB8 depth view) may be read
            dst_mask = re.match(r"^\w+\.(\w+) =", nxt).group(1)
            sm = _pc_stencil_tex(gen.b)
            if dst_mask != "w" or sm is None:
                continue
            uv = re.search(r"\.Sample\w*\(S_\w+, (.*)\)$", expr).group(1)
            gen.extra_decls.add(f"Texture2D<uint2> T_PCSTENCIL : register(t{sm[0]});")
            out[i] = f"{ind}float4 {tmp} = float4(0, 0, 0, float(_pc_stencil(({uv}).xy) & {sm[1]}u) / 255.0);"
            gen.rt_adapt.add("stencil")
        elif "depth" in tex.lower():
            # PS3 rebuilds 24-bit depth from the RGB8 view: weights 255/256.. or a byte round
            # (x*255+0.5, floor) then 1/256.. weights, whatever the literal layout
            wide = "\n".join(body[i + 2:i + 16])
            rgb8 = re.search(r"0\.99609375|0\.0039062", wide)
            if not _pc_reads_reversed_depth(gen.b, tex):
                out[i] = l + "  // UNVERIFIED_DEPTH"
            elif rgb8:
                dst_mask = re.match(r"^\w+\.(\w+) =", nxt).group(1)
                if "w" in dst_mask and _reads_w_later(body[i + 2:], reg):
                    # PS3 reads the stencil byte from the alpha of the ARGB8 depth view
                    sm = _pc_stencil_tex(gen.b)
                    st = sm[0] if sm else None
                    if st is None and gen.filmic:
                        # final composite: PC blends its DOF/blur without a stencil mask;
                        # stencil 0 lets the PS3 mask pass everywhere the same way
                        out[i] = f"{ind}float4 {tmp} = _enc_depth24s(({expr}).x, 0u);"
                        gen.rt_adapt.add("depth")
                        continue
                    if st is None:
                        out[i] = l + "  // UNVERIFIED_DEPTH (stencil)"
                        continue
                    uv = re.search(r"\.Sample\w*\(S_\w+, (.*)\)$", expr)
                    gen.extra_decls.add(f"Texture2D<uint2> T_PCSTENCIL : register(t{st});")
                    out[i] = (f"{ind}float4 {tmp} = _enc_depth24s(({expr}).x, "
                              f"_pc_stencil(({uv.group(1)}).xy) & {sm[1]}u);")
                    gen.rt_adapt.add("stencil")
                else:
                    out[i] = f"{ind}float4 {tmp} = _enc_depth24(({expr}).x);"
                gen.rt_adapt.add("depth")
            else:
                out[i] = f"{ind}float4 {tmp} = (1.0 - ({expr}).xxxx);"
                gen.rt_adapt.add("depth")
    return out


def _reads_w_later(lines, reg):
    """Does the code read reg.w before writing it again?"""
    for l in lines:
        l = l.strip()
        lhs, _, rhs = l.partition("=")
        if re.search(r"(?<![\w.])" + reg + r"\.[xyzw]*w", rhs if rhs else l):
            return True
        m = re.match(r"^" + reg + r"\.([xyzw]+)\s*$", lhs.strip())
        if m and "w" in m.group(1) and "?" not in rhs:
            return False
    return False


def _pc_stencil_tex(binding):
    """(slot, mask) of the stencil texture the PC program binds (uint view) and the bits
    it tests (`and r, stencil, mask` after the load), or None. PC keeps other per-frame
    engine bits in the stencil; the PS3 code must only see the bits PC itself reads."""
    if not binding.pc_code:
        return None
    import d3dc
    import dxbc
    slot = None
    for b in dxbc.parse(binding.pc_code).bindings:
        if b.type == "texture" and "stencil" in b.name.lower() and b.ret == 4:
            slot = b.slot
    if slot is None:
        return None
    asm = d3dc.disassemble(binding.pc_code).replace("\r", "").split("\n")
    mask = 0
    for i, l in enumerate(asm):
        m = re.match(r"^\s*ld\w* (r\d+)\.\w+, .*\bt" + str(slot) + r"\.", l)
        if not m:
            continue
        for nxt in asm[i + 1:i + 6]:
            mm = re.match(r"^\s*and \w+\.\w, " + m.group(1) + r"\.y, l\((\d+)\)", nxt)
            if mm:
                mask |= int(mm.group(1))
    return (slot, mask) if mask else None


def _pc_reads_reversed_depth(binding, tex):
    """The PC program samples `tex` and uses it negated right away (1 - d, or w - d + 1):
    it is the reversed-Z depth buffer. PS3 code expects standard depth."""
    if not binding.pc_code:
        return False
    import d3dc
    import dxbc
    slots = {b.slot for b in dxbc.parse(binding.pc_code).bindings if b.type == "texture" and b.name == tex}
    if not slots:
        return False
    asm = d3dc.disassemble(binding.pc_code).replace("\r", "").split("\n")
    seen = False
    for i, l in enumerate(asm):
        m = re.match(r"^\s*(?:sample\w*|ld\w*) (r\d+)\.\w+, .*\bt(\d+)\.", l)
        if not m or int(m.group(2)) not in slots:
            continue
        reg = m.group(1)
        if not re.search(r"-" + reg + r"\.x", "\n".join(asm[i + 1:i + 4])):
            return False
        seen = True
    return seen


_OUT_RE = re.compile(r"^\s*(mov|mul) o(\d+)\.([xyzw]+), (?:cb(\d+)\[(\d+)\]\.([xyzw]+)|l\(([^)]*)\))"
                     r"(?:, l\(([^)]*)\))?\s*$")


def _cb_var_expr(gen, binding, cb, row, comp):
    by_slot = {slot: name for (name, slot) in binding.cbuf_sizes}
    name = by_slot.get(int(cb))
    byte = int(row) * 16 + "xyzw".index(comp) * 4
    v = next((v for v in binding.cbuf_vars.get((name, int(cb)), [])
              if v.offset <= byte < v.offset + v.size and v.cls in (0, 1)
              and not v.elements and v.vtype == 3), None)
    if v is None:
        return None
    gen._mark(v)
    return ident(v.name) + ("" if v.size == 4 else "." + "xyzw"[(byte - v.offset) // 4])


_ATEST_LT = re.compile(r"^\s*lt (r\d+)\.([xyzw]), r\d+\.[xyzw], cb(\d+)\[(\d+)\]\.([xyzw])\s*$")
_ATEST_GE = re.compile(r"^\s*ge (r\d+)\.([xyzw]), cb(\d+)\[(\d+)\]\.([xyzw]), r\d+\.[xyzw]\s*$")


def pc_alpha_test(gen, binding, body):
    """PS3 alpha testing is a fixed-function render state (compare COLOR0.a with the
    reference); D3D11 has none, so the PC shader discards explicitly against a material
    variable. When the PS3 program has no discard of its own, emulate the PS3 render
    state with the reference variable the PC shader uses."""
    if not binding.pc_code or any("discard" in l for l in body):
        return []
    import d3dc
    asm = d3dc.disassemble(binding.pc_code).replace("\r", "").split("\n")
    for i, l in enumerate(asm):
        m = re.match(r"^\s*discard_nz (r\d+)\.([xyzw])\s*$", l)
        if not m:
            continue
        reg, c = m.groups()
        for prev in reversed(asm[max(0, i - 4):i]):
            for rx, op in ((_ATEST_LT, "<"), (_ATEST_GE, "<=")):
                mm = rx.match(prev)
                if mm and mm.group(1) == reg and mm.group(2) == c:
                    e = _cb_var_expr(gen, binding, *mm.groups()[2:])
                    if e is None:
                        return []
                    gen.warn.append("PS3 fixed-function alpha test emulated as on PC")
                    return [f"  if (OUT.c0.w {op} {e}) discard;"]
    return []


def pc_output_fills(gen, binding, outs, body):
    """Output components the PC shader sets to a constant or a material parameter but the
    PS3 program never writes (PS3 leaves them 0: its renderer does not read them, the PC
    deferred lighting does, e.g. GBuffer3.w = ShadowFalloff). Copy the PC expression."""
    if not binding.pc_code:
        return []
    import d3dc
    asm = d3dc.disassemble(binding.pc_code).replace("\r", "").split("\n")
    by_slot = {slot: name for (name, slot) in binding.cbuf_sizes}
    reg_of = {int(c[1:]): reg for c, _s, reg in outs}
    text = "\n".join(body)
    lines = []
    for l in asm:
        m = _OUT_RE.match(l)
        if not m:
            continue
        op, o, mask, cb, row, swz, lit, mul = m.groups()
        o = int(o)
        reg = reg_of.get(o)
        if reg is None:
            continue
        for k, c in enumerate(mask):
            if re.search(rf"(^|\n)\s*{reg}\.[xyzw]*{c}[xyzw]* =", text):
                continue                       # PS3 writes it: keep PS3
            if cb is not None:
                name = by_slot.get(int(cb))
                byte = int(row) * 16 + "xyzw".index(swz[min(k, len(swz) - 1)]) * 4
                v = next((v for v in binding.cbuf_vars.get((name, int(cb)), [])
                          if v.offset <= byte < v.offset + v.size and v.cls in (0, 1)
                          and not v.elements and v.vtype == 3), None)
                if v is None:
                    continue
                gen._mark(v)
                e = ident(v.name) + ("" if v.size == 4 else "." + "xyzw"[(byte - v.offset) // 4])
            else:
                vals = [x.strip() for x in lit.split(",")]
                e = vals[min(k, len(vals) - 1)]
                if e.startswith("0x"):
                    continue
            if op == "mul":
                mv = [x.strip() for x in (mul or "1").split(",")]
                e = f"{e} * {mv[min(k, len(mv) - 1)]}"
            elif op != "mov":
                continue
            if e in ("0", "0.000000"):
                continue
            lines.append(f"  OUT.c{o}.{c} = {e};")
            gen.warn.append(f"o{o}.{c} unwritten by PS3, set as on PC")
    return lines


_SEM_ATTR = {v: k for k, v in ATTR_SEMANTIC.items()}
_SEM_ATTR.update({v: k for k, v in ATTR_ALT.items()})


def pc_tint_coord(gen, binding):
    """How the PC program builds the TintPaletteSampler coordinate:
    x = a vertex input component (palette index), y = a material variable (palette row).
    Returns (ps3 attribute index, component, selector expression) or None."""
    if not binding.pc_code:
        return None
    import d3dc
    import dxbc
    refl = dxbc.parse(binding.pc_code)
    slots = {b.slot for b in refl.bindings if b.type == "texture" and b.name == "TintPaletteSampler"}
    sem = {e.register: e.semantic.upper() + str(e.index) for e in refl.inputs}
    asm = d3dc.disassemble(binding.pc_code).replace("\r", "").split("\n")
    for i, l in enumerate(asm):
        m = re.search(r"sample\w* \w+\.\w+, (r\d+)\.(\w+), t(\d+)\.", l)
        if not m or int(m.group(3)) not in slots:
            continue
        reg, swz = m.group(1), m.group(2)
        src = {}
        for prev in asm[max(0, i - 6):i]:
            mm = re.match(r"^\s*mov " + reg + r"\.([xy]), (v(\d+)\.([xyzw])|cb(\d+)\[(\d+)\]\.([xyzw]))\s*$", prev)
            if mm:
                src[mm.group(1)] = mm.groups()[1:]
        cx, cy = src.get(swz[0]), src.get(swz[1] if len(swz) > 1 else "y")
        if not cx or not cy or cx[1] is None or cy[3] is None:
            return None
        attr = _SEM_ATTR.get(sem.get(int(cx[1]), ""))
        sel = _cb_var_expr(gen, binding, cy[3], cy[4], cy[5])
        if attr is None or sel is None:
            return None
        return attr, cx[2], sel
    return None


_REMAP_RE = re.compile(r"^\s*mad o(\d+)\.(xy|xyzw|xyz), v(\d+)\.xy\w*, cb(\d+)\[(\d+)\]\.xy\w*, "
                       r"cb(\d+)\[(\d+)\]\.zw\w*\s*$")


def pc_screen_remap(gen, binding, needed):
    """PC screen-space VS get a [0,1] quad and map it with engine constants
    (out = v * cb.xy + cb.zw); the PS3 engine fed the PS3 program vertices already in
    that space and the PS3 program passes them through. Rebuild those PS3 inputs from
    the PC mapping. Returns prologue lines (or [])."""
    if not binding.pc_code:
        return []
    import d3dc
    import dxbc
    refl = dxbc.parse(binding.pc_code)
    osem = {e.register: (e.semantic.upper(), e.index) for e in refl.outputs}
    isem = {e.register: e.semantic.upper() + str(e.index) for e in refl.inputs}
    asm = d3dc.disassemble(binding.pc_code).replace("\r", "").split("\n")
    lines = []
    pre = {}        # rN -> (v, cb, row): rN.xy = vK.xy * cb[row].xy
    for l in asm:
        mm = re.match(r"^\s*mul (r\d+)\.xy, v(\d+)\.xy\w*, cb(\d+)\[(\d+)\]\.xy\w*\s*$", l)
        if mm:
            pre[mm.group(1)] = mm.groups()[1:]
            continue
        mr = re.match(r"^\s*mad o(\d+)\.(xy|xyzw|xyz), (r\d+)\.xy\w*, cb(\d+)\[(\d+)\]\.xy\w*, "
                      r"cb(\d+)\[(\d+)\]\.zw\w*\s*$", l)
        if mr and mr.group(3) in pre:
            v, pcb, prow = pre[mr.group(3)]
            l = f"mad o{mr.group(1)}.xy, v{v}.xy, cb{mr.group(4)}[{mr.group(5)}].xy, cb{mr.group(6)}[{mr.group(7)}].zw"
            prescale = (pcb, prow)
        else:
            prescale = None
        m = _REMAP_RE.match(l)
        if not m:
            continue
        o, _mask, v, cb1, r1, cb2, r2 = m.groups()
        if (cb1, r1) != (cb2, r2):
            continue
        sem = osem.get(int(o))
        src_attr = _SEM_ATTR.get(isem.get(int(v), ""))
        if sem is None or src_attr is None:
            continue
        if sem[0] == "SV_POSITION":
            dst = 0
        elif sem[0] == "TEXCOORD":
            dst = 8 + sem[1]
        else:
            continue
        if dst not in needed:
            continue
        name = dict((slot, n) for (n, slot) in binding.cbuf_sizes).get(int(cb1))
        var = next((x for x in binding.cbuf_vars.get((name, int(cb1)), [])
                    if x.offset == int(r1) * 16 and x.size == 16 and x.cls == 1), None)
        if var is None:
            return []
        gen._mark(var)
        e = ident(var.name)
        srcx = f"_src{src_attr}.xy"
        if prescale:
            pv = next((x for x in binding.cbuf_vars.get((dict((sl, n) for (n, sl) in binding.cbuf_sizes)
                                                            .get(int(prescale[0])), int(prescale[0])), [])
                       if x.offset == int(prescale[1]) * 16 and x.cls == 1), None)
            if pv is None:
                return []
            gen._mark(pv)
            srcx = f"({srcx} * {ident(pv.name)}.xy)"
        lines.append((dst, f"float4({srcx} * {e}.xy + {e}.zw, 0.0, 1.0)", src_attr))
    if not lines:
        return []
    srcs = sorted({s_ for _d, _e, s_ in lines})
    out = [f"float4 _src{a} = IN.v{a};" for a in srcs]
    out += [f"IN.v{d} = {e};" for d, e, _s in lines]
    gen.warn.append("screen-space inputs rebuilt from the PC quad mapping")
    return out


def build_vs(effect, prog, binding: Binding):
    gen = Gen(effect, binding)
    gen.prog_vars = set(prog.vars or ())
    code, needed = gen_vs(gen, prog)
    # PS3 tint shaders get the tint colour as COLOR1 from a per-instance vertex stream
    # filled on the CPU/SPU. PC has no such stream: COLOR1.z is the palette index and
    # the colour comes from TintPaletteSampler, as the PC shader does.
    tint = None
    tt = binding.textures.get("TintPaletteSampler")
    if 4 in needed and tt is not None:
        coord = pc_tint_coord(gen, binding)
        if coord is None:
            raise GenError("PC tint palette lookup not recognised")
        attr, comp, sel = coord
        needed = set(needed) | {attr}
        gen.used_tex["_tint"] = tt
        # read the index before COLOR1 is overwritten (it may be COLOR1 itself)
        tint = (f"IN.v4 = T_{tt.name}.SampleLevel(S_{tt.name}, "
                f"float2(IN.v{attr}.{comp}, {sel}), 0);")
        gen.warn.append(f"COLOR1 tint = TintPalette(v{attr}.{comp}, {sel}) as on PC")
    sem_ok = {e.semantic.upper() + str(e.index) for e in binding.inputs}
    # PS3 skins on the SPU (EDGE) before the vertex program runs, so PS3 has no skinned
    # vertex programs. When the PC program is a skinned one, do the same matrix-palette
    # skinning first (exactly as the PC shader does) and then run the PS3 program.
    skin = []
    bone = binding.vars.get("gBoneMtx")
    if (bone is not None and {"BLENDWEIGHT0", "BLENDINDICES0"} <= sem_ok
            and not ({1, 7} & needed) and "gBoneMtx" not in "\n".join(code)):
        gen._mark(bone)
        needed = set(needed) | {0, 1, 7}
        b = ident(bone.name)
        skin = ["int4 _bi = (int4)(IN.v7 * 255.001953);",
                f"float3x4 _bm = IN.v1.x * {b}[_bi.x] + IN.v1.y * {b}[_bi.y] + "
                f"IN.v1.z * {b}[_bi.z] + IN.v1.w * {b}[_bi.w];",
                "IN.v0.xyz = mul(_bm, float4(IN.v0.xyz, 1.0));"]
        if 2 in needed:
            skin.append("IN.v2.xyz = mul((float3x3)_bm, IN.v2.xyz);")
        for a in (14, 15):
            if a in needed:
                skin.append(f"IN.v{a}.xyz = mul((float3x3)_bm, IN.v{a}.xyz);")
        gen.warn.append("PC matrix-palette skinning applied before the PS3 program (PS3 skins on SPU)")
    screen = pc_screen_remap(gen, binding, needed)
    if screen:
        needed = set(needed) | {0}
    ins, defaults = [], []
    for a in sorted(needed):
        sem = ATTR_SEMANTIC.get(a)
        if sem not in sem_ok and ATTR_ALT.get(a) in sem_ok:
            sem = ATTR_ALT[a]
        if sem in sem_ok:
            ins.append(f"  float4 v{a} : {sem};")
        else:
            # the PC vertex layout for this shader has no such element
            dv = "float4(1,1,1,1)" if a in (3, 4) else "float4(0,0,0,1)"
            defaults.append(f"  IN.v{a} = {dv};")
            ins.append(f"  float4 v{a} : _UNUSED{a};")
            gen.warn.append(f"attr {a} ({sem}) not in PC layout, using {dv}")
    src = ["// generated from PS3 RSX microcode: " + prog.name]
    src += _decls(gen, "vs")
    for lo, vals in sorted(gen.lit_tables.items()):
        src.append(f"static const float4 _lit{lo}[{len(vals)}] = {{" + ", ".join(_vec(v) for v in vals) + "};")
    src.append("struct VSIn {")
    src += [l for l in ins if "_UNUSED" not in l] or ["  float4 v0 : POSITION0;"]
    src.append("};")
    if defaults:
        src.append("struct VSInX {")
        src += [l.replace("_UNUSED", "") .split(":")[0] + ";" for l in ins]
        src.append("};")
    src.append("struct VSOut {")
    src += [f"  float4 {n} : {s};" for n, s in IFACE]
    src.append("};")
    if defaults:
        src.append("VSOut main(VSIn IN0) {")
        src.append("  VSInX IN = (VSInX)0;")
        for l in ins:
            if "_UNUSED" not in l:
                f = l.split()[1]
                src.append(f"  IN.{f} = IN0.{f};")
        src += defaults
    else:
        src.append("VSOut main(VSIn IN) {")
    src.append("  VSOut OUT = (VSOut)0; OUT.pos = float4(0,0,0,1);")
    if tint:
        src.append("  " + tint)
    src += ["  " + l for l in skin]
    src += ["  " + l for l in screen]
    src += ["  " + l for l in _locals(gen)]
    src += ["  " + l for l in code]
    src.append("  OUT.col0 = saturate(OUT.col0); OUT.col1 = saturate(OUT.col1);")
    al = binding.textures.get("AdapLumSampler")
    if al is not None and not any("OUT.tc9" in l for l in code):
        gen.used_tex["_adaplum"] = al
        src.append(f"  OUT.tc9 = T_{al.name}.SampleLevel(S_{al.name}, float2(0, 0), 0).yyyy;")
    src.append("  return OUT;")
    src.append("}")
    return "\n".join(src), gen


def build_ps(effect, prog, binding: Binding):
    gen = Gen(effect, binding)
    gen.prog_vars = set(prog.vars or ())
    body = gen_ps(gen, prog)
    body = adapt_rt_formats(gen, body)
    if gen.filmic:
        body = gen.filmic_lines() + body
    control = struct.unpack(">I", prog.fp_info[16:20])[0]
    fp32 = bool(control & 0x40)
    depth = (control & 0xE) == 0xE
    color_regs = ["r0", "r2", "r3", "r4"] if fp32 else ["h0", "h4", "h6", "h8"]
    targets = sorted({e.index for e in binding.outputs if e.semantic.upper() == "SV_TARGET"})
    has_depth = any(e.semantic.upper() == "SV_DEPTH" for e in binding.outputs)
    if not targets and not has_depth:
        targets = [0]
    outs = []
    for t in targets:
        reg = color_regs[t] if t < 4 else None
        if reg is None:
            raise GenError(f"SV_Target{t} unsupported")
        (gen.temps if reg[0] == "r" else gen.half).add(int(reg[1:]))
        outs.append((f"c{t}", f"SV_Target{t}", reg))
    if has_depth and depth:
        gen.temps.add(1)
    fills = pc_output_fills(gen, binding, outs, body)
    fills += pc_alpha_test(gen, binding, body)
    src = ["// generated from PS3 RSX microcode: " + prog.name]
    if "_h2f" in "\n".join(body) or "_f2h" in "\n".join(body):
        src.append(HALF_HELPERS)
    if gen.extra_decls:
        src += sorted(gen.extra_decls)
    if "stencil" in gen.rt_adapt:
        src.append("uint _pc_stencil(float2 uv) { uint w, h; T_PCSTENCIL.GetDimensions(w, h);"
                   " return T_PCSTENCIL.Load(int3(uv * float2(w, h), 0)).y; }")
    if gen.rt_adapt:
        src.append(RT_HELPERS)
    if "_depth_as_rgb8" in "\n".join(body):
        src.append(DEPTH_HELPER)
    src += _decls(gen, "ps")
    src.append("struct PSIn {")
    src += [f"  float4 {n} : {s};" for n, s in IFACE]
    src.append("};")
    src.append("struct PSOut {")
    src += [f"  float4 {n} : {s};" for n, s, _ in outs]
    has_cov = any(e.semantic.upper() == "SV_COVERAGE" for e in binding.outputs)
    if has_depth:
        src.append("  float depth : SV_Depth;")
    if has_cov:      # PS3 has no coverage output: full coverage, alpha test does the clipping
        src.append("  uint coverage : SV_Coverage;")
    src.append("};")
    face = any("IN_face" in l for l in body)
    src.append("PSOut main(PSIn IN" + (", bool IN_face : SV_IsFrontFace" if face else "") + ") {")
    src.append("  PSOut OUT = (PSOut)0;")
    src += ["  " + l for l in _locals(gen)]
    src += ["  " + l for l in body]
    for n, _s, reg in outs:
        src.append(f"  OUT.{n} = {reg};")
    src += fills
    if has_cov:
        src.append("  OUT.coverage = 0xFFFFFFFF;")
    if has_depth:
        src.append("  OUT.depth = r1.z;" if depth else "  OUT.depth = IN.pos.z;")
        gen.temps.add(1)
    src.append("  return OUT;")
    src.append("}")
    text = "\n".join(src)
    if has_depth and depth and "float4 r1 = 0;" not in text:
        text = text.replace("PSOut OUT = (PSOut)0;", "PSOut OUT = (PSOut)0;\n  float4 r1 = 0;")
    return text, gen
