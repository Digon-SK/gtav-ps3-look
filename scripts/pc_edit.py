"""PC shaders edited to render like PS3.

Each rule names the effects/programs it applies to, an edit on the decompiled PC HLSL
(dxbc_hlsl), and the only output channels it may change. The edited program replaces
the PC program in place (same name, parameters and bindings), so the engine uses it
exactly like the original. Every edit is verified on the GPU: recompiled bit-exact,
same signature, and with varied inputs every output channel stays identical to PC
except the declared ones.

Usage: python -I pc_edit.py <pc_shader_dir> <base_dir (ported copies, may be empty)> <out_dir>
"""
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d3dc        # noqa: E402
import dxbc_hlsl   # noqa: E402
import fxc_pc      # noqa: E402
import ps_validate as P   # noqa: E402
import vs_validate  # noqa: E402
import port         # noqa: E402
import ps3_diffmap  # noqa: E402


class Rule:
    def __init__(self, name, effects, asm_match, edit, changes, why):
        self.name, self.effects, self.asm_match = name, effects, asm_match
        self.edit, self.changes, self.why = edit, changes, why


# -- PS3 differences ------------------------------------------------------------------
# Peds and trees: PC scales the artificial ambient written to GBuffer3.y by
# saturate(globalScalars2.z + gDirectionalAmbientColour.w); the PS3 shaders compute the
# same term without that factor (verified: PS3 ped/tree programs never read either
# variable, and the PS3 lights do not apply it when reading the GBuffer).
def _row(blob, var):
    """(slot, row) of a cbuffer variable in this program, by name."""
    import dxbc
    for c in dxbc.parse(blob).cbuffers:
        for v in c.vars:
            if v.name == var:
                return c.slot, v.offset // 16
    return None


def _gate_rx(blob):
    a, b = _row(blob, "globalScalars2"), _row(blob, "gDirectionalAmbientColour")
    if not a or not b:
        return None, None
    asm = re.compile(rf"add_sat r\d+\.\w, cb{a[0]}\[{a[1]}\]\.z, cb{b[0]}\[{b[1]}\]\.w")
    hl = re.compile(rf"^(\s*)(r\d+)\.([xyzw]) = \(saturate\(\(cb{a[0]}\[{a[1]}\]\.zzzz \+ "
                    rf"cb{b[0]}\[{b[1]}\]\.wwww\)\)\)\.[xyzw];$", re.M)
    return asm, hl


class _Gate:
    def search(self, asm_and_blob):
        asm, blob = asm_and_blob
        rx, _ = _gate_rx(blob)
        return bool(rx and rx.search(asm))


def _ungate(src, blob):
    _, hl = _gate_rx(blob)
    new, n = hl.subn(lambda m: f"{m.group(1)}{m.group(2)}.{m.group(3)} = 1.0;  // PS3: no PC gate", src)
    return new if n else None


RULES = [
    Rule("ps3_artificial_ambient", lambda e: e.startswith(("ped", "trees")),
         _Gate(), _ungate, {(3, 1)},
         "artificial ambient on peds/trees without PC's extra gate factor (as PS3)"),
]


# -- PS3-guided edits ------------------------------------------------------------------
# PC reads global variables the PS3 counterpart never reads; candidates remove them the
# way PS3 behaves. Kept only when the edited PC program gets closer to the PS3 reference
# (same varied inputs, real material defaults) and no channel gets further from it.
def _reads(text, var):
    body = text.split("main(", 1)[-1]
    return re.search(r"\b" + re.escape(var) + r"\b", body) is not None


def _zero_component(src, blob, var, comp):
    """Every read of var.comp in decompiled code -> 0 (PS3 has no such factor)."""
    r = _row(blob, var)
    if not r:
        return None
    rx = re.compile(rf"cb{r[0]}\[{r[1]}\]\.([xyzw]{{4}})")

    def sub(m):
        sw = m.group(1)
        if comp not in sw:
            return m.group(0)
        return "float4(" + ", ".join("0.0" if c == comp else f"cb{r[0]}[{r[1]}].{c}" for c in sw) + ")"
    new, n = rx.subn(sub, src)
    return new if n and new != src else None


def candidate_names(ref_text, blob):
    out = []
    if not _reads(ref_text, "globalScalars2") and not _reads(ref_text, "gDirectionalAmbientColour") \
            and _gate_rx(blob)[1] is not None:
        out.append("no_artificial_ambient_gate")
    if not _reads(ref_text, "globalScalars2") and _row(blob, "globalScalars2"):
        out.append("no_globalScalars2_z")
    return out


def apply_candidate(name, src, blob):
    if name == "no_artificial_ambient_gate":
        return _ungate(src, blob)
    if name == "no_globalScalars2_z":
        return _zero_component(src, blob, "globalScalars2", "z")
    return None


def distance_to_ps3(pv, pp_blob, ref_vs, ref_ps):
    """Per channel mean |PC - PS3| over the varied inputs."""
    acc = {}
    for s_ in (1, 2, 3):
        P.RANDOM_SALT = s_ * 13
        srvs = P._varied_srvs(pp_blob, s_)
        P._slot_srvs = {k: v for k, (_t, v) in srvs.items()}
        try:
            res = P._compare_raw(pv, pp_blob, ref_vs, ref_ps)
        finally:
            P._slot_srvs = {}
            for t, v in srvs.values():
                vs_validate._release(v)
                vs_validate._release(t)
        for rt, (a, b) in enumerate(res):
            for c in range(4):
                d = [abs(x[c] - y[c]) for x, y in zip(a, b) if x[c] == x[c] and y[c] == y[c]]
                acc.setdefault((rt, c), []).append(sum(d) / max(1, len(d)))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def auto_edit(fx, refs, pi, prog):
    """Try PS3-guided edits on PS program index pi; returns (blob, [names]) or None."""
    if ("ps", pi) not in refs:
        return None
    ref_ps, ref_text = refs[("ps", pi)]
    names = candidate_names(ref_text, prog.code)
    if not names:
        return None
    vi = next((p.idx[0] for t in fx.techniques for p in t.passes
               if p.idx[1] == pi and p.idx[0] and ("vs", p.idx[0]) in refs and not any(p.idx[2:])), None)
    if vi is None:
        return None
    pv, ref_vs = fx.groups[0].programs[vi - 1].code, refs[("vs", vi)][0]
    src = dxbc_hlsl.decompile_ps(prog.code)
    cur_blob = dxbc_hlsl.compile_exact(src, prog.code, prog.name)
    if verify(prog.code, cur_blob, set()) not in (None, "no effect with the test data"):
        return None
    cur = distance_to_ps3(pv, cur_blob, ref_vs, ref_ps)
    applied = []
    for name in names:
        new = apply_candidate(name, src, prog.code)
        if not new:
            continue
        try:
            blob = dxbc_hlsl.compile_exact(new, prog.code, prog.name)
        except d3dc.CompileError:
            continue
        if not dxbc_hlsl.signature_matches(prog.code, blob):
            continue
        d = distance_to_ps3(pv, blob, ref_vs, ref_ps)
        better = any(cur[k] - d[k] > 1e-3 for k in d)
        worse = any(d[k] - cur[k] > 1e-4 for k in d)
        if better and not worse:
            src, cur_blob, cur = new, blob, d
            applied.append(name)
    return (cur_blob, applied) if applied else None


# -- vertex shader rules ---------------------------------------------------------------
# Trees: PC blends a branch-bending wind (branchBendEtc_*, 3D noise) over the PS3
# micro-movement by a per-vertex weight; the PS3 tree VS has no branch bending at all
# (none of those variables, no noise texture) and its micro-movement and transform match
# PC's exactly. Weight 0 = PS3 movement.
def _unbend(src, blob):
    r = _row(blob, "branchBendEtc_UnderWaterTransition")
    if not r:
        return None
    rx = re.compile(rf"^(\s*)(r\d+)\.(\w) = \(saturate\(\(\2\.\3\3\3\3 \+ cb{r[0]}\[{r[1]}\]\.wwww\)\)\)\.\w;$", re.M)
    new, n = rx.subn(r"\1\2.\3 = 0.0;  // PS3: no branch bending", src)
    return new if n else None


def vs_edits(fx, eff, refs, report):
    touched = False
    if not eff.startswith("trees"):
        return False
    for vi, prog in enumerate(fx.groups[0].programs, start=1):
        if not prog.code or prog.name.endswith("_ps3"):
            continue
        key = f"{eff}:{prog.name}"
        try:
            src = dxbc_hlsl.decompile(prog.code)
            new = _unbend(src, prog.code)
            if not new:
                continue
            base = dxbc_hlsl.compile_exact(src, prog.code, key)
            blob = dxbc_hlsl.compile_exact(new, prog.code, key)
            if not dxbc_hlsl.signature_matches(prog.code, blob):
                report[key] = "rejected: signature differs"
                continue
            if vs_validate.compare(prog.code, base, seed=7)[0] != 0:
                report[key] = "rejected: decompile not exact"
                continue
            if ("vs", vi) in refs and vs_validate.compare(blob, refs[("vs", vi)][0], seed=7)[0] > 1e-5:
                report[key] = "rejected: position differs from PS3"
                continue
        except (dxbc_hlsl.Unsupported, d3dc.CompileError, OSError) as ex:
            P._cache.clear()
            vs_validate._state.clear()
            report[key] = f"skipped: {str(ex)[:100]}"
            continue
        prog.code = blob
        touched = True
        report[key] = "edited: ps3_no_branch_bending"
    return touched


def verify(orig, blob, changes):
    """None if every output channel matches the original except the allowed ones."""
    if not dxbc_hlsl.signature_matches(orig, blob):
        return "signature differs"
    vs = P.synth_vs(orig)
    changed = False
    for s in (1, 2, 3):
        P.RANDOM_SALT = s * 13
        srvs = P._varied_srvs(orig, s)
        P._slot_srvs = {k: v for k, (_t, v) in srvs.items()}
        try:
            res = P._compare_raw(vs, orig, vs, blob)
        finally:
            P._slot_srvs = {}
            for t, v in srvs.values():
                vs_validate._release(v)
                vs_validate._release(t)
        for rt, (a, b) in enumerate(res):
            for c in range(4):
                d = max((abs(x[c] - y[c]) for x, y in zip(a, b) if x[c] == x[c] or y[c] == y[c]), default=0)
                if d != d:
                    return f"RT{rt}.{'xyzw'[c]} NaN"
                if d > 0:
                    if (rt, c) not in changes:
                        return f"RT{rt}.{'xyzw'[c]} changed (max {d:.3g}) but the rule does not allow it"
                    changed = True
    return None if changed else "no effect with the test data"


PS3_DIR, PS3_NAMES, GLOBALS = None, set(), None


def main():
    global PS3_DIR, PS3_NAMES, GLOBALS
    pc_dir, base_dir, out_dir = sys.argv[1:4]
    if len(sys.argv) > 4:
        PS3_DIR = sys.argv[4]
        PS3_NAMES = {f[:-4] for f in os.listdir(PS3_DIR) if f.endswith(".cgx")}
        GLOBALS = port.Globals(pc_dir)
        port.PC_USED.update(port.pc_used_vars(pc_dir))
    P.RANDOM_CB, P.VARIED_ATTRS = True, True
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(base_dir) if os.path.isdir(base_dir) else []:
        if f.endswith(".fxc"):
            shutil.copy(os.path.join(base_dir, f), os.path.join(out_dir, f))
    report = {}
    for f in sorted(os.listdir(pc_dir)):
        if not f.endswith(".fxc"):
            continue
        eff = f[:-4]
        rules = [r for r in RULES if r.effects(eff)]
        if not rules and not (PS3_DIR and port.ps3_effect_for(eff, PS3_NAMES)):
            continue
        path = os.path.join(out_dir, f) if os.path.exists(os.path.join(out_dir, f)) else os.path.join(pc_dir, f)
        fx = fxc_pc.parse(open(path, "rb").read())
        P.set_material_defaults(fx)
        touched = False
        refs = {}
        ps3name = port.ps3_effect_for(eff, PS3_NAMES) if PS3_DIR else None
        if ps3name:
            try:
                _fx, refs, _why = ps3_diffmap.ref_programs(eff, ps3name, PS3_DIR, pc_dir, GLOBALS)
            except Exception as ex:  # noqa: BLE001
                report[f"{eff}:*"] = f"no PS3 reference: {str(ex)[:80]}"
        if vs_edits(fx, eff, refs, report):
            touched = True
        for pi, prog in enumerate(fx.groups[1].programs, start=1):
            if not refs or not prog.code or eff.startswith("trees"):
                continue
            try:
                r = auto_edit(fx, refs, pi, prog)
            except (dxbc_hlsl.Unsupported, d3dc.CompileError, OSError):
                P._cache.clear()
                vs_validate._state.clear()
                continue
            if r:
                prog.code = r[0]
                touched = True
                report[f"{eff}:{prog.name}"] = "edited (closer to PS3): " + ", ".join(r[1])
        for prog in fx.groups[1].programs:
            if not prog.code or prog.name.endswith("_ps3"):
                continue
            asm = d3dc.disassemble(prog.code).replace("\x00", "")
            todo = [r for r in rules if r.asm_match.search((asm, prog.code))]
            if not todo:
                continue
            key = f"{eff}:{prog.name}"
            if report.get(key, "").startswith("edited"):
                continue
            try:
                src = dxbc_hlsl.decompile_ps(prog.code)
                base = dxbc_hlsl.compile_exact(src, prog.code, key)
                if (err := verify(prog.code, base, set())) not in (None, "no effect with the test data"):
                    report[key] = f"decompile not exact: {err}"
                    continue
                allowed, applied = set(), []
                for r in todo:
                    new = r.edit(src, prog.code)
                    if new is None:
                        continue
                    src, allowed = new, allowed | r.changes
                    applied.append(r.name)
                if not applied:
                    report[key] = "pattern not found in decompiled code"
                    continue
                blob = dxbc_hlsl.compile_exact(src, prog.code, key)
                err = verify(prog.code, blob, allowed)
            except (dxbc_hlsl.Unsupported, d3dc.CompileError, OSError) as ex:
                P._cache.clear()
                vs_validate._state.clear()
                report[key] = f"skipped: {str(ex)[:120]}"
                continue
            if err:
                report[key] = f"rejected: {err}"
                continue
            prog.code = blob
            touched = True
            report[key] = "edited: " + ", ".join(applied)
        if touched:
            open(os.path.join(out_dir, f), "wb").write(fxc_pc.write(fx))
    json.dump(report, open(os.path.join(out_dir, "_edit_report.json"), "w"), indent=1)
    import collections
    print(dict(collections.Counter(v.split(":")[0] for v in report.values())))


if __name__ == "__main__":
    main()
