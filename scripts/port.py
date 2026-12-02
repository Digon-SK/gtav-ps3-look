"""Port GTA V PS3 (.cgx) shaders into PC legacy (.fxc) effects.

Usage:
  python -I port.py <ps3_cgx_dir> <pc_fxc_dir> <out_dir> [effect names...]

For each effect present on both platforms:
  * translate every RSX program that has a PC program of the same name and
    compile it (vs_4_0 / ps_4_0) against the PC bindings;
  * per technique pass: if its VS and PS (when present) both translated, the
    pass is pointed at the PS3 versions, otherwise it keeps the PC originals.
    A program needed in both forms gets its PS3 version appended as
    "<name>_ps3" so the original stays at its index;
  * passes using CS/DS/GS/HS stages are never touched;
  * cbuffers / textures a PS3 program needs but this PC effect lacks are
    imported from another PC effect that defines them;
  * writes <out_dir>/<effect>.fxc, <out_dir>/_hlsl/<effect>/*.hlsl, _report.json.
"""
import copy
import json
import re
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgx       # noqa: E402
import d3d11_check  # noqa: E402
import vs_validate  # noqa: E402
import ps_validate  # noqa: E402
import d3dc      # noqa: E402
import dxbc      # noqa: E402
import fxc_pc    # noqa: E402
import hlsl_gen  # noqa: E402

STAGE_IDX = {"vs": 0, "ps": 1}


class Globals:
    """Layouts and fxc-level definitions gathered from every PC effect."""

    def __init__(self, pc_dir):
        self.cb_layout = {}     # name -> {"size", "vars": {var: (off, size)}}
        self.cb_def = {}        # name -> fxc_pc.CBuf
        self.cb_vars = {}       # name -> [fxc_pc.Variable]
        self.tex = {}           # name -> (PcTex, fxc_pc.Variable or None)
        for fn in sorted(os.listdir(pc_dir)):
            if not fn.endswith(".fxc"):
                continue
            f = fxc_pc.parse(open(os.path.join(pc_dir, fn), "rb").read())
            var_cb = {}
            for g in f.groups[:2]:
                for p in g.programs:
                    if not p.code:
                        continue
                    try:
                        s = dxbc.parse(p.code)
                    except Exception:  # noqa: BLE001
                        continue
                    for cb in s.cbuffers:
                        t = self.cb_layout.setdefault(cb.name, {"size": cb.size, "vars": {}})
                        t["size"] = max(t["size"], cb.size)
                        for v in cb.vars:
                            t["vars"].setdefault(v.name, v)
                            var_cb[v.name] = cb.name
                    for alias, pt in tex_pairs(s):
                        if alias not in self.tex:
                            self.tex[alias] = (pt, None)
            for c in f.cb1 + f.cb2:
                self.cb_def.setdefault(c.name, c)
            for v in f.vars1 + f.vars2:
                if v.type == 6:
                    if v.name in self.tex and self.tex[v.name][1] is None:
                        self.tex[v.name] = (self.tex[v.name][0], v)
                    continue
                cbn = var_cb.get(v.name)
                if cbn:
                    lst = self.cb_vars.setdefault(cbn, [])
                    if all(x.name != v.name for x in lst):
                        lst.append(v)


def tex_pairs(refl):
    """Pair each texture with its sampler (same name, else same slot); yield both names."""
    samplers = [b for b in refl.bindings if b.type == "sampler"]
    by_name = {b.name: b for b in samplers}
    by_slot = {b.slot: b for b in samplers}
    for b in refl.bindings:
        if b.type != "texture":
            continue
        sm = by_name.get(b.name) or by_slot.get(b.slot)
        # the HLSL identifiers use the texture name; both names resolve to it
        pt = hlsl_gen.PcTex(b.name, b.slot, sm.slot if sm else b.slot, b.dim,
                            bool(sm and sm.flags & 2), ((b.flags >> 2) & 3) + 1)
        yield b.name, pt
        if sm and sm.name != b.name:
            yield sm.name, pt


def pcvar(v, cbname, slot):
    return hlsl_gen.PcVar(v.name, cbname, slot, v.offset, v.size, v.vtype, v.cls, v.rows, v.cols,
                          v.elements)


LIGHT_AOS = {"gLightPositionAndInvDistSqr", "gLightDirectionAndFalloffExponent",
             "gLightColourAndCapsuleExtent", "gLightConeScale", "gLightConeOffset", "gNumForwardLights"}


def effect_layouts(fx: fxc_pc.Fxc):
    """cbuffer layouts declared by any program of this effect (name -> {size, vars})."""
    out = {}
    for g in fx.groups[:2]:
        for p in g.programs:
            if not p.code:
                continue
            try:
                s = dxbc.parse(p.code)
            except Exception:  # noqa: BLE001
                continue
            for cb in s.cbuffers:
                t = out.setdefault(cb.name, {"size": cb.size, "vars": {}})
                t["size"] = max(t["size"], cb.size)
                for v in cb.vars:
                    t["vars"].setdefault(v.name, v)
    return out


def make_binding(stage, fx: fxc_pc.Fxc, prog: fxc_pc.Program, G: Globals, wanted=(), fxl=None,
                 strict=False):
    """PC-side view for one program. `wanted`: PS3 parameter names the PS3 program reads;
    used to pick between PC cbuffers that compete for the same slot."""
    si = STAGE_IDX[stage]
    refl = dxbc.parse(prog.code)
    vars_, sizes, tex, cbv = {}, {}, {}, {}
    taken = {}
    want = set(wanted)
    if any(w.startswith(("gLight0", "gLight1")) for w in want):
        want |= LIGHT_AOS
    for cb in refl.cbuffers:                          # the program's own cbuffers
        sizes[(cb.name, cb.slot)] = cb.size
        taken[cb.slot] = cb.name
        cbv[(cb.name, cb.slot)] = [pcvar(v, cb.name, cb.slot) for v in cb.vars]
        for v in cbv[(cb.name, cb.slot)]:
            vars_[v.name] = v

    cands = []
    if strict:      # only what the original PC program itself binds
        for alias, pt in tex_pairs(refl):
            tex.setdefault(alias, pt)
        return hlsl_gen.Binding(stage, vars_, sizes, tex, cbv, refl.inputs, refl.outputs, prog.code)
    in_fx = {c.name for c in fx.cb1 + fx.cb2}
    for name, c in list({c.name: c for c in fx.cb1 + fx.cb2}.items()) + list(G.cb_def.items()):
        t = G.cb_layout.get(name)
        if not t:
            continue
        hits = len(want & set(t["vars"]))
        cands.append((-hits, name not in in_fx, name, c.slots[si]))
    for _h, _imp, name, slot in sorted(set(cands)):
        if taken.get(slot, name) != name or (name, slot) in sizes:
            continue
        t = (fxl or {}).get(name) or G.cb_layout[name]
        taken[slot] = name
        sizes[(name, slot)] = t["size"]
        cbv[(name, slot)] = [pcvar(v, name, slot) for v in t["vars"].values()]
        for v in cbv[(name, slot)]:
            vars_.setdefault(v.name, v)
    for alias, pt in tex_pairs(refl):
        tex.setdefault(alias, pt)
    for name, (pt, _v) in G.tex.items():
        tex.setdefault(name, pt)
    for v in fx.vars2 + fx.vars1:
        if v.type == 6 and v.name not in tex:
            tex[v.name] = hlsl_gen.PcTex(v.name, v.slot & 63, v.slot & 63, "Texture2D", False)
    return hlsl_gen.Binding(stage, vars_, sizes, tex, cbv, refl.inputs, refl.outputs)


def import_defs(fx: fxc_pc.Fxc, used_cb, used_tex, G: Globals, rep):
    have_cb = {c.name for c in fx.cb1 + fx.cb2}
    have_var = {v.name for v in fx.vars1 + fx.vars2}
    for name, _slot in used_cb:
        if name not in have_cb and name in G.cb_def:
            fx.cb1.append(copy.deepcopy(G.cb_def[name]))
            have_cb.add(name)
            for v in G.cb_vars.get(name, []):
                if v.name not in have_var:
                    fx.vars1.append(copy.deepcopy(v))
                    have_var.add(v.name)
            rep.setdefault("imported", []).append(f"cbuffer {name}")
    for t in used_tex:
        if t.name not in have_var:
            v = G.tex.get(t.name, (None, None))[1]
            if v is not None:
                fx.vars2.append(copy.deepcopy(v))
                have_var.add(t.name)
                rep.setdefault("imported", []).append(f"texture {t.name}")


TREE_SHADOW_VS = ("VS_Cascade_Micromovments", "VS_CascadeShadows_draw")
TREE_VISIBLE_VS = ("VS_PropFoliageDeferredLod", "VS_PropFoliageDeferred")


# PC-only parts of program names, for work PS3 does elsewhere: alpha test / cut-out is a
# fixed-function render state on PS3 (emulated), NC/C/_SSTA are MSAA coverage variants,
# skinning runs on the SPU (added back on PC), DOF / water refraction / tint / lightweight
# are extra PC passes over the same shading. Longest tokens first.
PC_TOKENS = ["_SubSampleAlphaClipNC", "_SubSampleAlphaClipC", "_AlphaClipNC", "_AlphaClipC",
             "_AlphaClip2", "_AlphaClip", "AlphaTest", "ClipNC", "ClipC", "_CutOut", "CutOut",
             "_WaterRefraction", "_DOF", "_Tint", "_SSTA", "_lightweight0", "_lightweight4",
             "_lightweight8", "skinned", "Skin", "NC"]


def ps3_alias(ps3, stage, name):
    """PS3 programs a PC-only program variant can be generated from, best first.
    The strict interface check decides whether a candidate is usable."""
    cands = []

    def add(n):
        if n != name and n not in cands:
            cands.append(n)
    frontier = [name]
    for _ in range(3):                      # remove up to three PC-only tokens
        nxt = []
        for n in frontier:
            for t in PC_TOKENS:
                if t in ("skinned", "Skin") and stage != "vs":
                    continue
                if t in n:
                    m = n.replace(t, "", 1)
                    add(m)
                    nxt.append(m)
            if n.endswith("C") and not n.endswith("NC"):
                add(n[:-1])
                nxt.append(n[:-1])
        frontier = nxt
    if name in ("VS_Cascade_Micromovments", "VS_CascadeShadows_draw_instanced"):
        add("VS_CascadeShadows_draw")
    return [ps3[(stage, c)] for c in cands if (stage, c) in ps3]


PC_USED = set()
_DECL_RE = re.compile(r"^\s+(?:row_major |column_major )?\w+ (\w+)(?:\[\d+\])? : packoffset", re.M)


def _declared_vars(text):
    return _DECL_RE.findall(text)


def pc_used_vars(pc_dir):
    """Every cbuffer variable some PC program actually reads (the engine sets those)."""
    out = set()
    for f in os.listdir(pc_dir):
        if not f.endswith(".fxc"):
            continue
        fx = fxc_pc.parse(open(os.path.join(pc_dir, f), "rb").read())
        for g in fx.groups:
            for p in g.programs:
                if not p.code:
                    continue
                try:
                    refl = dxbc.parse(p.code)
                except Exception:  # noqa: BLE001
                    continue
                for c in refl.cbuffers:
                    out.update(v.name for v in c.vars if v.flags & 2)
    return out


def compat(stage, orig, blob, text):
    """Strict mode: the new program must be a drop-in replacement of the PC program."""
    if "[loop]" in text:
        return "flow-control loop"
    code = text.split("PSOut main", 1)[-1]
    for v in _declared_vars(text):
        if v not in PC_USED and re.search(r"\b" + re.escape(v) + r"\b", text.split("main(", 1)[-1]):
            return f"reads '{v}', which no PC shader uses (the PC engine does not set it)"
    if "UNVERIFIED_DEPTH" in code:
        return "reads a depth texture whose PC convention could not be verified"
    if ("0.99609375" in code and "_enc_depth24" not in code) or "_depth_as_rgb8(" in code:
        return "reads depth in the PS3 RGB8 format (depth copy/downsample plumbing)"
    a, b = dxbc.parse(orig), dxbc.parse(blob)
    ca = {(c.name, c.slot): c.size for c in a.cbuffers}
    for c in b.cbuffers:
        if (c.name, c.slot) not in ca:
            return f"cbuffer {c.name}@{c.slot} not bound by PC program"
        if c.size > ca[(c.name, c.slot)]:
            return f"cbuffer {c.name} larger than PC ({c.size} > {ca[(c.name, c.slot)]})"
    ba = {(x.type, x.slot, x.dim) for x in a.bindings}    # the engine binds by slot
    for x in b.bindings:
        if x.type != "cbuffer" and (x.type, x.slot, x.dim) not in ba:
            return f"{x.type} {x.name}@{x.slot} not bound by PC program"
    if stage == "vs":
        ia = {(e.semantic.upper(), e.index): e.comp for e in a.inputs}
        for e in b.inputs:
            if ia.get((e.semantic.upper(), e.index)) != e.comp:
                return f"vertex input {e.semantic}{e.index} not in PC layout"
        # same constants + same vertices on the GPU: clip positions must match PC's
        for attempt in range(4):
            try:
                err, _n = vs_validate.compare(orig, blob, seed=7)
                break
            except OSError as ex:
                if attempt == 3:
                    return f"position check failed to run ({ex})"
                # device removed (DXGI 0x887A0005): start over on a fresh device
                vs_validate._state.clear()
                try:
                    import ps_validate
                    ps_validate._cache.clear()
                except ImportError:
                    pass
                import time
                time.sleep(0.2)
        if err > 1e-3:
            return f"clip position differs from PC (rel. error {err:.3g})"
    else:
        oa = sorted((e.semantic.upper(), e.index, e.comp) for e in a.outputs)
        ob = sorted((e.semantic.upper(), e.index, e.comp) for e in b.outputs)
        if oa != ob:
            return f"outputs differ {ob} vs PC {oa}"
    err = d3d11_check.create(stage, blob)
    if err:
        return "device rejected: " + err
    return None


# PC-only material variants (next-gen features, MSAA): on PS3 the same objects used the
# base shader. Tint is never dropped (it carries the object colour).
EFFECT_TOKENS = ["ms0", "ms", "_pxm", "_dpm", "_twiddle", "_wind", "_clip", "_batch", "_um",
                 "_geomnightonly", "_vertdecal", "_texdecal", "_mask", "_lvr", "_ammo", "_palette",
                 "_cutout", "_emissive", "_diff_only", "diff", "_camera_aligned", "_camera_facing",
                 "_spm", "_ttn", "_tt", "_tn", "_siren", "_enveff", "2"]


def ps3_effect_for(name, ps3_names):
    """PS3 effect to port a PC effect from: itself, or the base it is a variant of."""
    if name in ps3_names:
        return name
    frontier, seen = [name], {name}
    for _ in range(4):
        nxt = []
        for n in frontier:
            for t in EFFECT_TOKENS:
                if t in n:
                    m = n.replace(t, "", 1).replace("__", "_").strip("_")
                    if m in seen:
                        continue
                    seen.add(m)
                    if m in ps3_names and (m.endswith("_tnt") or not name.endswith("_tnt"))                             and ("_tnt" in m) == ("_tnt" in name):
                        return m
                    nxt.append(m)
        frontier = nxt
    return None


# Render-pipeline effects chain passes through intermediate buffers whose formats differ
# between PS3 and PC; mixing writers and readers breaks them. Only the final consumers
# listed here are ported (they read PC-format inputs and produce the final image);
# the internal chains stay entirely PC. None = keep the whole effect PC.
# postfx stays PC entirely: the PS3 composite applies the same Hable curve with the same
# visualsettings values as PC (verified), but reads PC buffers with PS3 conventions.
PIPELINE_ONLY = {"postfx": None,
                 "im": None, "cascadeshadows_processing": None, "ssao": None,
                 "rage_fastmipmap": None, "skinblend": None, "lightray": None}


# writers of intermediate buffers inside otherwise ported effects (shadow impostors,
# water ripple maps) and the deferred ambient pass (not verifiable offline yet): PC
# directional: PS3 specular blows up (up to 40x PC) in high-gloss pixels in the per-pixel check
# directional: PS3 light on PC foliage GBuffer renders trees white towards the sun and
# black far away in-game; foliage cannot be drawn in the offline check yet
PIPELINE_ONLY.update({"deferred_ambient": None, "tiled_lighting": None, "directional": None})
# skinned VS: identical in the offline check, but in-game cloth/ped skinning data differs
# (spiked jackets); a VS adds nothing to the PS3 look, so keep PC's
EXCLUDE_PROGS = re.compile(r"Ripple|ImposterShadow|ambientScale|pointCM")
SKINNED_VS = re.compile(r"^VS_\w*Skin|drawskinned")


def pipeline_allows(base, prog_name):
    if EXCLUDE_PROGS.search(prog_name):
        return False
    if SKINNED_VS.search(prog_name) and (base.startswith("ped") or "cloth" in base):
        return False
    # trees/bushes render black in-game in every build while identical offline: PC until
    # the in-game input that differs is found
    if base.startswith("trees"):
        return False
    # car paint: PS3 paint colour comes out far darker than PC (0.13 vs 0.59 albedo)
    if base.startswith("vehicle_paint"):
        return False
    if base not in PIPELINE_ONLY:
        return True
    rx = PIPELINE_ONLY[base]
    return bool(rx and rx.match(prog_name))


def port_effect(name, ps3_dir, pc_dir, out_dir, G, strict=False, ps3_name=None):
    rep = {"effect": name, "programs": {}, "passes_ported": 0, "passes_total": 0}
    e = cgx.parse(open(os.path.join(ps3_dir, (ps3_name or name) + ".cgx"), "rb").read())
    if ps3_name and ps3_name != name:
        rep["from_ps3_effect"] = ps3_name
    fx = fxc_pc.parse(open(os.path.join(pc_dir, name + ".fxc"), "rb").read())
    ps_validate.set_material_defaults(fx)
    ps3 = {("vs", p.name): p for p in e.vs if p.code}
    ps3.update({("ps", p.name): p for p in e.ps if p.code})
    hdir = os.path.join(out_dir, "_hlsl", name)
    os.makedirs(hdir, exist_ok=True)
    results = {}      # (stage, idx) -> (blob, used_cb, used_tex)
    fxl = effect_layouts(fx)
    for stage in ("vs", "ps"):
        for idx, p in enumerate(fx.groups[STAGE_IDX[stage]].programs, start=1):
            key = f"{stage}:{p.name}"
            srcs = [ps3[(stage, p.name)]] if (stage, p.name) in ps3 else []
            if not srcs and strict:
                srcs = ps3_alias(ps3, stage, p.name)
            if strict and name.startswith("trees") and stage == "vs" and p.name in TREE_SHADOW_VS:
                # PS3 tree shadow VS has no wind (or another one): cast the shadow with the
                # visible pass VS so the shadow moves exactly like the drawn mesh
                vis = [ps3[("vs", c)] for c in TREE_VISIBLE_VS if ("vs", c) in ps3]
                srcs = vis[:1] + [s for s in srcs if s not in vis[:1]]
            if not p.code:
                continue
            if strict and not pipeline_allows(ps3_name or name, p.name):
                rep["programs"][key] = "kept PC: internal render-pipeline pass"
                continue
            if not srcs:
                rep["programs"][key] = "no PS3 counterpart"
                continue
            for src3 in srcs:
                via = "" if src3.name == p.name else f" [from PS3 {src3.name}]"
                try:
                    binding = make_binding(stage, fx, p, G, src3.vars, fxl, strict)
                    build = hlsl_gen.build_vs if stage == "vs" else hlsl_gen.build_ps
                    text, gen = build(e, src3, binding)
                    open(os.path.join(hdir, f"{stage}_{p.name}.hlsl"), "w").write(text)
                    sm = dxbc.parse(p.code)
                    target = f"{stage}_{sm.major}_{sm.minor}" if strict else f"{stage}_4_0"
                    blob = d3dc.compile_hlsl(text, target, f"{name}:{p.name}")
                    if strict:
                        why = compat(stage, p.code, blob, text)
                        if why:
                            rep["programs"][key] = f"REJECT: {why}{via}"
                            continue
                    results[(stage, idx)] = (blob, list(gen.used_cb), list(gen.used_tex.values()))
                    rep["programs"][key] = "ok" + via + (f" ({len(gen.warn)} warnings)" if gen.warn else "")
                    if gen.warn:
                        rep.setdefault("warnings", {})[key] = sorted(set(gen.warn))[:20]
                    break
                except (hlsl_gen.GenError, d3dc.CompileError) as ex:
                    msg = str(ex)
                    if "): " in msg:
                        msg = msg.split("): ", 1)[1]
                    rep["programs"][key] = f"FAIL: {type(ex).__name__}: {msg[:300]}{via}"
                except Exception as ex:  # noqa: BLE001
                    rep["programs"][key] = f"CRASH: {type(ex).__name__}: {ex}{via}"
                    rep.setdefault("tracebacks", {})[key] = traceback.format_exc()[-1500:]

    if strict and COPIES:
        return _assign_copies(name, fx, results, out_dir, rep)
    if strict:
        return _assign_strict(name, fx, results, out_dir, rep)
    # per-pass assignment
    need_orig, need_new = set(), set()
    plan = []
    for t in fx.techniques:
        for p in t.passes:
            rep["passes_total"] += 1
            vs, ps = p.idx[0], p.idx[1]
            nodes = [n for n in (("vs", vs), ("ps", ps)) if n[1]]
            ok = bool(nodes) and not any(p.idx[2:]) and all(n in results for n in nodes)
            plan.append((p, nodes, ok))
            (need_new if ok else need_orig).update(nodes)
            rep["passes_ported"] += ok
    unreferenced = [k for k in results if k not in need_orig and k not in need_new]
    need_new.update(unreferenced)
    new_index = {}
    for node in sorted(need_new):
        stage, idx = node
        g = fx.groups[STAGE_IDX[stage]]
        prog = g.programs[idx - 1]
        blob, used_cb, used_tex = results[node]
        bufs = list(prog.buffers)
        have = {n for n, _ in bufs}
        for cbn, slot in used_cb:
            if cbn not in have:
                bufs.append((cbn, slot))
                have.add(cbn)
        if node in need_orig:
            if len(g.programs) >= 254:
                rep.setdefault("notes", []).append(f"{stage} group full, kept PC for {prog.name}")
                continue
            g.programs.append(fxc_pc.Program(prog.name + "_ps3", list(prog.vars), bufs, blob,
                                             prog.ver))
            new_index[node] = len(g.programs)
        else:
            prog.code, prog.buffers = blob, bufs
            new_index[node] = idx
        import_defs(fx, used_cb, used_tex, G, rep)
    for p, nodes, ok in plan:
        if ok and all(n in new_index for n in nodes):
            for stage, idx in nodes:
                p.idx[STAGE_IDX[stage]] = new_index[(stage, idx)]
    out = fxc_pc.write(fx)
    fxc_pc.parse(out)
    open(os.path.join(out_dir, name + ".fxc"), "wb").write(out)
    rep["ported_programs"] = len(new_index)
    return rep


COPIES = False


def _assign_copies(name, fx, results, out_dir, rep):
    """Per-pass: a pass whose VS and PS both translated uses the PS3 programs. A program
    also used by passes that stay PC gets a copy ("<name>_ps3") with exactly the same
    metadata (variables, cbuffers) as the PC original; otherwise it is replaced in place.
    Nothing else in the effect changes."""
    passes = [p for t in fx.techniques for p in t.passes]
    rep["passes_total"] = len(passes)

    def nodes(p):
        return [n for n in (("vs", p.idx[0]), ("ps", p.idx[1])) if n[1]]

    ok = {id(p) for p in passes
          if nodes(p) and not any(p.idx[2:]) and all(n in results for n in nodes(p))}
    # render each candidate pass and its PC original on the GPU; drop gross mismatches
    checked = {}
    for p in passes:
        if id(p) not in ok or not (p.idx[0] and p.idx[1]):
            continue
        key = (p.idx[0], p.idx[1])
        if key not in checked:
            pv, pp = fx.groups[0].programs[p.idx[0] - 1], fx.groups[1].programs[p.idx[1] - 1]
            for attempt in range(4):
                try:
                    r = ps_validate.compare(pv.code, pp.code, results[("vs", p.idx[0])][0],
                                            results[("ps", p.idx[1])][0])
                    checked[key] = ps_validate.verdict(r)
                    if not checked[key] and ps_validate.needs_pixel_check(pp.code):
                        checked[key] = ps_validate.pixel_verdict(
                            pv.code, pp.code, results[("vs", p.idx[0])][0], results[("ps", p.idx[1])][0])
                    break
                except OSError as ex:
                    checked[key] = f"render check failed ({ex})"
                    ps_validate._cache.clear()
                    vs_validate._state.clear()
        if checked[key]:
            ok.discard(id(p))
            rep.setdefault("pass_rejects", {})[f"{fx.groups[0].programs[p.idx[0]-1].name}+"
                                                f"{fx.groups[1].programs[p.idx[1]-1].name}"] = checked[key]
    while True:
        users = {}
        for p in passes:
            for n in nodes(p):
                users.setdefault(n, []).append(p)
        need_copy = {n for n, ps in users.items() if n in results
                     and any(id(p) in ok for p in ps) and any(id(p) not in ok for p in ps)}
        full = set()
        for gi, st in ((0, "vs"), (1, "ps")):
            have = len(fx.groups[gi].programs)
            for n in sorted(x for x in need_copy if x[0] == st):
                if have >= 254:
                    full.add(n)
                else:
                    have += 1
        drop = {id(p) for p in passes if id(p) in ok and any(n in full for n in nodes(p))}
        if not drop:
            break
        ok -= drop
    new_index = {}
    copies = replaced = 0
    for n, ps in users.items():
        if n not in results or not any(id(p) in ok for p in ps):
            continue
        st, i = n
        g = fx.groups[STAGE_IDX[st]]
        prog = g.programs[i - 1]
        blob = results[n][0]
        if n in need_copy:
            g.programs.append(fxc_pc.Program(prog.name + "_ps3", list(prog.vars), list(prog.buffers),
                                             blob, prog.ver))
            new_index[n] = len(g.programs)
            copies += 1
        else:
            prog.code = blob
            new_index[n] = i
            replaced += 1
    for p in passes:
        if id(p) in ok:
            for st, i in nodes(p):
                p.idx[STAGE_IDX[st]] = new_index[(st, i)]
    rep["passes_ported"] = len(ok)
    rep["ported_programs"] = copies + replaced
    rep["program_copies"] = copies
    if copies or replaced:
        out = fxc_pc.write(fx)
        fxc_pc.parse(out)
        open(os.path.join(out_dir, name + ".fxc"), "wb").write(out)
    return rep


def _assign_strict(name, fx, results, out_dir, rep):
    """Replace a program in place only when every pass using it gets fully ported
    (both VS and PS), so a ported VS never feeds an original PS or vice versa.
    No programs, cbuffers or variables are added; program metadata stays as on PC."""
    passes = [p for t in fx.techniques for p in t.passes]
    rep["passes_total"] = len(passes)
    users = {}
    for p in passes:
        for st, i in (("vs", p.idx[0]), ("ps", p.idx[1])):
            if i:
                users.setdefault((st, i), []).append(p)
    ok = {id(p) for p in passes
          if (p.idx[0] or p.idx[1]) and not any(p.idx[2:])
          and all(n in results for n in (("vs", p.idx[0]), ("ps", p.idx[1])) if n[1])}
    while True:
        bad = {n for n, ps in users.items() if any(id(p) not in ok for p in ps)}
        drop = {id(p) for p in passes if id(p) in ok
                and any(n in bad for n in (("vs", p.idx[0]), ("ps", p.idx[1])) if n[1])}
        if not drop:
            break
        ok -= drop
    replaced = 0
    for node, ps in users.items():
        if node in results and all(id(p) in ok for p in ps):
            st, i = node
            fx.groups[STAGE_IDX[st]].programs[i - 1].code = results[node][0]
            replaced += 1
    rep["passes_ported"] = len(ok)
    rep["ported_programs"] = replaced
    if replaced:
        out = fxc_pc.write(fx)
        fxc_pc.parse(out)
        open(os.path.join(out_dir, name + ".fxc"), "wb").write(out)
    return rep


def main():
    args = sys.argv[1:]
    global COPIES
    strict = "--strict" in args
    COPIES = "--copies" in args
    args = [a for a in args if a not in ("--strict", "--copies")]
    ps3_dir, pc_dir, out_dir = args[:3]
    names = args[3:]
    os.makedirs(out_dir, exist_ok=True)
    if not names:
        a = {f[:-4] for f in os.listdir(ps3_dir) if f.endswith(".cgx")}
        b = {f[:-4] for f in os.listdir(pc_dir) if f.endswith(".fxc")}
        names = sorted(b) if strict else sorted(a & b)
    ps3_names = {f[:-4] for f in os.listdir(ps3_dir) if f.endswith(".cgx")}
    G = Globals(pc_dir)
    PC_USED.update(pc_used_vars(pc_dir))
    reports = []
    tp = tt = tprog = 0
    for n in names:
        try:
            src = ps3_effect_for(n, ps3_names) if strict else n
            if src is None:
                continue
            r = port_effect(n, ps3_dir, pc_dir, out_dir, G, strict, src)
        except Exception as ex:  # noqa: BLE001
            r = {"effect": n, "error": f"{type(ex).__name__}: {ex}", "passes_ported": 0,
                 "passes_total": 0, "ported_programs": 0,
                 "traceback": traceback.format_exc()[-1500:]}
        reports.append(r)
        tp += r["passes_ported"]
        tt += r["passes_total"]
        tprog += r.get("ported_programs", 0)
        print(f"{n:40} passes {r['passes_ported']:3}/{r['passes_total']:<3} programs {r.get('ported_programs', 0):3}"
              + (f"  ERROR {r['error']}" if "error" in r else ""), flush=True)
    json.dump(reports, open(os.path.join(out_dir, "_report.json"), "w"), indent=1)
    print(f"TOTAL passes ported {tp}/{tt}, programs ported {tprog}")


if __name__ == "__main__":
    main()
