"""Map where PS3 and PC shaders compute different results.

For every PC pass whose vertex and pixel programs have a PS3 counterpart, the PS3
programs are translated as a *reference* (no gates, no exclusions) and both pipelines
are rendered with the same varied inputs and the game's own material parameter
defaults. Per render target channel we record max/mean difference and both means.

Usage: python -I ps3_diffmap.py <ps3_dir> <pc_dir> <out_json> [effect ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgx          # noqa: E402
import d3dc         # noqa: E402
import dxbc         # noqa: E402
import fxc_pc       # noqa: E402
import hlsl_gen     # noqa: E402
import port         # noqa: E402
import ps_validate as P   # noqa: E402
import vs_validate  # noqa: E402

SEEDS = (1, 2, 3)


def ref_programs(name, ps3name, ps3_dir, pc_dir, G):
    e = cgx.parse(open(os.path.join(ps3_dir, ps3name + ".cgx"), "rb").read())
    fx = fxc_pc.parse(open(os.path.join(pc_dir, name + ".fxc"), "rb").read())
    ps3 = {("vs", p.name): p for p in e.vs if p.code}
    ps3.update({("ps", p.name): p for p in e.ps if p.code})
    fxl = port.effect_layouts(fx)
    out, why = {}, {}
    for stage, gi in (("vs", 0), ("ps", 1)):
        for idx, p in enumerate(fx.groups[gi].programs, start=1):
            if not p.code:
                continue
            srcs = [ps3[(stage, p.name)]] if (stage, p.name) in ps3 else port.ps3_alias(ps3, stage, p.name)
            if not srcs:
                why[(stage, idx)] = "no PS3 counterpart"
                continue
            try:
                b = port.make_binding(stage, fx, p, G, srcs[0].vars, fxl, True)
                text, _gen = (hlsl_gen.build_vs if stage == "vs" else hlsl_gen.build_ps)(e, srcs[0], b)
                sm = dxbc.parse(p.code)
                out[(stage, idx)] = (d3dc.compile_hlsl(text, f"{stage}_{sm.major}_{sm.minor}", p.name), text)
            except Exception as ex:  # noqa: BLE001
                why[(stage, idx)] = f"{type(ex).__name__}: {str(ex)[:100]}"
    return fx, out, why


def compare_pass(pv, pp, nv, np_):
    stats = {}
    drew = False
    for s in SEEDS:
        P.RANDOM_SALT = s * 13
        srvs = P._varied_srvs(pp, s)
        P._slot_srvs = {k: v for k, (_t, v) in srvs.items()}
        try:
            res = P._compare_raw(pv, pp, nv, np_)
        finally:
            P._slot_srvs = {}
            for t, v in srvs.values():
                vs_validate._release(v)
                vs_validate._release(t)
        for rt, (a, b) in enumerate(res):
            for c in range(4):
                xs = [x[c] for x in a]
                ys = [y[c] for y in b]
                drew = drew or any(x != 0 for x in xs)
                d = [abs(x - y) for x, y in zip(xs, ys) if x == x and y == y]
                st = stats.setdefault(f"RT{rt}.{'xyzw'[c]}", [0.0, 0.0, 0.0, 0.0, 0])
                st[0] = max(st[0], max(d, default=0.0))
                st[1] += sum(d) / max(1, len(d))
                st[2] += sum(xs) / len(xs)
                st[3] += sum(ys) / len(ys)
                st[4] += 1
    out = {}
    for k, (mx, md, mpc, mps3, n) in stats.items():
        if mx > 1e-4:
            out[k] = {"max": round(mx, 4), "mean": round(md / n, 4), "pc": round(mpc / n, 4), "ps3": round(mps3 / n, 4)}
    return out, drew


def main():
    ps3_dir, pc_dir, outp = sys.argv[1:4]
    only = set(sys.argv[4:])
    P.RANDOM_CB, P.VARIED_ATTRS = True, True
    G = port.Globals(pc_dir)
    port.PC_USED.update(port.pc_used_vars(pc_dir))
    ps3_names = {f[:-4] for f in os.listdir(ps3_dir) if f.endswith(".cgx")}
    result = {}
    for f in sorted(os.listdir(pc_dir)):
        name = f[:-4]
        if not f.endswith(".fxc") or (only and name not in only):
            continue
        ps3name = port.ps3_effect_for(name, ps3_names)
        if not ps3name:
            continue
        try:
            fx, progs, why = ref_programs(name, ps3name, ps3_dir, pc_dir, G)
        except Exception as ex:  # noqa: BLE001
            result[name] = {"error": str(ex)[:200]}
            continue
        P.set_material_defaults(fx)
        eff = {}
        seen = set()
        for t in fx.techniques:
            for p in t.passes:
                vi, pi = p.idx[0], p.idx[1]
                if not (vi and pi) or any(p.idx[2:]) or (vi, pi) in seen:
                    continue
                seen.add((vi, pi))
                key = f"{fx.groups[0].programs[vi-1].name}+{fx.groups[1].programs[pi-1].name}"
                if ("vs", vi) not in progs or ("ps", pi) not in progs:
                    eff[key] = {"status": "no reference: " + "; ".join(
                        why.get(k, "?") for k in (("vs", vi), ("ps", pi)) if k not in progs)}
                    continue
                pv, pp = fx.groups[0].programs[vi - 1].code, fx.groups[1].programs[pi - 1].code
                r = None
                for _ in range(3):
                    try:
                        r = compare_pass(pv, pp, progs[("vs", vi)][0], progs[("ps", pi)][0])
                        break
                    except OSError as ex:
                        P._cache.clear()
                        vs_validate._state.clear()
                        r = ("render failed", str(ex)[:80])
                if r and r[0] == "render failed":
                    eff[key] = {"status": "render failed"}
                    continue
                diffs, drew = r
                eff[key] = {"status": "identical" if not diffs else "differs", "drew": drew, "diff": diffs}
        result[name] = {"ps3": ps3name, "passes": eff}
        json.dump(result, open(outp, "w"), indent=1)
        print(name, sum(v.get("status") == "differs" for v in eff.values()), "differ /", len(eff), flush=True)
    json.dump(result, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
