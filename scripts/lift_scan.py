"""Decompile every PC pixel shader, recompile exactly, and check signature and pixels.
Usage: python -I lift_scan.py <pc_shader_dir> <out_json>"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fxc_pc, ps_validate as P, dxbc_hlsl as L, vs_validate
P.RANDOM_CB = True; P.VARIED_ATTRS = True
d, outp = sys.argv[1], sys.argv[2]
res = {}
for f in sorted(os.listdir(d)):
    if not f.endswith('.fxc'):
        continue
    fx = fxc_pc.parse(open(os.path.join(d, f), 'rb').read())
    vs_for = {}
    for t in fx.techniques:
        for p in t.passes:
            if p.idx[0] and p.idx[1] and not any(p.idx[2:]):
                vs_for.setdefault(p.idx[1], p.idx[0])
    for i, pp in enumerate(fx.groups[1].programs, 1):
        if not pp.code:
            continue
        key = f"{f[:-4]}:{pp.name}"
        try:
            blob = L.compile_exact(L.decompile_ps(pp.code), pp.code, key)
        except L.Unsupported as ex:
            res[key] = f"unsupported: {ex}"; continue
        except Exception as ex:
            res[key] = f"compile error: {str(ex)[:120]}"; continue
        if not L.signature_matches(pp.code, blob):
            res[key] = "signature differs"; continue
        if i not in vs_for:
            res[key] = "ok (no pass to render)"; continue
        pv = fx.groups[0].programs[vs_for[i] - 1]
        worst, drew = 0.0, False
        try:
            for s in (1, 2):
                P.RANDOM_SALT = s * 11
                srvs = P._varied_srvs(pp.code, s); P._slot_srvs = {k: v for k, (t, v) in srvs.items()}
                try:
                    rr = P._compare_raw(pv.code, pp.code, pv.code, blob)
                finally:
                    P._slot_srvs = {}
                    for t, v in srvs.values():
                        vs_validate._release(v); vs_validate._release(t)
                for A, B in rr:
                    for x, y in zip(A, B):
                        for c in range(4):
                            if x[c] != x[c] and y[c] != y[c]:
                                continue
                            drew = drew or x[c] != 0
                            e = abs(x[c] - y[c]) / max(abs(x[c]), 1.0)
                            worst = max(worst, e if e == e else 1.0)
        except OSError as ex:
            P._cache.clear(); vs_validate._state.clear()
            res[key] = f"render failed ({ex})"; continue
        res[key] = ("exact" if worst == 0 else f"differs {worst:.3g}") + ("" if drew else " (PC draws nothing)")
json.dump(res, open(outp, 'w'), indent=0)
c = collections.Counter(v.split(':')[0].split(' (')[0] if not v.startswith('differs') else 'differs' for v in res.values())
print(len(res), 'pixel shaders:', dict(c))
