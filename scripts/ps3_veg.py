"""Convert GTA V PS3 drawables (.cdr) into CodeWalker ydr XML for PC legacy.

* geometry: EDGE positions + RSX attributes + EDGE compressed indices, every LOD
* vertex layout: every element the PC shader's vertex shaders read (union of ISGN),
  filled from PS3 data or RSX defaults (missing COLOR = 0,0,0,1 like on PS3)
* materials: PC parameter list (fxc variables with UIName); PS3 values where the
  name matches, PC defaults otherwise; textures from PS3 .ctd dictionaries,
  embedded into the ydr (HD '+hi' versions preferred)
* collision (Bounds): copied from the PC drawable
"""
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dxbc          # noqa: E402
import edge_index    # noqa: E402
import edge_vertex as ev  # noqa: E402
import fxc_pc        # noqa: E402
import ps3_ctd       # noqa: E402
import ps3_res       # noqa: E402
import ps3_shaders   # noqa: E402

# Cg vertex attribute slot -> CodeWalker layout element
SLOT_TAG = {0: "Position", 1: "BlendWeights", 2: "Normal", 3: "Colour0", 4: "Colour1",
            7: "BlendIndices", 8: "TexCoord0", 9: "TexCoord1", 10: "TexCoord2", 11: "TexCoord3",
            12: "TexCoord4", 13: "TexCoord5", 14: "Tangent", 15: "TexCoord7"}
SEM_TAG = {"POSITION0": "Position", "NORMAL0": "Normal", "COLOR0": "Colour0", "COLOR1": "Colour1",
           "BLENDWEIGHT0": "BlendWeights", "BLENDINDICES0": "BlendIndices", "TANGENT0": "Tangent"}
SEM_TAG.update({f"TEXCOORD{i}": f"TexCoord{i}" for i in range(8)})
ORDER = ["Position", "BlendWeights", "BlendIndices", "Normal", "Colour0", "Colour1",
         "TexCoord0", "TexCoord1", "TexCoord2", "TexCoord3", "TexCoord4", "TexCoord5",
         "TexCoord6", "TexCoord7", "Tangent"]
WIDTH = {"Position": 3, "Normal": 3, "Colour0": 4, "Colour1": 4, "BlendWeights": 4,
         "BlendIndices": 4, "Tangent": 4}


def fnum(v):
    if abs(v) < 1e-9:
        return "0"
    s = f"{v:.7g}"
    return s


class ShaderInfo:
    """PC-side facts about a shader: material params (+defaults) and required vertex elements."""
    cache = {}

    def __init__(self, fxc_dir, name):
        f = fxc_pc.parse(open(os.path.join(fxc_dir, name + ".fxc"), "rb").read())
        self.textures, self.vectors = [], []
        for v in f.vars2:
            if not any(p[0] == "UIName" for p in v.params):
                continue
            if v.type == 6:
                self.textures.append(v.name)
            else:
                vals = [struct.unpack("<f", struct.pack("<I", x))[0] for x in v.values][:4]
                self.vectors.append((v.name, (vals + [0, 0, 0, 0])[:4]))
        self.vectors.reverse()
        sems = set()
        for p in f.groups[0].programs:
            if p.code and "skin" not in p.name.lower():
                try:
                    for e in dxbc.parse(p.code).inputs:
                        sems.add(f"{e.semantic.upper()}{e.index}")
                except Exception:  # noqa: BLE001
                    pass
        self.elements = [t for t in ORDER if t in {SEM_TAG.get(s) for s in sems}] or ["Position"]

    @classmethod
    def get(cls, fxc_dir, name):
        if name not in cls.cache:
            cls.cache[name] = cls(fxc_dir, name)
            ref = REF_LAYOUTS.get(name)
            if ref:
                cls.cache[name].elements = list(ref)
        return cls.cache[name]


# shader name -> vertex layout most used by PC drawables with that shader (filled by learn_layouts)
REF_LAYOUTS = {}


def learn_layouts(pc_xml_paths):
    """Collect the vertex layout PC itself uses for each shader."""
    import collections
    names = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "work", "shader_names.txt")).read().split()
    by_hash = {f"hash_{ps3_shaders.jenk(n):08X}": n for n in names}
    seen = collections.defaultdict(collections.Counter)
    for p in pc_xml_paths:
        try:
            root = ET.parse(p).getroot()
        except Exception:  # noqa: BLE001
            continue
        sh = root.find("ShaderGroup/Shaders")
        if sh is None:
            continue
        snames = [by_hash.get(s.find("Name").text, s.find("Name").text) for s in sh]
        for tag in ("DrawableModelsHigh", "DrawableModelsMedium", "DrawableModelsLow", "DrawableModelsVeryLow"):
            m = root.find(tag)
            if m is None:
                continue
            for item in m:
                if item.find("HasSkin") is not None and item.find("HasSkin").get("value") != "0":
                    continue
                for g in item.find("Geometries"):
                    si = int(g.find("ShaderIndex").get("value"))
                    lay = tuple(c.tag for c in g.find("VertexBuffer/Layout"))
                    if si < len(snames):
                        seen[snames[si]][lay] += 1
    for name, c in seen.items():
        REF_LAYOUTS[name] = c.most_common(1)[0][0]
    return REF_LAYOUTS


class TexIndex:
    """name(lower) -> (res, texture dict, is_hi) over PS3 .ctd dictionaries."""

    def __init__(self):
        self.tex = {}

    def add(self, full, raw, sysf, gfxf):
        try:
            r = ps3_res.Res(raw, sysf, gfxf)
            ts = ps3_ctd.textures(r)
        except Exception:  # noqa: BLE001
            return
        hi = "+hi" in os.path.basename(full).lower()
        for t in ts:
            k = t["name"].lower()
            old = self.tex.get(k)
            if old is None or (hi and not old[2]) or (t["w"] > old[1]["w"]):
                self.tex[k] = (r, t, hi)


DECL_TAGS = ["Position", "BlendWeights", "BlendIndices", "Normal", "Colour0", "Colour1",
             "TexCoord0", "TexCoord1", "TexCoord2", "TexCoord3", "TexCoord4", "TexCoord5",
             "TexCoord6", "TexCoord7", "Tangent", "Binormal"]
# CodeWalker VertexComponentType (same enumeration on PS3, big-endian data)
DECL_TYPE = {1: ("e", 2), 2: ("f", 1), 3: ("e", 4), 4: ("f", 1), 5: ("f", 2), 6: ("f", 3), 7: ("f", 4),
             8: ("B", 4), 9: ("C", 4), 10: ("N", 1)}


def std_vertices(g, r):
    """Decode a grcVertexBufferGCM using its declaration -> {tag: [values per vertex]}."""
    out = {}
    off = 0
    for bit in range(16):
        if not (g["decl_flags"] >> bit) & 1:
            continue
        t = (g["decl_types"] >> (4 * bit)) & 0xF
        kind, cnt = DECL_TYPE.get(t, (None, 0))
        size = {"e": 2 * cnt, "f": 4 * cnt, "B": 4, "C": 4, "N": 4}.get(kind, 0)
        vals = []
        for v in range(g["nverts"]):
            o = g["vb_off"] + v * g["stride"] + off
            if kind == "e":
                vals.append([ev._half(x) for x in struct.unpack_from(f">{cnt}H", r.d, o)])
            elif kind == "f":
                vals.append(list(struct.unpack_from(f">{cnt}f", r.d, o)))
            elif kind in ("B", "C"):
                vals.append([x / 255.0 for x in r.d[o:o + 4]])
            elif kind == "N":
                vals.append(ev.decode_attr({"format": ev.F_X11Y11Z10N, "count": 1, "offset": 0}, r.d, o))
        out[DECL_TAGS[bit]] = vals
        off += size
    return out


def geometry_vertices(g, r, elements):
    n = g["nverts"]
    if g.get("kind") == "std":
        by_tag = std_vertices(g, r)
        attrs = {0: by_tag.get("Position", [[0, 0, 0]] * n)}
    else:
        attrs = {}
        if g["spu_desc"] and any(a["id"] == ev.A_POS for a in g["spu_desc"]["attrs"]):
            attrs[0] = ev.decode_positions(g, r)
        streams = [(g["rsx_desc"], g["rsx_bytes"])]
        if g.get("spu2_desc") and g.get("spu2_bytes"):
            streams.append((g["spu2_desc"], g["spu2_bytes"]))
        if g["spu_desc"]:
            streams.append(({"stride": g["spu_desc"]["stride"],
                             "attrs": [a for a in g["spu_desc"]["attrs"] if a["format"] != ev.F_FIXED]},
                            g["spu_bytes"]))
        for desc, data in streams:
            for a in (desc or {"attrs": []})["attrs"]:
                attrs[a["slot"]] = [ev.decode_attr(a, data, v * desc["stride"]) for v in range(n)]
        by_tag = {SLOT_TAG.get(s): v for s, v in attrs.items() if SLOT_TAG.get(s)}
    lines = []
    for v in range(n):
        parts = []
        for tag in elements:
            val = by_tag.get(tag, [None] * n)[v]
            if tag.startswith("Colour"):
                c = [int(round(x * 255)) for x in val] if val else [0, 0, 0, 255]
                parts.append(" ".join(str(min(255, max(0, x))) for x in (c + [255] * 4)[:4]))
            elif tag == "Tangent":
                t = list(val) if val else [1, 0, 0, 1]
                parts.append(" ".join(fnum(x) for x in (t + [1])[:4]))
            elif tag == "BlendIndices":
                parts.append("0 0 0 0")
            elif tag == "BlendWeights":
                parts.append("255 0 0 0")
            else:
                w = WIDTH.get(tag, 2)
                x = list(val) if val else [0.0] * w
                parts.append(" ".join(fnum(y) for y in (x + [0.0] * w)[:w]))
        lines.append("   ".join(parts))
    pos = np.array(attrs[0]) if 0 in attrs else np.zeros((n, 3))
    return lines, pos


def shader_xml(s, info, used_tex):
    out = [f"   <Item>", f"    <Name>{s['name']}</Name>", f"    <FileName>{s['name']}.sps</FileName>",
           f"    <RenderBucket value=\"{s['bucket']}\" />", "    <Parameters>"]
    ps3 = {p[0]: p for p in s["params"]}
    for tname in info.textures:
        tex = ps3.get(tname, (None, None, None))[2]
        if tex:
            used_tex.add(tex)
            out.append(f"     <Item name=\"{tname}\" type=\"Texture\">\n      <Name>{escape(tex)}</Name>\n     </Item>")
        else:
            out.append(f"     <Item name=\"{tname}\" type=\"Texture\" />")
    for vname, dflt in info.vectors:
        p = ps3.get(vname)
        vals = p[2][0] if p and p[1] == "Vector" and p[2] else dflt
        x, y, z, w = (list(vals) + [0, 0, 0, 0])[:4]
        out.append(f"     <Item name=\"{vname}\" type=\"Vector\" x=\"{fnum(x)}\" y=\"{fnum(y)}\" z=\"{fnum(z)}\" w=\"{fnum(w)}\" />")
    out += ["    </Parameters>", "   </Item>"]
    return out


def texture_xml(texidx, names, outdir, missing):
    items = []
    for name in sorted(names, key=str.lower):
        hit = texidx.tex.get(name.lower())
        if not hit:
            missing.append(name)
            continue
        r, t, _hi = hit
        if t["fmt"] not in ("DXT1", "DXT3", "DXT5", "A8R8G8B8", "B8", "R5G6B5", "A1R5G5B5", "A4R4G4B4"):
            missing.append(f"{name} ({t['fmt']})")
            continue
        data = ps3_ctd.level_data(r, t)
        fn = f"{t['name']}.dds"
        open(os.path.join(outdir, fn), "wb").write(ps3_ctd.dds(t, data))
        fmt = {"DXT1": "D3DFMT_DXT1", "DXT3": "D3DFMT_DXT3", "DXT5": "D3DFMT_DXT5",
               "A8R8G8B8": "D3DFMT_A8R8G8B8", "B8": "D3DFMT_L8", "R5G6B5": "D3DFMT_R5G6B5",
               "A1R5G5B5": "D3DFMT_A1R5G5B5", "A4R4G4B4": "D3DFMT_A4R4G4B4"}[t["fmt"]]
        usage = "NORMAL" if t["name"].lower().endswith("_n") else "DIFFUSE"
        items += ["   <Item>", f"    <Name>{escape(t['name'])}</Name>", "    <Unk32 value=\"128\" />",
                  f"    <Usage>{usage}</Usage>", "    <UsageFlags>UNK24</UsageFlags>",
                  "    <ExtraFlags value=\"0\" />", f"    <Width value=\"{t['w']}\" />",
                  f"    <Height value=\"{t['h']}\" />", f"    <MipLevels value=\"{t['mips']}\" />",
                  f"    <Format>{fmt}</Format>", f"    <FileName>{escape(fn)}</FileName>", "   </Item>"]
    return items


def convert(name, raw, sysf, gfxf, pc_xml, fxc_dir, texidx, outdir):
    os.makedirs(outdir, exist_ok=True)
    r = ps3_res.Res(raw, sysf, gfxf)
    d = ps3_res.drawable(r)
    shaders = ps3_shaders.shader_group(r, r.ptr(0x8))
    pc_root = ET.parse(pc_xml).getroot() if pc_xml and os.path.exists(pc_xml) else None
    report = {"name": name, "missing_tex": [], "lods": []}
    infos = [ShaderInfo.get(fxc_dir, s["name"]) if os.path.exists(os.path.join(fxc_dir, s["name"] + ".fxc"))
             else None for s in shaders]
    if any(i is None for i in infos):
        raise ValueError(f"shader without PC fxc: {[s['name'] for s, i in zip(shaders, infos) if i is None]}")
    used_tex = set()
    shader_lines = []
    for s, info in zip(shaders, infos):
        shader_lines += shader_xml(s, info, used_tex)
    allpos = []
    lod_lines = []
    tags = ("DrawableModelsHigh", "DrawableModelsMedium", "DrawableModelsLow", "DrawableModelsVeryLow")
    for li, models in enumerate(d["lods"]):
        if not models:
            continue
        L = [f" <{tags[li]}>"]
        for m in models:
            L += ["  <Item>", "   <RenderMask value=\"255\" />", "   <Flags value=\"0\" />",
                  "   <HasSkin value=\"0\" />", "   <BoneIndex value=\"0\" />", "   <Unknown1 value=\"0\" />",
                  "   <Geometries>"]
            for gi, g in enumerate(m["geoms"]):
                if g["kind"] == "std":
                    idx = list(struct.unpack_from(f">{g['nidx']}H", r.d, g["ib_off"]))
                else:
                    g["spu_bytes"] = r.d[g["spu_off"]:g["spu_off"] + g["spu_size"]] if g["spu_off"] is not None else b""
                    g["rsx_bytes"] = r.d[g["rsx_off"]:g["rsx_off"] + g["rsx_size"]] if g["rsx_off"] is not None else b""
                    g["spu2_bytes"] = r.d[g["spu2_off"]:g["spu2_off"] + g["spu2_size"]] \
                        if g.get("spu2_off") is not None else b""
                    comp = r.d[g["idx_off"]:g["idx_off"] + g["idx_size"]]
                    if g["idx_flavor"] != 3:
                        raise ValueError(f"index flavour {g['idx_flavor']} not supported")
                    idx = edge_index.decode_indices(comp, g["nidx"])
                if idx and max(idx) >= g["nverts"]:
                    raise ValueError("index out of range")
                si = m["shader_map"][gi]
                elements = infos[si].elements
                lines, pos = geometry_vertices(g, r, elements)
                allpos.append(pos)
                mn, mx = pos.min(0), pos.max(0)
                L += ["    <Item>", f"     <ShaderIndex value=\"{si}\" />",
                      f"     <BoundingBoxMin x=\"{fnum(mn[0])}\" y=\"{fnum(mn[1])}\" z=\"{fnum(mn[2])}\" w=\"0\" />",
                      f"     <BoundingBoxMax x=\"{fnum(mx[0])}\" y=\"{fnum(mx[1])}\" z=\"{fnum(mx[2])}\" w=\"0\" />",
                      "     <VertexBuffer>", "      <Flags value=\"0\" />", "      <Layout type=\"GTAV1\">"]
                L += [f"       <{t} />" for t in elements]
                L += ["      </Layout>", "      <Data>"] + ["       " + l for l in lines] + ["      </Data>",
                      "     </VertexBuffer>", "     <IndexBuffer>", "      <Data>"]
                for k in range(0, len(idx), 24):
                    L.append("       " + " ".join(str(i) for i in idx[k:k + 24]))
                L += ["      </Data>", "     </IndexBuffer>", "    </Item>"]
                report["lods"].append((li, gi, g["nverts"], g["nidx"] // 3, shaders[si]["name"]))
            L += ["   </Geometries>", "  </Item>"]
        L.append(f" </{tags[li]}>")
        lod_lines += L
    P = np.vstack(allpos)
    bmin, bmax = P.min(0), P.max(0)
    c = (bmin + bmax) / 2
    rad = float(np.linalg.norm(P - c, axis=1).max())
    tex_items = texture_xml(texidx, used_tex, outdir, report["missing_tex"])
    flags = [r.u32(0x60 + 4 * i) for i in range(4)]
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<Drawable>", f" <Name>{name}.#dr</Name>",
           f" <BoundingSphereCenter x=\"{fnum(c[0])}\" y=\"{fnum(c[1])}\" z=\"{fnum(c[2])}\" />",
           f" <BoundingSphereRadius value=\"{fnum(rad)}\" />",
           f" <BoundingBoxMin x=\"{fnum(bmin[0])}\" y=\"{fnum(bmin[1])}\" z=\"{fnum(bmin[2])}\" />",
           f" <BoundingBoxMax x=\"{fnum(bmax[0])}\" y=\"{fnum(bmax[1])}\" z=\"{fnum(bmax[2])}\" />"]
    for tag, v in zip(("LodDistHigh", "LodDistMed", "LodDistLow", "LodDistVlow"), d["lod_dist"]):
        out.append(f" <{tag} value=\"{fnum(v)}\" />")
    for tag, v in zip(("FlagsHigh", "FlagsMed", "FlagsLow", "FlagsVlow"), flags):
        out.append(f" <{tag} value=\"{v & 0xFF}\" />")
    out.append(" <ShaderGroup>")
    if tex_items:
        out += ["  <TextureDictionary>"] + tex_items + ["  </TextureDictionary>"]
    out += ["  <Shaders>"] + shader_lines + ["  </Shaders>", " </ShaderGroup>"]
    out += lod_lines
    if pc_root is not None and pc_root.find("Bounds") is not None:
        out.append(ET.tostring(pc_root.find("Bounds"), encoding="unicode"))
    out += [" <Lights />", "</Drawable>"]
    path = os.path.join(outdir, name + ".ydr.xml")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    return path, report
