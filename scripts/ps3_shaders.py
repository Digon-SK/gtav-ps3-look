"""PS3 shader group parsing (grmShaderGroup / grmShader) for GTA V drawables."""
import struct

NAMES = """DiffuseSampler BumpSampler SpecSampler DetailSampler heightSampler TintPaletteSampler
DiffuseSampler2 BumpSampler2 SpecSampler2 EnvironmentSampler DirtSampler DamageSampler
matMaterialColorScale HardAlphaBlend useTessellation wetnessMultiplier globalAnimUV1 globalAnimUV0
bumpiness specMapIntMask specularIntensityMult specularFalloffMult specularFresnel ShadowFalloff
AlphaTest AlphaScale SelfShadowing UseTreeNormals WindGlobalParams umGlobalParams detailSettings
heightBias heightScale SpecDesaturateExponent SpecDesaturateIntensity tessellationMultiplier
emissiveMultiplier TintPaletteSelector parallaxSelfShadowAmount POMDisable POMFlags
SpecularColor spec2Factor diffuse2SpecMod reflectivePower AlphaTestValue alphaRef
NoiseSampler TreeNormalsSampler wind_freq wind_amp fadeAlphaLOD1 fadeAlphaDistUmTimer
fadeAlphaLOD2 fadeAlphaLOD2Far fadeAlphaLOD2LowerFrequency LeafVibrationStrength
GrassSampler gScaleRange gLodFadeInstRange gWindBendingGlobals gWindBendScaleVar
gAlphaTest gAlphaToCoverageScale DistEntityCullFlags plantColor umPedCollisionParams
gUseComputeShaderOutputBuffer zShiftScale UVScrollSpeed linearScrollSpeed""".split()


def jenk(s):
    h = 0
    for c in s.lower().encode():
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    h = (h + (h << 15)) & 0xFFFFFFFF
    return h


SHADER_NAMES = """default normal normal_spec normal_detail normal_spec_detail normal_diffspec
normal_diffspec_detail normal_reflect normal_spec_reflect normal_cubemap_reflect spec spec_reflect
cutout cutout_fence emissive emissive_alpha alpha decal decal_tnt glass trees trees_lod trees_lod2
trees_normal trees_normal_spec trees_normal_diffspec trees_tnt trees_normal_spec_tnt
trees_normal_diffspec_tnt trees_shadow_proxy trees_camera_aligned trees_camera_facing
trees_normal_spec_camera_aligned trees_normal_spec_camera_facing grass grass_batch
normal_tnt normal_spec_tnt default_tnt normal_alpha normal_spec_alpha normal_decal
normal_spec_decal normal_cutout normal_spec_cutout normal_detail_dpm normal_spec_detail_dpm
normal_tnt_alpha cloth_default cloth_normal_spec blend_2lyr terrain_cb_4lyr spec_twiddle_tnt
normal_spec_twiddle_tnt normal_um normal_spec_um normal_decal_tnt""".split()

PARAM_BY_HASH = {jenk(n): n for n in NAMES}
SHADER_BY_HASH = {jenk(n): n for n in SHADER_NAMES}
_names_file = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__))), "work", "shader_names.txt")
if __import__("os").path.exists(_names_file):
    SHADER_BY_HASH.update({jenk(n): n for n in open(_names_file).read().split()})


def shader_group(r, sg):
    """-> list of shaders {name, name_hash, params: [(name, 'Texture', texname) | (name, 'Vector', [floats...])]}"""
    out = []
    sp = r.ptr(sg + 8)
    n = r.u16(sg + 0xC)
    for i in range(n):
        so = r.ptr(sp + 4 * i)
        po = r.ptr(so)
        nh = r.u32(so + 4)
        cnt = r.u8(so + 8)
        bucket = r.u8(so + 9)
        entries = [(r.u8(po + 8 * k), r.u8(po + 8 * k + 1), r.off(r.u32(po + 8 * k + 4))) for k in range(cnt)]
        # value blocks follow the entries, the name hashes follow the values
        end = po + 8 * cnt
        for t, _reg, vp in entries:
            if t and vp is not None:
                end = max(end, vp + 16 * t)
        hashes = [r.u32(end + 4 * k) for k in range(cnt)]
        params = []
        for (t, _reg, vp), h in zip(entries, hashes):
            pname = PARAM_BY_HASH.get(h, f"hash_{h:08X}")
            if t == 0:
                tex = None
                if vp is not None:
                    np_ = r.ptr(vp + 0x20) if vp + 0x24 <= len(r.d) else None
                    try:
                        tex = r.cstr(np_) if np_ is not None else None
                    except ValueError:
                        tex = None
                params.append((pname, "Texture", tex))
            else:
                vals = [list(struct.unpack_from(">4f", r.d, vp + 16 * j)) for j in range(t)] if vp is not None else []
                params.append((pname, "Vector", vals))
        out.append({"name": SHADER_BY_HASH.get(nh, f"hash_{nh:08X}"), "name_hash": nh,
                    "bucket": bucket, "params": params})
    return out
