bl_info = {
    "name": "HG Hair Cards 发片工具",
    "author": "Yimiao Dai",
    "version": (1, 5, 0),
    "blender": (5, 1, 0),
    "location": "3D Viewport > Sidebar (N) > Hair 头发",
    "description": "Grow and sculpt hair forms on the scalp, then extract flow guides for Hair Lab. Human Generator compatible.",
    "category": "Object",
}

"""
这个工具做两件事：做出并雕刻头发的形体；从形体上提取发流线，交给 Hair Lab 做发片。它自己不做发片。

结构说明 Structure
- 底座 Base = 从头皮取出来的一块网格 + 几何节点
- 一簇 Clump / 马尾 / 发包 / 发束 = 一条中心线（曲线物体）+ 几何节点扫出来的形体；曲线里另外存着发根的轮廓和表面雕刻
- 发流线 Guides = 沿形体的 UV 取出来的毛发曲线；先是清楚的细线，转换以后才是 Hair Lab 的格式
- 所有参数随时能改；雕过的东西叠在参数上面，不会因为改参数丢掉
"""

import blf
import bpy
import bmesh
import gpu
import math
import random
import time
from collections import defaultdict
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


# v9：发丝参数打包成 4 个向量属性（v8 读 12 个属性，超过 GPU 上限，材质显示粉紫色）
COLLECTION_NAME = "HairCards"


# 材质能读的顶点属性有上限（GPU 约 16 个，位置、法线、UV、切线也占名额）。
# 以前 12 个 hc_ 属性 + UV + 切线 + 位置 + 法线 超过上限，着色器编译失败，整片显示成粉紫色。
# 现在 12 个数打包进 4 个向量属性 hc_p0 ~ hc_p3，每个存 3 个数（材质里再拆开）。
PACK = [("strands", "thick", "density"), ("fill", "layer", "curl"),
        ("curl_freq", "clump", "shift"), ("seed", "hairline", "solid")]


def store_packed(b, geo, vals, domain="POINT"):
    """vals: {名字: 节点输出或数值}，没给的写 0。写成 hc_p0 ~ hc_p3"""
    for i, trio in enumerate(PACK):
        st = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain=domain)
        b.feed(st.inputs["Geometry"], geo)
        st.inputs["Name"].default_value = "hc_p%d" % i
        b.feed(st.inputs["Value"], b.combine(*[vals.get(k, 0.0) for k in trio]))
        geo = st.outputs["Geometry"]
    return geo


# 颜色：渐变映射色标 (位置, 十六进制 sRGB)，左端=暗/发根，右端=亮/发梢
COLOR_PRESETS = {
    "BLACK":   ("自然黑 Natural Black", [(0.0, "0b0908"), (0.6, "1e1915"), (1.0, "3d332b")], 0.15, 0.6),
    "BLUEBLK": ("蓝黑 Blue Black",      [(0.0, "05070c"), (0.6, "141a26"), (1.0, "34405a")], 0.1, 0.6),
    "DKBROWN": ("深棕 Dark Brown",      [(0.0, "140c08"), (0.5, "3b2416"), (1.0, "6e4a33")], 0.25, 0.6),
    "CHESTNUT": ("栗棕 Chestnut",       [(0.0, "2a120a"), (0.5, "6a3320"), (1.0, "a5653f")], 0.3, 0.6),
    "ASH":     ("亚麻金 Ash Blonde",    [(0.0, "4f4232"), (0.45, "a38f74"), (1.0, "e6d8bd")], 0.35, 0.55),
    "COPPER":  ("铜红 Copper",          [(0.0, "3a1208"), (0.5, "8f3616"), (1.0, "d8803f")], 0.3, 0.6),
    "SILVER":  ("银灰 Silver Grey",     [(0.0, "3a3a3e"), (0.5, "9c9ca3"), (1.0, "ececf0")], 0.2, 0.55),
    "PINK":    ("粉色渐变 Pink Ombre",  [(0.0, "2a1a1e"), (0.3, "8e4560"), (0.65, "e08aa8"), (1.0, "f8cbd8")], 0.75, 0.4),
}
# (粗糙度, 各向异性, 高光强度)
GLOSS_PRESETS = {
    "MATTE":   ("哑光 Matte",            0.65, 0.3, 0.3),
    "NATURAL": ("自然 Natural",          0.42, 0.6, 0.5),
    "SILKY":   ("丝亮 Silky",            0.26, 0.8, 0.75),
    "DOLL":    ("娃娃假发 Doll Wig",     0.14, 0.9, 1.0),
}


def _enum(d):
    return [(k, v[0], "") for k, v in d.items()]


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(h):
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0)


# ---------------------------------------------------------------------------
# 小型节点表达式工具 Node expression helper（几何节点和着色器节点共用）
# ---------------------------------------------------------------------------
class NB:
    def __init__(self, tree):
        self.t = tree
        self.made = {}   # 一样的计算只建一个节点（节点越多，Blender 建得越慢）

    def once(self, key, args, make):
        for a in args:
            key += (a.s.as_pointer(),) if isinstance(a, Ex) else (a.as_pointer(),) if isinstance(a, bpy.types.NodeSocket) else (a,)
        if key not in self.made:
            self.made[key] = make()
        return self.made[key]

    def node(self, typ, **props):
        if not props and typ in ("GeometryNodeInputPosition", "GeometryNodeInputNormal", "GeometryNodeInputTangent", "GeometryNodeInputIndex",
                                 "GeometryNodeInputRadius", "GeometryNodeSplineParameter", "GeometryNodeSplineLength") and ("in", typ) in self.made:
            return self.made["in", typ]
        n = self.t.nodes.new(typ)
        if not props:
            self.made["in", typ] = n
        for k, v in props.items():
            if getattr(n, k) != v:
                setattr(n, k, v)
        return n

    def feed(self, sock, val):
        if isinstance(val, Ex):
            self.t.links.new(val.s, sock)
        elif isinstance(val, bpy.types.NodeSocket):
            self.t.links.new(val, sock)
        else:
            sock.default_value = val

    def ex(self, sock, vec=False):
        return Ex(self, sock, vec)

    def math(self, op, *args):
        return self.once(("m", op), args, lambda: self._math(op, *args))

    def _math(self, op, *args):
        n = self.node("ShaderNodeMath", operation=op)
        for i, a in enumerate(args):
            self.feed(n.inputs[i], a)
        return Ex(self, n.outputs[0])

    def vmath(self, op, a, b=None, scale=None):
        return self.once(("v", op), (a, b, scale), lambda: self._vmath(op, a, b, scale))

    def _vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.feed(n.inputs[0], a)
        if b is not None:
            self.feed(n.inputs[1], b)
        if scale is not None:
            self.feed(n.inputs["Scale"], scale)
        if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE"):
            return Ex(self, n.outputs["Value"])
        return Ex(self, n.outputs["Vector"], True)

    def maprange(self, val, fmin, fmax, tmin, tmax, smooth=False):
        return self.once(("r", smooth), (val, fmin, fmax, tmin, tmax), lambda: self._maprange(val, fmin, fmax, tmin, tmax, smooth))

    def _maprange(self, val, fmin, fmax, tmin, tmax, smooth=False):
        n = self.node("ShaderNodeMapRange", data_type="FLOAT",
                      interpolation_type="SMOOTHSTEP" if smooth else "LINEAR", clamp=True)
        for i, a in enumerate((val, fmin, fmax, tmin, tmax)):
            self.feed(n.inputs[i], a)
        return Ex(self, n.outputs[0])

    def combine(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for i, a in enumerate((x, y, z)):
            self.feed(n.inputs[i], a)
        return Ex(self, n.outputs[0], True)

    def lerp(self, a, b, f):
        return self.once(("mix",), (a, b, f), lambda: self._lerp(a, b, f))

    def _lerp(self, a, b, f):
        vec = Ex._isvec(a) or Ex._isvec(b)
        if not isinstance(self.t, bpy.types.GeometryNodeTree) or Ex._isvec(f):
            return a + (b - a) * f
        n = self.node("ShaderNodeMix", data_type="VECTOR" if vec else "FLOAT", clamp_factor=False)
        S_ = [x for x in n.inputs if x.enabled]
        for x, v in zip(S_, (f, a, b)):
            self.feed(x, v)
        return Ex(self, next(x for x in n.outputs if x.enabled), vec)


class Ex:
    def __init__(self, b, s, vec=False):
        self.b, self.s, self.vec = b, s, vec

    @staticmethod
    def _isvec(o):
        return isinstance(o, Ex) and o.vec or isinstance(o, tuple)

    def _bin(self, o, sop, vop, rev=False):
        a, c = (o, self) if rev else (self, o)
        if self.vec or self._isvec(o):
            return self.b.vmath(vop, a, c)
        return self.b.math(sop, a, c)

    def __add__(self, o): return self._bin(o, "ADD", "ADD")
    def __radd__(self, o): return self._bin(o, "ADD", "ADD", True)
    def __sub__(self, o): return self._bin(o, "SUBTRACT", "SUBTRACT")
    def __rsub__(self, o): return self._bin(o, "SUBTRACT", "SUBTRACT", True)
    def __neg__(self): return self * -1.0

    def __mul__(self, o):
        if self.vec and not self._isvec(o):
            return self.b.vmath("SCALE", self, scale=o)
        if not self.vec and isinstance(o, Ex) and o.vec:
            return self.b.vmath("SCALE", o, scale=self)
        return self._bin(o, "MULTIPLY", "MULTIPLY")

    def __rmul__(self, o): return self.__mul__(o)


def socket_ids(tree):
    return {it.name: it.identifier for it in tree.interface.items_tree
            if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT"}


def _input_slot(mod, sid):
    """兼容不同 Blender 版本的修改器输入：
    较新版本用 mod.properties.inputs.<id>.value，较旧版本用 mod["<id>"]"""
    props = getattr(mod, "properties", None)
    inputs = getattr(props, "inputs", None) if props is not None else None
    if inputs is not None and hasattr(inputs, sid):
        return getattr(inputs, sid), "value"
    return mod, f'["{sid}"]'


# ---------------------------------------------------------------------------
# 材质 Materials
# ---------------------------------------------------------------------------
def _mat_flags(m):
    for attr, val in (("surface_render_method", "DITHERED"), ("use_backface_culling", False),
                      ("blend_method", "HASHED"), ("use_transparent_shadow", True)):
        try:
            setattr(m, attr, val)
        except (AttributeError, TypeError):
            pass


def _value_node(b, name, label, val):
    n = b.node("ShaderNodeValue")
    n.name, n.label = name, label
    n.outputs[0].default_value = val
    return Ex(b, n.outputs[0])


HAIR_VALUE_NODES = [
    ("HC_Rough",   "粗糙度 Roughness"),
    ("HC_Aniso",   "各向异性 Anisotropic"),
    ("HC_Spec",    "高光强度 Specular"),
    ("HC_Ombre",   "根梢渐变 Root-to-Tip"),
    ("HC_StrandVar", "发丝明暗 Strand Variation"),
    ("HC_RootAO",  "发根阴影 Root Shadow"),
    ("HC_Transl",  "透光 Translucency"),
    ("HC_EdgeSoft", "边缘虚化 Edge Softness"),
    ("HC_Wander",  "发丝交错 Strand Wander"),
]
HAIR_DEFAULTS = {"HC_Rough": 0.42, "HC_Aniso": 0.6, "HC_Spec": 0.5, "HC_Ombre": 0.25, "HC_StrandVar": 0.6,
                 "HC_RootAO": 0.45, "HC_Transl": 0.25, "HC_EdgeSoft": 0.18, "HC_Wander": 2.0}
HAIR_MAT_VER = 11   # v11：底座的发际线、中缝：一根根参差地开始，不再整片虚掉
#  # v10：碎发（物体属性 hc_cont = 1）发丝从发根到发梢完整连贯、不断开；v9 v9：发尾的花纹按真实长度走（拉长发尾不会把花纹拉成一大块一大块）；v8：真发丝


def _glossy(b):
    for idn in ("ShaderNodeBsdfGlossy", "ShaderNodeBsdfAnisotropic"):   # 不同版本的名字：先用新的（带各向异性）
        try:
            n = b.node(idn)
        except RuntimeError:
            continue
        if "Anisotropy" in n.inputs:
            return n
        b.t.nodes.remove(n)
    raise RuntimeError("no glossy node")


def build_hair_nodes(m):
    """头发材质的节点（写实版）：
    发丝：两层不同粗细的发丝叠在一起，每根粗细、长短、明暗都不同；往发梢聚成一束一束（发束聚拢）；
          沿发丝方向有轻微的弯曲抖动；底色填充也带斑驳
    颜色：渐变映射 + 发根阴影 + 发丝边缘略暗 + 沿发丝方向的细微色带
    光照：两道各向异性高光（一道偏白、窄；一道带发色、宽，像真头发的两层高光）+ 透光"""
    nt = m.node_tree
    nt.nodes.clear()
    b = NB(nt)

    packs = []
    for i in range(len(PACK)):
        a = b.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="hc_p%d" % i)
        sp = b.node("ShaderNodeSeparateXYZ")
        b.feed(sp.inputs[0], a.outputs["Vector"])
        packs.append(sp)
    slot = {k: (i, j) for i, trio in enumerate(PACK) for j, k in enumerate(trio)}

    def attr(n):
        i, j = slot[n]
        return Ex(b, packs[i].outputs[j])

    def noise(vec, detail=2.0):
        n = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
        b.feed(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = 1.0
        n.inputs["Detail"].default_value = detail
        return Ex(b, n.outputs["Fac"])

    def white(w):
        wn = b.node("ShaderNodeTexWhiteNoise", noise_dimensions="1D")
        b.feed(wn.inputs["W"], w)
        return Ex(b, wn.outputs["Value"])

    vals = {k: _value_node(b, k, lab, HAIR_DEFAULTS[k]) for k, lab in HAIR_VALUE_NODES}
    uvn = b.node("ShaderNodeUVMap", uv_map="UVMap")
    sep = b.node("ShaderNodeSeparateXYZ")
    b.feed(sep.inputs[0], uvn.outputs[0])
    u, v = Ex(b, sep.outputs[0]), Ex(b, sep.outputs[1])
    S, C, F = attr("strands"), attr("curl"), attr("curl_freq")
    D, L, T = attr("density"), attr("layer"), attr("thick")
    FILL, SHIFT, SEED, CL = attr("fill"), attr("shift"), attr("seed"), attr("clump")
    HL, SOLID = attr("hairline"), attr("solid")   # 只有底座有：发际线附近 1 → 里面 0；底座 = 1（发片读出来都是 0）
    # 发尾的长度系数（发尾实际长度 / 20 厘米；没有这个属性的发片、底座 = 1）：
    # 发丝的弯曲、明暗花纹按真实长度走，发尾拉长了花纹也不会被拉成一大块一大块
    lenx = b.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="hc_len")
    LF = Ex(b, lenx.outputs["Fac"])
    LF = b.lerp(1.0, LF, b.math("GREATER_THAN", LF, 0.001))
    vp = v * LF
    # 发际线不沿着网格走：加一点不规则的起伏（按物体自己的坐标，和 UV 无关）
    tc = b.node("ShaderNodeTexCoord")
    hn = noise(Ex(b, tc.outputs["Object"], True) * 45.0, 4.0)
    hf = noise(Ex(b, tc.outputs["Object"], True) * 260.0, 2.0)   # 细的参差（一两毫米）
    HL = b.math("MINIMUM", b.math("MAXIMUM", (HL - 0.5) * 1.6 + 0.5 + (hn - 0.5) * 0.9 + (hf - 0.5) * 0.7, 0.0), 1.0) \
        * b.math("GREATER_THAN", HL, 0.001)

    # 碎发（物体自定义属性 hc_cont = 1）：每根发丝从发根完整连到发梢，不断开、不交错、不分层
    contn = b.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="hc_cont")
    CONT = b.math("MINIMUM", b.math("MAXIMUM", Ex(b, contn.outputs["Fac"]), 0.0), 1.0)
    NC = 1.0 - CONT
    # 发束聚拢：每 6 根左右一束，越往发梢越往这一束的中间收
    Sc = b.math("MAXIMUM", S * (1 / 6), 1.0)
    ci = b.math("FLOOR", u * Sc)
    cc = (ci + 0.5) * b.math("DIVIDE", 1.0, Sc)
    k = CL * (0.6 + 0.4 * white(ci + SEED * 3.1)) * b.math("POWER", v, 1.2) * NC
    u2 = cc + (u - cc) * (1.0 - k)
    wob = (noise(b.combine(u * S * 0.15, vp * 2.5, SEED * 0.37)) - 0.5) * 0.8 \
        + (noise(b.combine(u * S * 0.6, vp * 9.0, SEED * 0.71 + 5.0)) - 0.5) * 0.25
    wob = wob * NC
    curl = C * b.math("SINE", v * F * (2 * math.pi) + SEED) * NC

    def layer(mult, off, tmul, dmul, lmul):
        base_uc = (u2 * S + wob) * mult + off
        i0 = b.math("FLOOR", base_uc)
        # 发丝交错：每根发丝自己弯（幅度、快慢、起点都不一样），越往发梢弯得越多，相邻的发丝会交叉
        amp = vals["HC_Wander"] * (0.3 + 0.7 * white(i0 + SEED + 71.3)) * mult
        wander = amp * b.math("SINE", vp * (1.5 + 2.5 * white(i0 + 29.1)) * (2 * math.pi) + white(i0 + 13.7) * 6.283) * v * NC
        uc = base_uc + curl * mult + wander
        idx = b.math("FLOOR", uc)
        f = b.math("FRACT", uc)
        r = lambda o: white(idx + SEED * 17.31 + o)
        rk, rl, rv, rt = r(0.0), r(101.7), r(233.1), r(57.3)
        Ti = T * tmul * (0.65 + 0.7 * rt)
        core = b.maprange(b.math("ABSOLUTE", f - 0.5) * 2.0, Ti * 0.5, Ti, 1.0, 0.0, smooth=True)
        keep = b.math("LESS_THAN", rk, D * dmul * (1.0 - 0.7 * HL))   # 底座的发际线附近：发丝稀一些
        keep = b.math("MAXIMUM", keep, CONT)
        slen = 1.0 - L * lmul * rl * NC
        tip = b.maprange(v, slen - 0.12, slen, 1.0, 0.0, smooth=True)
        rs = 0.25 + 0.65 * r(311.9)   # 这一根从离发际线多远的地方开始（HL：1 = 线上，0 = 里面）
        root = b.maprange(HL, rs - 0.2, rs, 1.0, 0.0, smooth=True)
        return core * keep * tip * root, rv, core

    aA, rvA, coreA = layer(1.0, 0.0, 1.0, 1.0, 1.0)
    aB, rvB, coreB = layer(1.73, 0.37, 0.6, 0.55, 1.15)   # 第二层：更细、更稀、更参差
    aB, coreB = aB * NC, coreB * NC   # 碎发没有第二层（第二层的发丝长短参差，看起来是小短线）
    # 底色：发片往发梢渐隐；底座一直实（v 是往汇合点的方向，不是发梢），只在发际线附近透明
    fill_alpha = FILL * b.lerp(b.maprange(v, 0.55, 0.92, 1.0, 0.0, smooth=True), 1.0, SOLID) \
        * b.maprange(noise(b.combine(u * S * 0.3, vp * 4.0, SEED)), 0.3, 0.7, 0.5, 1.0) * (1.0 - HL)
    alpha = b.math("MAXIMUM", b.math("MAXIMUM", aA, aB), fill_alpha) * b.lerp(b.maprange(v, 0.0, 0.03, 0.6, 1.0), 1.0, SOLID)
    # 发片两边虚掉：看不出发片的硬边
    uf = b.math("FRACT", u)
    edge = b.math("MINIMUM", uf, 1.0 - uf)
    edge_fade = b.maprange(edge, 0.0, b.math("MAXIMUM", vals["HC_EdgeSoft"], 0.001), 0.1, 1.0, smooth=True)
    alpha = alpha * b.lerp(edge_fade, 1.0, SOLID)   # 底座的 u 是绕发际线一圈，不做两边虚化
    alpha = alpha * (1.0 - 0.9 * b.math("POWER", HL, 0.7))   # 越靠近发际线越薄


    # 颜色
    rvs = b.lerp(rvA, rvB, b.math("LESS_THAN", aA, aB))
    base = b.lerp(0.5, rvs, vals["HC_StrandVar"])
    streak = (noise(b.combine(u2 * S * 0.5, vp * 1.5, SEED * 1.3)) - 0.5) * 0.15
    val = b.lerp(base, v, vals["HC_Ombre"]) + SHIFT + streak
    # 真发丝（曲线）：每根一个随机明暗，沿发丝从发根到发梢渐变；和发片共用同一个渐变映射
    hinfo = b.node("ShaderNodeHairInfo")
    is_strand = Ex(b, hinfo.outputs["Is Strand"])
    s_int = Ex(b, hinfo.outputs["Intercept"])
    s_val = b.lerp(b.lerp(0.5, Ex(b, hinfo.outputs["Random"]), vals["HC_StrandVar"]), s_int, vals["HC_Ombre"])
    ramp = b.node("ShaderNodeValToRGB")
    ramp.name, ramp.label = "HC_Ramp", "渐变映射 Gradient Map"
    b.feed(ramp.inputs[0], b.lerp(val, s_val, is_strand))
    col = Ex(b, ramp.outputs["Color"], True)
    ao = b.maprange(v, 0.0, 0.35, vals["HC_RootAO"], 1.0, smooth=True)
    strand_h = b.math("MAXIMUM", coreA, coreB)   # 每根发丝的“高度”：凹凸、边缘略暗都用它
    depth = b.lerp(0.75, 1.0, strand_h)
    shade = col * (ao * depth)

    tangent = b.node("ShaderNodeTangent", direction_type="UV_MAP", uv_map="UVMap")
    # 每根发丝鼓起来一点（凹凸），高光就会一根根断开，不再是一整片
    bump = b.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.0005
    b.feed(bump.inputs["Height"], strand_h)
    nrm = bump.outputs["Normal"]
    diff = b.node("ShaderNodeBsdfPrincipled")
    b.feed(diff.inputs["Normal"], nrm)
    b.feed(diff.inputs["Base Color"], shade)
    diff.inputs["Roughness"].default_value = 0.7
    diff.inputs["Specular IOR Level"].default_value = 0.0
    trl = b.node("ShaderNodeBsdfTranslucent")
    b.feed(trl.inputs["Color"], shade)
    b.feed(trl.inputs["Normal"], nrm)
    dmix = b.node("ShaderNodeMixShader")
    b.feed(dmix.inputs[0], vals["HC_Transl"])
    b.feed(dmix.inputs[1], diff.outputs[0])
    b.feed(dmix.inputs[2], trl.outputs[0])

    def gloss(color, rough):
        g = _glossy(b)
        b.feed(g.inputs["Color"], color)
        b.feed(g.inputs["Roughness"], rough)
        b.feed(g.inputs["Anisotropy"], vals["HC_Aniso"])
        g.inputs["Rotation"].default_value = 0.25
        b.feed(g.inputs["Tangent"], tangent.outputs[0])
        b.feed(g.inputs["Normal"], nrm)
        return g.outputs[0]

    spec = vals["HC_Spec"]
    # 真头发的反光很弱（约 4%），没有菲涅耳的光泽节点要压低
    g1 = gloss(b.lerp(b.combine(1.0, 1.0, 1.0), col, 0.3) * (spec * 0.1), vals["HC_Rough"])
    g2 = gloss(col * (spec * 0.35), b.math("MINIMUM", vals["HC_Rough"] * 1.8, 1.0))
    add1 = b.node("ShaderNodeAddShader")
    b.feed(add1.inputs[0], dmix.outputs[0])
    b.feed(add1.inputs[1], g1)
    add2 = b.node("ShaderNodeAddShader")
    b.feed(add2.inputs[0], add1.outputs[0])
    b.feed(add2.inputs[1], g2)
    tr = b.node("ShaderNodeBsdfTransparent")
    fin = b.node("ShaderNodeMixShader")
    b.feed(fin.inputs[0], alpha)
    b.feed(fin.inputs[1], tr.outputs[0])
    b.feed(fin.inputs[2], add2.outputs[0])
    # 真发丝：物理头发着色（Chiang 模型），发根稍暗
    hb = b.node("ShaderNodeBsdfHairPrincipled", model="CHIANG", parametrization="COLOR")
    # 物理头发着色会把颜色“透”得更浅：压暗一点（gamma 1.5），和发片的颜色看起来一致
    hg = b.node("ShaderNodeGamma")
    b.feed(hg.inputs["Color"], col * b.maprange(s_int, 0.0, 0.2, b.lerp(vals["HC_RootAO"], 1.0, 0.6), 1.0, smooth=True))
    hg.inputs["Gamma"].default_value = 1.5
    b.feed(hb.inputs["Color"], hg.outputs[0])
    b.feed(hb.inputs["Roughness"], b.math("MINIMUM", vals["HC_Rough"] * 0.8, 1.0))
    hb.inputs["Radial Roughness"].default_value = 0.55
    hb.inputs["Coat"].default_value = 0.15
    hb.inputs["IOR"].default_value = 1.55
    hb.inputs["Offset"].default_value = math.radians(2.0)
    hb.inputs["Random Roughness"].default_value = 0.25
    smix = b.node("ShaderNodeMixShader")
    b.feed(smix.inputs[0], is_strand)
    b.feed(smix.inputs[1], fin.outputs[0])
    b.feed(smix.inputs[2], hb.outputs[0])
    out = b.node("ShaderNodeOutputMaterial")
    b.feed(out.inputs["Surface"], smix.outputs[0])

    for i, n in enumerate(nt.nodes):
        n.location = ((i % 12) * 220, -(i // 12) * 260)
    out.location = (2800, 0)
    m["hc_ver"] = HAIR_MAT_VER


def build_hair_material(name, color_key="DKBROWN", gloss_key="NATURAL"):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    _mat_flags(m)
    m["hc_kind"] = "hair"
    build_hair_nodes(m)
    apply_color(m, color_key)
    apply_gloss(m, gloss_key)
    return m


def upgrade_hair_material(m):
    """旧版头发材质换成新版节点，你调过的渐变色标和数值都保留"""
    if not m or m.get("hc_kind") != "hair" or m.get("hc_ver") == HAIR_MAT_VER:
        return
    nodes = m.node_tree.nodes
    ramp = nodes.get("HC_Ramp")
    stops = [(e.position, tuple(e.color)) for e in ramp.color_ramp.elements] if ramp else None
    keep = {k: nodes[k].outputs[0].default_value for k, _ in HAIR_VALUE_NODES if k in nodes and k in HAIR_DEFAULTS}
    build_hair_nodes(m)
    for im in [i for i in bpy.data.images if i.name.startswith("HC_Atlas_") and i.users == 0]:
        bpy.data.images.remove(im)   # 以前内置的贴图：不用了
    nodes = m.node_tree.nodes
    for k, val in keep.items():
        nodes[k].outputs[0].default_value = val
    if stops:
        els = nodes["HC_Ramp"].color_ramp.elements
        while len(els) > 1:
            els.remove(els[-1])
        els[0].position, els[0].color = stops[0]
        for pos, colr in stops[1:]:
            els.new(pos).color = colr


def apply_color(mat, key):
    ramp = mat.node_tree.nodes.get("HC_Ramp") if mat and mat.node_tree else None
    if ramp is None:
        return False
    _, stops, ombre, svar = COLOR_PRESETS[key]
    els = ramp.color_ramp.elements
    while len(els) > 1:
        els.remove(els[-1])
    els[0].position = stops[0][0]
    els[0].color = hex_rgba(stops[0][1])
    for p, h in stops[1:]:
        e = els.new(p)
        e.color = hex_rgba(h)
    nodes = mat.node_tree.nodes
    nodes["HC_Ombre"].outputs[0].default_value = ombre
    nodes["HC_StrandVar"].outputs[0].default_value = svar
    mat["hc_color"] = key
    return True


def apply_gloss(mat, key):
    nodes = mat.node_tree.nodes if mat and mat.node_tree else None
    if not nodes or "HC_Spec" not in nodes:
        return False
    _, r, a, s = GLOSS_PRESETS[key]
    nodes["HC_Rough"].outputs[0].default_value = r
    nodes["HC_Aniso"].outputs[0].default_value = a
    nodes["HC_Spec"].outputs[0].default_value = s
    mat["hc_gloss"] = key
    return True


def shared_hair_material(color_key, gloss_key):
    """新头发用的材质：同一个发色 + 光泽共用一个。材质上记着自己现在是什么发色、光泽（换过发色的不会再被当成原来那个）；
    旧文件的材质没有记，按名字认。“独立材质”（hc_unique）不拿来给新头发用"""
    name = "HC_Hair_" + color_key.title()
    m = bpy.data.materials.get(name)
    if m is None or m.get("hc_kind") != "hair" or m.get("hc_unique") \
            or m.get("hc_color", color_key) != color_key or m.get("hc_gloss", gloss_key) != gloss_key:
        m = next((x for x in bpy.data.materials if x.get("hc_kind") == "hair" and not x.get("hc_unique")
                  and x.get("hc_color") == color_key and x.get("hc_gloss") == gloss_key), None)
    if m is None:
        m = build_hair_material(name, color_key, gloss_key)
    upgrade_hair_material(m)
    return m


# ---------------------------------------------------------------------------
# 创建头发物体
# ---------------------------------------------------------------------------
def hair_collection(context):
    """所有头发都在 HairCards 集合里（名字沿用旧文件的）"""
    col = bpy.data.collections.get(COLLECTION_NAME)
    if col is None:
        col = bpy.data.collections.new(COLLECTION_NAME)
    if col not in context.scene.collection.children_recursive:   # 新建的，或者在大纲里删掉过、数据还留着的
        context.scene.collection.children.link(col)
    return col


def find_head_bone(arm):
    if arm is None:
        return None
    names = [bn.name for bn in arm.data.bones]
    for cand in ("head", "Head", "DEF-spine.006", "spine.006", "ORG-spine.006"):
        if cand in names:
            return cand
    for n in names:
        if "head" in n.lower() and "top" not in n.lower():
            return n
    return None


def follow_surface(bvh, start, d, length, npts, gap=0.001, steps=48):
    """从发根沿方向 d 往外长，贴着身体表面走，同时慢慢被“重力”往下拉；
    走过头顶、离开表面以后就自然往下垂。返回 npts 个点（第一个是发根）"""
    down = Vector((0, 0, -1))
    p, dirv, path = start.copy(), d.normalized(), [start.copy()]
    step = length / steps
    for _ in range(steps):
        q = p + dirv * step
        near = False
        hit = bvh.find_nearest(q) if bvh else (None, None, None, None)
        if hit[0] is not None:
            h = (q - hit[0]).dot(hit[1])
            if h < gap:   # 钻进去了：推回表面上
                q = hit[0] + hit[1] * gap
            near = h < gap * 3
        newdir = (q - p).normalized() if (q - p).length > 1e-12 else dirv
        newdir = (newdir + down * 0.07).normalized()
        if near and newdir.dot(hit[1]) < 0:   # 贴着表面：不往里钻，顺着表面滑
            newdir = (newdir - hit[1] * newdir.dot(hit[1])).normalized()
        dirv = newdir
        p = q
        path.append(p.copy())
    return [path[round(i * steps / (npts - 1))] for i in range(npts)]


def _world_vertex_data(obj, context):
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    use = me if len(me.vertices) == len(obj.data.vertices) else obj.data
    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted_safe().transposed()
    co = [mw @ vtx.co for vtx in use.vertices]
    nr = [(nmat @ vtx.normal).normalized() for vtx in use.vertices]
    polys = [p.vertices[:] for p in use.polygons]
    ev.to_mesh_clear()
    return co, nr, polys


def _chains(edges):
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    used = set()

    def free(vv):
        return [n for n in adj[vv] if frozenset((vv, n)) not in used]

    def walk(start):
        chain, cur = [start], start
        while True:
            nxt = free(cur)
            if not nxt:
                return chain
            used.add(frozenset((cur, nxt[0])))
            cur = nxt[0]
            chain.append(cur)

    out = []
    for vv in list(adj):
        if len(adj[vv]) == 1 and free(vv):
            out.append(walk(vv))
    for vv in list(adj):
        while free(vv):
            out.append(walk(vv))
    return out


# ---------------------------------------------------------------------------
# 中心线（贝塞尔，带控制柄）的读写
# 中心线每个点：co 位置, hl/hr 左右控制柄, r 宽度倍数, t 扭转, man 控制柄是否手动调过
#   没调过（自动）：控制柄按前后两个点自动算，线平滑穿过每个点
#   调过（手动）：两边控制柄对齐（ALIGNED），按你拖的来
# ---------------------------------------------------------------------------
def read_spine(obj):
    """att：这个点附着在头皮上时离头皮的距离（米）；None = 没附着"""
    sp = obj.data.splines[0]
    if sp.type == "BEZIER":
        S = [dict(co=b.co.copy(), hl=b.handle_left.copy(), hr=b.handle_right.copy(), r=b.radius, t=b.tilt,
                  man=b.handle_left_type == "ALIGNED") for b in sp.bezier_points]
    else:
        S = [dict(co=p.co.xyz.copy(), hl=None, hr=None, r=p.radius, t=p.tilt, man=False) for p in sp.points]
    att = list(obj.data.get("hc_att", []))
    for k, d in enumerate(S):
        a = att[k] if len(att) == len(S) else -1.0
        d["att"] = a if a >= 0 else None
    if obj.data.get("hc_shape_line"):   # 发尾：每个点的厚度记在第 1 条线的点半径上
        sps = obj.data.splines
        th = [p.radius for p in sps[1].points] if len(sps) > 1 and len(sps[1].points) == len(S) else []
        for k, d in enumerate(S):
            d["th"] = th[k] if th else 1.0
    return S


def shape_line(S):
    """发尾的厚度记录线：每个控制点一个点，x = 它在形状线上的位置（0~1，按长度）"""
    D = bezier_dense(S)
    acc, L = [0.0], 0.0
    for a, b in zip(D, D[1:]):
        L += (b[0] - a[0]).length
        acc.append(L)
    pos = [0.0] * len(S)
    for k, d in enumerate(D):
        if d[2] == 0.0:
            pos[d[1]] = acc[k]
    pos[-1] = L
    L = max(L, 1e-9)
    return [Vector((min(max(x / L, 0.0), 1.0), 0.0, 0.0)) for x in pos]


def auto_handles(S):
    """没手动调过的点：控制柄沿前后两点的连线，长度是到相邻点距离的 1/3（平滑穿过）"""
    n = len(S)
    for i, d in enumerate(S):
        if d["man"] and d["hl"] is not None:
            continue
        c = d["co"]
        prev = S[i - 1]["co"] if i > 0 else None
        nxt = S[i + 1]["co"] if i < n - 1 else None
        if prev is None and nxt is None:
            tan, dl, dr = Vector((0, 0, -1)), 0.01, 0.01
        else:
            tan = (nxt - c) if prev is None else (c - prev) if nxt is None else (nxt - prev)
            tan = tan.normalized() if tan.length > 1e-12 else Vector((0, 0, -1))
            dl = (c - prev).length / 3 if prev is not None else (nxt - c).length / 3
            dr = (nxt - c).length / 3 if nxt is not None else dl
        d["hl"], d["hr"] = c - tan * dl, c + tan * dr
    return S


def write_spine(cu, S, R=None):
    """写中心线（和发根线）。点数没变就直接改；变了就重建"""
    auto_handles(S)
    sps = cu.splines
    shape = bool(cu.get("hc_shape_line"))
    if shape:
        R = shape_line(S)
    elif R is None:
        R = [p.co.xyz.copy() for p in sps[1].points] if len(sps) > 1 else []
    more = [(sp.use_cyclic_u, [tuple(p.co) for p in sp.points]) for sp in list(sps)[2:]]   # 发根轮廓、表面雕刻
    ok = (len(sps) == (2 if R else 1) + len(more) and sps[0].type == "BEZIER" and len(sps[0].bezier_points) == len(S)
          and (not R or (sps[1].type == "POLY" and len(sps[1].points) == len(R))))
    if not ok:
        sps.clear()
        sp = sps.new("BEZIER")
        sp.bezier_points.add(len(S) - 1)
        if R:
            rp = sps.new("POLY")
            rp.points.add(len(R) - 1)
        for c, P in more:
            xp = sps.new("POLY")
            xp.points.add(len(P) - 1)
            xp.use_cyclic_u = c
            xp.points.foreach_set("co", [x for p in P for x in p])
    for bp, d in zip(sps[0].bezier_points, S):
        typ = "ALIGNED" if d["man"] else "FREE"
        if bp.handle_left_type != typ:
            bp.handle_left_type = bp.handle_right_type = typ
        for attr, val in (("co", d["co"]), ("handle_left", d["hl"]), ("handle_right", d["hr"])):
            if (getattr(bp, attr) - val).length > 1e-8:
                setattr(bp, attr, val)
        if abs(bp.radius - d["r"]) > 1e-7 or abs(bp.tilt - d["t"]) > 1e-7:
            bp.radius, bp.tilt = d["r"], d["t"]
    if R:
        for pt, q in zip(sps[1].points, R):
            if (pt.co.xyz - q).length > 1e-8:
                pt.co = (*q, 1.0)
    if shape:
        for pt, d in zip(sps[1].points, S):
            th = d.get("th", 1.0)
            if abs(pt.radius - th) > 1e-7:
                pt.radius = th
    att = [float(d["att"]) if d.get("att") is not None else -1.0 for d in S]
    if list(cu.get("hc_att", [])) != att:
        cu["hc_att"] = att


def bezier_dense(S, steps=12):
    """贝塞尔线采样（显示、找“点在线上”用），返回 [(点, 属于第几段, 段内比例)]"""
    out = []
    for i in range(len(S) - 1):
        p0, p1, p2, p3 = S[i]["co"], S[i]["hr"], S[i + 1]["hl"], S[i + 1]["co"]
        for k in range(steps):
            u = k / steps
            a = 1 - u
            out.append((p0 * a ** 3 + p1 * 3 * a * a * u + p2 * 3 * a * u * u + p3 * u ** 3, i, u))
    out.append((S[-1]["co"], max(0, len(S) - 2), 1.0))
    return out


# ---------------------------------------------------------------------------
# X 轴对称 Mirror X
# 镜像在头骨自己的坐标里做（头骨在身体中线上），摆姿势也对；没绑头骨的按世界 X=0
# ---------------------------------------------------------------------------
FLIP = Matrix.Scale(-1.0, 4, (1.0, 0.0, 0.0))


def _alive(o):
    try:
        return o is not None and o.name in bpy.data.objects
    except ReferenceError:
        return False


def remove_hair(o):
    """删掉一块头发（连同它的发流线）"""
    if _alive(o):
        for g in guide_all(o):
            guide_drop(g)
        data = o.data
        bpy.data.objects.remove(o)
        if data and data.users == 0:
            (bpy.data.curves if isinstance(data, bpy.types.Curve) else bpy.data.meshes).remove(data)


# ---------------------------------------------------------------------------
# 调整模式：像 tube 一样直接在视图里拖点；按住 Alt 显示控制柄
# ---------------------------------------------------------------------------
_sh = None
_adjust = None   # 同一时间只有一个调整
_brush = None    # 正在用的笔刷工具


def build_body_bvh(body, context):
    """身体现在的表面（世界坐标，带姿势和形态键）"""
    ev = body.evaluated_get(context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    mw = body.matrix_world
    bvh = BVHTree.FromPolygons([mw @ v.co for v in me.vertices], [p.vertices[:] for p in me.polygons])
    ev.to_mesh_clear()
    return bvh


class HC_OT_adjust(bpy.types.Operator):
    """直接在视图里拖中心线的点：拖点移动 · 点线上加点 · 点上滚轮 宽度 · Ctrl+滚轮 扭转 · X 删点 ·
    按住 Alt 显示控制柄（拖控制柄调弯曲，Shift+点 控制柄回到自动）·
    Esc、右键、回车、点空白处结束；Tab 结束并回到头部编辑模式"""
    bl_idname = "hc.adjust"
    bl_label = "拖点调整 Edit Points"
    bl_options = {"REGISTER", "UNDO"}

    PASS = {"MIDDLEMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "NDOF_MOTION"}

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D" and context.mode in {"OBJECT", "EDIT_MESH"} \
            and _pen_tool is None and _brush is None

    def invoke(self, context, event):
        global _adjust
        if _adjust:
            _adjust.done(context)
        st = S(context)
        editable = lambda o: hair_kind(o) == "tail"
        cards = []
        for o in _selected_hair(context):   # 选的是底座：调它的发尾 / tube
            cards += tubes_of(o) if hair_kind(o) == "base" else [o]
        if not cards:
            cards = [bpy.data.objects.get(n) for n in st.last_batch.split("|") if n]
        cards = list(dict.fromkeys(o for o in cards if editable(o)))
        if not cards:
            self.report({"WARNING"}, "先选中一束头发 Select a hair form first")
            return {"CANCELLED"}
        self.back_edit = context.active_object if context.mode == "EDIT_MESH" else None
        if self.back_edit:
            bpy.ops.object.mode_set(mode="OBJECT")
        self.cards, self.hover, self.drag, self.stopped, self.alt = cards, None, None, False, False
        self.tail_move = self.tail_off = None   # 正在挪整个发尾
        self.show_handles = False   # H：一直显示控制柄（不用一直按着 Alt）
        self.hist, self.fut = [], []   # 调整里的撤回 / 重做：改之前存一份中心线
        self.sel, self.bvhs = set(), {}   # 选中的点 (发片, 第几个)；身体表面缓存
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_cb, (context,), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        _adjust = self
        context.workspace.status_text_set(
            "拖点：Ctrl+Z 撤回 ｜ 拖点 移动（发尾的黄色大点 = 挪整个发尾的位置）｜ Shift+点 多选，A 全选 ｜ Shift+滚轮 选中的点贴近 / 离开头 ｜ "
            "点线上 加点 ｜ 点上滚轮 宽度 ｜ 点上 Ctrl+滚轮 扭转 ｜ 点上 X 删点 ｜ "
            "线上 Backspace 删整根 ｜ H 显示/隐藏弯度控制柄（或按住 Alt），Ctrl+点 控制柄回到自动 ｜ 中键 转视角 ｜ "
            "Esc、右键、回车 结束（点空白处：先取消选择，再点一次结束）｜ Tab 结束并回到头部编辑")
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    # ---- 坐标
    def spine_world(self, o):
        M = o.matrix_world
        S = read_spine(o)
        auto_handles(S)
        return [dict(d, co=M @ d["co"], hl=M @ d["hl"], hr=M @ d["hr"]) for d in S]

    def pts_world(self, o):
        return [d["co"] for d in self.spine_world(o)]

    def to2d(self, context, W):
        r, rv = context.region, context.region_data
        return [view3d_utils.location_3d_to_region_2d(r, rv, w) for w in W]

    def locked(self, o, i):
        return i == 0 and o.get("hc_tube") == "CLUMP"   # 发根在画的范围正中，不动

    HANDLE_MIN_PX = 40.0   # 控制柄在屏幕上至少离点这么远（自动控制柄常常很短，和点挤在一起抓不到）

    def handle_2d(self, p2, h2):
        """控制柄画在哪 / 在哪抓：方向是真的，太短就在屏幕上拉长到 HANDLE_MIN_PX"""
        if p2 is None or h2 is None:
            return h2
        v = h2 - p2
        if v.length < 1e-6:
            return p2 + Vector((self.HANDLE_MIN_PX, 0.0))
        return p2 + v.normalized() * max(v.length, self.HANDLE_MIN_PX)

    def find_point(self, context, m, handles=False):
        """鼠标下的点：(物体, 第几个, 'co' / 'hl' / 'hr')。显示控制柄时控制柄优先（范围更大）"""
        if handles:
            best, bd = None, 18.0
            for o in self.cards:
                SW = self.spine_world(o)
                n = len(SW)
                P2 = self.to2d(context, [d["co"] for d in SW])
                for i, d in enumerate(SW):
                    for k in ("hl", "hr"):
                        if (k == "hl" and i == 0) or (k == "hr" and i == n - 1):
                            continue
                        h2 = self.handle_2d(P2[i], self.to2d(context, [d[k]])[0])
                        if h2 is not None and (h2 - m).length < bd:
                            best, bd = (o, i, k), (h2 - m).length
            if best:
                return best
        best, bd = None, 14.0
        for o in self.cards:
            for i, d in enumerate(self.spine_world(o)):
                keys = ("co", "hl", "hr") if handles else ("co",)
                for k, p in zip(keys, self.to2d(context, [d[k] for k in keys])):
                    if k == "hl" and i == 0:
                        continue   # 发根前面没有线，左控制柄不用
                    if k == "hr" and i == len(o.data.splines[0].bezier_points) - 1:
                        continue
                    if p is not None and (p - m).length < bd:
                        best, bd = (o, i, k), (p - m).length
        return best

    def find_on_curve(self, context, m):
        best = None
        for o in self.cards:
            D = bezier_dense(self.spine_world(o))
            S2 = self.to2d(context, [d[0] for d in D])
            for k in range(len(D) - 1):
                a, b = S2[k], S2[k + 1]
                if a is None or b is None:
                    continue
                dv = b - a
                t = max(0.0, min(1.0, (m - a).dot(dv) / (dv.length_squared or 1.0)))
                dist = (a + dv * t - m).length
                if dist < 10 and (best is None or dist < best[0]):
                    best = (dist, o, D[k][1] + 1, D[k][0].lerp(D[k + 1][0], t))
        return best[1:] if best else None

    # ---- 画
    def draw_cb(self, context):
        global _sh
        if self.stopped:
            return
        try:
            items = []
            for o in self.cards:
                SW = self.spine_world(o)
                curve = [d[0] for d in bezier_dense(SW)]
                items.append((o, SW, self.to2d(context, curve)))
        except (ReferenceError, AttributeError, IndexError):
            return
        if _sh is None:
            _sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")

        def batch(kind, pts, col, size=None):
            pts = [(p.x, p.y, 0.0) for p in pts if p is not None]
            if not pts:
                return
            if size:
                gpu.state.point_size_set(size)
            _sh.bind()
            _sh.uniform_float("color", col)
            batch_for_shader(_sh, kind, {"pos": pts}).draw(_sh)

        gpu.state.line_width_set(2.0)
        for o, SW, C2 in items:
            batch("LINE_STRIP", C2, (0.85, 0.45, 0.6, 0.95))
        for o, SW, C2 in items:
            P2 = self.to2d(context, [d["co"] for d in SW])
            if self.alt or self.show_handles:   # 控制柄：亮色、够大、离点有距离，好抓
                n = len(SW)
                for i, d in enumerate(SW):
                    hs = [k for k in ("hl", "hr") if not (k == "hl" and i == 0) and not (k == "hr" and i == n - 1)]
                    H2 = [self.handle_2d(P2[i], h) for h in self.to2d(context, [d[k] for k in hs])]
                    col = (1.0, 0.72, 0.15, 1.0) if d["man"] else (0.3, 0.85, 1.0, 1.0)
                    gpu.state.line_width_set(2.0)
                    for h in H2:
                        batch("LINES", [P2[i], h] if P2[i] is not None and h is not None else [], col)
                    batch("POINTS", H2, (0.1, 0.1, 0.1, 1.0), 15)
                    batch("POINTS", H2, col, 11)
                    hv = self.hover
                    if hv and hv[0] == o and hv[1] == i and hv[2] in hs:
                        batch("POINTS", [H2[hs.index(hv[2])]], (1.0, 1.0, 1.0, 1.0), 13)
            batch("POINTS", [p for i, p in enumerate(P2) if (o, i) in self.sel], (1.0, 0.55, 0.1, 1.0), 19)  # 选中：橙色外圈
            batch("POINTS", P2, (0.45, 0.15, 0.3, 1.0), 14)
            batch("POINTS", [p for i, p in enumerate(P2) if not self.locked(o, i)], (1.0, 1.0, 1.0, 1.0), 9)
            batch("POINTS", [p for i, p in enumerate(P2) if self.locked(o, i)], (0.6, 0.6, 0.6, 1.0), 9)
            if P2[0] is not None and main_base(o) is not None:   # 汇合点：拖它 = 挪整个发尾
                batch("POINTS", P2[:1], (0.1, 0.1, 0.1, 1.0), 24)
                batch("POINTS", P2[:1], (1.0, 0.85, 0.1, 1.0), 19)
                blf.size(0, 13.0)
                blf.color(0, 1.0, 0.85, 0.1, 1.0)
                blf.position(0, P2[0].x + 18, P2[0].y + 8, 0)
                blf.draw(0, "拖这里：挪位置 Move")
                gpu.state.blend_set("ALPHA")
            if self.hover and self.hover[0] == o and self.hover[2] == "co" and self.hover[1] < len(P2):
                batch("POINTS", [P2[self.hover[1]]], (0.23, 0.36, 0.86, 1.0), 9)
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")

    # ---- 结束
    def done(self, context):
        global _adjust
        if _adjust is self:
            _adjust = None
        for o in getattr(self, "cards", []) if not self.stopped else ():
            if _alive(o):
                len_note(o)
        if not self.stopped:   # 拖过发尾：底座的发流跟着汇合点重新算
            for o in getattr(self, "cards", []):
                if _alive(o) and main_base(o) is not None:
                    sync_flow(o)
        self.stopped = True
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        _tool_quiet(context)

    def cancel(self, context):
        self.done(context)

    @staticmethod
    def over_ui(context, event):
        for reg in context.area.regions:
            if reg.type != "WINDOW" and reg.width > 1 and reg.height > 1 \
                    and reg.x <= event.mouse_x < reg.x + reg.width and reg.y <= event.mouse_y < reg.y + reg.height:
                return True
        return False

    def modal(self, context, event):
        if self.stopped:
            return {"CANCELLED"}
        if not all(_alive(o) for o in self.cards) or context.mode != "OBJECT":
            self.done(context)
            return {"PASS_THROUGH"}
        try:
            return self.step(context, event)
        except Exception as err:
            self.done(context)
            self.report({"ERROR"}, f"调整出错，已结束：{err}")
            return {"CANCELLED"}

    # ---- 贴头
    def bvh(self, o):
        body = gn_input(o, "身体 Body")
        if not body:
            return None
        if body.name not in self.bvhs:
            self.bvhs[body.name] = build_body_bvh(body, bpy.context)
        return self.bvhs[body.name]

    def by_card(self):
        out = {}
        for o, i in self.sel:
            out.setdefault(o, []).append(i)
        return out

    def hug(self, step):
        """选中的点贴近头 / 离开头一点"""
        for o, idxs in self.by_card().items():
            T = TubeSculpt(o, self.bvh(o))
            self.snap(o)
            T.hug([1.0 if i in idxs else 0.0 for i in range(len(T.S))], step)
            T.write()

    def snap(self, *objs):
        """改之前存一份（Ctrl+Z 回到这里）"""
        step = []
        for o in dict.fromkeys(objs):
            if _alive(o):
                step.append((o, [dict(d) for d in read_spine(o)], o.matrix_world.copy()))
        if step:
            self.hist.append(step)
            del self.hist[:-200]
            self.fut.clear()

    def undo(self, context, redo=False):
        src, dst = (self.fut, self.hist) if redo else (self.hist, self.fut)
        while src:
            step = src.pop()
            step = [x for x in step if _alive(x[0])]
            if not step:
                continue
            dst.append([(o, [dict(d) for d in read_spine(o)], o.matrix_world.copy()) for o, *_ in step])
            for o, S_, M in step:
                write_spine(o.data, [dict(d) for d in S_])
                o.matrix_world = M
                o.update_tag()
            context.view_layer.update()
            for o, *_ in step:
                if main_base(o) is not None:
                    sync_flow(o)
            self.sel.clear()
            self.hover, self.drag = None, None
            context.area.tag_redraw()
            return

    def move(self, o, i, which, w):
        """把点（或控制柄）挪到世界坐标 w；附着的点贴着头皮表面滑"""
        S = read_spine(o)
        auto_handles(S)
        p = o.matrix_world.inverted() @ w
        d = S[i]
        if which == "co":
            delta = p - d["co"]
            d["co"] = p
            if d["man"]:   # 手动的控制柄跟着点一起走
                d["hl"], d["hr"] = d["hl"] + delta, d["hr"] + delta
        else:   # 拖控制柄：这个点变成手动，另一边的控制柄反向对齐（长度不变）
            other = "hr" if which == "hl" else "hl"
            d[which] = p
            v = d["co"] - p
            if v.length > 1e-9:
                d[other] = d["co"] + v.normalized() * (d[other] - d["co"]).length
            d["man"] = True
        write_spine(o.data, S)

    def step(self, context, event):
        r = context.region
        m = Vector((event.mouse_region_x, event.mouse_region_y))
        if event.type in {"LEFT_ALT", "RIGHT_ALT"}:   # 按住 Alt 显示控制柄
            self.alt = event.value == "PRESS" or (event.value != "RELEASE" and self.alt)
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        inside = 0 <= m.x < r.width and 0 <= m.y < r.height
        if event.type == "H" and event.value == "PRESS" and inside and not (event.ctrl or event.alt or event.shift):
            self.show_handles = not self.show_handles
            self.hover = None
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if not self.drag and (not inside or self.over_ui(context, event)):
            return {"PASS_THROUGH"}   # 侧栏里照常调参数
        if event.type in self.PASS or event.type.startswith("NUMPAD_") or event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE", "RET"} and event.value == "PRESS":
            self.done(context)
            return {"FINISHED"}
        if event.type == "Z" and event.value == "PRESS" and (event.ctrl or event.oskey) and not self.drag:
            self.undo(context, redo=event.shift)   # Ctrl+Z 撤回、Ctrl+Shift+Z 重做（调整里的每一步）
            return {"RUNNING_MODAL"}
        if event.type == "TAB" and event.value == "PRESS":
            self.done(context)
            if self.back_edit and _alive(self.back_edit):
                for o in context.selected_objects:
                    o.select_set(False)
                self.back_edit.select_set(True)
                context.view_layer.objects.active = self.back_edit
                bpy.ops.object.mode_set(mode="EDIT")
                return {"FINISHED"}
            return {"PASS_THROUGH"}

        if event.type == "MOUSEMOVE":
            if self.drag:
                o, i, which, depth, off = self.drag
                if self.tail_move is not None:
                    q = m + self.tail_off
                    self.tail_move.to(view3d_utils.region_2d_to_origin_3d(r, context.region_data, q),
                                      view3d_utils.region_2d_to_vector_3d(r, context.region_data, q),
                                      view3d_utils.region_2d_to_location_3d(r, context.region_data, q, depth))
                    context.area.tag_redraw()
                    return {"RUNNING_MODAL"}
                w = view3d_utils.region_2d_to_location_3d(r, context.region_data, m, depth) + off
                if which == "co" and len(self.sel) > 1:   # 多选：一起动
                    d = w - self.spine_world(o)[i]["co"]
                    for c, k in list(self.sel):
                        self.move(c, k, "co", self.spine_world(c)[k]["co"] + d)
                else:
                    self.move(o, i, which, w)
            else:
                self.hover = self.find_point(context, m, self.alt or self.show_handles)
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                hit = self.find_point(context, m, self.alt or self.show_handles)
                if hit and event.ctrl and hit[2] == "co":   # Ctrl+点：控制柄回到自动
                    self.snap(hit[0])
                    S = read_spine(hit[0])
                    S[hit[1]]["man"] = False
                    write_spine(hit[0].data, S)
                    context.area.tag_redraw()
                    return {"RUNNING_MODAL"}
                if hit and hit[2] == "co" and self.locked(hit[0], hit[1]):
                    return {"RUNNING_MODAL"}
                if hit and event.shift and hit[2] == "co":   # Shift+点：多选（再点一次取消）
                    key = (hit[0], hit[1])
                    self.sel.symmetric_difference_update({key})
                    context.area.tag_redraw()
                    return {"RUNNING_MODAL"}
                on_new_point = not hit
                if not hit:
                    on = self.find_on_curve(context, m)
                    if not on:
                        if self.sel:   # 点空白处：先取消选择，再点一次才结束
                            self.sel.clear()
                            context.area.tag_redraw()
                            return {"RUNNING_MODAL"}
                        self.done(context)
                        return {"FINISHED"}
                    o, k, w = on
                    self.snap(o)
                    S = read_spine(o)
                    nb = [S[j] for j in (k - 1, k) if 0 <= j < len(S)]
                    S.insert(k, dict(co=o.matrix_world.inverted() @ w, hl=None, hr=None, man=False, att=None,
                                     r=sum(q["r"] for q in nb) / len(nb), t=sum(q["t"] for q in nb) / len(nb),
                                     th=sum(q.get("th", 1.0) for q in nb) / len(nb)))
                    write_spine(o.data, S)
                    self.sel.clear()   # 点的编号变了
                    hit = (o, k, "co")
                o, i, which = hit
                mb = main_base(o) if which == "co" and i == 0 else None
                if not on_new_point:
                    self.snap(*([o] + [c for c, _ in self.sel] + (tubes_of(mb) if mb is not None else [])))
                if which == "co" and (o, i) not in self.sel:   # 点一下：只选这一个
                    self.sel = {(o, i)}
                wp = self.spine_world(o)[i][which]
                off_ = wp - view3d_utils.region_2d_to_location_3d(r, context.region_data, m, wp)
                if which != "co":   # 控制柄是按拉长后的位置抓的：直接跟着鼠标走
                    off_ = Vector()
                self.drag = (o, i, which, wp, off_)
                bvh = self.bvh(o) if mb is not None else None
                self.tail_move = _TailMove(o, mb, bvh) if bvh is not None else None
                self.tail_off = self.to2d(context, [wp])[0] - m if self.tail_move is not None else None
                self.hover = hit
            else:
                if self.tail_move is not None:   # 发尾挪好了：底座的发流马上重新汇过来
                    context.view_layer.update()
                    sync_flow(self.drag[0])
                    self.tail_move = None
                self.drag = None
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"} and event.shift and self.sel:
            self.hug(0.1 if event.type == "WHEELDOWNMOUSE" else -0.1)   # Shift+滚轮：往下 = 贴近头，往上 = 离开
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "A" and event.value == "PRESS" and not (event.ctrl or event.alt):
            every = {(o, i) for o in self.cards for i in range(len(read_spine(o))) if not self.locked(o, i)}   # A：全选 / 全不选
            self.sel = set() if self.sel == every else every
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            hit = self.find_point(context, m)
            if not hit:
                return {"PASS_THROUGH"}   # 不在点上：照常缩放视图
            o, i, _ = hit
            self.snap(o)
            bp = o.data.splines[0].bezier_points[i]
            up = event.type == "WHEELUPMOUSE"
            if event.ctrl:
                bp.tilt += math.radians(10 if up else -10)
            else:
                bp.radius = max(0.05, bp.radius * (1.1 if up else 1 / 1.1))
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "BACK_SPACE" and event.value == "PRESS" and not self.find_point(context, m):
            on = self.find_on_curve(context, m)   # 鼠标在线上（不在点上）：整根删掉
            if on:
                o = on[0]
                self.cards = [c for c in self.cards if c is not o]
                self.sel = {k for k in self.sel if k[0] in self.cards}
                self.hover, self.drag = None, None
                remove_hair(o)
                context.area.tag_redraw()
                if not self.cards:
                    self.done(context)
                    return {"FINISHED"}
            return {"RUNNING_MODAL"}
        if event.type in {"X", "DEL", "BACK_SPACE"} and event.value == "PRESS":
            hit = self.find_point(context, m)
            if hit and not self.locked(hit[0], hit[1]):
                o, i, _ = hit
                self.snap(o)
                S = read_spine(o)
                if len(S) > 2:
                    S.pop(i)
                    write_spine(o.data, S)
                    self.hover = None
                    self.sel.clear()
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        return {"RUNNING_MODAL"}


def _tool_quiet(context):
    """工具结束：清掉底部状态栏的提示，重画视图"""
    if context.workspace:
        context.workspace.status_text_set(None)
    for area in context.screen.areas if context.screen else []:
        if area.type == "VIEW_3D":
            area.tag_redraw()


def _stop_tools(context=None):
    """正在用的视图工具全部收掉（换文件、关插件时）。只收画面上的东西，不碰数据"""
    global _adjust, _brush
    for t in (_adjust, _brush):
        try:
            if t is not None and t.handle:
                bpy.types.SpaceView3D.draw_handler_remove(t.handle, "WINDOW")
                t.handle = None
        except (ReferenceError, ValueError, AttributeError, RuntimeError):
            pass
    _adjust = _brush = None
    _pen_clear()
    try:
        _tool_quiet(context or bpy.context)
    except (AttributeError, RuntimeError):
        pass


class HC_OT_adjust_tail(bpy.types.Operator):
    """打开这一组发尾的曲线：拖黄色大点 = 挪马尾 / 发包的位置（底座发流跟着走），拖其他点 = 改形状。正在画线的话会先结束画线"""
    bl_idname = "hc.adjust_tail"
    bl_label = "拖发尾：形状和位置 Edit Tail"
    name: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and _brush is None

    def execute(self, context):
        b = bpy.data.objects.get(self.name)
        if hair_kind(b) != "base" or not tubes_of(b):
            self.report({"WARNING"}, "这一组没有发尾 No tail in this set")
            return {"CANCELLED"}
        if _pen_tool is not None:   # 正在画线 / 改线：先让它自己收尾，再打开
            _pen_tool.want_exit, _pen_tool.want_tail = True, self.name
            return {"FINISHED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        T = tubes_of(b)
        for o in T[:1]:
            o.hide_set(False)
        _pick(context, T[:1])
        bpy.ops.hc.adjust("INVOKE_REGION_WIN")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 属性组 Scene settings
# ---------------------------------------------------------------------------
GROOM_MODES = [   # (键, 名字, 说明)
    ("PULL", "拉 Pull", "抓住头发表面往任意方向拖，改整体轮廓"),
    ("LIFT", "鼓起 Inflate", "刷过的地方：加 = 鼓起来，减 = 压下去"),
    ("COMB", "梳发流 Comb", "顺着刷的方向把头发梳过去，只改发丝走向，不改形状"),
    ("EDGE", "推发际线 Move", "抓住发际线贴着头皮拖，拖到哪算哪"),
    ("HAIR", "涂发际线 Paint", "在发际线上涂：加 = 头发往外长，减 = 往里退"),
    ("SOFT", "涂虚实 Softness", "在边缘上涂：加 = 更虚、更参差，减 = 更齐、更实"),
    ("THICK", "涂厚薄 Thickness", "在边缘上涂：加 = 边缘更厚、更鼓，减 = 更薄、更贴头皮"),
    ("SMOOTH", "抹平 Smooth", "把形状、发流、发际线抹顺（任何笔刷按住 Ctrl 都是抹平）"),
    ("ERASE", "还原 Restore", "刷过的地方慢慢变回参数定的样子")]
ZONE_MODES = [
    ("AREA", "涂范围 Area", "这一层头发盖住哪里：加 = 涂上，减 = 擦掉"),
    ("WAY", "梳走向 Comb", "顺着想要的方向刷，这一层的线就跟着这个方向弯过去"),
    ("UNWAY", "还原走向 Restore", "刷过的地方变回跟着底层发流"),
    ("SMOOTH", "抹顺 Smooth", "把走向抹顺、边界抹圆（任何笔刷按住 Ctrl 都是抹顺）")]
ZONE_SIGNED = {"AREA": ("加 + 涂上", "减 - 擦掉")}
GROOM_SIGNED = {   # 分加 / 减的笔刷：(加是什么, 减是什么)
    "LIFT": ("加 + 鼓起", "减 - 压下"), "HAIR": ("加 + 往外长", "减 - 往里退"),
    "SOFT": ("加 + 更虚", "减 - 更实"), "THICK": ("加 + 更厚", "减 - 更薄")}

SCULPT_MODES = [
    ("PULL", "拖 Grab", "抓住表面往任意方向拖：拉出形状、改轮廓；底座：抓住边缘拖 = 挪发际线"),
    ("BEND", "弯 Bend", "抓住这一段整个弯过去，粗细不变"),
    ("LIFT", "鼓 / 瘦 Inflate", "加 = 表面鼓起来，减 = 压下去"),
    ("SMOOTH", "抹顺 Smooth", "把表面和走向抹顺（任何笔刷按住 Ctrl 都是抹顺）"),
    ("HUG", "贴头 Hug", "加 = 这一段贴近头，减 = 离开头"),
    ("COMB", "梳 Comb", "底座：把发流顺着刷的方向梳过去"),
    ("ADD", "加一束 Draw", "按住拖 = 画出一束新头发；从头上、别的头发上、空中开始都行"),
    ("CUT", "剪短 / 接长 Length", "减 = 点哪剪到哪，加 = 按住拖着接长；底座：发际线往里退 / 往外长"),
    ("DEL", "删 Delete", "点一下，删掉那一块（可以撤回）；底座不会被删")]
SCULPT_SIGNED = {"LIFT": ("加 + 鼓起", "减 - 压下"), "HUG": ("加 + 贴近", "减 - 离开"), "CUT": ("加 + 接长", "减 - 剪短")}


class HC_Settings(bpy.types.PropertyGroup):
    # ---- 面板现在显示哪一步
    stage: bpy.props.EnumProperty(name="步骤 Step", default="CREATE", items=[
        ("CREATE", "1 长头发", "长头发 Grow：在头皮上画范围，长出一簇，或者做底座 + 发尾", 0),
        ("ADJUST", "2 雕刻调整", "雕刻调整 Sculpt & Shape：雕形状，调贴头、弯曲、长短粗细", 1),
        ("GUIDE", "3 发流线", "发流线 Hair Guides：从形体上取线，看清楚了再转给 Hair Lab", 2)])
    make: bpy.props.EnumProperty(name="画的范围做成什么 What", default="CLUMP", items=[
        ("CLUMP", "一簇头发", "一簇 Clump：范围里长出一整块头发"),
        ("BASE", "底座 + 发尾", "底座 + 发尾 Base & Tail：贴头的一层，头发汇到发包 / 马尾")])
    clump_len: bpy.props.FloatProperty(name="长度 Length", default=0.18, min=0.01, max=1.5, unit="LENGTH", description="新长出来的一簇有多长；之后随时能改")
    region_size: bpy.props.FloatProperty(name="涂鸦笔刷 Paint Size", default=0.010, min=0.002, max=0.06, unit="LENGTH", precision=3, description="涂范围的笔刷半径；快捷键 [ ]")
    sculpt_mode: bpy.props.EnumProperty(name="笔刷 Brush", default="PULL", items=[tuple(x) for x in SCULPT_MODES])
    guide_live: bpy.props.BoolProperty(name="头发改了自动更新线 Auto Update", default=False,
                                       description="雕底座、拖发尾、调参数停下来以后，正显示着的发流线自动重取一遍")
    color: bpy.props.EnumProperty(name="当前发色 Colour", items=_enum(COLOR_PRESETS), default="DKBROWN")
    gloss: bpy.props.EnumProperty(name="当前光泽 Gloss", items=_enum(GLOSS_PRESETS), default="NATURAL")
    tail: bpy.props.EnumProperty(name="发尾 Tail", default="BUN", items=[
        ("BUN", "发包 Bun", "汇合处盘一个发包（曲线可调）"), ("PONYTAIL", "马尾 Ponytail", "汇合处扎一束马尾（曲线、尾部形状可调）"),
        ("NONE", "无 None", "只要底座"),
        ("BOW", "蝴蝶结 Bow", "汇合处扎一个蝴蝶结：大发环 + 小发环 + 结，每个都能单独调、再加")])
    groom_mode: bpy.props.EnumProperty(name="笔刷 Brush", default="PULL", items=[tuple(x) for x in GROOM_MODES])
    zone_mode: bpy.props.EnumProperty(name="笔刷 Brush", default="AREA", items=[tuple(x) for x in ZONE_MODES])
    flow_keep: bpy.props.BoolProperty(name="保留手梳过的 Keep Combing", default=False,
                                      description="重排发流时，用“梳发流”笔刷梳过的走向留着；不勾 = 全部从头排")
    groom_sign: bpy.props.EnumProperty(name="加 / 减 Add / Subtract", default="ADD", items=[
        ("ADD", "加 +", "快捷键 X 切换；按住 Shift 临时反过来", "ADD", 0), ("SUB", "减 -", "快捷键 X 切换；按住 Shift 临时反过来", "REMOVE", 1)])
    groom_size: bpy.props.FloatProperty(name="笔刷大小 Size", default=0.025, min=0.003, max=0.15, unit="LENGTH", precision=3,
                                        description="半径；快捷键 [ ]。大笔刷改轮廓，小笔刷修细节")
    groom_strength: bpy.props.FloatProperty(name="强度 Strength", default=0.5, min=0.05, max=1.0, subtype="FACTOR",
                                            description="快捷键 - =；数位板有压感")
    groom_sym: bpy.props.BoolProperty(name="左右对称刷 Symmetry", default=True, description="刷一边，另一边镜像着一起变")
    tube_radius: bpy.props.FloatProperty(name="手画粗细 Draw Radius", default=0.012, min=0.002, max=0.08, unit="LENGTH", precision=3,
                                         description="手画的 tube 有多粗（半径）；画的时候滚轮也能改")
    zone_sym: bpy.props.BoolProperty(name="左右对称 Symmetry (X)", default=True, update=lambda s, c: _pen_redraw(),
                                     description="以后画的线开不开对称：只画一边，另一边自动也有一组；只画半圈、两头停在中线上，会自动对称成一整圈。已经画好的线在 Pen 里右键单独开关")
    sym_edit: bpy.props.BoolProperty(name="左右对称 Symmetry", description="开着：改一边，另一边跟着变（参数、雕刻、拖点都算），两边原来不一样的细节会留着。关掉：只动选中的这一边",
                                     get=lambda s: s.pair_sync and s.groom_sym, set=lambda s, v: (setattr(s, "pair_sync", v), setattr(s, "groom_sym", v))[0])
    pair_sync: bpy.props.BoolProperty(name="左右一起调 Edit Both Sides", default=True, update=lambda s, c: _twin_switch(),
                                      description="左右对称的两组：改一边的参数或形状，另一边跟着变。"
                                                  "想让两边不一样就关掉")
    pen_show: bpy.props.BoolProperty(name="显示画的线 Show Lines", default=True, update=lambda s, c: _pen_show_lines(),
                                     description="视图里显示 / 隐藏 pen 画的线（生成以后自动藏起来；点“编辑线”时总会显示）")
    zone_bun: bpy.props.FloatProperty(name="发尾大小 Bun Size", default=1.0, min=0.2, max=3.0,
                                      description="发包 / 马尾的大小按圈的大小自动定，再乘上这个倍数")
    body: bpy.props.PointerProperty(type=bpy.types.Object)   # 最近用的头模
    last_batch: bpy.props.StringProperty()   # 最近一次生成的头发（名字用 | 隔开），没选头发时“拖点调整”就调它们
def S(context):
    return context.scene.hc_settings


# ---------------------------------------------------------------------------
# 操作 Operators
# ---------------------------------------------------------------------------


def _spine_auto(o):
    S_ = read_spine(o)
    auto_handles(S_)
    return S_


def _own(o):
    """选到的是发流线：算到它的本体（底座 / 发束）上"""
    return guide_src(o) or o


def _is_hair(o):
    return hair_kind(o) in ("base", "tail")


def _focus(context):
    """面板现在对着哪块头发；没选头发 = None"""
    o = _own(context.active_object)
    return o if _is_hair(o) else None


def _selected_hair(context):
    """选中的所有头发（本体，不重复）"""
    objs = list(context.selected_objects)
    if context.active_object and context.active_object not in objs:
        objs.append(context.active_object)
    return list(dict.fromkeys(o for o in map(_own, objs) if _is_hair(o)))


def _active_material(context):
    """选中的头发的材质"""
    o = _focus(context)
    return gn_input(o, "材质 Material") if o is not None else None


class HC_OT_apply_color(bpy.types.Operator):
    """把发色预设套到当前材质（所有用这个材质的头发一起变）"""
    bl_idname = "hc.apply_color"
    bl_label = "套用发色 Apply Colour"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        mat = _active_material(context)
        if not apply_color(mat, S(context).color):
            self.report({"WARNING"}, "当前材质不是头发材质 Not a hair material")
            return {"CANCELLED"}
        return {"FINISHED"}


class HC_OT_apply_gloss(bpy.types.Operator):
    """把光泽预设套到当前材质"""
    bl_idname = "hc.apply_gloss"
    bl_label = "套用光泽 Apply Gloss"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        mat = _active_material(context)
        if not apply_gloss(mat, S(context).gloss):
            self.report({"WARNING"}, "当前材质不是头发材质 Not a hair material")
            return {"CANCELLED"}
        return {"FINISHED"}


class HC_OT_split_material(bpy.types.Operator):
    """给选中的头发复制出一个独立材质，之后改颜色只影响它们"""
    bl_idname = "hc.split_material"
    bl_label = "独立材质 Make Unique"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        mat = _active_material(context)
        if not mat:
            return {"CANCELLED"}
        new = mat.copy()
        new["hc_unique"] = 1   # 以后新生成的头发不会用到它
        for o in _selected_hair(context):   # 选中的都换（以前多选底座、发尾只换得到一个）
            gn_input(o, "材质 Material", new)
            o.update_tag()
        return {"FINISHED"}


class HC_OT_bake_mesh(bpy.types.Operator):
    """把选中的头发（形体，或者线上 Hair Lab 做的发片）复制并合并成一个普通网格，原来的保留可编辑"""
    bl_idname = "hc.bake_mesh"
    bl_label = "合并为网格 Bake to Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        lines = [o for o in context.selected_objects if guide_src(o) is not None]   # 选中的是发流线：合并线上的发片
        cards = [o for o in _selected_hair(context) if o not in map(_own, lines)]
        cards += lines
        if not cards:
            self.report({"WARNING"}, "先选中头发或发流线 Select hair first")
            return {"CANCELLED"}
        dg = context.evaluated_depsgraph_get()
        col = hair_collection(context)
        made = []
        for o in cards:
            ev = o.evaluated_get(dg)
            if o in lines:   # 毛发曲线物体：发片是节点生成的，从计算结果里拿
                geo = ev.evaluated_geometry()
                if geo.mesh is None or not len(geo.mesh.polygons):
                    continue
                me = geo.mesh.copy()
            else:
                me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
            mo = bpy.data.objects.new(o.name + "_mesh", me)
            col.objects.link(mo)
            mo.matrix_world = o.matrix_world
            made.append(mo)
        if not made:
            self.report({"WARNING"}, "线上还没有发片：先接 Hair Lab 发片 No cards on the guides yet")
            return {"CANCELLED"}
        for o in context.selected_objects:
            o.select_set(False)
        for mo in made:
            mo.select_set(True)
        context.view_layer.objects.active = made[0]
        if len(made) > 1:
            with context.temp_override(active_object=made[0], selected_editable_objects=made,
                                       selected_objects=made):
                bpy.ops.object.join()
        made[0].name = "HairCards_Export"
        self.report({"INFO"}, "已合并 Baked. 导出：File > Export > Wavefront (.obj)")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 发型底座 Hair Base + 发尾 Tail（发包 / 马尾）
# 底座：选一圈闭合的边（比如发际线），圈里面的头皮复制出来，往外鼓成一层有厚度的头发；
#       发际线处薄、往里慢慢变厚；发流从发际线一路汇到“汇合点”
# 发尾：在汇合点上的发包或马尾，是一条曲线（和发片一样用“调整”拖点），挪了汇合点，底座的发流跟着重新算
# ---------------------------------------------------------------------------
BASE_GN, TAIL_GN = "HC_Base_v10", "HC_Tail_v24"   # 发尾 v9：马尾的根部是扎住的一束（从头皮里长出来、有粗细），不再从一个尖点张开
ROOTED = "发根接到头皮 Root to Scalp"
TAIL_TIE = ("扎口粗细 Tie Size", "根部挑出 Root Lift")   # 只有马尾用
#   # 发尾 v8：只把稍微穿进头里的地方推出来，插在头里很深的根部不推（不再被压扁贴在头皮上、拉出长刺）   # 底座 v4：细分 + 不穿头皮；发尾 v7：给材质记下真实长度（v6 去掉了锯齿；每个点可以单独定宽、厚、转角）
BASE_LOOK = [   # 底座、发尾都写给材质的发丝属性（和发片一样的意思）
    ("strands", "发丝密度 Strands per cm", 12.0, 1.0, 40.0), ("thick", "发丝粗细 Strand Thickness", 1.2, 0.1, 1.8),
    ("density", "疏密 Density", 0.95, 0.0, 1.0), ("fill", "底色填充 Base Fill", 0.85, 0.0, 1.0),
    ("layer", "尾端层次 Tip Layering", 0.05, 0.0, 1.0), ("curl", "发丝卷曲 Strand Curl", 0.0, 0.0, 4.0),
    ("curl_freq", "卷曲次数 Curl Count", 3.0, 0.0, 30.0), ("clump", "发束聚拢 Clumping", 0.25, 0.0, 1.0),
    ("shift", "颜色偏移 Colour Shift", 0.0, -0.5, 0.5), ("seed", "随机种子 Seed", 0.0, 0.0, 9999.0)]


def _sock(iface, name, typ, default=None, mn=None, mx=None, subtype=None):
    s = iface.new_socket(name, in_out="INPUT", socket_type=typ)
    if default is not None:
        s.default_value = default
    if mn is not None:
        s.min_value, s.max_value = mn, mx
    if subtype:
        s.subtype = subtype
    return s


def _store_look(b, gi, geo, perim=None, extra=None):
    """把发丝参数写成网格属性（材质读，打包成 hc_p0 ~ hc_p3）。
    perim：每厘米发丝数要乘的长度（米）；extra：另外要写的值，比如 {"hairline": ..., "solid": 1.0}"""
    vals = dict(extra or {})
    for key, label, *_ in BASE_LOOK:
        if key in vals:
            continue
        val = gi.outputs[label]
        if key == "strands" and perim is not None:
            val = b.math("MAXIMUM", Ex(b, val) * perim * 100.0, 1.0)
        vals[key] = val
    return store_packed(b, geo, vals)


def _finish(b, gi, go, geo):
    sm = b.node("GeometryNodeSetShadeSmooth")
    b.feed(sm.inputs["Geometry"], geo)
    mt = b.node("GeometryNodeSetMaterial")
    b.feed(mt.inputs["Geometry"], sm.outputs["Geometry"])
    b.feed(mt.inputs["Material"], gi.outputs["材质 Material"])
    b.feed(go.inputs[0], mt.outputs["Geometry"])


FORM_INPUTS = ("头顶高度 Crown Height", "前面蓬起 Front Lift", "后脑饱满 Back Volume", "两侧饱满 Side Volume", "枕部饱满 Nape Volume")
FORM_PRESETS = {   # (头顶, 前面, 后脑, 两侧, 枕部)
    "SLEEK": ("贴头 Sleek", (0.0, 0.0, 0.0, 0.0, 0.0)),
    "NATURAL": ("自然 Natural", (0.008, 0.003, 0.007, 0.002, 0.001)),
    "CROWN": ("高颅顶 High Crown", (0.018, 0.006, 0.012, 0.0, 0.0)),
    "FULL": ("蓬松 Full", (0.016, 0.012, 0.016, 0.011, 0.007)),
}
PART_WIDTH = 0.0006   # 中缝宽度的默认值（0.62 以前是 0.002）


def get_base_tree():
    tree = bpy.data.node_groups.get(BASE_GN)
    if tree:
        return tree
    tree = bpy.data.node_groups.new(BASE_GN, "GeometryNodeTree")
    I = tree.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _sock(I, "厚度 Thickness", "NodeSocketFloat", 0.008, 0.0, 0.05)
    _sock(I, "发际线过渡 Hairline Blend", "NodeSocketFloat", 0.025, 0.001, 0.2)
    _sock(I, "汇合处加厚 Gather Volume", "NodeSocketFloat", 0.5, 0.0, 3.0)
    _sock(I, "发际线虚化 Hairline Fade", "NodeSocketFloat", 0.02, 0.0, 0.1)
    _sock(I, "中缝过渡 Parting Blend", "NodeSocketFloat", 0.05, 0.001, 0.2)
    _sock(I, "中缝宽度 Parting Width", "NodeSocketFloat", PART_WIDTH, 0.0, 0.03)
    for n in FORM_INPUTS:
        _sock(I, n, "NodeSocketFloat", 0.0, -0.01, 0.06)
    _sock(I, "壳面平滑 Shell Smoothness", "NodeSocketInt", 25, 0, 100)
    _sock(I, "细分 Subdivisions", "NodeSocketInt", 1, 0, 3)
    _sock(I, "离头皮距离 Scalp Gap", "NodeSocketFloat", 0.0006, 0.0, 0.01)
    for key, label, d, mn, mx in BASE_LOOK:
        _sock(I, label, "NodeSocketFloat", d, mn, mx)
    I.new_socket("身体 Body", in_out="INPUT", socket_type="NodeSocketObject")
    I.new_socket("材质 Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    b = NB(tree)
    gi, go = b.node("NodeGroupInput"), b.node("NodeGroupOutput")

    def NA(name):
        n = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
        n.inputs["Name"].default_value = name
        return Ex(b, n.outputs["Attribute"])
    # 先细分：底座是从头模的面复制来的（没有细分），人物模型渲染时是细分过的、更圆，
    # 平的面在额头、转角处会被头皮顶穿。细分以后形状跟头皮一致
    sub = b.node("GeometryNodeSubdivisionSurface")
    # UV 不平滑（底座 UV 有接缝和汇合点的尖齿，平滑会把它们拉歪）；不同版本这个设置在不同地方
    if "UV Smooth" in sub.inputs:
        sub.inputs["UV Smooth"].default_value = "None"
    else:
        try:
            sub.uv_smooth = "NONE"
        except (AttributeError, TypeError):
            pass
    b.feed(sub.inputs["Mesh"], gi.outputs["Geometry"])
    b.feed(sub.inputs["Level"], gi.outputs["细分 Subdivisions"])
    # 往外鼓：沿法线，发际线处 0，离发际线越远越厚，往汇合点再加厚一点
    # 中缝（紧挨着另一组底座的边，hc_part = 1）：头发平平地倒向两边，起来得慢；头皮只露细细一条
    part = NA("hc_part")
    edge = b.maprange(NA("hc_edge") * (1.0 + NA("hc_thick")), 0.0, b.lerp(Ex(b, gi.outputs["发际线过渡 Hairline Blend"]), Ex(b, gi.outputs["中缝过渡 Parting Blend"]), part),
                      0.0, 1.0, smooth=True)
    vflow = NA("hc_flow_v")
    amount = Ex(b, gi.outputs["厚度 Thickness"]) * edge * (1.0 + Ex(b, gi.outputs["汇合处加厚 Gather Volume"]) * vflow * vflow)
    sp = b.node("GeometryNodeSetPosition")
    b.feed(sp.inputs["Geometry"], sub.outputs["Mesh"])
    # 整体形态：按在头的哪一面（hc_dir：x 左右，-y 朝脸，z 上）分成几块鼓起来，从发际线慢慢起，到扎起来的地方收紧
    dr = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    dr.inputs["Name"].default_value = "hc_dir"
    ds = b.node("ShaderNodeSeparateXYZ")
    b.feed(ds.inputs[0], dr.outputs["Attribute"])
    dx, dy, dz = b.math("ABSOLUTE", ds.outputs[0]), Ex(b, ds.outputs[1]), Ex(b, ds.outputs[2])

    def zone(x, lo, hi):
        return b.maprange(x, lo, hi, 0.0, 1.0, smooth=True)
    f_ = [Ex(b, gi.outputs[n]) for n in FORM_INPUTS]
    form = f_[0] * zone(dz, 0.3, 0.95) + f_[1] * zone(-dy, 0.0, 0.75) * zone(dz, 0.0, 0.5) \
        + f_[2] * zone(dy, 0.1, 0.85) * zone(dz, -0.35, 0.2) + f_[3] * zone(dx, 0.35, 0.9) \
        + f_[4] * zone(dy, 0.1, 0.7) * zone(-dz, -0.1, 0.4)
    form = form * zone(NA("hc_edge"), 0.0, 0.075) * (1.0 - zone(vflow, 0.72, 0.97))
    sc = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")   # 雕出来的形状（见“雕底座 Groom”）；发际线上钉住
    sc.inputs["Name"].default_value = "hc_sculpt"
    sculpt = Ex(b, sc.outputs["Attribute"], True) * b.maprange(NA("hc_edge"), 0.0, 0.006, 0.0, 1.0, smooth=True)
    # 壳面平滑：所有起伏（厚度、形态、雕刻）加在一起再抹匀，只剩大的体积起伏，不会有褶皱；发际线钉住不动
    bl = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    b.feed(bl.inputs["Value"], Ex(b, b.node("GeometryNodeInputNormal").outputs[0], True) * (amount + form) + sculpt)
    b.feed(bl.inputs["Iterations"], gi.outputs["壳面平滑 Shell Smoothness"])
    b.feed(bl.inputs["Weight"], b.maprange(NA("hc_edge"), 0.0, 0.012, 0.0, 1.0, smooth=True))
    # 汇合点：头壳往里收，正好收到发尾的根部（hc_pw：离汇合点越近越接近 1；hc_pole：收到哪，见 pole_attrs）
    po = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    po.inputs["Name"].default_value = "hc_pole"
    b.feed(sp.inputs["Offset"], b.lerp(Ex(b, bl.outputs[0], True), Ex(b, po.outputs["Attribute"], True), NA("hc_pw")))
    # 不穿头皮：每个点找身体表面最近的点，离表面不到“离头皮距离”的沿表面法线推出去（先抹匀再保底推一次，不起折）
    oi = b.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    b.feed(oi.inputs["Object"], gi.outputs["身体 Body"])

    def nearest(field):
        sn = b.node("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
        b.feed(sn.inputs["Mesh"], oi.outputs["Geometry"])
        b.feed(sn.inputs["Value"], field)
        return Ex(b, sn.outputs["Value"], True)
    here = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
    q = nearest(b.node("GeometryNodeInputPosition").outputs[0])
    qn = b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))
    push = qn * b.math("MAXIMUM", Ex(b, gi.outputs["离头皮距离 Scalp Gap"]) - b.vmath("DOT_PRODUCT", here - q, qn), 0.0)
    pst = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
    b.feed(pst.inputs["Geometry"], sp.outputs["Geometry"])
    pst.inputs["Name"].default_value = "_push"
    b.feed(pst.inputs["Value"], push)
    pn = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    pn.inputs["Name"].default_value = "_push"
    blur = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    b.feed(blur.inputs["Value"], pn.outputs["Attribute"])
    blur.inputs["Iterations"].default_value = 4
    soft = b.node("GeometryNodeSetPosition")
    b.feed(soft.inputs["Geometry"], pst.outputs["Geometry"])
    b.feed(soft.inputs["Offset"], blur.outputs[0])
    hard = b.node("GeometryNodeSetPosition")
    b.feed(hard.inputs["Geometry"], soft.outputs["Geometry"])
    b.feed(hard.inputs["Offset"], push)
    rmp = b.node("GeometryNodeRemoveAttribute")
    b.feed(rmp.inputs["Geometry"], hard.outputs["Geometry"])
    rmp.inputs["Name"].default_value = "_push"
    sp = rmp
    # 发际线附近：hc_hairline 从 1（发际线上）慢慢降到 0，材质里底色变透明、发丝变稀，网格边缘看不出直角
    soft = 1.0 + NA("hc_soft")   # 刷过的边缘虚实：1 = 不变，0 = 齐、实，大于 1 = 更虚
    # 虚化是按网格点存的，至少有一格那么宽：中缝比一格窄得多，只能靠“虚多少”来控制，
    # 所以中缝线上的虚化程度跟着“中缝宽度”走（2 毫米 = 0.6，0 = 一点不虚）
    pw = b.math("MINIMUM", Ex(b, gi.outputs["中缝宽度 Parting Width"]) * 300.0, 1.0)

    def near(d, w):   # 线上 1 → 离开 w 米 0
        return 1.0 - b.maprange(d, 0.0, b.math("MAXIMUM", Ex(b, gi.outputs[w]) * soft, 0.0001), 0.0, 1.0, smooth=True)
    # 发际线按离“真正的发际线”多远虚（hc_rim，不算中缝）：中缝首尾那两头和旁边一样往里退，不会留下一个尖角
    hl = b.math("MAXIMUM", near(NA("hc_rim"), "发际线虚化 Hairline Fade"), near(NA("hc_edge"), "中缝宽度 Parting Width") * pw * part) \
        * b.math("MINIMUM", soft, 1.0)
    # 发流线上接了发片：发束盖住的过渡带（hc_band 米宽）里头壳退到后面去（见 _bundle_shell）
    bd = NA("hc_band")
    hb = 1.0 - b.maprange(NA("hc_edge"), bd * 0.5, b.math("MAXIMUM", bd * 1.25, 0.0001), 0.0, 1.0, smooth=True)
    hl = b.math("MAXIMUM", hl, hb * b.math("GREATER_THAN", bd, 0.001))
    geo = sp.outputs["Geometry"]
    geo = _store_look(b, gi, geo, NA("hc_perim"), extra={"hairline": hl, "solid": 1.0})
    _finish(b, gi, go, geo)
    return tree


def _cached_tree(name, build):
    """节点组第一次要建好几秒：建好以后存一份在本机，以后直接读。读写不了就照常现建"""
    import hashlib
    import os
    tree = bpy.data.node_groups.get(name)
    if tree:
        return tree
    path = None
    try:
        with open(__file__, "rb") as f:
            tag = hashlib.md5(f.read()).hexdigest()[:10]
        folder = bpy.utils.user_resource("DATAFILES", path="hg_hair_forms", create=True)
        path = os.path.join(folder, "nodes_%s_%s.blend" % ("_".join(map(str, bpy.app.version)), tag))
        if os.path.exists(path):
            with bpy.data.libraries.load(path) as (src, dst):
                dst.node_groups = [n for n in src.node_groups if n == name]
            tree = bpy.data.node_groups.get(name)
            if tree and tree.library is None:
                return tree
    except (OSError, RuntimeError, NameError, ValueError):
        pass
    tree = build()
    try:
        if path:
            for old in os.listdir(folder):   # 旧版本留下的
                if old.startswith("nodes_%s_" % "_".join(map(str, bpy.app.version))):
                    os.remove(os.path.join(folder, old))
            bpy.data.libraries.write(path, {tree}, fake_user=False)
    except (OSError, RuntimeError):
        pass
    return tree


def get_tail_tree():
    return _cached_tree(TAIL_GN, _build_tail_tree)


def _build_tail_tree():
    """发尾 = 沿曲线扫出来的一束头发（截面椭圆，发丝顺着曲线、可以拧转）。
    发包：曲线默认盘成螺旋（拧起来的一股头发盘一圈多）；马尾：曲线从汇合点往下垂，尾部形状可调。
    曲线用“调整”拖点改走向，点上滚轮改那一段的粗细"""
    tree = bpy.data.node_groups.get(TAIL_GN)
    if tree:
        return tree
    tree = bpy.data.node_groups.new(TAIL_GN, "GeometryNodeTree")
    I = tree.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _sock(I, "马尾 Ponytail", "NodeSocketBool", False)
    _sock(I, "粗细 Radius", "NodeSocketFloat", 0.012, 0.002, 0.2)
    _sock(I, "截面扁平 Flatten", "NodeSocketFloat", 0.75, 0.2, 1.0)
    _sock(I, "发丝拧转 Strand Twist", "NodeSocketFloat", 2.0, -10.0, 10.0)
    _sock(I, "根部收紧 Tie Pinch", "NodeSocketFloat", 0.0, 0.0, 0.9)
    _sock(I, ROOTED, "NodeSocketBool", False)
    _sock(I, TAIL_TIE[0], "NodeSocketFloat", 0.013, 0.003, 0.05)
    _sock(I, TAIL_TIE[1], "NodeSocketFloat", 0.015, 0.0, 0.06)
    _sock(I, "弯曲程度 Curl Amount", "NodeSocketFloat", 0.0, 0.0, 1.5)
    _sock(I, "卷的大小 Curl Size", "NodeSocketFloat", 0.035, 0.005, 0.2)
    _sock(I, "从哪开始弯 Curl From", "NodeSocketFloat", 0.4, 0.0, 1.0)
    _sock(I, "弯到哪里 Curl To", "NodeSocketFloat", 1.0, 0.0, 1.0)
    _sock(I, "压平成波浪 Flat Wave", "NodeSocketFloat", 0.0, 0.0, 1.0)
    _sock(I, "分成几撮 Locks", "NodeSocketFloat", 0.0, 0.0, 60.0)   # 0 = 自动：不弯是一整块，一弯就按卷的大小分成小撮
    _sock(I, "长短参差 Uneven Tips", "NodeSocketFloat", 0.5, 0.0, 1.0)
    _sock(I, "随机种子 Lock Seed", "NodeSocketFloat", 0.0, 0.0, 9999.0)
    _sock(I, "左右翻转 Flip Side", "NodeSocketFloat", 1.0, -1.0, 1.0)   # 镜像的那一边 = -1：卷的方向也对称
    _sock(I, "尾部收窄 Tip Taper", "NodeSocketFloat", 0.7, 0.0, 1.0)
    _sock(I, "尾部散开 Tip Flare", "NodeSocketFloat", 0.0, 0.0, 2.0)
    _sock(I, "尾部范围 Tip Length", "NodeSocketFloat", 0.3, 0.02, 1.0)
    _sock(I, "长度分段 Length Segments", "NodeSocketFloat", 64.0, 8.0, 400.0)
    _sock(I, "离身体距离 Body Gap", "NodeSocketFloat", 0.0008, 0.0, 0.02)
    for key, label, d, mn, mx in BASE_LOOK:
        _sock(I, label, "NodeSocketFloat", d, mn, mx)
    I.new_socket("身体 Body", in_out="INPUT", socket_type="NodeSocketObject")
    I.new_socket("材质 Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    for k in UNDER:   # 压在哪几簇上面（自动填）
        I.new_socket(k, in_out="INPUT", socket_type="NodeSocketObject")
    b = NB(tree)
    gi, go = b.node("NodeGroupInput"), b.node("NodeGroupOutput")
    G = lambda n: Ex(b, gi.outputs[n])
    R = G("粗细 Radius")

    def _NA(name):
        n = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
        n.inputs["Name"].default_value = name
        return Ex(b, n.outputs["Attribute"])
    NA = lambda *a, **k: b.once(("NA", str(sorted(k.items()))), a, lambda: _NA(*a, **k))

    # 0. 曲线里第 0 条是形状线；第 1 条（如果有）是“每个点的厚度”记录线：
    #    放在 x = 0~1 上（x = 控制点在形状线上的位置），点的半径 = 那个控制点的厚度
    cmp = b.node("FunctionNodeCompare", data_type="INT", operation="EQUAL")
    ins = [x for x in cmp.inputs if x.type == "INT" and getattr(x, "enabled", True)]
    b.feed(ins[0], b.node("GeometryNodeInputIndex").outputs[0])
    ins[1].default_value = 0
    sep = b.node("GeometryNodeSeparateGeometry", domain="CURVE")
    b.feed(sep.inputs["Geometry"], gi.outputs["Geometry"])
    b.feed(sep.inputs["Selection"], cmp.outputs[0])

    # 其余的线：闭合的一圈 = 发根的轮廓（画的范围）；不闭合的 = 表面雕刻的格子
    idx = Ex(b, b.node("GeometryNodeInputIndex").outputs[0])
    cyc = Ex(b, b.node("GeometryNodeInputSplineCyclic").outputs[0])

    def pick(sel):
        n = b.node("GeometryNodeSeparateGeometry", domain="CURVE")
        b.feed(n.inputs["Geometry"], gi.outputs["Geometry"])
        b.feed(n.inputs["Selection"], sel)
        c = b.node("GeometryNodeAttributeDomainSize", component="CURVE")
        b.feed(c.inputs["Geometry"], n.outputs["Selection"])
        return n.outputs["Selection"], b.math("GREATER_THAN", c.outputs["Spline Count"], 0.5)
    late = b.math("GREATER_THAN", idx, 1.5)
    ring, is_clump = pick(late * cyc)
    grid, carved = pick(late * (1.0 - cyc))
    record, _ = pick(b.math("COMPARE", idx, 1.0, 0.1))

    # 一簇的走向先抹顺：控制点之间、贴头和垂下来之间的折角都化成弧线（两头不动）
    fine = b.node("GeometryNodeResampleCurve")
    b.feed(fine.inputs["Curve"], sep.outputs["Selection"])
    fine.inputs["Count"].default_value = 64
    arc_ = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    b.feed(arc_.inputs["Value"], b.node("GeometryNodeInputPosition").outputs[0])
    arc_.inputs["Iterations"].default_value = 40
    vf = Ex(b, b.node("GeometryNodeSplineParameter").outputs["Factor"])
    pf = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
    hold = b.maprange(vf, 0.0, 0.14, 0.0, 1.0, smooth=True) * b.maprange(vf, 0.86, 1.0, 1.0, 0.0, smooth=True)
    bow = b.node("GeometryNodeSetPosition")
    b.feed(bow.inputs["Geometry"], fine.outputs["Curve"])
    b.feed(bow.inputs["Position"], b.lerp(pf, Ex(b, arc_.outputs["Value"], True), hold))
    pth = b.node("GeometryNodeSwitch", input_type="GEOMETRY")
    b.feed(pth.inputs["Switch"], is_clump)
    b.feed(pth.inputs["False"], sep.outputs["Selection"])
    b.feed(pth.inputs["True"], bow.outputs["Geometry"])

    # 1. 曲线重采样，算每一点的粗细：整体粗细 × 点上的粗细（滚轮 / 右侧栏）× 根部收紧 × 尾部形状 × 两头圆头收口
    res = b.node("GeometryNodeResampleCurve")
    b.feed(res.inputs["Curve"], pth.outputs["Output"])
    # 弯曲：在选的那一段里绕着原来的走向转圈（卷越小转得越密）
    amt, c0, c1 = G("弯曲程度 Curl Amount"), G("从哪开始弯 Curl From"), G("弯到哪里 Curl To")
    span = b.math("MAXIMUM", c1 - c0, 0.02)
    sl = b.node("GeometryNodeSampleIndex", data_type="FLOAT", domain="CURVE")
    b.feed(sl.inputs["Geometry"], pth.outputs["Output"])
    b.feed(sl.inputs["Value"], b.node("GeometryNodeSplineLength").outputs["Length"])
    curls = b.math("DIVIDE", span * Ex(b, sl.outputs[0]), G("卷的大小 Curl Size") * b.lerp(2.7, 1.9, b.math("MINIMUM", amt, 1.5)))   # 一共几圈：弯得越轻，圈和圈隔得越远
    b.feed(res.inputs["Count"], b.math("MAXIMUM", G("长度分段 Length Segments"), b.math("MINIMUM", b.math("MAXIMUM", curls * 40.0, 110.0) * b.math("GREATER_THAN", amt, 0.001), 420.0)))
    v = Ex(b, b.node("GeometryNodeSplineParameter").outputs["Factor"])
    # 马尾的根部：从头皮里垂直长出来，再弯下去接上曲线（拖的曲线不变，只改根部这几厘米）；分段往根部挤密一点，弯的地方才圆
    pony = G("马尾 Ponytail")
    oi = b.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    b.feed(oi.inputs["Object"], gi.outputs["身体 Body"])

    def _nearest(field, at=None):
        sn = b.node("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
        b.feed(sn.inputs["Mesh"], oi.outputs["Geometry"])
        b.feed(sn.inputs["Value"], field)
        if at is not None:
            b.feed(sn.inputs["Sample Position"], at)
        return Ex(b, sn.outputs["Value"], True)
    nearest = lambda *a, **k: b.once(("nearest", str(sorted(k.items()))), a, lambda: _nearest(*a, **k))

    def along(f, field=None, vec=False):
        sc = b.node("GeometryNodeSampleCurve", mode="FACTOR", data_type="FLOAT")
        b.feed(sc.inputs["Curves"], pth.outputs["Output"])
        b.feed(sc.inputs["Factor"], f)
        if field is None:
            return Ex(b, sc.outputs["Position"], True)
        b.feed(sc.inputs["Value"], field)
        return Ex(b, sc.outputs["Value"])
    sp_len = b.node("GeometryNodeSampleIndex", data_type="FLOAT", domain="CURVE")
    b.feed(sp_len.inputs["Geometry"], pth.outputs["Output"])
    b.feed(sp_len.inputs["Value"], b.node("GeometryNodeSplineLength").outputs["Length"])
    Len = Ex(b, sp_len.outputs[0])
    lift = G(TAIL_TIE[1])
    f = v * (0.4 + 0.6 * v)
    s = f * Len
    p0 = along(0.0)
    q0 = nearest(b.node("GeometryNodeInputPosition").outputs[0], p0)
    n0 = b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0], p0))
    turn = b.math("MINIMUM", 0.03 + lift * 2.0, Len * 0.4)   # 多长以内弯完
    out = q0 + n0 * (s - 0.012)
    cen = along(f) + n0 * (lift * b.maprange(s, turn, turn + 0.02 + lift * 5.0, 1.0, 0.0, smooth=True))
    w0 = b.maprange(s, 0.0, turn, 1.0, 0.0, smooth=True)
    near0 = b.math("LESS_THAN", b.vmath("DISTANCE", p0, q0), 0.04)   # 离头很远的（自己拖到半空的）不动
    root = b.node("GeometryNodeSetPosition")
    b.feed(root.inputs["Geometry"], res.outputs["Curve"])
    b.feed(root.inputs["Selection"], b.math("MULTIPLY", pony, near0))
    b.feed(root.inputs["Position"], cen + (out - cen) * w0)
    keep = b.node("GeometryNodeSetCurveRadius")
    b.feed(keep.inputs["Radius"], along(f, b.node("GeometryNodeInputRadius").outputs[0]))
    tl = b.node("GeometryNodeSetCurveTilt")
    b.feed(tl.inputs["Tilt"], along(f, b.node("GeometryNodeInputCurveTilt").outputs[0]))
    for x in (keep, tl):   # 先按新的位置取好粗细和转角，再挪点
        b.feed(x.inputs["Curve"], res.outputs["Curve"])
        b.feed(x.inputs["Selection"], b.math("MULTIPLY", pony, near0))
        res = x
    b.feed(root.inputs["Geometry"], res.outputs["Curve"])

    # 发包：曲线是悬在头皮上方盘起来的，起点要接下去：从起点正下方的头皮里长出来，立起来以后顺着弯进盘好的那一圈
    high = b.vmath("DISTANCE", p0, q0)
    into = b.math("MINIMUM", high * 0.9 + 0.01, Len * 0.35)   # 盘的那一圈从多长的地方接上
    t = b.math("MINIMUM", b.math("DIVIDE", v * Len, b.math("MAXIMUM", into, 0.0001)), 1.0)
    at = b.math("DIVIDE", into, b.math("MAXIMUM", Len, 0.0001))
    end = along(at)
    go_on = b.vmath("NORMALIZE", along(at + 0.02) - end) * into
    t2, t3 = t * t, t * t * t
    rise = (q0 - n0 * 0.012) * (2.0 * t3 - 3.0 * t2 + 1.0) + n0 * (into * 1.2 * (t3 - 2.0 * t2 + t)) + end * (3.0 * t2 - 2.0 * t3) + go_on * (t3 - t2)
    up = b.node("GeometryNodeSetPosition")
    b.feed(up.inputs["Geometry"], root.outputs["Geometry"])
    b.feed(up.inputs["Selection"], G(ROOTED) * (1.0 - pony) * b.math("LESS_THAN", t, 1.0) * b.math("LESS_THAN", high, 0.12))
    b.feed(up.inputs["Position"], rise)
    root = up

    class _R:
        outputs = {"Curve": root.outputs["Geometry"]}
    # 一簇：宽的那面一直顺着头（不然会拧）
    face = b.node("GeometryNodeSetCurveNormal")
    face.inputs["Mode"].default_value = "Free"
    b.feed(face.inputs["Curve"], root.outputs["Geometry"])
    b.feed(face.inputs["Selection"], is_clump)
    here_ = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
    b.feed(face.inputs["Normal"], b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", here_ - (q0 - n0 * 0.09), b.vmath("NORMALIZE", b.node("GeometryNodeInputTangent").outputs[0]))))

    class _R:
        outputs = {"Curve": face.outputs["Curve"]}
    res = _R
    pr = Ex(b, b.node("GeometryNodeInputRadius").outputs[0])
    L1 = b.node("GeometryNodeSplineLength").outputs["Length"]
    s1 = v * L1
    grow = b.maprange(s1, 0.018, 0.018 + b.math("MINIMUM", R * 2.5, Ex(b, L1) * 0.3), 0.0, 1.0, smooth=True)   # 过了扎口再蓬开
    tie = b.lerp(b.lerp(1.0 - G("根部收紧 Tie Pinch"), 1.0, b.maprange(v, 0.0, 0.18, 0.0, 1.0, smooth=True)),
                 b.lerp(b.math("MINIMUM", b.math("DIVIDE", G(TAIL_TIE[0]), R), 1.0), 1.0, grow), pony)
    tz = b.maprange(v, 1.0 - G("尾部范围 Tip Length"), 1.0, 0.0, 1.0, smooth=True)
    tip = b.math("MAXIMUM", 1.0 + (G("尾部散开 Tip Flare") - G("尾部收窄 Tip Taper")) * b.math("POWER", tz, 1.5), 0.03)

    def cap(t):
        t = b.math("MINIMUM", b.math("MAXIMUM", t, 0.0), 1.0)
        return b.math("SQRT", b.math("MAXIMUM", 1.0 - (1.0 - t) * (1.0 - t), 0.0))
    ends = b.lerp(cap(v * 25.0), 1.0, b.math("MAXIMUM", pony * near0, is_clump)) * cap((1.0 - v) * 30.0)   # 马尾的根在头皮里，不用收口
    width = R * pr * tie * tip * ends
    # 新版“曲线转网格”用 Scale 输入缩放截面（旧版用曲线半径）：两个都设上，哪个版本都对
    rad = b.node("GeometryNodeSetCurveRadius")
    env = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")   # 整块在这里有多宽（收尖的 / 不收尖的），分撮时用
    b.feed(env.inputs["Geometry"], res.outputs["Curve"])
    env.inputs["Name"].default_value = "_e"
    b.feed(env.inputs["Value"], b.combine(R * pr * tie * tip, R * pr * tie, 0.0))
    b.feed(rad.inputs["Curve"], env.outputs["Geometry"])
    b.feed(rad.inputs["Radius"], width)
    st = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    b.feed(st.inputs["Geometry"], rad.outputs["Curve"])
    st.inputs["Name"].default_value = "_v"
    b.feed(st.inputs["Value"], v)
    # 每个点的厚度：在记录线上按位置取（两个控制点之间平滑过渡）；没有记录线 = 1
    scv = b.node("GeometryNodeSampleCurve", mode="LENGTH", data_type="FLOAT")
    b.feed(scv.inputs["Curves"], record)
    b.feed(scv.inputs["Value"], b.node("GeometryNodeInputRadius").outputs[0])
    b.feed(scv.inputs["Length"], v)
    cnt = b.node("GeometryNodeAttributeDomainSize", component="CURVE")
    b.feed(cnt.inputs["Geometry"], record)
    has = b.math("GREATER_THAN", cnt.outputs["Spline Count"], 0.5)
    th = b.lerp(1.0, Ex(b, scv.outputs["Value"]), has)
    th = b.lerp(th, b.math("DIVIDE", 1.0, G("截面扁平 Flatten")), pony * (1.0 - grow))   # 扎口是圆的，出来以后才变扁
    sth = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    b.feed(sth.inputs["Geometry"], st.outputs["Geometry"])
    sth.inputs["Name"].default_value = "_th"
    b.feed(sth.inputs["Value"], th)
    sln = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")   # 给材质：发尾长度 / 20 厘米
    b.feed(sln.inputs["Geometry"], sth.outputs["Geometry"])
    sln.inputs["Name"].default_value = "hc_len"
    b.feed(sln.inputs["Value"], Ex(b, b.node("GeometryNodeSplineLength").outputs["Length"]) * (1.0 / 0.2))
    st = sln
    # 截面中心和截面“厚度”方向（曲线转网格时截面的 y 轴落在 切线×法线 上，法线已经含转角）
    T = b.vmath("NORMALIZE", b.node("GeometryNodeInputTangent").outputs[0])
    for name, val in (("_c", b.node("GeometryNodeInputPosition").outputs[0]),
                      ("_t", T), ("hc_fn", b.node("GeometryNodeInputNormal").outputs[0]),
                      ("_b", b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", T, b.node("GeometryNodeInputNormal").outputs[0])))):
        sx = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
        b.feed(sx.inputs["Geometry"], st.outputs["Geometry"])
        sx.inputs["Name"].default_value = name
        b.feed(sx.inputs["Value"], val)
        st = sx

    # 2. 截面：一圈（首尾不连，接缝处 UV 才是连续的 0~1），按“扁平”压扁
    arc = b.node("GeometryNodeCurveArc", mode="RADIUS")
    arc.inputs["Resolution"].default_value = FORM_N + 1   # 和表面雕刻的格子对齐
    arc.inputs["Radius"].default_value = 1.0
    arc.inputs["Sweep Angle"].default_value = 2 * math.pi
    sq = b.node("GeometryNodeTransform")
    b.feed(sq.inputs["Geometry"], arc.outputs["Curve"])
    b.feed(sq.inputs["Scale"], b.combine(1.0, G("截面扁平 Flatten"), 1.0))
    pu = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    b.feed(pu.inputs["Geometry"], sq.outputs["Geometry"])
    pu.inputs["Name"].default_value = "_u"
    b.feed(pu.inputs["Value"], b.node("GeometryNodeSplineParameter").outputs["Factor"])

    c2m = b.node("GeometryNodeCurveToMesh")
    b.feed(c2m.inputs["Curve"], st.outputs["Geometry"])
    b.feed(c2m.inputs["Profile Curve"], pu.outputs["Geometry"])
    if "Scale" in c2m.inputs:
        b.feed(c2m.inputs["Scale"], b.node("GeometryNodeInputRadius").outputs[0])
    # 每个点的厚度：只缩放截面的厚度方向（宽度不变）
    def _NV(name):
        n = b.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
        n.inputs["Name"].default_value = name
        return Ex(b, n.outputs["Attribute"], True)
    NV = lambda *a, **k: b.once(("NV", str(sorted(k.items()))), a, lambda: _NV(*a, **k))
    bax = NV("_b")
    dlt = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True) - NV("_c")
    thk = b.node("GeometryNodeSetPosition")
    b.feed(thk.inputs["Geometry"], c2m.outputs["Mesh"])
    b.feed(thk.inputs["Offset"], bax * (b.vmath("DOT_PRODUCT", dlt, bax) * (NA("_th") - 1.0)))
    # 发根：最下面和画的范围完全对上，往上慢慢变成截面的形状
    at0 = b.node("GeometryNodeSampleCurve", mode="FACTOR", data_type="FLOAT_VECTOR")
    b.feed(at0.inputs["Curves"], st.outputs["Geometry"])
    b.feed(at0.inputs["Factor"], 0.0)
    b.feed(at0.inputs["Value"], NV("hc_fn"))
    C0, T0, F0 = Ex(b, at0.outputs["Position"], True), b.vmath("NORMALIZE", at0.outputs["Tangent"]), b.vmath("NORMALIZE", at0.outputs["Value"])

    def _on_ring(f):
        n = b.node("GeometryNodeSampleCurve", mode="FACTOR", data_type="FLOAT")
        b.feed(n.inputs["Curves"], ring)
        b.feed(n.inputs["Factor"], f)
        return Ex(b, n.outputs["Position"], True)
    on_ring = lambda *a, **k: b.once(("on_ring", str(sorted(k.items()))), a, lambda: _on_ring(*a, **k))
    a0 = on_ring(0.0) - C0
    a0 = b.vmath("NORMALIZE", a0 - n0 * b.vmath("DOT_PRODUCT", a0, n0))

    def _foot_at(ang):
        """截面上朝这个方向的头发，发根在范围边上的哪一点"""
        e = F0 * b.math("COSINE", ang) + b.vmath("CROSS_PRODUCT", T0, F0) * b.math("SINE", ang)
        k_ = b.math("DIVIDE", b.vmath("DOT_PRODUCT", e, n0), b.math("MAXIMUM", 1.0 + b.vmath("DOT_PRODUCT", T0, n0), 0.05))
        dirv = e - (T0 + n0) * k_   # 截面上的方向 → 头皮上的方向
        az = b.math("ARCTAN2", b.vmath("DOT_PRODUCT", dirv, b.vmath("CROSS_PRODUCT", n0, a0)), b.vmath("DOT_PRODUCT", dirv, a0))
        return on_ring(b.math("FRACT", az * (0.5 / math.pi) + 1.0))
    foot_at = lambda *a, **k: b.once(("foot_at", str(sorted(k.items()))), a, lambda: _foot_at(*a, **k))
    foot = foot_at(NA("_u") * (2 * math.pi))
    away = NA("_v") * Len
    reach = b.math("MINIMUM", R * 3.0, Len * 0.5)
    down_ = b.maprange(away, 0.0, reach, 1.0, 0.0, smooth=True) * is_clump
    here2 = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
    stand = b.node("GeometryNodeSetPosition")
    b.feed(stand.inputs["Geometry"], thk.outputs["Geometry"])
    b.feed(stand.inputs["Selection"], is_clump)
    # 从后面盖过来的在上，从前面长出来的压在下面，不然前面那圈边会顶出一道棱
    fl_ = along(0.3) - C0
    over_ = b.vmath("DOT_PRODUCT", foot - C0, b.vmath("NORMALIZE", fl_ - n0 * b.vmath("DOT_PRODUCT", fl_, n0))) * b.math("DIVIDE", -1.2, R)
    over_ = b.math("MAXIMUM", b.math("MINIMUM", over_, 1.0), -1.0) * down_ * (1.0 - down_) * 4.0 * R * G("截面扁平 Flatten") * 0.7
    b.feed(stand.inputs["Position"], b.lerp(here2, foot + (NV("_c") - C0) * 0.8, down_) + b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0])) * over_)
    # 表面雕刻：在格子里取这一点的偏移（四格之间平滑过渡）
    def carve_at(u_, v_):
        gu, gv = u_ * float(FORM_N), v_ * float(FORM_N - 1)
        iu, iv = b.math("FLOOR", gu), b.math("MINIMUM", b.math("FLOOR", gv), float(FORM_N - 2))
        fu, fv = gu - iu, gv - iv

        def cell(du, dv):
            n = b.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
            b.feed(n.inputs["Geometry"], grid)
            b.feed(n.inputs["Value"], b.node("GeometryNodeInputPosition").outputs[0])
            b.feed(n.inputs["Index"], b.math("FLOORED_MODULO", iu + du, float(FORM_N)) + (iv + dv) * float(FORM_N))
            return Ex(b, n.outputs["Value"], True)
        mv = b.lerp(b.lerp(cell(0.0, 0.0), cell(1.0, 0.0), fu), b.lerp(cell(0.0, 1.0), cell(1.0, 1.0), fu), fv)
        return [b.vmath("DOT_PRODUCT", mv, b.combine(*k)) for k in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
    mx, my, mz = carve_at(NA("_u"), NA("_v"))
    carve = b.node("GeometryNodeSetPosition")
    b.feed(carve.inputs["Geometry"], stand.outputs["Geometry"])
    b.feed(carve.inputs["Selection"], carved)
    b.feed(carve.inputs["Offset"], NV("hc_fn") * mx + NV("_b") * my + NV("_t") * mz)
    thk = carve
    # 分撮：每一撮是单独的一小束，发根各自落在画的范围里面；弯曲 = 每一撮自己卷，走向先让开头皮再卷
    size, flat = G("卷的大小 Curl Size"), G("截面扁平 Flatten")
    curly = b.math("GREATER_THAN", amt, 0.001)
    wavy = 1.0 - G("压平成波浪 Flat Wave")
    tight = b.math("LESS_THAN", size, 0.03) * is_clump * wavy   # 小卷：一根根独立的螺旋
    soft_ = b.maprange(amt, 0.7, 0.9, 1.0, 0.0, smooth=True)   # 弯得轻的大波浪
    loose = b.math("MAXIMUM", b.maprange(size, 0.045, 0.055, 1.0, 0.0, smooth=True), soft_) * is_clump * wavy * (1.0 - tight) * curly   # 中卷：贴着头的 S 弯，发片一直朝外，不立起来
    auto = b.lerp(1.0, b.math("MINIMUM", b.math("MAXIMUM", b.math("ROUND", b.math("DIVIDE", R * R * flat * 0.9, size * size * b.lerp(0.0185, 0.021, tight))), b.lerp(14.0, b.lerp(6.0, 10.0, loose * soft_), is_clump)), 48.0), curly)
    ask = b.math("ROUND", G("分成几撮 Locks"))
    pack = loose   # 弯起来的一簇：横着排开，薄一点、宽一点
    Nl = b.lerp(auto, ask, b.math("GREATER_THAN", ask, 0.5))
    split = b.math("MAXIMUM", b.math("GREATER_THAN", Nl, 1.5), curly)
    path = st.outputs["Geometry"]

    def _along_path(f, field, vec=True):
        n = b.node("GeometryNodeSampleCurve", mode="FACTOR", data_type="FLOAT_VECTOR")
        b.feed(n.inputs["Curves"], path)
        b.feed(n.inputs["Factor"], f)
        b.feed(n.inputs["Value"], field)
        return Ex(b, n.outputs["Value"], True)
    along_path = lambda *a, **k: b.once(("along_path", str(sorted(k.items()))), a, lambda: _along_path(*a, **k))

    def put(geo, name, val, typ="FLOAT"):
        n = b.node("GeometryNodeStoreNamedAttribute", data_type=typ, domain="POINT")
        b.feed(n.inputs["Geometry"], geo)
        n.inputs["Name"].default_value = name
        b.feed(n.inputs["Value"], val)
        return n.outputs["Geometry"]
    dup = b.node("GeometryNodeDuplicateElements", domain="SPLINE")
    b.feed(dup.inputs["Geometry"], path)
    b.feed(dup.inputs["Amount"], Nl)
    lg = put(dup.outputs["Geometry"], "_i", dup.outputs["Duplicate Index"])
    li, lv = NA("_i"), Ex(b, b.node("GeometryNodeSplineParameter").outputs["Factor"])

    def _rnd(k):
        n = b.node("FunctionNodeRandomValue", data_type="FLOAT")
        b.feed(n.inputs["ID"], li)
        b.feed(n.inputs["Seed"], G("随机种子 Lock Seed") + float(k))
        return Ex(b, next(o for o in n.outputs if o.enabled))
    rnd = lambda *a, **k: b.once(("rnd", str(sorted(k.items()))), a, lambda: _rnd(*a, **k))
    side = G("左右翻转 Flip Side")
    turn_ = li * 2.399963 + G("随机种子 Lock Seed")
    turn_ = b.lerp(math.pi - turn_, turn_, b.math("GREATER_THAN", side, 0.0))
    rho = b.math("SQRT", b.math("DIVIDE", li + 0.5, Nl)) * b.math("GREATER_THAN", Nl, 1.5)
    facing = b.vmath("DOT_PRODUCT", along_path(0.3, NV("_b")), nearest(b.node("GeometryNodeInputNormal").outputs[0], along(0.3)))
    facing = b.math("GREATER_THAN", facing, 0.0) * 2.0 - 1.0   # _g 朝外还是朝里
    # 几簇叠在一起：像瓦片一样横着排开，只分三层，从后面长出来的在上
    row = b.math("FLOORED_MODULO", li, 3.0) - 1.0
    tx = b.math("MAXIMUM", b.math("MINIMUM", (li + 0.5 + (rnd(18) - 0.5) * 0.5) * b.math("DIVIDE", 2.0, Nl) - 1.0, 0.97), -0.97) * side
    ty = (row * 0.7 + (rnd(19) - 0.5) * 0.3) * b.math("SQRT", 1.0 - tx * tx) * facing
    tiled = b.math("GREATER_THAN", pack, 0.5)
    turn_ = b.lerp(turn_, b.math("ARCTAN2", ty, tx), tiled)
    rho = b.lerp(rho, b.math("SQRT", tx * tx + ty * ty), tiled)
    ry = b.math("SQRT", 1.0 - tx * tx) * b.lerp(b.lerp(-0.35, 0.4, row + 1.0), 1.0, b.math("MAXIMUM", row, 0.0)) * facing   # 发根：一层在边上，一层在中间，一层靠前
    baby = b.math("LESS_THAN", b.math("FLOORED_MODULO", li, 5.0), 2.5) * b.math("GREATER_THAN", tight, 0.5)   # 小卷：沿着范围的边有一圈短短的小绒卷
    ring_a = (b.math("FLOOR", li * 0.2) * 3.0 + b.math("FLOORED_MODULO", li, 5.0) + rnd(21) * 0.6) * b.math("DIVIDE", 2.0 * math.pi, b.math("MAXIMUM", Nl * 0.6, 1.0))
    turn_ = b.lerp(turn_, b.lerp(math.pi - ring_a, ring_a, b.math("GREATER_THAN", side, 0.0)), baby)
    rho = b.lerp(rho, 1.0, baby)
    turn_r = b.lerp(turn_, b.math("ARCTAN2", ry, tx), tiled)
    rho_r = b.lerp(rho, b.math("SQRT", tx * tx + ry * ry), tiled)
    fv = lv * (1.0 - G("长短参差 Uneven Tips") * 0.45 * rnd(1) * b.math("GREATER_THAN", Nl, 1.5)) * (1.0 - baby * (0.72 - 0.2 * rnd(20)))   # 有的撮长、有的撮短
    hand = b.lerp(1.0, b.math("GREATER_THAN", rnd(16), 0.5) * 2.0 - 1.0, b.math("GREATER_THAN", tight, 0.5))   # 小卷有往左拧的、有往右拧的
    nz = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(nz.inputs["Vector"], b.combine(b.math("COSINE", turn_) * side * rho, b.math("SINE", turn_) * rho, G("随机种子 Lock Seed") * 7.31 + fv * 1.5))
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 0.9, 0.0
    drift = (Ex(b, nz.outputs[0]) - 0.5) * b.lerp(1.6, 0.9, tiled)   # 挨着的几撮步调相近，远一点的慢慢错开
    c0j = c0 + (rnd(2) - 0.5) * 0.08   # 开始弯的地方也不齐
    rv = b.maprange(fv, c0j, c0j + span, 0.0, 1.0)
    s0 = c0j * 0.2   # 从这里起就有一点弧度；到 full 才是完整的卷
    full = c0j + b.math("MINIMUM", b.math("DIVIDE", 1.4 * span, b.math("MAXIMUM", curls, 0.1)), span * 0.54)
    full = b.lerp(full, b.math("MINIMUM", full, c0j + b.math("DIVIDE", 0.026, Len)), tight)
    ramp = b.math("MINIMUM", b.math("MAXIMUM", b.math("DIVIDE", fv - s0, full - s0), 0.0), 1.0)
    on = b.math("POWER", ramp, 1.7) \
        * b.lerp(b.maprange(rv, 0.78, 1.0, 1.0, 0.0, smooth=True), 1.0, b.math("GREATER_THAN", c1, 0.985))   # 只弯中间一段的，两头平滑接回去
    xw = b.math("MINIMUM", b.math("MAXIMUM", fv - s0, 0.0), full - s0)   # 转了多少：由慢到快，一直是连续的
    wound = (xw * 0.4 + b.math("DIVIDE", xw * xw * 0.3, full - s0) + b.math("MAXIMUM", fv - full, 0.0)) * b.math("DIVIDE", 1.0, span)
    hr = on * amt * size * 0.5 * (0.85 + 0.3 * rnd(3)) * b.lerp(1.08, 0.8, rv) * b.lerp(1.0, 0.55, tight) * (1.0 - baby * 0.35)   # 这一撮卷的半径：越往发梢卷得越紧一点
    ew = along_path(fv, NV("_e"))
    e0, e1 = b.vmath("DOT_PRODUCT", ew, b.combine(1.0, 0.0, 0.0)), b.vmath("DOT_PRODUCT", ew, b.combine(0.0, 1.0, 0.0))
    ew = b.lerp(e0, e1, 0.65)   # 一撮一撮分开的，发梢不收到一个点上
    Fl, Bl, Tl = (b.vmath("NORMALIZE", along_path(fv, NV(k))) for k in ("hc_fn", "_b", "_t"))
    cl = along_path(fv, NV("_c"))
    lx, ly, lz = carve_at(b.math("FRACT", turn_ * (0.5 / math.pi) + 1.0), fv)
    lx, ly, lz = (k * rho * carved for k in (lx, ly, lz))
    fat = rho * (0.82 + pack * 0.14) * ew * (1.0 + 0.3 * on * amt)
    spot = cl + Fl * (b.math("COSINE", turn_) * fat + lx) + Bl * (b.math("SINE", turn_) * fat * flat * (1.0 - pack * 0.3) + ly) + Tl * lz
    sway = R * b.lerp(0.06, 0.2, b.math("MINIMUM", amt * 1.5, 1.0)) * (1.0 - pack * 0.6) * b.maprange(fv, 0.06, 0.6, 0.0, 1.0, smooth=True) * b.math("GREATER_THAN", Nl, 1.5)
    slow = lambda k: b.math("SINE", (fv * (0.75 + 0.6 * rnd(k)) + rnd(k + 1)) * (2.0 * math.pi)) - b.math("SINE", rnd(k + 1) * (2.0 * math.pi)) * (1.0 - fv)
    loose_ = tight * (1.0 - baby) * b.maprange(rho, 0.55, 0.9, 0.0, 1.0, smooth=True) * rnd(22) * b.maprange(fv, 0.15, 0.8, 0.0, 1.0, smooth=True) * 0.012
    spot = spot + Fl * (b.math("COSINE", turn_) * loose_) + Bl * (b.math("MAXIMUM", b.math("SINE", turn_) * facing, 0.35) * facing * loose_)
    spot = spot + Fl * (slow(10) * sway * side) + Bl * (slow(12) * sway * 0.5)
    rootl = b.maprange(fv * Len, 0.0, reach, 1.0, 0.0, smooth=True) * is_clump
    spot = b.lerp(spot, C0 + (foot_at(turn_r) - C0) * (b.lerp(rho_r * b.lerp(0.92, 1.0, tiled), b.lerp(b.math("POWER", rho, 0.6) * 0.88, 0.8, baby), tight)) + (cl - C0) * 0.8, rootl)
    spot = spot + b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0], spot)) * (tight * b.maprange(fv * Len, 0.0, 0.014, 0.0, 1.0) * b.lerp(0.009, 0.005, baby))
    lr = R * 1.2 * b.math("SQRT", b.math("DIVIDE", flat, Nl)) * b.math("DIVIDE", e1, R)   # 每一撮多粗：合起来正好填满
    lr = b.lerp(lr, b.math("MINIMUM", lr, size * 0.15), b.maprange(fv, s0, full, 0.0, 1.0, smooth=True) * b.math("MINIMUM", amt * 2.0, 1.0))
    lr = lr * b.lerp(1.0, b.maprange(fv * Len, 0.0, b.math("MINIMUM", R * 1.6, Len * 0.3), 0.6, 1.0, smooth=True), is_clump)   # 从头皮里细细地长出来，再慢慢饱满
    lr = lr * b.lerp(1.0, 0.62 + 0.8 * rnd(14), b.math("GREATER_THAN", Nl, 1.5))   # 有粗有细
    lr = lr * (1.0 - baby * 0.35)
    lr = b.lerp(lr, b.math("MINIMUM", lr, b.math("DIVIDE", R * 1.5, Nl) * (0.85 + 0.3 * rnd(14))), pack)
    stray = tight * (1.0 - baby) * b.maprange(rho, 0.55, 0.9, 0.0, 1.0, smooth=True) * b.math("POWER", rnd(22), 1.5)   # 小卷外层有几撮松松地飘出来
    hr = hr * (1.0 + stray * 0.35)
    lg = put(put(put(lg, "_lr", lr), "_hr", hr), "_fv", fv)
    # 靠近发根是扁扁的一片，叠在一起；越往下越分开、越圆
    sheet = b.maprange(fv, b.lerp(0.25, s0, curly), b.lerp(1.0, full, curly), 1.0, 0.0, smooth=True) * is_clump * b.math("GREATER_THAN", Nl, 1.5) * (1.0 - tight)
    lg = put(lg, "_sh", sheet)
    lg = put(put(lg, "_rv", b.lerp(
        wound * (0.9 + 0.2 * rnd(4)) + ramp * (rnd(15) - 0.5) * b.math("MINIMUM", b.lerp(0.2, 0.14, is_clump), b.math("DIVIDE", 1.5, b.math("MAXIMUM", curls, 0.1))),
        wound * (b.lerp(0.97, 1.6, tight) + b.lerp(0.06, 0.5, tight) * rnd(4)) + b.math("DIVIDE", b.lerp(drift, rnd(15) * 3.0, tight), b.math("MAXIMUM", curls, 0.1)) * ramp, tight + loose) * hand), "_go", b.maprange(fv * Len, 0.006, 0.03, 0.0, 1.0, smooth=True))
    lg = put(put(put(lg, "_f", Fl, "FLOAT_VECTOR"), "_g", Bl, "FLOAT_VECTOR"), "_s", spot, "FLOAT_VECTOR")
    ls = b.node("GeometryNodeSetPosition")
    b.feed(ls.inputs["Geometry"], lg)
    b.feed(ls.inputs["Position"], NV("_s"))

    def clear(geo, room, soft):
        """离头皮不够 room 的地方往外推；soft：沿着头发抹匀，不起折"""
        p_ = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
        q_, n_ = nearest(b.node("GeometryNodeInputPosition").outputs[0]), b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))
        lack = b.math("MAXIMUM", room - b.vmath("DOT_PRODUCT", p_ - q_, n_), 0.0)
        off = n_ * (lack * b.math("LESS_THAN", b.vmath("DISTANCE", p_, q_), 0.06) * NA("_go"))
        if soft:
            bl = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
            b.feed(bl.inputs["Value"], off)
            bl.inputs["Iterations"].default_value = soft
            off = Ex(b, bl.outputs["Value"], True)
        n = b.node("GeometryNodeSetPosition")
        b.feed(n.inputs["Geometry"], geo)
        b.feed(n.inputs["Offset"], off)
        return n.outputs["Geometry"]
    gap = G("离身体距离 Body Gap")
    layered = is_clump * curly * wavy * split * (1.0 - b.maprange(size, 0.045, 0.055, 0.0, 1.0, smooth=True) * b.maprange(amt, 0.7, 0.9, 0.0, 1.0, smooth=True))   # 又大又满的卷：保持原来的样子
    def stack(geo, wide_, high_, on_, rise_):
        """从最里面那一撮开始，一撮一撮往外叠：外面的让开里面的，谁在上谁在下从头到尾不变"""
        size_ = b.node("GeometryNodeAttributeDomainSize", component="CURVE")
        b.feed(size_.inputs["Geometry"], geo)
        ri, ro = b.node("GeometryNodeRepeatInput"), b.node("GeometryNodeRepeatOutput")
        ri.pair_with_output(ro)
        b.feed(ri.inputs["Iterations"], (Ex(b, size_.outputs["Spline Count"]) - 1.0) * b.math("GREATER_THAN", on_, 0.001))
        b.feed(ri.inputs["Geometry"], geo)
        cnt = b.math("DIVIDE", size_.outputs["Point Count"], b.math("MAXIMUM", size_.outputs["Spline Count"], 1.0))
        k_ = Ex(b, ri.outputs["Iteration"])
        pi_ = Ex(b, b.node("GeometryNodeInputIndex").outputs[0])
        mine = b.math("FLOOR", b.math("DIVIDE", pi_ + 0.5, cnt))

        def at(field, i, vec=False):
            n = b.node("GeometryNodeFieldAtIndex", data_type="FLOAT_VECTOR" if vec else "FLOAT", domain="POINT")
            b.feed(n.inputs["Index"], i)
            b.feed(n.inputs["Value"], field)
            return Ex(b, n.outputs[0], vec)
        rel = b.math("DIVIDE", NA("_fv"), b.math("MAXIMUM", at(NA("_fv"), k_ * cnt + cnt - 1.0), 0.01)) * (cnt - 1.0)   # 那一撮上同样高度的点
        lo = b.math("MINIMUM", b.math("FLOOR", rel), cnt - 2.0)
        fr = b.math("MINIMUM", rel - lo, 1.0)
        lo = lo + k_ * cnt

        def there(field, vec=False):
            return b.lerp(at(field, lo, vec), at(field, lo + 1.0, vec), fr)
        me_ = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
        d_ = me_ - there(b.node("GeometryNodeInputPosition").outputs[0], True)
        up = NV("_up")
        dh = b.vmath("DOT_PRODUCT", d_, up)
        dw = b.vmath("DOT_PRODUCT", d_, NV("_la"))
        w_, h_ = NA(wide_) + there(NA(wide_)), NA(high_) + there(NA(high_))
        c_ = b.math("DIVIDE", dw, b.math("MAXIMUM", w_, 1e-6))
        c_ = b.math("SQRT", b.math("MAXIMUM", 1.0 - c_ * c_, 0.0))
        fade = b.maprange(rel, cnt - 1.0, cnt * 1.12, 1.0, 0.0, smooth=True)   # 里面那撮已经到头了，慢慢落回来
        go_ = b.math("MAXIMUM", h_ * c_ * 1.15 - dh, 0.0) * b.math("GREATER_THAN", mine, k_ + 0.5) * b.math("GREATER_THAN", c_, 0.0) * fade * b.maprange(NA("_fv") * Len, 0.004, rise_, 0.0, 1.0, smooth=True)
        sm_ = b.node("GeometryNodeBlurAttribute", data_type="FLOAT")
        b.feed(sm_.inputs["Value"], go_)
        sm_.inputs["Iterations"].default_value = 14
        mv_ = b.node("GeometryNodeSetPosition")
        b.feed(mv_.inputs["Geometry"], ri.outputs["Geometry"])
        b.feed(mv_.inputs["Offset"], up * (Ex(b, sm_.outputs["Value"]) * on_))
        b.feed(ro.inputs["Geometry"], mv_.outputs["Geometry"])
        return ro.outputs["Geometry"]
    # 从里到外排好顺序
    # 每一撮在整块的表面上占哪一段（绕一圈排开，外面的占得宽，里面的不露出来）
    whole = is_clump * (1.0 - tight)
    turn_u = b.math("FRACT", b.lerp(math.pi - turn_, turn_, b.math("GREATER_THAN", side, 0.0)) * (0.5 / math.pi) + 2.0)   # 镜像的那一边从对称的位置开始数，左右才一样
    byu = b.node("GeometryNodeSortElements", domain="CURVE")
    b.feed(byu.inputs["Geometry"], put(put(ls.outputs["Geometry"], "_tu", turn_u), "_sw", b.maprange(rho, 0.38, 0.62, 0.02, 1.0, smooth=True) * lr))
    b.feed(byu.inputs["Sort Weight"], turn_u)

    def per_lock(x, out="Leading"):
        a_ = b.node("GeometryNodeAccumulateField", data_type="FLOAT", domain="CURVE")
        b.feed(a_.inputs["Value"], x)
        return Ex(b, a_.outputs[out])
    all_ = b.math("MAXIMUM", per_lock(NA("_sw"), "Total"), 1e-6)
    midu = b.math("DIVIDE", per_lock(NA("_sw")) - NA("_sw") * 0.5, all_)
    centre = midu + b.math("DIVIDE", per_lock((NA("_tu") - midu) * NA("_sw"), "Total"), all_)
    arcs = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="CURVE")
    b.feed(arcs.inputs["Geometry"], byu.outputs["Geometry"])
    arcs.inputs["Name"].default_value = "_au"
    b.feed(arcs.inputs["Value"], b.combine(b.lerp(0.5 - centre, centre, b.math("GREATER_THAN", side, 0.0)), b.math("DIVIDE", NA("_sw"), all_), 0.0))
    srt = b.node("GeometryNodeSortElements", domain="CURVE")
    b.feed(srt.inputs["Geometry"], arcs.outputs["Geometry"])
    b.feed(srt.inputs["Sort Weight"], b.lerp(li, b.lerp((b.math("SINE", turn_) * rho + (rnd(17) - 0.5) * 0.15) * facing, row + tx * side * 0.2, tiled), b.math("GREATER_THAN", layered, 0.001)))
    # 几簇叠在一起：整簇往头上压一压（最多压下去一厘米多，垂下来的那段跟着平移，不起折）
    p_ = b.node("GeometryNodeInputPosition").outputs[0]
    n_ = b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))
    h_ = b.math("MAXIMUM", b.vmath("DOT_PRODUCT", Ex(b, p_, True) - nearest(p_), n_), 0.0)
    dn_ = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    b.feed(dn_.inputs["Value"], n_ * (b.math("MINIMUM", h_, 0.026) * pack * -0.42))
    dn_.inputs["Iterations"].default_value = 40
    low_ = b.node("GeometryNodeSetPosition")
    b.feed(low_.inputs["Geometry"], srt.outputs["Geometry"])
    b.feed(low_.inputs["Offset"], dn_.outputs["Value"])
    lg = clear(low_.outputs["Geometry"], b.lerp(NA("_hr") * 0.8 + NA("_lr"), NA("_hr") * b.lerp(0.06, 0.2, pack) + NA("_lr") * 0.45, b.math("MAXIMUM", pack, whole)) + gap, 40)
    lg = put(put(lg, "_up", NV("_g") * facing, "FLOAT_VECTOR"), "_la", NV("_f"), "FLOAT_VECTOR")
    lg = stack(put(lg, "_cr", (NA("_hr") + NA("_lr") * 0.6) * 0.57), "_cr", "_cr", layered * b.math("GREATER_THAN", tight, 0.5), 0.13)
    wind = b.node("GeometryNodeSetPosition")
    b.feed(wind.inputs["Geometry"], lg)
    ph = NA("_rv") * curls * (2.0 * math.pi) * side
    pw_ = b.node("GeometryNodeInputPosition").outputs[0]
    clear_by = b.vmath("DOT_PRODUCT", Ex(b, pw_, True) - nearest(pw_), b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))) - NA("_lr") * 0.6
    squash = b.lerp(1.0, b.math("MAXIMUM", b.math("MINIMUM", b.math("DIVIDE", clear_by, b.math("MAXIMUM", NA("_hr"), 0.0001)), 1.0), 0.08), whole)
    b.feed(wind.inputs["Offset"], NV("_f") * (b.math("SINE", ph) * NA("_hr")) + NV("_g") * (b.math("COSINE", ph) * squash * NA("_hr") * (1.0 - G("压平成波浪 Flat Wave")) * b.lerp(1.0, b.maprange(NA("_fv"), full, 1.0, 0.3, 0.8) * (1.0 - pack * 0.35), loose)))
    roll = ph * b.math("MINIMUM", amt * 2.0, 1.0) * (1.0 - NA("_sh")) * (1.0 - G("压平成波浪 Flat Wave"))   # 发片慢慢转过去，不突然翻面
    roll = b.lerp(roll, b.math("SINE", ph) * 0.45 * b.math("MINIMUM", amt * 2.0, 1.0) * (1.0 - NA("_sh")), loose)
    lg = put(put(wind.outputs["Geometry"], "_ro", roll), "_o", NV("_f") * b.math("SINE", roll) + NV("_g") * b.math("COSINE", roll), "FLOAT_VECTOR")   # 朝卷的外面
    lg = clear(lg, NA("_lr") * LOCK_FLAT + gap, 30)
    even = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")   # 推开以后再抹匀一遍，不留折角
    b.feed(even.inputs["Value"], b.node("GeometryNodeInputPosition").outputs[0])
    even.inputs["Iterations"].default_value = 8
    soft = b.node("GeometryNodeSetPosition")
    b.feed(soft.inputs["Geometry"], lg)
    b.feed(soft.inputs["Selection"], b.math("GREATER_THAN", lv, 0.02) * b.math("LESS_THAN", lv, 0.98))
    b.feed(soft.inputs["Position"], even.outputs["Value"])
    lg = clear(soft.outputs["Geometry"], NA("_lr") * LOCK_FLAT * 0.9 + gap, 3)
    # 在头上的那段：发片平铺在头皮上，朝外 = 头皮的朝向；垂下来以后 = 整簇的朝向
    tn_ = b.vmath("NORMALIZE", b.node("GeometryNodeInputTangent").outputs[0])
    ps_ = b.node("GeometryNodeInputPosition").outputs[0]
    sk_ = b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))
    on_head = b.maprange(b.vmath("DISTANCE", ps_, nearest(ps_)), 0.025, 0.05, 1.0, 0.0, smooth=True) * b.maprange(NA("_fv") * Len, reach * 0.7, reach * 1.6, 1.0, 0.0, smooth=True)
    u0_ = b.lerp(NV("_g") * facing, sk_, on_head)
    u0_ = b.vmath("NORMALIZE", u0_ - tn_ * b.vmath("DOT_PRODUCT", u0_, tn_))
    l0_ = b.vmath("CROSS_PRODUCT", tn_, u0_)
    l0_ = l0_ * (b.math("GREATER_THAN", b.vmath("DOT_PRODUCT", l0_, NV("_f")), 0.0) * 2.0 - 1.0)
    lg = put(put(lg, "_up", b.lerp(NV("_g") * facing, u0_, layered), "FLOAT_VECTOR"), "_la", b.lerp(NV("_f"), l0_, layered), "FLOAT_VECTOR")
    lg = put(lg, "_o", b.lerp(NV("_o"), NV("_la") * b.math("SINE", NA("_ro")) + NV("_up") * (b.math("COSINE", NA("_ro")) * facing), layered * b.math("LESS_THAN", tight, 0.5)), "FLOAT_VECTOR")
    # 每一撮这里有多宽、多厚（算上翻过去的角度）
    wd_ = NA("_lr") * 1.2 * b.maprange(lv, 0.45, 1.0, 1.0, 0.35, smooth=True) * (1.0 + 0.5 * NA("_sh") + pack * 0.3)
    tk_0 = NA("_lr") * LOCK_FLAT * b.maprange(lv, 0.45, 1.0, 1.0, 0.35, smooth=True) * b.lerp(1.0, 0.3, NA("_sh")) * (1.0 - pack * 0.3) * b.maprange(lv * Len, 0.002, 0.03, 0.2, 1.0, smooth=True)
    cs, sn = b.math("COSINE", NA("_ro")), b.math("SINE", NA("_ro"))
    hyp = lambda x, y: b.math("SQRT", x * x + y * y)
    lg = put(put(lg, "_ew", hyp(wd_ * cs, tk_0 * sn)), "_eh", hyp(wd_ * sn, tk_0 * cs))
    # 压在别的簇上面：从外往里看，碰到的第一层头发就是要让开的高度
    below = b.node("GeometryNodeJoinGeometry")
    for k in UNDER:
        oi_ = b.node("GeometryNodeObjectInfo", transform_space="RELATIVE")
        b.feed(oi_.inputs["Object"], gi.outputs[k])
        tree.links.new(oi_.outputs["Geometry"], below.inputs[0])
    hn_ = b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))
    here_ = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
    ray = b.node("GeometryNodeRaycast")
    b.feed(ray.inputs["Target Geometry"], below.outputs[0])
    b.feed(ray.inputs["Source Position"], here_ + hn_ * 0.05)
    b.feed(ray.inputs["Ray Direction"], hn_ * -1.0)
    b.feed(ray.inputs["Ray Length"], 0.05 + NA("_eh"))
    lay_ = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    b.feed(lay_.inputs["Value"], hn_ * (layered * (0.0505 + NA("_eh") - Ex(b, ray.outputs["Hit Distance"])) * Ex(b, ray.outputs["Is Hit"]) * NA("_go")))
    lay_.inputs["Iterations"].default_value = 90
    over = b.node("GeometryNodeSetPosition")
    b.feed(over.inputs["Geometry"], lg)
    b.feed(over.inputs["Offset"], lay_.outputs["Value"])
    lg = stack(over.outputs["Geometry"], "_ew", "_eh", layered * b.math("LESS_THAN", tight, 0.5), 0.03)
    lg = stack(lg, "_ew", "_eh", layered * b.math("LESS_THAN", tight, 0.5), 0.03)   # 抹匀时又碰上的，再让一遍
    arc_t = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    b.feed(arc_t.inputs["Value"], b.node("GeometryNodeInputPosition").outputs[0])
    arc_t.inputs["Iterations"].default_value = 22
    tip_ = b.node("GeometryNodeSetPosition")
    b.feed(tip_.inputs["Geometry"], lg)
    b.feed(tip_.inputs["Position"], b.lerp(Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True), Ex(b, arc_t.outputs["Value"], True), b.maprange(lv, 0.55, 0.8, 0.0, 1.0, smooth=True) * tiled))
    lg = clear(tip_.outputs["Geometry"], NA("_eh") * tiled + gap * tiled - (1.0 - tiled), 8)
    mt_ = b.node("GeometryNodeSetCurveNormal")   # 一撮是扁的：宽的那面跟着卷翻过去
    mt_.inputs["Mode"].default_value = "Free"
    b.feed(mt_.inputs["Curve"], lg)
    b.feed(mt_.inputs["Normal"], b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", NV("_o"), b.vmath("NORMALIZE", b.node("GeometryNodeInputTangent").outputs[0]))))
    thin = NA("_lr") * b.maprange(lv, 0.45, 1.0, 1.0, 0.3, smooth=True) * cap((1.0 - lv) * 14.0) * b.lerp(cap(lv * 25.0), b.maprange(b.lerp(lv, fv, tight) * Len, 0.0, b.lerp(b.lerp(0.03, 0.022, tiled), 0.013, tight), b.lerp(b.lerp(0.12, 0.45, tiled), b.lerp(0.1, 0.02, baby), tight), 1.0, smooth=True), is_clump)
    lrad = b.node("GeometryNodeSetCurveRadius")
    b.feed(lrad.inputs["Curve"], mt_.outputs["Curve"])
    b.feed(lrad.inputs["Radius"], thin)
    arc2 = b.node("GeometryNodeCurveArc", mode="RADIUS")
    arc2.inputs["Resolution"].default_value = LOCK_N + 1
    arc2.inputs["Radius"].default_value = 1.0
    arc2.inputs["Sweep Angle"].default_value = 2 * math.pi
    lm = b.node("GeometryNodeCurveToMesh")
    tan_ = b.vmath("NORMALIZE", b.node("GeometryNodeInputTangent").outputs[0])
    wide = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", NV("_o"), tan_))
    lcu = put(put(lrad.outputs["Curve"], "_v", lv), "_lc", b.node("GeometryNodeInputPosition").outputs[0], "FLOAT_VECTOR")
    lcu = put(put(lcu, "_wd", wide, "FLOAT_VECTOR"), "_tk", b.vmath("CROSS_PRODUCT", tan_, wide), "FLOAT_VECTOR")
    lcu = put(lcu, "_rt", b.lerp(b.maprange(lv * Len, 0.002, 0.03, 0.2, 1.0, smooth=True), 1.0, tight) * is_clump + 1.0 - is_clump)
    b.feed(lm.inputs["Curve"], lcu)
    oval = b.node("GeometryNodeTransform")
    b.feed(oval.inputs["Geometry"], arc2.outputs["Curve"])
    oval.inputs["Scale"].default_value = (1.2, LOCK_FLAT, 1.0)
    b.feed(lm.inputs["Profile Curve"], put(oval.outputs["Geometry"], "_u", b.node("GeometryNodeSplineParameter").outputs["Factor"]))
    if "Scale" in lm.inputs:
        b.feed(lm.inputs["Scale"], b.node("GeometryNodeInputRadius").outputs[0])
    dl_ = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True) - NV("_lc")
    press = b.node("GeometryNodeSetPosition")
    b.feed(press.inputs["Geometry"], lm.outputs["Mesh"])
    b.feed(press.inputs["Offset"], NV("_wd") * (b.vmath("DOT_PRODUCT", dl_, NV("_wd")) * (NA("_sh") * 0.5 + pack * 0.3))
           + NV("_tk") * (b.vmath("DOT_PRODUCT", dl_, NV("_tk")) * (b.lerp(1.0, b.lerp(0.55, 0.3, layered), NA("_sh")) * NA("_rt") * (1.0 - pack * 0.3) - 1.0)))
    # 发根是完整的一片（就是整块头发的表面），往下才一撮一撮地分开
    solid_ = thk.outputs["Geometry"]
    rows = b.node("GeometryNodeAttributeDomainSize", component="MESH")
    b.feed(rows.inputs["Geometry"], solid_)
    rows = b.math("ROUND", b.math("DIVIDE", rows.outputs["Point Count"], float(FORM_N + 1)))

    def on_solid(u_, v_):
        """整块的表面上，绕一圈的 u、从根到梢的 v 是哪一点"""
        gu, gv = b.math("FRACT", u_ + 2.0) * float(FORM_N), b.math("MINIMUM", b.math("MAXIMUM", v_, 0.0), 1.0) * (rows - 1.0)
        iu, iv = b.math("MINIMUM", b.math("FLOOR", gu), float(FORM_N - 1)), b.math("MINIMUM", b.math("FLOOR", gv), rows - 2.0)

        def pick(du, dv):
            n = b.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
            b.feed(n.inputs["Geometry"], solid_)
            b.feed(n.inputs["Value"], b.node("GeometryNodeInputPosition").outputs[0])
            b.feed(n.inputs["Index"], (iv + dv) * float(FORM_N + 1) + iu + du)
            return Ex(b, n.outputs["Value"], True)
        return b.lerp(b.lerp(pick(0.0, 0.0), pick(1.0, 0.0), gu - iu), b.lerp(pick(0.0, 1.0), pick(1.0, 1.0), gu - iu), gv - iv)
    mid_u, span_ = b.vmath("DOT_PRODUCT", NV("_au"), b.combine(1.0, 0.0, 0.0)), b.vmath("DOT_PRODUCT", NV("_au"), b.combine(0.0, 1.0, 0.0))
    top_ = on_solid(mid_u, NA("_fv"))
    core = b.lerp(top_, on_solid(mid_u + 0.5, NA("_fv")), 0.5)
    s2 = b.math("GREATER_THAN", b.math("SINE", mid_u * (2.0 * math.pi)), 0.0) * 2.0 - 1.0   # 这一撮在朝外的一面还是贴头的一面（整撮一个方向，不来回翻）
    s1 = s2 * -1.0
    ax_, ay_ = b.math("COSINE", NA("_u") * (2.0 * math.pi)), b.math("SINE", NA("_u") * (2.0 * math.pi)) * s2
    inner_ = b.maprange(span_ * Nl, 0.1, 0.4, 0.55, 0.0)   # 里面的几撮藏在里头
    deep_ = b.math("MAXIMUM", ay_ * -0.3, 0.0) + inner_ + b.math("POWER", ax_, 6.0) * 0.03
    split_at = R * 1.4
    apart = b.maprange(NA("_fv") * Len, split_at, split_at + b.math("MAXIMUM", Len * 0.32, R * 2.5), 0.0, 1.0, smooth=True)
    merge_ = b.node("GeometryNodeSetPosition")
    b.feed(merge_.inputs["Geometry"], press.outputs["Geometry"])
    b.feed(merge_.inputs["Selection"], whole)
    b.feed(merge_.inputs["Position"], b.lerp(b.lerp(on_solid(mid_u + ax_ * s1 * span_ * 0.5, NA("_fv")), core, deep_), Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True), apart))
    press_ = put(merge_.outputs["Geometry"], "_hl", b.maprange(NA("_fv") * Len, 0.0, 0.006, 1.3, 0.0) * whole)   # 最开头几毫米是一根根的，不是一刀切的边
    lmesh = put(put(press_, "hc_lock", li + 1.0), "hc_lu", b.math("FRACT", turn_ * (0.5 / math.pi) + 1.0))
    sheet_ = b.node("GeometryNodeMeshGrid")   # 头壳：横 = 绕范围一圈，竖 = 从中间到边
    for k_, v_ in (("Size X", 1.0), ("Size Y", 1.0), ("Vertices X", 145), ("Vertices Y", 32)):
        sheet_.inputs[k_].default_value = v_
    gp = b.node("GeometryNodeInputPosition").outputs[0]
    gx, gr = b.vmath("DOT_PRODUCT", gp, b.combine(1.0, 0.0, 0.0)) + 0.5, b.vmath("DOT_PRODUCT", gp, b.combine(0.0, 1.0, 0.0)) + 0.5
    shell = put(put(sheet_.outputs["Mesh"], "_u", gx), "_rho", gr)
    rim = on_ring(NA("_u"))
    flat_ = C0 + (rim - C0) * NA("_rho")
    capm = b.node("GeometryNodeSetPosition")
    b.feed(capm.inputs["Geometry"], shell)
    b.feed(capm.inputs["Position"], nearest(gp, flat_) + b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0], flat_)) * b.lerp(0.0006, 0.0012, tight))
    fw_ = b.vmath("NORMALIZE", along(0.3) - C0)
    capg = put(put(put(capm.outputs["Geometry"], "_v", 0.02), "_fv", 0.0), "hc_lock", -1.0)
    capg = put(put(capg, "_bd", 1.0), "_hl", b.maprange((1.0 - NA("_rho")) * b.vmath("DISTANCE", rim, C0), 0.0, 0.005, 1.0, 0.0))
    weld = b.node("GeometryNodeMergeByDistance")   # 绕一圈的首尾焊在一起
    b.feed(weld.inputs["Geometry"], capg)
    weld.inputs["Distance"].default_value = 0.00002
    iron = b.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")   # 头模面数低的时候，不把一块块棱面印到底色上
    b.feed(iron.inputs["Value"], gp)
    iron.inputs["Iterations"].default_value = 30
    ironed = b.node("GeometryNodeSetPosition")
    b.feed(ironed.inputs["Geometry"], weld.outputs["Geometry"])
    b.feed(ironed.inputs["Position"], b.lerp(Ex(b, gp, True), Ex(b, iron.outputs["Value"], True) + b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0])) * b.lerp(0.0002, 0.0004, tight), 1.0 - NA("_hl")))
    capg = ironed.outputs["Geometry"]
    r_pts = b.node("GeometryNodeCurveToPoints", mode="EVALUATED")
    b.feed(r_pts.inputs["Curve"], lcu)
    r_one = b.node("GeometryNodeDeleteGeometry", domain="POINT")   # 每一撮只留发根那一点
    b.feed(r_one.inputs["Geometry"], r_pts.outputs["Points"])
    b.feed(r_one.inputs["Selection"], b.math("GREATER_THAN", NA("_v"), 0.0001))
    fw_ = b.vmath("NORMALIZE", fw_ - n0 * b.vmath("DOT_PRODUCT", fw_, n0))
    sd_ = b.vmath("CROSS_PRODUCT", fw_, n0)
    cell = R * b.math("SQRT", b.math("DIVIDE", 1.0, Nl)) * 1.15   # 每一撮大约占多大一块
    lat, run_ = b.vmath("DOT_PRODUCT", Ex(b, gp, True) - C0, sd_), b.vmath("DOT_PRODUCT", Ex(b, gp, True) - C0, fw_)
    ri_, ro_ = b.node("GeometryNodeRepeatInput"), b.node("GeometryNodeRepeatOutput")
    ri_.pair_with_output(ro_)
    b.feed(ri_.inputs["Iterations"], b.math("MINIMUM", Nl, 60.0))
    b.feed(ri_.inputs["Geometry"], put(put(capg, "_ps", lat), "_nr", 0.0))
    one_ = b.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
    b.feed(one_.inputs["Geometry"], r_one.outputs["Geometry"])
    b.feed(one_.inputs["Value"], gp)
    b.feed(one_.inputs["Index"], ri_.outputs["Iteration"])
    off_ = Ex(b, gp, True) - Ex(b, one_.outputs["Value"], True)
    dx_, ds_ = b.vmath("DOT_PRODUCT", off_, sd_), b.vmath("DOT_PRODUCT", off_, fw_) - cell * 0.25
    reach_ = b.maprange(ds_, cell * -2.4, 0.0, 0.0, 1.0, smooth=True) * b.maprange(ds_, 0.0, cell * 1.3, 1.0, 0.0, smooth=True)
    near_ = b.math("EXPONENT", dx_ * dx_ * b.math("DIVIDE", -1.0, cell * cell * 1.3))
    pull = b.math("TANH", dx_ * b.math("DIVIDE", 1.0, cell * 0.4)) * near_ * reach_ * cell * 0.2
    b.feed(ro_.inputs["Geometry"], put(put(ri_.outputs["Geometry"], "_ps", NA("_ps") + pull), "_nr", b.math("MAXIMUM", NA("_nr"), near_ * reach_)))
    soft_n = b.node("ShaderNodeTexNoise", noise_dimensions="3D")
    b.feed(soft_n.inputs["Vector"], Ex(b, gp, True) * b.math("DIVIDE", 0.45, cell))
    soft_n.inputs["Scale"].default_value, soft_n.inputs["Detail"].default_value = 1.0, 0.0
    ripple = b.math("SINE", run_ * b.math("DIVIDE", 2.0 * math.pi, size * 1.3) + Ex(b, soft_n.outputs[0]) * 4.0) * size * 0.03
    capg = put(ro_.outputs["Geometry"], "_cu", b.combine((NA("_ps") + ripple) * b.math("DIVIDE", 3.6, R * (2.0 * math.pi) * b.math("SQRT", Nl)) + 0.5, run_ * 3.0 + 0.35, 0.0), "FLOAT_VECTOR")
    pick_ = b.node("GeometryNodeSwitch", input_type="GEOMETRY")   # 只有一簇头发才有（马尾、发包没有）
    b.feed(pick_.inputs["Switch"], is_clump)
    b.feed(pick_.inputs["True"], capg)
    bedg = pick_.outputs["Output"]
    both = b.node("GeometryNodeJoinGeometry")
    tree.links.new(bedg, both.inputs[0])
    tree.links.new(lmesh, both.inputs[0])
    lmesh = both.outputs[0]
    sw = b.node("GeometryNodeSwitch", input_type="GEOMETRY")
    b.feed(sw.inputs["Switch"], split)
    b.feed(sw.inputs["False"], put(put(thk.outputs["Geometry"], "_fv", NA("_v")), "_i", 0.0))
    b.feed(sw.inputs["True"], lmesh)

    class thk:
        outputs = {"Geometry": sw.outputs["Output"]}
    # UV：横向绕一圈（随长度拧转，发丝就是螺旋的），纵向沿曲线
    vv = NA("_v")
    uvst = b.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT2", domain="CORNER")
    b.feed(uvst.inputs["Geometry"], thk.outputs["Geometry"])
    uvst.inputs["Name"].default_value = "UVMap"
    b.feed(uvst.inputs["Value"], b.lerp(b.combine(
        b.lerp(NA("_u") + vv * G("发丝拧转 Strand Twist"), b.math("DIVIDE", NA("_i") + NA("_u"), Nl), split), vv, 0.0), NV("_cu"), NA("_bd")))

    # 3. 不穿进身体
    here = Ex(b, b.node("GeometryNodeInputPosition").outputs[0], True)
    q = nearest(b.node("GeometryNodeInputPosition").outputs[0])
    qn = b.vmath("NORMALIZE", nearest(b.node("GeometryNodeInputNormal").outputs[0]))
    need = G("离身体距离 Body Gap") * (1.0 - NA("_bd") * (1.0 - tight) * 0.5) - b.vmath("DOT_PRODUCT", here - q, qn)
    shallow = b.maprange(need, b.lerp(0.004, 0.022, is_clump), b.lerp(0.009, 0.032, is_clump), 1.0, 0.0, smooth=True)
    push = b.node("GeometryNodeSetPosition")
    b.feed(push.inputs["Geometry"], uvst.outputs["Geometry"])
    b.feed(push.inputs["Offset"], qn * b.math("MULTIPLY", b.math("MAXIMUM", need, 0.0), shallow))
    # 发尾是实心的一束（底色不按发片那样往发梢渐隐、两边不虚化），只在尾部范围里慢慢变回“发梢”
    tzm = b.maprange(NA("_v"), 1.0 - G("尾部范围 Tip Length"), 1.0, 0.0, 1.0, smooth=True)
    geo = _store_look(b, gi, push.outputs["Geometry"], R * (2 * math.pi) * b.lerp(1.0, b.math("SQRT", Nl), split),
                      extra={"solid": 1.0 - b.lerp(tzm, b.maprange(NA("_v"), 0.86, 1.0, 0.0, 1.0, smooth=True), split), "shift": Ex(b, gi.outputs["颜色偏移 Colour Shift"]) - NA("_bd") * NA("_nr") * 0.12, "hairline": NA("_hl"), "fill": b.math("MAXIMUM", gi.outputs["底色填充 Base Fill"], NA("_bd"))})
    for name, typ, val in (("hc_gu", "FLOAT", NA("_u")), ("hc_gv", "FLOAT", NA("_v")), ("hc_ev", "FLOAT", NA("_fv")), ("hc_fb", "FLOAT_VECTOR", NV("_b"))):   # 雕刻工具认格子用
        n = b.node("GeometryNodeStoreNamedAttribute", data_type=typ, domain="POINT")
        b.feed(n.inputs["Geometry"], geo)
        n.inputs["Name"].default_value = name
        b.feed(n.inputs["Value"], val)
        geo = n.outputs["Geometry"]
    for name in ("_u", "_v", "_th", "_c", "_b", "_t", "_e", "_i", "_lr", "_hr", "_fv", "_rv", "_go", "_f", "_g", "_s", "_o", "_sh", "_lc", "_wd", "_tk", "_rt", "_ro", "_cr", "_ew", "_eh", "_up", "_la", "_bd", "_hl", "_cu", "_rho", "_ps", "_nr", "_tu", "_sw", "_au"):
        rm = b.node("GeometryNodeRemoveAttribute")
        b.feed(rm.inputs["Geometry"], geo)
        rm.inputs["Name"].default_value = name
        geo = rm.outputs["Geometry"]
    _finish(b, gi, go, geo)
    return tree


def mod_input(mod, name, value=None):
    """读 / 写一个修改器的输入（按显示名）"""
    sid = socket_ids(mod.node_group)[name]
    owner, path = _input_slot(mod, sid)
    if value is None:
        return owner.value if path == "value" else owner[sid]
    if path == "value":
        owner.value = value
    else:
        owner[sid] = value


def _body_of(o):
    try:
        if _is_hair(o):
            return gn_input(o, "身体 Body") or o.get("hc_body")
    except (KeyError, AttributeError):
        return o.get("hc_body")
    return None


_undo_busy = [False]    # 正在撤回 / 重做：自动更新全部停下


_REVEAL = [False]   # 正在临时显示藏起来的头发（读形状用）：这段时间的更新信号不理


def _reveal(context, pieces):
    """藏起来的头发 Blender 不计算，读不到形状（以前藏了发尾再生成 / 调参数就没反应）：
    临时显示出来读完再藏回去（同一步里完成，界面上看不到闪烁）。返回要恢复的列表"""
    saved = []
    vl = context.view_layer
    objs = []
    for o in pieces:
        if o not in objs:
            objs.append(o)
    for x in objs:
        try:
            hv, hs = x.hide_viewport, x.hide_get(view_layer=vl)
        except (RuntimeError, ReferenceError):
            continue
        if hv or hs:
            saved.append((x.name, hv, hs))
    if saved:
        _REVEAL[0] = True
        for nm, hv, hs in saved:
            x = bpy.data.objects.get(nm)
            x.hide_viewport = False
            try:
                x.hide_set(False, view_layer=vl)
            except RuntimeError:
                pass
        vl.update()
    return saved


def _unreveal(context, saved):
    if not saved:
        return
    vl = context.view_layer
    try:
        for nm, hv, hs in saved:
            x = bpy.data.objects.get(nm)
            if x is None:
                continue
            try:
                x.hide_set(hs, view_layer=vl)
            except RuntimeError:
                pass
            x.hide_viewport = hv
        vl.update()
    finally:
        _REVEAL[0] = False


def _undo_pre(*_):
    _undo_busy[0] = True


@persistent
def _undo_post(*_):
    _undo_busy[0] = False


@persistent
def _load_post(*_):
    _undo_busy[0] = False


def _handlers():
    return (("undo_pre", _undo_pre), ("redo_pre", _undo_pre), ("undo_post", _undo_post), ("redo_post", _undo_post),
            ("undo_post", _pen_undo_post), ("redo_post", _pen_undo_post), ("load_post", _twin_load_post),
            ("depsgraph_update_post", _twin_depsgraph), ("depsgraph_update_post", _tail_follow),
            ("depsgraph_update_post", _guide_depsgraph), ("load_post", _load_post), ("load_post", _hc_load_post))


def _handlers_on():
    for attr, f in _handlers():
        lst = getattr(bpy.app.handlers, attr)
        if f not in lst:
            lst.append(f)


def _handlers_off():
    for attr, f in _handlers():
        lst = getattr(bpy.app.handlers, attr)
        if f in lst:
            lst.remove(f)
    for f in (_twin_undone, _hc_startup, _param_tick, _guide_tick):
        if bpy.app.timers.is_registered(f):
            bpy.app.timers.unregister(f)


def gn_input(obj, name, value=None):
    """读 / 写底座、发尾修改器上的一个输入（按显示名）"""
    mod = next((m for m in obj.modifiers if m.type == "NODES" and m.node_group), None)
    sid = socket_ids(mod.node_group)[name]
    owner, path = _input_slot(mod, sid)
    if value is None:
        return owner.value if path == "value" else owner[sid]
    if path == "value":
        owner.value = value
    else:
        owner[sid] = value


def hair_kind(o):
    return o.get("hc_kind") if o else None


def reset_inputs(mod):
    """修改器的输入全部回到节点组里的默认值。
    换节点组时，新加的输入会继承旧节点组里同一个内部编号的数值（比如旧的“发丝密度”跑到新的“长度分段”上），先清掉"""
    for it in mod.node_group.interface.items_tree:
        if getattr(it, "item_type", "") != "SOCKET" or it.in_out != "INPUT" or not hasattr(it, "default_value"):
            continue
        owner, path = _input_slot(mod, it.identifier)
        try:
            val = it.default_value
            val = tuple(val) if hasattr(val, "__len__") and not isinstance(val, str) else val
            if path == "value":
                owner.value = val
            else:
                owner[it.identifier] = val
        except (TypeError, ValueError, AttributeError, KeyError):
            pass


def _swap_gn(o, tree_fn, name):
    """旧版底座 / 发尾：换成当前的几何节点，已经调过的参数照搬"""
    mod = next((m for m in o.modifiers if m.type == "NODES" and m.node_group), None)
    if mod is None or mod.node_group.name == name:
        return
    old = {}
    for it in mod.node_group.interface.items_tree:
        if getattr(it, "item_type", "") == "SOCKET" and it.in_out == "INPUT" and it.socket_type != "NodeSocketGeometry":
            try:
                old[it.name] = gn_input(o, it.name)
            except KeyError:
                pass
    mod.node_group = tree_fn()
    reset_inputs(mod)
    for k, val in old.items():
        try:
            gn_input(o, k, val)
        except (KeyError, TypeError, ValueError):
            pass


def _upgrade_tail(o):
    """旧版发尾（发包是一个球、辫子是一节节的球）换成新版：辫子 → 马尾，旧发包 → 螺旋发包"""
    mod = next((m for m in o.modifiers if m.type == "NODES" and m.node_group), None)
    if mod is None or mod.node_group.name == TAIL_GN:
        return
    if mod.node_group.name in ("HC_Tail_v9", "HC_Tail_v10", "HC_Tail_v12", "HC_Tail_v13", "HC_Tail_v14", "HC_Tail_v15", "HC_Tail_v16", "HC_Tail_v17", "HC_Tail_v18", "HC_Tail_v19", "HC_Tail_v20", "HC_Tail_v21", "HC_Tail_v22", "HC_Tail_v23"):   # 新加的弯曲默认是 0：样子不变
        _swap_gn(o, get_tail_tree, TAIL_GN)
        gn_input(o, ROOTED, o.get("hc_tube") in (None, "COIL") and not gn_input(o, "马尾 Ponytail"))   # 发包的起点以前悬在头皮上方
        return
    if mod.node_group.name in ("HC_Tail_v7", "HC_Tail_v8"):   # 只换节点组，参数照搬；扎口按原来根部的粗细，太粗的收到 1.8 厘米
        _swap_gn(o, get_tail_tree, TAIL_GN)
        gn_input(o, TAIL_TIE[0], max(0.006, min(0.018, gn_input(o, "粗细 Radius") * (1.0 - gn_input(o, "根部收紧 Tie Pinch")))))
        return
    if mod.node_group.name in ("HC_Tail_v3", "HC_Tail_v4", "HC_Tail_v5", "HC_Tail_v6"):   # 参数照搬，补上每个点的厚度记录线
        _swap_gn(o, get_tail_tree, TAIL_GN)
        o.data["hc_shape_line"] = 1
        write_spine(o.data, read_spine(o))
        return
    try:
        braid = bool(gn_input(o, "辫子 Braid"))
    except KeyError:
        braid = False
    _swap_gn(o, get_tail_tree, TAIL_GN)
    mode = "PONYTAIL" if braid else "BUN"
    for k, val in TAIL_DEFAULTS[mode].items():
        gn_input(o, k, val)
    S = read_spine(o)
    if mode == "BUN" and len(S) <= 2:
        G = o.matrix_world @ S[0]["co"]
        n = (o.matrix_world.to_3x3() @ (S[-1]["co"] - S[0]["co"])) if len(S) > 1 else Vector((0, 1, 0))
        Mi = o.matrix_world.inverted()
        write_spine(o.data, [dict(co=Mi @ p, hl=None, hr=None, r=1.0, t=0.0, man=False, att=None)
                             for p in bun_coil(G, n)])
    o.data["hc_shape_line"] = 1
    write_spine(o.data, read_spine(o))


def _upgrade_base(o):
    """旧版底座换成新版：参数照搬，补上身体（防穿模用）"""
    mod = next((m for m in o.modifiers if m.type == "NODES" and m.node_group), None)
    if mod is None or mod.node_group.name == BASE_GN:
        return
    old_ver = mod.node_group.name
    _swap_gn(o, get_base_tree, BASE_GN)
    if "hc_loop" in o and (o.data.attributes.get("hc_pw") is None or o.get("hc_flow_ver") != 2):   # v7：发流也记在点上；v8：汇合点往发尾根部收
        try:
            refresh_flow(o)
        except (KeyError, ValueError, ReferenceError) as e:
            print("HG Hair Cards: flow", o.name, e)
    if old_ver in ("HC_Base_v3", "HC_Base_v4", "HC_Base_v5") and abs(gn_input(o, "中缝宽度 Parting Width") - 0.002) < 1e-5:   # 没调过的：换成新的、更细的默认值
        gn_input(o, "中缝宽度 Parting Width", PART_WIDTH)
    body = o.get("hc_body")
    if not _alive(body):
        arm = o.parent if o.parent and o.parent.type == "ARMATURE" else None
        body = next((x for x in bpy.data.objects if x.type == "MESH" and arm and x.find_armature() == arm), None)
    if body is not None:
        o["hc_body"] = body
        gn_input(o, "身体 Body", body)


def upgrade_all():
    with _TwinHold():
        return _upgrade_all()


def _upgrade_all():
    """打开旧文件 / 启用插件时：把旧版底座、发尾、头发材质都换成当前版本。
    旧版材质读的属性太多，在新版 Blender 里会显示粉紫色，这里自动修好"""
    for o in list(bpy.data.objects):
        try:
            kind = hair_kind(o)
            if kind == "base":
                _upgrade_base(o)
                t = o.get("hc_tail")
                if _alive(t) and t.get("hc_set") is None:   # 主发尾也记着自己属于哪组（Shift+D 复制出来的就自动算这组的 tube）
                    t["hc_set"] = o
            elif kind == "tail":
                _upgrade_tail(o)
                len_note(o)
        except Exception as e:   # 一个物体出错不要影响其他的
            print("HG Hair Cards: upgrade failed for", o.name, e)
    for a, b in _twin_pairs(bpy.context.scene):   # 左右两边卷的方向要相反
        for x, y in _twin_parts(a, b):
            if hair_kind(x) == "tail" and gn_input(x, "左右翻转 Flip Side") == gn_input(y, "左右翻转 Flip Side"):
                gn_input(y, "左右翻转 Flip Side", -gn_input(x, "左右翻转 Flip Side"))
    try:
        _mark_partings()
    except Exception as e:
        print("HG Hair Cards: partings", e)
    for m in list(bpy.data.materials):
        try:
            if m.get("hc_kind") == "hair":
                upgrade_hair_material(m)
        except Exception as e:
            print("HG Hair Cards: material upgrade failed for", m.name, e)


@persistent   # 没有这个标记，打开别的文件时 Blender 会把它去掉，旧文件就不会自动升级
def _hc_load_post(*_):
    _stop_tools()   # 换文件时还开着的工具 / 导出：状态清掉，不然按钮会一直是灰的
    upgrade_all()
    guide_upgrade()
    for body in {o.get("hc_body") for o in bpy.data.objects if o.get("hc_tube") == "CLUMP"} - {None}:
        restack(body)


def _hc_startup():
    upgrade_all()
    guide_upgrade()
    return None


def base_flow(base, G_world):
    """底座的发流 UV：横向 = 沿发际线的位置（0~1），纵向 = 从发际线（0）到汇合点（1）。
    方法：从汇合点看过去，每个点落在发际线的哪个角度上，就是它属于哪一缕；离汇合点越近 v 越大"""
    me = base.data
    M = base.matrix_world
    G = M.inverted() @ G_world
    loop = [Vector(p) for p in base["hc_loop"]]
    n = len(loop)
    cen = sum(loop, Vector()) / n
    axis = (cen - G)
    if axis.length < 1e-9:
        axis = Vector((0, 0, 1))
    axis.normalize()
    ref = (loop[0] - G) - axis * (loop[0] - G).dot(axis)
    ref = ref.normalized() if ref.length > 1e-9 else axis.orthogonal().normalized()
    ref2 = axis.cross(ref)
    ang = lambda p: math.atan2((p - G).dot(ref2), (p - G).dot(ref))
    seg = [(loop[(k + 1) % n] - loop[k]).length for k in range(n)]
    tot = sum(seg) or 1.0
    s = [0.0]
    for k in range(n - 1):
        s.append(s[-1] + seg[k])
    A = [ang(p) for p in loop]

    def on_loop(theta, near):
        """每个点（角度 theta、位置 near）对应发际线上的哪里（沿线比例）。发际线弯回来（耳朵）时同一个角度会对上好几段，
        取离这个点最近的那段（以前取第一段，结果和发际线往哪边绕有关，左右两边不一样）"""
        LP, S0, SG = np.array([tuple(p) for p in loop]), np.array(s), np.array(seg)
        A0, dL = np.array(A), np.roll(LP, -1, 0) - LP
        turn = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
        D = turn(np.roll(A0, -1) - A0)
        out = np.empty(len(theta))
        for i in range(0, len(theta), 2000):   # 分批，内存不会一下用太多
            g_ = turn(theta[i:i + 2000, None] - A0[None])
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(np.abs(D) > 1e-9, g_ / D, -1.0)
            hit = (t >= 0.0) & (t <= 1.0)
            q = LP[None] + dL[None] * np.where(hit, t, 0.0)[..., None]
            dist = np.where(hit, np.linalg.norm(q - near[i:i + 2000, None], axis=2), np.inf)
            k, r = dist.argmin(1), np.arange(len(dist))
            miss = np.abs(g_).argmin(1)   # 一段都没对上：角度最近的那个点
            out[i:i + 2000] = np.where(hit.any(1), (S0[k] + SG[k] * t[r, k]) / tot, S0[miss] / tot)
        return out

    import heapq
    import numpy as np
    nv = len(me.vertices)
    P = [v.co.copy() for v in me.vertices]
    E = np.array([e.vertices[:] for e in me.edges], dtype=np.int64)
    edge_at = me.attributes.get("hc_edge")
    dE = np.zeros(nv)
    if edge_at:
        edge_at.data.foreach_get("value", dE)
    fixed = dE <= 1e-9   # 发际线上的点：不动

    # 1. 先按“从汇合点看过去的角度”给每个点一个沿发际线的位置（只当初始值）
    ang0 = 2 * math.pi * on_loop(np.array([ang(p) for p in P]), np.array([tuple(p) for p in P]))
    # 发际线上的点：直接用它在发际线上的真实位置（按长度）。从汇合点看过去，耳朵那段弯回来的发际线角度会重叠，
    # 按角度找会把整段挤到同一个位置上，那里的发丝就拧成一团
    LP = np.array([tuple(p) for p in loop])
    for i in np.nonzero(fixed)[0] if edge_at else ():
        k = int(np.argmin(np.sum((LP - np.array(P[i])) ** 2, axis=1)))
        ang0[i] = 2 * math.pi * s[k] / tot
    # 2. 再在底座上把它抹平（发际线上的点不动）。
    #    发丝的走向 = 绕汇合点的角度 + 一个处处连续的修正量，只抹修正量：发丝一定收在汇合点上。
    #    （以前直接抹方向的 cos/sin，收拢的地方会自己漂到整块头发的中间，马尾越靠边、和根部差得越远）
    deg = np.bincount(E.ravel(), minlength=nv).astype(float)
    deg[deg == 0] = 1

    def nmean(x):
        acc = np.zeros(nv)
        np.add.at(acc, E[:, 0], x[E[:, 1]])
        np.add.at(acc, E[:, 1], x[E[:, 0]])
        return acc / deg
    turn = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    g0 = min(range(nv), key=lambda i: (P[i] - G).length)
    Q = np.array([tuple(p) for p in P])
    sL = 2 * math.pi * np.array(s) / tot
    aB = np.zeros(nv)
    fix = np.where(fixed)[0] if edge_at else np.zeros(0, int)
    aB[fix] = sL[[int(np.argmin(np.sum((LP - Q[i]) ** 2, axis=1))) for i in fix]]

    # 两点之间拉得多紧按面的形状算（余切权重）：网格被涂抹拉开、挤密的地方，发流也不会折
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    pair, cot = [], []
    for k in range(3):
        i, j, o_ = tri[:, k], tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]
        x, y = Q[i] - Q[o_], Q[j] - Q[o_]
        cot.append((x * y).sum(1) / np.maximum(np.linalg.norm(np.cross(x, y), axis=1), 1e-12))
        pair.append(np.sort(np.stack([i, j], 1), axis=1))
    EW, inv = np.unique(np.concatenate(pair), axis=0, return_inverse=True)
    cw = np.bincount(inv.ravel(), np.clip(np.concatenate(cot), -30.0, 30.0)) * 0.5
    pos = np.maximum(cw, 0.05)   # 摊平时要全是正的，才不会翻面；抹平走向用原来的（可以是负的），才和网格怎么斜没关系

    def relax(ea, eb, w, val, free, cw, mass=0.0, goal=0.0):
        """解到最平顺：每个自由点 = 旁边点（扣掉两点之间应有的差 w）的加权平均；不自由的点固定在 val。
        mass > 0：同时靠近 goal，越大越靠近"""
        dg = np.bincount(ea, cw, nv) + np.bincount(eb, cw, nv) + mass
        free = free & (np.bincount(ea, minlength=nv) + np.bincount(eb, minlength=nv) > 0)
        lap = lambda x: np.where(free, dg * x - np.bincount(ea, cw * x[eb], nv) - np.bincount(eb, cw * x[ea], nv), 0.0)
        x = np.zeros(nv)
        r = np.where(free, np.bincount(ea, cw * w, nv) - np.bincount(eb, cw * w, nv) + mass * goal, 0.0) - lap(np.where(free, 0.0, val))
        r = np.where(free, r, 0.0)
        p_ = r.copy()
        rr = float(r @ r)
        r0 = max(rr, 1e-30)
        for _ in range(4000):
            if rr < 1e-16 * r0 or rr < 1e-20:
                break
            Ap = lap(p_)
            al = rr / max(float(p_ @ Ap), 1e-30)
            x += al * p_
            r -= al * Ap
            rn = float(r @ r)
            p_ = r + (rn / rr) * p_
            rr = rn
        return np.where(free, x, val)
    # 先把整块底座摊平成一个圆（发际线 = 圆周），在圆里绕着汇合点量角度：不管头发多大一块、汇合点多靠边，都正好绕一圈
    ea, eb = EW[:, 0], EW[:, 1]
    none = np.zeros(len(EW))
    Z = np.stack([relax(ea, eb, none, f(aB), ~fixed, pos) for f in (np.cos, np.sin)], 1)
    if fixed[g0]:   # 汇合点正好在边上：往里挪到旁边的点
        Q_in = np.where(fixed[:, None], np.inf, Q)
        g0 = int(np.argmin(np.linalg.norm(Q_in - np.array(G), axis=1)))
    a0 = np.arctan2(Z[:, 1] - Z[g0, 1], Z[:, 0] - Z[g0, 0])
    aL = np.arctan2(np.sin(sL) - Z[g0, 1], np.cos(sL) - Z[g0, 0])
    fL = np.unwrap(turn(sL - aL))   # 发际线上的修正量：沿线连续
    f0 = np.zeros(nv)
    f0[fix] = np.interp(aB[fix], sL, fL)
    ok = (ea != g0) & (eb != g0)   # 汇合点自己没有角度
    ea, eb, cw = ea[ok], eb[ok], cw[ok]
    free = ~fixed
    fh = relax(ea, eb, turn(a0[eb] - a0[ea]), f0, free, cw)
    # 按“平顺度”和“直直对着汇合点”的那套混合
    sm = float(getattr(base, "hc_flow_smooth", 0.5))
    if sm < 1.0:
        f1 = fh + turn(ang0 - a0 - fh)
        size = np.linalg.norm(np.cross(Q[tri[:, 1]] - Q[tri[:, 0]], Q[tri[:, 2]] - Q[tri[:, 0]]), axis=1) / 6.0
        hold = np.bincount(tri.ravel(), np.repeat(size, 3), nv) / 0.03 ** 2   # 3 厘米以内的起伏抹掉，更大的走向留着
        f1 = relax(ea, eb, turn(a0[eb] - a0[ea]), f0, free, cw, hold, f1)
        fh = f1 * (1 - sm) + fh * sm
    # 备用的一套：全用正的权重，线会跟着网格弯一点，但一定不翻折
    safe = relax(ea, eb, turn(a0[eb] - a0[ea]), f0, free, np.maximum(cw, 0.05))
    U = ((a0 + fh) / (2 * math.pi)) % 1.0

    # 3. 纵向：沿着网格走，离发际线多远 / (离发际线 + 离汇合点)：发际线 0，汇合点 1，中间均匀
    nb = defaultdict(list)
    for a, b in E:
        d = (P[a] - P[b]).length
        nb[a].append((b, d))
        nb[b].append((a, d))
    dG = {g0: (P[g0] - G).length}
    heap = [(dG[g0], g0)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dG.get(i, 1e9):
            continue
        for j, w in nb[i]:
            if d + w < dG.get(j, 1e9):
                dG[j] = d + w
                heapq.heappush(heap, (d + w, j))
    dGa = np.array([dG.get(i, 1e9) for i in range(nv)])
    V = dE / np.maximum(dE + dGa, 1e-9)
    for _ in range(20):
        V = np.where(fixed, 0.0, nmean(V))
        V[g0] = 1.0
    V = np.clip(V / max(V.max(), 1e-9), 0.0, 1.0)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    mix = np.zeros(nv)   # 网格特别歪的地方偶尔会翻折（取线会断）：那几处慢慢换成备用的
    for _ in range(20):
        bad = flow_flips(U, V, tri, g0)
        if not bad.any():
            break
        mix[tri[bad].ravel()] = 1.0
        mix = np.maximum(mix, nmean(mix) * 0.6)
        U = ((a0 + fh * (1 - mix) + safe * mix) / (2 * math.pi)) % 1.0
    U = (U + flow_shift(base, U, V, np.array([tuple(p) for p in P]), tri, E)) % 1.0
    if me.attributes.get("hc_dir") is None:
        write_dir(base)
    pole_attrs(base, G, g0, dGa)
    du = _attr_get(me, "hc_du")
    if du is not None:   # 梳过的
        U = (U + du) % 1.0
    write_flow_uv(me, U, V)
    base["hc_flow_ver"] = 2
    base["hc_flow_old"] = False
    base["hc_gl"] = list(G)   # 这次按哪里算的（底座自己的坐标）
    me.update()


POLE_R = 0.12   # 离汇合点多远开始往里收（米）：范围大、收得慢，看不出凹坑


def pole_attrs(base, G, g0, dist):
    """头壳在汇合点附近怎么收：高度降到发尾根部那么高（不然发尾根部埋在头壳里，露出来的地方和发流中心对不上），
    最中间那个点再横着挪到发尾根部里面。dist：每个点沿网格离汇合点多远"""
    import numpy as np
    me, M = base.data, base.matrix_world
    n = len(me.vertices)
    N = np.empty(n * 3, np.float32)
    me.vertex_normals.foreach_get("vector", N)
    N = N.reshape(-1, 3).astype(np.float64)
    d = np.clip(dist - dist.min(), 0.0, 1.0) * M.median_scale
    smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    t, T = base.get("hc_tail"), G
    if _alive(t) and t.type == "CURVE" and len(t.data.splines) and t.data.splines[0].type == "BEZIER":
        D = bezier_dense(_spine_auto(t))   # 收到根部往里约 6 毫米的地方：发流的中心正好被发尾盖住
        run, last = 0.0, D[0][0]
        for q, *_ in D[1:]:
            run += (t.matrix_world.to_3x3() @ (q - last)).length
            last = q
            if run > 0.006:
                break
        try:
            pony = bool(gn_input(t, "马尾 Ponytail"))
        except KeyError:
            pony = False
        T = M.inverted() @ (t.matrix_world @ (D[0][0] if pony else last))   # 马尾从头皮垂直长出来，中心就在第一个点
    nn = Vector(N[g0])
    v = T - me.vertices[g0].co
    s = 1.0 / max(M.median_scale, 1e-9)
    h = min(max((G - me.vertices[g0].co).dot(nn), 0.003 * s), 0.008 * s)
    side = v - nn * v.dot(nn)
    if side.length > 0.012 * s:
        side = side.normalized() * 0.012 * s
    _attr_set(me, "hc_pole", N * h + np.array(side)[None] * (1.0 - smooth(d / 0.03))[:, None], 3)
    _attr_set(me, "hc_pw", np.clip(1.0 - d / POLE_R, 0, 1) ** 2)   # 外圈平滑接上，越近收得越直


def write_flow_uv(me, U, V):
    """每个点的发流 (u, v) → 网格的 UV 和点属性"""
    import numpy as np
    nl = len(me.loops)
    LV = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", LV)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    cnt = np.diff(np.append(ls, nl))
    lu, lv = U[LV].copy(), V[LV]
    # 接缝：一个面跨过 u = 0/1 的地方，把小的那边加 1（不然这个面上贴图会挤成一团）
    wide = np.repeat(np.maximum.reduceat(lu, ls) - np.minimum.reduceat(lu, ls) > 0.5, cnt)
    lu[wide & (lu < 0.5)] += 1.0
    # 汇合点：一圈面都连到这一个点。它在 UV 里只有一个位置的话，这一圈面在 UV 里会叠在一起，
    # 贴图和真发丝在这里都找不到位置。每个面里汇合点的 u 改成这个面另外几个角的平均（UV 里变成一排不重叠的尖齿）
    gl = LV == int(np.argmax(V))
    oth = np.add.reduceat(np.where(gl, 0.0, lu), ls) / np.maximum(np.add.reduceat((~gl).astype(float), ls), 1)
    lu = np.where(gl, np.repeat(oth, cnt), lu)
    uvl = me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.stack([lu, lv], 1).astype("f").ravel())
    _attr_set(me, "hc_flow_v", V)
    _attr_set(me, "hc_flow_u", U)


def refresh_flow(base):
    """按现在的发尾 / 汇合点重新算这个底座的发流"""
    t = base.get("hc_tail")
    G = tail_gather(t) if _alive(t) else Vector(base["hc_gather"]) if "hc_gather" in base \
        else base.matrix_world.translation.copy()
    base_flow(base, G)
    if _alive(t):
        base["hc_gather"] = list(G)


@persistent
def _tail_follow(scene, depsgraph):
    """用 G / R / S 直接挪了主发尾（没走“拖发尾”工具）：底座的发流也跟过去"""
    if _undo_busy[0] or _adjust is not None or _brush is not None or _twin_busy[0]:
        return
    for u in depsgraph.updates:
        if not isinstance(u.id, bpy.types.Object) or not u.is_updated_transform:
            continue
        t = u.id.original
        if hair_kind(t) != "tail" or t.type != "CURVE":
            continue
        b = main_base(t)
        if b is None or "hc_gl" not in b:
            continue
        if (b.matrix_world.inverted_safe() @ tail_gather(t) - Vector(b["hc_gl"])).length > 0.0003:   # 和底座的相对位置变了（摆姿势不算）
            _param_queue(b, "FLOW")


def tail_gather(tail):
    """发尾的第一个点（世界坐标）= 底座发流的汇合点"""
    return tail.matrix_world @ tail.data.splines[0].bezier_points[0].co


def refresh_bases_for(tail):
    for o in bpy.data.objects:
        if hair_kind(o) == "base" and o.get("hc_tail") == tail:
            G = tail_gather(tail)
            base_flow(o, G)
            o["hc_gather"] = list(G)   # 以后改线、换发尾都从现在的位置算
            o.update_tag()


def sync_flow(tail):
    """发尾挪过：这边和对称那边的底座，发流都重新算"""
    t = twin_of(tail)
    if t is not None:
        _twin_sync()
        bpy.context.view_layer.update()
        refresh_bases_for(t)
    refresh_bases_for(tail)


def main_base(o):
    """o 是某组底座的主发尾（第一个点 = 汇合点）：返回那个底座，否则 None"""
    b = base_of_tube(o)
    return b if b is not None and b.get("hc_tail") == o else None


class _TailMove:
    """拖主发尾的第一个点：整个发尾（连同这组的其他 tube）贴着头皮挪，方向跟着头皮转；不会挪出底座"""

    def __init__(self, tail, base, bvh):
        at, me, M = base.data.attributes.get("hc_edge"), base.data, base.matrix_world
        ed = [x.value for x in at.data] if at else [1.0] * len(me.vertices)
        lim = min(0.008, 0.3 * max(ed))   # 离发际线太近，发流没地方收
        co = [M @ v.co for v in me.vertices]
        F = [p.vertices[:] for p in me.polygons]
        self.area = BVHTree.FromPolygons(co, [f for f in F if min(ed[i] for i in f) >= lim] or F)
        self.bvh, self.g0 = bvh, tail_gather(tail)
        loc, self.n0, _, _ = bvh.find_nearest(self.g0)
        self.h = (self.g0 - loc).dot(self.n0)
        self.upright = _set_mode(base) != "BUN"   # 马尾、蝴蝶结：只绕竖直方向转，还是往下垂、正着；发包：完全跟着头皮
        self.mats = [(o, o.matrix_world.copy()) for o in tubes_of(base)]

    def to(self, origin, d, w):
        """origin、d：鼠标射线；w：没指到底座上时，用离它最近的地方"""
        p = self.area.ray_cast(origin, d)[0]
        p = p if p is not None else self.area.find_nearest(w)[0]
        loc, n, _, _ = self.bvh.find_nearest(p)
        a, b_ = self.n0.copy(), n.copy()
        if self.upright:
            a.z = b_.z = 0.0
        Q = a.rotation_difference(b_).to_matrix().to_4x4() if a.length > 0.2 and b_.length > 0.2 else Matrix.Identity(4)
        X = Matrix.Translation(loc + n * self.h) @ Q @ Matrix.Translation(-self.g0)
        for o, M in self.mats:
            o.matrix_world = X @ M


def _new_base(context, body, co, nr, fverts, loop, name="HairBase"):
    """用一块头皮（世界坐标的点、面）和它外边的一圈点做一个底座物体。
    返回 (底座, 用到的点, 中心, 材质, 骨架, 骨头)；汇合点和发流由调用的地方接着做"""
    st = S(context)
    used = sorted({i for f in fverts for i in f})
    remap = {i: k for k, i in enumerate(used)}
    cen = sum((co[i] for i in used), Vector()) / len(used)
    me = bpy.data.meshes.new(name)
    me.from_pydata([co[i] - cen for i in used], [], [[remap[i] for i in f] for f in fverts])
    me.update()
    base = bpy.data.objects.new(name, me)
    hair_collection(context).objects.link(base)
    base.location = cen
    base["hc_kind"] = "base"
    base["hc_loop"] = [list(co[i] - cen) for i in loop]
    dist = edge_distance(co, fverts, loop)
    at = me.attributes.new("hc_edge", "FLOAT", "POINT")
    at.data.foreach_set("value", [dist.get(i, 0.0) for i in used])
    perim = sum((co[a] - co[c]).length for a, c in zip(loop, loop[1:] + loop[:1]))
    at = me.attributes.new("hc_perim", "FLOAT", "POINT")
    at.data.foreach_set("value", [perim] * len(used))
    mod = base.modifiers.new("HairBase", "NODES")
    mod.node_group = get_base_tree()
    base["hc_body"] = body
    gn_input(base, "身体 Body", body)
    mat = shared_hair_material(st.color, st.gloss)
    gn_input(base, "材质 Material", mat)
    gn_input(base, "随机种子 Seed", float(random.randint(0, 9999)))
    arm = body.find_armature()
    bone = find_head_bone(arm)
    if arm and bone:
        base.parent, base.parent_type, base.parent_bone = arm, "BONE", bone
        context.view_layer.update()
        base.matrix_world = Matrix.Translation(cen)
    context.view_layer.update()   # 头模没有骨架时也要：接着算发流要用底座现在的位置
    return base, used, cen, mat, arm, bone


class HC_OT_make_base(bpy.types.Operator):
    """选一圈闭合的边（比如发际线）：圈里面的头皮变成一层头发底座，发流汇到后面，再加一个发包或辫子"""
    bl_idname = "hc.make_base"
    bl_label = "生成底座 Make Hair Base"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def execute(self, context):
        st = S(context)
        body = context.edit_object
        bm = bmesh.from_edit_mesh(body.data)
        bm.faces.ensure_lookup_table()
        edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select]
        loops = [c for c in _chains(edges) if len(c) > 3 and c[0] == c[-1]]
        if not loops:
            self.report({"WARNING"}, "请选一圈闭合的边（Alt+点击可以选一整圈）Select a closed edge loop")
            return {"CANCELLED"}
        loop = max(loops, key=len)[:-1]
        wall = {frozenset(p) for p in zip(loop, loop[1:] + loop[:1])}
        # 圈的两边各长一片面
        regions = []
        e0 = next(e for e in bm.edges if frozenset((e.verts[0].index, e.verts[1].index)) in wall)
        for seed in e0.link_faces:
            reg, stack = {seed}, [seed]
            while stack:
                for e in stack.pop().edges:
                    if frozenset((e.verts[0].index, e.verts[1].index)) in wall:
                        continue
                    for f in e.link_faces:
                        if f not in reg:
                            reg.add(f)
                            stack.append(f)
            regions.append(reg)
        # 头发那一边：包含头顶最高点的那片（比“小的那片”可靠：头发区域可能比半个头还大）
        mw = body.matrix_world
        faces = max(regions, key=lambda reg: max((mw @ v.co).z for f in reg for v in f.verts))
        fverts = [[v.index for v in f.verts] for f in faces]
        st.body = body
        bpy.ops.object.mode_set(mode="OBJECT")
        co, nr, polys = _world_vertex_data(body, context)
        bvh = BVHTree.FromPolygons(co, polys)
        base, used, cen, mat, arm, bone = _new_base(context, body, co, nr, fverts, loop)
        # 汇合点：底座里最靠后的地方（发包偏上，马尾偏中）
        fwd = (body.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized()
        down = Vector((0, 0, -1))
        want = -fwd + (down * 0.2 if st.tail == "PONYTAIL" else -down * 0.3)
        gi = max(used, key=lambda i: (co[i] - cen).dot(want))
        G = co[gi] + nr[gi] * 0.004
        made = [base]
        if st.tail == "BOW":
            made += [_set_add_tail(context, base, body, co[gi], nr[gi], "BOW", mat, bvh, arm, bone)] + extra_tubes(base)
        elif st.tail != "NONE":
            tail = make_tail(context, body, G, nr[gi], st.tail, mat, bvh, arm, bone)
            base["hc_tail"], tail["hc_set"] = tail, base
            made.append(tail)
            base_flow(base, tail_gather(tail))
        else:
            base_flow(base, G)
            base["hc_gather"] = list(G)
        st.last_batch = "|".join(o.name for o in made if hair_kind(o) == "tail")
        for o in context.selected_objects:
            o.select_set(False)
        base.select_set(True)
        context.view_layer.objects.active = base
        self.report({"INFO"}, "底座做好了；点“调整”可以拖发尾 Base made; Adjust to move the tail")
        return {"FINISHED"}


def bun_coil(G, n, Rb=0.04, r=0.014, turns=1.6, k=12, side=1):
    """发包默认的形状：从汇合点（中心）往外盘的螺旋，中间高、外圈低，贴着头"""
    n = n.normalized()
    e1 = n.cross(Vector((0, 0, 1)))
    if e1.length < 1e-3:
        e1 = n.cross(Vector((1, 0, 0)))
    e1.normalize()
    e2 = n.cross(e1).normalized()
    e1 = e1 * side   # side = -1：反着盘（左右对称的两个发包，盘的方向也对称）
    pts = []
    for i in range(k):
        t = i / (k - 1)
        th = t * 2 * math.pi * turns
        rho = Rb * (0.12 + 0.88 * t)
        h = r * (1.8 - 0.9 * t)
        pts.append(G + n * h + (e1 * math.cos(th) + e2 * math.sin(th)) * rho)
    return pts


TAIL_DEFAULTS = {   # 新建时的参数
    "BUN": {ROOTED: True, "底色填充 Base Fill": 0.0, "马尾 Ponytail": False, "粗细 Radius": 0.014, "截面扁平 Flatten": 0.75, "发丝拧转 Strand Twist": 2.0,
            "根部收紧 Tie Pinch": 0.0, "尾部收窄 Tip Taper": 0.3, "尾部散开 Tip Flare": 0.0, "尾部范围 Tip Length": 0.15},
    "PONYTAIL": {ROOTED: False, "底色填充 Base Fill": 0.0, "马尾 Ponytail": True, "粗细 Radius": 0.02, "截面扁平 Flatten": 0.8, "发丝拧转 Strand Twist": 0.3,
                 "根部收紧 Tie Pinch": 0.35, "尾部收窄 Tip Taper": 0.3, "尾部散开 Tip Flare": 0.35,
                 "尾部范围 Tip Length": 0.3},
}


def make_tail(context, body, G, n, mode, mat, bvh, arm, bone, size=1.0, side=1, name="HairTail"):
    """发尾曲线：发包 = 从汇合点盘出去的螺旋；马尾 = 从汇合点贴着后脑往下垂"""
    if mode == "PONYTAIL":
        d = Vector((0, 0, -1)) - n * Vector((0, 0, -1)).dot(n)
        d = d.normalized() if d.length > 1e-6 else Vector((0, 0, -1))
        pts = follow_surface(bvh, G, d, 0.30, 6, gap=0.02)
    else:
        pts = bun_coil(G, n, Rb=0.04 * size, r=0.014 * size, side=side)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu["hc_shape_line"] = 1
    write_spine(cu, [dict(co=p - G, hl=None, hr=None, r=1.0, t=0.0, man=False, att=None) for p in pts])
    tail = bpy.data.objects.new(name, cu)
    hair_collection(context).objects.link(tail)
    tail.location = G
    tail["hc_kind"] = "tail"
    mod = tail.modifiers.new("HairTail", "NODES")
    mod.node_group = get_tail_tree()
    for k, val in TAIL_DEFAULTS[mode].items():
        gn_input(tail, k, val)
    if size != 1.0:
        gn_input(tail, "粗细 Radius", TAIL_DEFAULTS[mode]["粗细 Radius"] * size)
    if side < 0:
        gn_input(tail, "发丝拧转 Strand Twist", -TAIL_DEFAULTS[mode]["发丝拧转 Strand Twist"])
    gn_input(tail, "身体 Body", body)
    gn_input(tail, "材质 Material", mat)
    gn_input(tail, "随机种子 Seed", float(random.randint(0, 9999)))
    if arm and bone:
        tail.parent, tail.parent_type, tail.parent_bone = arm, "BONE", bone
        context.view_layer.update()
        tail.matrix_world = Matrix.Translation(G)
    context.view_layer.update()
    len_note(tail)
    return tail


# ---------------------------------------------------------------------------
# Pen 画圈 → 底座 + 发包 / 马尾
# 用立体 pen 在头皮上画线（用法、编辑方式和 Surface Pen 一样：单击直线点、拖动曲线点、拖点移动、双击切换 / 加点、右键菜单）。
# 每个闭合的圈生成一组：底座 + 发尾；一个头上可以有很多组。
#   · 从圈上一点画一条线到圈上另一点：把这个圈分成两组（比如中分）
#   · 开着对称：只画一边，另一边自动有；只画半圈、两头停在中线上，自动对称成一整圈
# 线一直留着：回去改了线，已经生成的底座跟着变，发尾和调过的参数不动。
# 底座网格的边缘正好落在画的线上，和头模的布线无关
# ---------------------------------------------------------------------------
PEN_KEY = "hc_pen"            # 线物体上存的控制点（JSON）
CORNER, SMOOTH = 0, 1
PX_POINT, PX_HANDLE, PX_SEG = 10, 9, 7
PEN_STEP = 0.003              # 线上每隔多远一个点（米）
P_ORANGE, P_DIM, P_WHITE = (1, .55, .1, 1), (1, .55, .1, .25), (1, 1, 1, 1)
P_BLUE, P_DARK, P_MIR = (.4, .8, 1, 1), (.1, .1, .1, 1), (.4, .8, 1, .55)
PEN_HELP_DRAW = ("单击：直线点 ｜ 按住拖：曲线点 ｜ 拖已有的点：移动 ｜ 点第一个点：闭合成圈 ｜ 点别的线：从那里接 ｜ "
                 "双击点：直线/曲线 ｜ 双击线：加点 ｜ 右键：菜单 ｜ 退格：删上一个点 ｜ Enter：结束这条 ｜ Ctrl+Z：撤回，加 Shift：重做 ｜ Esc：退出")
PEN_HELP_CIRCLE = "在头皮上按住拖 = 从中心画一个圆 ｜ 右键：菜单 ｜ Ctrl+Z：撤回，加 Shift：重做 ｜ Esc：退出"
PEN_HELP_EDIT = ("点线：选整条 ｜ 点 / Shift+点：选点 ｜ 拖：移动 ｜ 空处拖：框选 ｜ 拖蓝色手柄：改弧度 ｜ 双击点：直线/曲线 ｜ "
                 "双击线：加点 ｜ 右键：菜单 ｜ X：删 ｜ C：闭合/打开 ｜ A：全选 ｜ Ctrl+Z：撤回，加 Shift：重做 ｜ Esc / Enter：退出并更新底座")


def _pen_uid():
    return "%08x" % random.SystemRandom().randrange(1 << 32)


class _PenLine:
    """一条线：控制点（co 位置、hl / hr 两个手柄、kind 直线点 / 曲线点、j 连在一起的点的编号），坐标在头模自己的坐标里"""

    def __init__(self, pts=None, closed=False, uid=None, sym=True, skip=()):
        self.pts, self.closed, self.uid = pts or [], closed, uid or _pen_uid()
        self.sym = sym            # 这条线开不开左右对称（每条线自己的，改面板开关只影响以后画的）
        self.skip = set(skip)     # 手动删掉的那几组：再点生成也不会又冒出来

    def copy(self):
        return _PenLine([{k: (v.copy() if isinstance(v, Vector) else v) for k, v in p.items()} for p in self.pts],
                        self.closed, self.uid, self.sym, self.skip)

    def to_json(self):
        import json
        return json.dumps({"closed": self.closed, "uid": self.uid, "sym": self.sym, "skip": sorted(self.skip),
                           "pts": [[list(p["co"]), list(p["hl"]), list(p["hr"]), p["kind"], p["j"]] for p in self.pts]})

    @staticmethod
    def from_json(s):
        import json
        d = json.loads(s)
        return _PenLine([{"co": Vector(e[0]), "hl": Vector(e[1]), "hr": Vector(e[2]), "kind": e[3], "j": e[4]}
                         for e in d["pts"]], d["closed"], d.get("uid"), d.get("sym", True), d.get("skip", ()))

    def neighbours(self, i):
        n = len(self.pts)
        prev = self.pts[i - 1]["co"] if n > 1 and (i > 0 or self.closed) else None
        nxt = self.pts[(i + 1) % n]["co"] if n > 1 and (i < n - 1 or self.closed) else None
        return prev, nxt

    def handles(self, i):
        p = self.pts[i]
        if p["kind"] == SMOOTH:
            return p["hl"], p["hr"]
        prev, nxt = self.neighbours(i)
        co = p["co"]
        return (co + (prev - co) / 3 if prev is not None else co.copy(),
                co + (nxt - co) / 3 if nxt is not None else co.copy())

    def segments(self):
        n = len(self.pts)
        segs = [(i, i + 1) for i in range(n - 1)]
        if self.closed and n > 2:
            segs.append((n - 1, 0))
        return segs

    def ctrl(self, i, j):
        return self.pts[i]["co"], self.handles(i)[1], self.handles(j)[0], self.pts[j]["co"]

    def is_end(self, i):
        return not self.closed and len(self.pts) > 1 and i in (0, len(self.pts) - 1)


def _pen_point(co, j=-1):
    return {"co": co.copy(), "hl": co.copy(), "hr": co.copy(), "kind": CORNER, "j": j}


def _pen_snap(bvh, p, ref=None, reach=None):
    """最近的表面点。给了 ref（那里应该朝外的方向）时，不会贴到耳朵背面、内壁那种朝反方向的面上"""
    loc, nrm, _, dist = bvh.find_nearest(p)
    if loc is None:
        return p.copy(), Vector((0, 0, 1))
    if ref is None or nrm.dot(ref) >= 0.0:
        return loc, nrm
    ref = ref.normalized()
    far = reach if reach is not None else max(dist * 4.0, 1e-4)
    for d_, lim in ((ref, far), (-ref, max(dist * 2.0, 1e-4))):
        o, gone = p.copy(), 0.0
        for _ in range(16):
            hit, hn, _, d = bvh.ray_cast(o, d_, lim - gone)
            if hit is None:
                break
            if hn.dot(ref) > 0.0:
                return hit, hn
            gone += d + 1e-6
            if gone >= lim:
                break
            o = hit + d_ * 1e-6
    return loc, nrm


def _pen_tangent(h, co, n):
    d = h - co
    return co + d - n * d.dot(n)


def _pen_auto_handles(line, i, n):
    co = line.pts[i]["co"]
    prev, nxt = line.neighbours(i)
    if prev is not None and nxt is not None:
        d = nxt - prev
    elif nxt is not None:
        d = nxt - co
    elif prev is not None:
        d = co - prev
    else:
        d = n.orthogonal()
    d = d - n * d.dot(n)
    if d.length < 1e-12:
        d = n.orthogonal()
    d.normalize()
    lr = (nxt - co).length / 3 if nxt is not None else (co - prev).length / 3 if prev is not None else 0.01
    ll = (co - prev).length / 3 if prev is not None else lr
    line.pts[i]["hl"], line.pts[i]["hr"] = co - d * ll, co + d * lr


def _pen_sample(line, i, j, bvh, step):
    """一段线上的点：贴着表面，但不跟着表面的小坑洼抖"""
    from mathutils import geometry
    c = line.ctrl(i, j)
    L = (c[1] - c[0]).length + (c[2] - c[1]).length + (c[3] - c[2]).length
    n = max(4, min(400, int(L / step) + 1))
    curve = geometry.interpolate_bezier(*c, n + 1)
    n0, n1 = _pen_snap(bvh, c[0])[1], _pen_snap(bvh, c[3])[1]
    reach, last = L * 0.5 + step * 10, len(curve) - 1
    off = [_pen_snap(bvh, p, n0.lerp(n1, k / max(last, 1)), reach)[0] - p for k, p in enumerate(curve)]
    for _ in range(min(12, len(off) // 2)):
        off = [off[0]] + [(off[k - 1] + off[k] * 2 + off[k + 1]) * 0.25 for k in range(1, len(off) - 1)] + [off[-1]]
    return [p + d for p, d in zip(curve, off)]


def _pen_split(line, i, j, t, bvh):
    """在 i→j 这一段的 t 处加一个点，形状不变。返回新点的序号"""
    P0, P1, P2, P3 = line.ctrl(i, j)
    a, b, c = P0.lerp(P1, t), P1.lerp(P2, t), P2.lerp(P3, t)
    d, e = a.lerp(b, t), b.lerp(c, t)
    ref = _pen_snap(bvh, P0)[1].lerp(_pen_snap(bvh, P3)[1], t)
    co, n = _pen_snap(bvh, d.lerp(e, t), ref, (P3 - P0).length * 0.5 + 1e-4)
    smooth = line.pts[i]["kind"] == SMOOTH or line.pts[j]["kind"] == SMOOTH
    if line.pts[i]["kind"] == SMOOTH:
        line.pts[i]["hr"] = a
    if line.pts[j]["kind"] == SMOOTH:
        line.pts[j]["hl"] = c
    p = _pen_point(co)
    p["hl"], p["hr"], p["kind"] = _pen_tangent(d, co, n), _pen_tangent(e, co, n), SMOOTH if smooth else CORNER
    at = j if j != 0 else len(line.pts)
    line.pts.insert(at, p)
    return at


def _pen_lines(body):
    return sorted((o for o in body.children if o.get(PEN_KEY) is not None), key=lambda o: o.name) if body else []


class _PenDoc:
    """一个头上画的所有线"""

    def __init__(self, context, target):
        self.target = target
        self.bvh = BVHTree.FromObject(target, context.evaluated_depsgraph_get())
        self.step = PEN_STEP / max(target.matrix_world.median_scale, 1e-9)
        self.items, seen = [], set()      # {obj, line, segs}
        for ob in _pen_lines(target):
            line = _PenLine.from_json(ob[PEN_KEY])
            if line.uid in seen:          # 复制出来的线：换一个新编号
                line.uid = _pen_uid()
                for p in line.pts:
                    p["j"] = -1
                ob[PEN_KEY] = line.to_json()
            seen.add(line.uid)
            it = {"obj": ob, "line": line, "segs": []}
            self.resample(it)
            self.items.append(it)

    def resample(self, it, only=None):
        line, segs = it["line"], it["line"].segments()
        if only is None or len(it["segs"]) != len(segs):
            it["segs"] = [_pen_sample(line, i, j, self.bvh, self.step) for i, j in segs]
        else:
            # 直线点的手柄跟着邻居走：挪一个点，两边隔一段的也可能变
            for k, (i, j) in enumerate(segs):
                if i in only or j in only:
                    it["segs"][k] = _pen_sample(line, i, j, self.bvh, self.step)
        it["mir"] = None

    def add(self):
        self.items.append({"obj": None, "line": _PenLine(sym=bpy.context.scene.hc_settings.zone_sym), "segs": [], "mir": None})
        return len(self.items) - 1

    def poly(self, it):
        """整条线的点（闭合的不重复首点）"""
        if not it["segs"]:
            return [p["co"] for p in it["line"].pts]
        pts = list(it["segs"][0])
        for s in it["segs"][1:]:
            pts.extend(s[1:])
        if it["line"].closed and len(pts) > 2:
            pts.pop()
        return pts

    def mirror_line(self, it):
        """开着对称时，这条线在另一边的样子（画预览用）；跨中线的圈本身不对称出来"""
        if it.get("mir") is None:
            P, ms = self.poly(it), self.target.matrix_world.median_scale
            it["mir"] = []
            if len(P) > 2 and it["line"].sym and _pen_mirrors(P, it["line"].closed, ms):
                Q = [_pen_snap(self.bvh, Vector((-p.x, p.y, p.z)))[0] for p in P]
                it["mir"] = Q + Q[:1] if it["line"].closed else Q
        return it["mir"]

    def snapshot(self):
        return [(it["obj"], it["line"].copy()) for it in self.items]

    def restore(self, snap_):
        keep = {o.name for o, _ in snap_ if _alive(o)}
        for it in self.items:
            ob = it["obj"]
            if _alive(ob) and ob.name not in keep:
                _pen_remove(ob)
        self.items = [{"obj": o if _alive(o) else None, "line": l, "segs": []} for o, l in snap_]
        for it in self.items:
            self.resample(it)

    def commit(self):
        keep = []
        for it in self.items:
            line, ob = it["line"], it["obj"] if _alive(it["obj"]) else None
            it["obj"] = ob
            if len(line.pts) < 2:
                if ob is not None:
                    _pen_remove(ob)
                    it["obj"] = None
                if line.pts:
                    keep.append(it)
                continue
            if ob is None:
                cu = bpy.data.curves.new("HairPenLine", "CURVE")
                cu.dimensions = "3D"
                ob = it["obj"] = bpy.data.objects.new("HairPenLine", cu)
                hair_collection(bpy.context).objects.link(ob)
                ob.parent = self.target
                ob.matrix_parent_inverse = Matrix.Identity(4)
                ob.show_in_front, ob.hide_render = True, True
                if _pen_handlers:
                    ob.hide_set(True)
            cu = ob.data
            cu.splines.clear()
            P = self.poly(it)
            sp = cu.splines.new("POLY")
            sp.points.add(len(P) - 1)
            sp.points.foreach_set("co", [x for p in P for x in (p.x, p.y, p.z, 1.0)])
            sp.use_cyclic_u = line.closed
            ob[PEN_KEY] = line.to_json()
            ob.update_tag()
            keep.append(it)
        self.items = keep

    def partners(self, k, i):
        j = self.items[k]["line"].pts[i]["j"]
        if j < 0:
            return []
        return [(k2, i2) for k2, it in enumerate(self.items) for i2, p in enumerate(it["line"].pts)
                if p["j"] == j and (k2, i2) != (k, i)]

    def link(self, k1, i1, k2, i2):
        p1, p2 = self.items[k1]["line"].pts[i1], self.items[k2]["line"].pts[i2]
        top = max((p["j"] for it in self.items for p in it["line"].pts), default=-1)
        p1["j"] = p2["j"] = p2["j"] if p2["j"] >= 0 else p1["j"] if p1["j"] >= 0 else top + 1

    def set_co(self, k, i, co, nrm, moved):
        """挪一个点，和它连在一起的点一起走"""
        for kk, ii in [(k, i)] + self.partners(k, i):
            p = self.items[kk]["line"].pts[ii]
            delta = co - p["co"]
            p["co"] = co.copy()
            if p["kind"] == SMOOTH:
                p["hl"] = _pen_tangent(p["hl"] + delta, co, nrm)
                p["hr"] = _pen_tangent(p["hr"] + delta, co, nrm)
            moved.setdefault(kk, set()).add(ii)


def _pen_remove(ob):
    cu = ob.data
    bpy.data.objects.remove(ob)
    if cu is not None and cu.users == 0:
        bpy.data.curves.remove(cu)


def _pen_mirrors(P, closed, scale=1.0):
    """这条线开着对称时要不要在另一边也来一份：整个在一边的圈，或者两头都停在中线上的半圈"""
    xs = [p.x * scale for p in P]
    lo, hi = min(xs), max(xs)
    if closed:
        return lo > -0.008 or hi < 0.008
    return (abs(xs[0]) < 0.01 and abs(xs[-1]) < 0.01 and max(-lo, hi) > 0.02 and min(-lo, hi) < 0.01)


# ---- 画线工具的公共部分 -----------------------------------------------------
_pen_tool = None              # 正在用的工具（右键菜单要用）
_pen_handlers = set()
_PEN_NAV = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM",
            "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION"}


def _pen_redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


_pen_stale = False   # Blender 撤回过，工具手里的物体要重新找


@persistent
def _pen_undo_post(*_):
    """Blender 撤回 / 重做以后：线的显示和开关对上；工具开着的话，让它重新找回自己的线"""
    global _pen_stale
    if _pen_tool is not None:
        _pen_stale = True
    else:
        _pen_show_lines()
    _twin_after_undo()


def _pen_show_lines():
    """按“显示画的线”开关显示 / 隐藏所有线物体"""
    try:
        show = bpy.context.scene.hc_settings.pen_show
        for o in bpy.context.view_layer.objects:
            if o.get(PEN_KEY) is not None:
                o.hide_set(not show)
    except (AttributeError, RuntimeError, ReferenceError):
        pass


def _pen_clear():
    """收掉画在视图上的东西；工具结束、插件关掉时都要调用"""
    global _pen_tool
    _pen_tool = None
    for h in list(_pen_handlers):
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        except (ValueError, RuntimeError):
            pass
        _pen_handlers.discard(h)


class _PenBase:
    help_text = ""

    # ---- 视图
    def to2d(self, v):
        return view3d_utils.location_3d_to_region_2d(self.region, self.rv3d, self.doc.target.matrix_world @ v)

    def ray(self, mouse):
        o = view3d_utils.region_2d_to_origin_3d(self.region, self.rv3d, mouse)
        d = view3d_utils.region_2d_to_vector_3d(self.region, self.rv3d, mouse)
        inv = self.doc.target.matrix_world.inverted()
        return inv @ o, (inv.to_3x3() @ d).normalized()

    def view_key(self):
        return tuple(tuple(r) for r in self.rv3d.perspective_matrix)

    def visible(self, v):
        """这个点有没有被头挡住（底座、头发不算挡）"""
        key = self.view_key()
        if key != self._vkey:
            self._vkey, self._vis = key, {}
        ck = (round(v.x, 6), round(v.y, 6), round(v.z, 6))
        r = self._vis.get(ck)
        if r is None:
            s = self.to2d(v)
            r = False
            if s is not None:
                o, d = self.ray(s)
                hit, _, _, dist = self.doc.bvh.ray_cast(o, d)
                r = hit is None or dist >= (v - o).length - self.doc.step * 3
            self._vis[ck] = r
        return r

    def surface_hit(self, mouse):
        o, d = self.ray(mouse)
        loc, nrm, _, _ = self.doc.bvh.ray_cast(o, d)
        return loc, nrm

    def plane_hit(self, mouse, co, n):
        from mathutils import geometry
        o, d = self.ray(mouse)
        return geometry.intersect_line_plane(o, o + d, co, n)

    def follow(self, mouse, old):
        """鼠标下的表面点；鼠标滑到头外面时，沿切面滑过去再贴回来"""
        loc, nrm = self.surface_hit(mouse)
        if loc is not None:
            return loc, nrm
        n = _pen_snap(self.doc.bvh, old)[1]
        h = self.plane_hit(mouse, old, n)
        return _pen_snap(self.doc.bvh, h, n) if h is not None else (None, None)

    def normal_at(self, co):
        return _pen_snap(self.doc.bvh, co)[1]

    # ---- 点选
    def pick_point(self, mouse):
        m, best = Vector(mouse), None
        for k, it in enumerate(self.doc.items):
            for i, p in enumerate(it["line"].pts):
                s = self.to2d(p["co"])
                if s is None or (s - m).length > PX_POINT or not self.visible(p["co"]):
                    continue
                d = (s - m).length
                if best is None or d < best[0]:
                    best = (d, k, i)
        return best[1:] if best else None

    def pick_handle(self, mouse, sel):
        m = Vector(mouse)
        for k, i in sel:
            if k >= len(self.doc.items) or i >= len(self.doc.items[k]["line"].pts):
                continue
            p = self.doc.items[k]["line"].pts[i]
            if p["kind"] == SMOOTH:
                for side in ("hr", "hl"):
                    s = self.to2d(p[side])
                    if s is not None and (s - m).length <= PX_HANDLE:
                        return k, i, side
        return None

    def pick_segment(self, mouse, skip=None):
        from mathutils import geometry
        m = Vector(mouse)
        for k, it in enumerate(self.doc.items):
            if k == skip:
                continue
            for sk, (i, j) in enumerate(it["line"].segments()):
                seg = it["segs"][sk] if sk < len(it["segs"]) else []
                S2 = [self.to2d(p) for p in seg]
                for a in range(len(seg) - 1):
                    A, B = S2[a], S2[a + 1]
                    if A is None or B is None:
                        continue
                    f = min(max(geometry.intersect_point_line(m, A, B)[1], 0.0), 1.0) if (B - A).length > 1e-9 else 0.0
                    if (A.lerp(B, f) - m).length <= PX_SEG and self.visible(seg[a]):
                        return k, i, j, (a + f) / (len(seg) - 1)
        return None

    # ---- 撤回
    def moment(self):
        """现在的样子：所有线、选中的点、面板上的对称开关"""
        return self.doc.snapshot(), self.state(), bpy.context.scene.hc_settings.zone_sym

    def push(self):
        self.history.append(self.moment())
        del self.history[:-100]
        self.future.clear()

    def undo(self, redo=False, keep=True):
        """撤回 / 重做工具里的一步。keep=False：丢掉这一步，不留给重做"""
        src, dst = (self.future, self.history) if redo else (self.history, self.future)
        if not src:
            return
        if keep:
            dst.append(self.moment())
        snap_, st, sym = src.pop()
        self.doc.restore(snap_)
        self.set_state(st)
        self.doc.commit()
        sc = bpy.context.scene.hc_settings
        if sc.zone_sym != sym:
            sc.zone_sym = sym

    def sym_lines(self):
        """面板上切换对称时，跟着一起改的线"""
        return []

    def revive(self):
        """工具开着的时候 Blender 自己撤回过（比如点了 编辑 > 撤回）：物体都换成了新的，按名字、编号重新找回来"""
        global _pen_stale
        _pen_stale = False
        body = bpy.data.objects.get(self.body_name)
        if body is None:
            return False
        self.doc.target = body
        have = {_PenLine.from_json(o[PEN_KEY]).uid: o for o in _pen_lines(body)}
        for it in self.doc.items:
            it["obj"] = have.pop(it["line"].uid, None)
        for o in have.values():   # 工具里已经没有的线
            _pen_remove(o)
        self.doc.commit()
        for it in self.doc.items:
            if it["obj"] is not None:
                it["obj"].hide_set(True)
        return True

    # ---- 编辑动作
    def drag_handle(self, mouse, k, i, side):
        it = self.doc.items[k]
        p = it["line"].pts[i]
        co = p["co"]
        h = self.plane_hit(mouse, co, self.normal_at(co))
        if h is None:
            return
        other = "hl" if side == "hr" else "hr"
        length = (p[other] - co).length
        p[side] = h
        if (h - co).length > 1e-12:
            p[other] = co - (h - co).normalized() * length
        self.doc.resample(it, {i})

    def toggle_kind(self, pts, kind=None):
        for k, i in pts:
            line = self.doc.items[k]["line"]
            p = line.pts[i]
            p["kind"] = kind if kind is not None else (CORNER if p["kind"] == SMOOTH else SMOOTH)
            if p["kind"] == SMOOTH:
                _pen_auto_handles(line, i, self.normal_at(p["co"]))
        for k in {k for k, _ in pts}:
            self.doc.resample(self.doc.items[k])

    def insert_on(self, seg):
        k, i, j, t = seg
        ni = _pen_split(self.doc.items[k]["line"], i, j, t, self.doc.bvh)
        self.doc.resample(self.doc.items[k])
        self.after_insert(k, ni)

    def after_insert(self, k, ni):
        pass

    def after_delete(self):
        pass

    def delete_points(self, pts):
        by = defaultdict(set)
        for k, i in pts:
            by[k].add(i)
        for k, idx in by.items():
            ln = self.doc.items[k]["line"]
            ln.pts = [p for i, p in enumerate(ln.pts) if i not in idx]
            if len(ln.pts) < 3:
                ln.closed = False
            self.doc.resample(self.doc.items[k])

    # ---- 右键菜单
    def menu_points(self):
        return {self.menu_hit[1:3]}

    def open_menu(self, context, mouse):
        global _pen_tool
        hit = self.pick_point(mouse)
        if hit is not None:
            self.menu_hit = ("pt",) + hit
        else:
            seg = self.pick_segment(mouse)
            self.menu_hit = ("seg",) + seg if seg is not None else None
        _pen_tool = self
        context.window_manager.popup_menu(self.draw_menu, title="Pen", icon="GREASEPENCIL")

    def draw_menu(self, menu, context):
        L, hit = menu.layout, self.menu_hit

        def item(text, action, icon="NONE"):
            L.operator("hc.pen_act", text=text, icon=icon).action = action
        if hit is not None:
            ln = self.doc.items[hit[1]]["line"]
            if hit[0] == "pt":
                item("直线点 / 曲线点 Straight / Curve", "toggle", "HANDLE_AUTO")
                item("删除点 Delete Point", "delete_pt", "REMOVE")
            else:
                item("在此加点 Add Point", "add", "ADD")
            if len(ln.pts) >= 3:
                item("打开线 Open" if ln.closed else "闭合成圈 Close", "close", "MESH_CIRCLE")
                item("整条变圆滑 Smooth All", "smooth", "SMOOTHCURVE")
            item("左右对称：关掉 Symmetry Off" if ln.sym else "左右对称：打开 Symmetry On", "sym", "MOD_MIRROR")
            L.separator()
            item("删除整条线 Delete Line", "delete_line", "TRASH")
        self.extra_menu(item)
        L.separator()
        item("生成底座 + 发尾 Make", "make", "MOD_SOLIDIFY")
        item("退出 Exit", "exit", "CANCEL")

    def extra_menu(self, item):
        pass

    def do_action(self, action, context):
        hit = self.menu_hit
        if action in ("exit", "make"):
            self.want_exit, self.want_make = True, action == "make"
            return
        if action == "finish":
            self.finish_line()
            return
        if action == "zone_sym":   # 面板上的对称开关：和画线一样算一步，能撤回
            self.push()
            sc = context.scene.hc_settings
            sc.zone_sym = not sc.zone_sym
            for it in self.sym_lines():
                if it["line"].sym != sc.zone_sym:
                    it["line"].sym, it["line"].skip, it["mir"] = sc.zone_sym, set(), None
            self.commit_keep()
            return
        if hit is None or hit[1] >= len(self.doc.items):
            return
        self.push()
        it = self.doc.items[hit[1]]
        ln = it["line"]
        if action == "toggle":
            self.toggle_kind(self.menu_points())
        elif action == "smooth":
            self.toggle_kind([(hit[1], i) for i in range(len(ln.pts))], SMOOTH)
        elif action == "delete_pt":
            self.delete_points(self.menu_points())
            self.after_delete()
        elif action == "add":
            self.insert_on(hit[1:])
        elif action == "close" and len(ln.pts) >= 3:
            ln.closed = not ln.closed
            self.doc.resample(it)
            self.after_close(hit[1])
        elif action == "sym":
            ln.sym, ln.skip, it["mir"] = not ln.sym, set(), None
        elif action == "delete_line":
            ln.pts.clear()
            self.after_delete()
        self.commit_keep()

    def after_close(self, k):
        pass

    def commit_keep(self):
        self.doc.commit()

    def double_click(self, mouse):
        """双击点：直线 / 曲线；双击线：加点"""
        while len(self.history) > self.press_hist:   # 双击的第一下做的事先撤掉
            self.undo(keep=False)
        self.drag = None
        hit = self.pick_point(mouse)
        if hit is not None:
            self.push()
            self.toggle_kind([hit])
            self.commit_keep()
            return
        seg = self.pick_segment(mouse)
        if seg is not None:
            self.push()
            self.insert_on(seg)
            self.commit_keep()

    # ---- 和 Blender 打交道
    def setup(self, context, target):
        self.want_exit = self.want_make = False
        self.want_tail = ""   # 退出以后接着拖哪一组的发尾
        self.menu_hit = None
        self.press_hist = 0
        self.doc = _PenDoc(context, target)
        self.history, self.future = [], []
        self.body_name = target.name
        self.hover = self.drag = None
        self._vkey, self._vis = None, {}

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "请在 3D 视图里用")
            return {"CANCELLED"}
        target = _zone_body(context)
        if target is None:
            self.report({"WARNING"}, "先选中头部模型（HG_Body）")
            return {"CANCELLED"}
        if _adjust:
            _adjust.done(context)
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        _pen_clear()
        global _pen_tool, _pen_stale
        _pen_tool, _pen_stale = self, False
        if isinstance(self, _PenDraw):
            S(context).pen_show = True   # 新画的线退出以后还看得见（生成以后再藏）
        self.area = context.area
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.rv3d = self.area.spaces.active.region_3d
        S(context).body = target
        self.setup(context, target)
        self.on_start(context)
        h = bpy.types.SpaceView3D.draw_handler_add(_pen_draw, (self,), "WINDOW", "POST_PIXEL")
        _pen_handlers.add(h)
        for it in self.doc.items:   # 工具自己画线，线物体先藏起来
            if it["obj"] is not None:
                it["obj"].hide_set(True)
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set(self.help())
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def help(self):
        return self.help_text

    def leave(self, context):
        try:
            self.doc.commit()
        finally:
            _pen_clear()
            _pen_show_lines()
            try:
                context.workspace.status_text_set(None)
            except Exception:
                pass
            _pen_redraw()

    def cancel(self, context):
        self.leave(context)

    def finish(self, context):
        body = self.doc.target
        self.leave(context)
        for o in context.selected_objects:
            o.select_set(False)
        body.select_set(True)
        context.view_layer.objects.active = body
        if self.want_make:
            _pen_make(self, context, body)
        elif any(o.get("hc_pen_key") and o.get("hc_body") == body for o in context.scene.objects):
            _pen_make(self, context, body, create=False)   # 已经生成的：线改了就跟着变
        if self.want_tail:
            with context.temp_override(area=self.area, region=self.region):
                bpy.ops.hc.adjust_tail(name=self.want_tail)
        return {"FINISHED"}

    def modal(self, context, event):
        try:
            self.area.tag_redraw()
            if (_pen_stale or not _alive(self.doc.target)) and not self.revive():
                _pen_clear()
                context.workspace.status_text_set(None)
                return {"CANCELLED"}
            # 撤回 / 重做：鼠标在哪都归工具管（在侧栏上按 Ctrl+Z 时放给 Blender，会把工具正在用的东西撤没）
            if event.type == "Z" and (event.ctrl or event.oskey):
                if event.value == "PRESS":
                    self.drag = None
                    self.undo(redo=event.shift)
                return {"RUNNING_MODAL"}
            if self.want_exit:
                return self.finish(context)
            if context.area != self.area and self.drag is None:
                return {"PASS_THROUGH"}
            if event.type in _PEN_NAV or event.type.startswith("NUMPAD_") and event.type != "NUMPAD_ENTER":
                return {"PASS_THROUGH"}
            mouse = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
            inside = 0 <= mouse[0] <= self.region.width and 0 <= mouse[1] <= self.region.height
            for r in self.area.regions:   # 侧栏、工具栏盖在视图上面
                if r.type != "WINDOW" and r.width > 1 and r.x <= event.mouse_x <= r.x + r.width \
                        and r.y <= event.mouse_y <= r.y + r.height:
                    inside = False
            if not inside and getattr(self, "box", None) is None and self.drag is None:
                return {"PASS_THROUGH"}
            if event.value == "PRESS" and event.type == "ESC":
                return self.finish(context)
            if event.value == "PRESS" and event.type == "RIGHTMOUSE":
                self.open_menu(context, mouse)
            elif event.type == "LEFTMOUSE" and event.value == "DOUBLE_CLICK":
                self.double_click(mouse)
            elif self.handle_event(event, mouse) == "EXIT":
                return self.finish(context)
        except Exception as e:   # 出错也不能把人卡在工具里
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, "Pen：%s" % e)
            self.leave(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class _PenDraw(_PenBase):
    shape = "PEN"

    def help(self):
        return PEN_HELP_CIRCLE if self.shape == "CIRCLE" else PEN_HELP_DRAW

    def on_start(self, context):
        self.cur = None          # 正在画的那条线
        self.at_start = False    # 从头上那一端接着画

    def state(self):
        return self.cur, self.at_start

    def set_state(self, st):
        self.cur, self.at_start = st
        if self.cur is not None and self.cur >= len(self.doc.items):
            self.cur = None

    def cur_line(self):
        return self.doc.items[self.cur]["line"] if self.cur is not None else None

    def end_index(self):
        return 0 if self.at_start else len(self.cur_line().pts) - 1

    def finish_line(self):
        self.doc.commit()
        self.cur, self.at_start = None, False

    def circle_points(self, d, mouse):
        A, n = d["co"], d["n"]
        h = self.plane_hit(mouse, A, n)
        if h is None:
            return None
        r = (h - A).length
        u = n.orthogonal().normalized()
        v = n.cross(u).normalized()
        pts = []
        for a, b in ((u, v), (v, -u), (-u, -v), (-v, u)):
            c, cn = _pen_snap(self.doc.bvh, A + a * r, n, r + 1e-4)
            p = _pen_point(c)
            p["kind"] = SMOOTH
            p["hl"], p["hr"] = _pen_tangent(c - b * r * 0.5523, c, cn), _pen_tangent(c + b * r * 0.5523, c, cn)
            pts.append(p)
        return pts

    def add_point(self, co, link=None):
        if self.cur is None:
            self.cur, self.at_start = self.doc.add(), False
        line = self.cur_line()
        if self.at_start:
            line.pts.insert(0, _pen_point(co))
            i = 0
            if link is not None and link[0] == self.cur:
                link = (link[0], link[1] + 1)
        else:
            line.pts.append(_pen_point(co))
            i = len(line.pts) - 1
        if link is not None:
            self.doc.link(self.cur, i, *link)
        self.doc.resample(self.doc.items[self.cur])
        return i

    def handle_event(self, event, mouse):
        t, v = event.type, event.value
        if t == "MOUSEMOVE":
            self.on_move(mouse)
        elif t == "LEFTMOUSE" and v == "PRESS":
            self.press_hist = len(self.history)
            self.on_press(mouse, event.shift)
        elif t == "LEFTMOUSE" and v == "RELEASE":
            self.on_release()
        elif v == "PRESS" and t == "V":
            hit = self.pick_point(mouse)
            if hit is not None:
                self.push()
                self.toggle_kind([hit])
                self.commit_keep()
        elif v == "PRESS" and t in {"BACK_SPACE", "X", "DEL"}:
            if self.cur is not None and self.cur_line().pts:
                self.push()
                self.cur_line().pts.pop(self.end_index())
                self.doc.resample(self.doc.items[self.cur])
                if not self.cur_line().pts:
                    self.cur, self.at_start = None, False
                self.commit_keep()
        elif v == "PRESS" and t in {"RET", "NUMPAD_ENTER", "N"}:
            self.finish_line()

    def sym_lines(self):
        return [self.doc.items[self.cur]] if self.cur is not None else []

    def commit_keep(self):
        ref = self.doc.items[self.cur] if self.cur is not None and self.cur < len(self.doc.items) else None
        self.doc.commit()
        self.cur = next((n for n, it in enumerate(self.doc.items) if it is ref), None)
        if self.cur is None:
            self.at_start = False

    def after_delete(self):
        if self.cur is not None and not self.cur_line().pts:
            self.cur, self.at_start = None, False

    def after_insert(self, k, ni):
        pass

    def after_close(self, k):
        if k == self.cur:
            self.cur, self.at_start = None, False

    def extra_menu(self, item):
        if self.cur is not None:
            item("结束这条线 Finish Line (Enter)", "finish", "CHECKMARK")

    def on_press(self, mouse, shift):
        if self.shape == "CIRCLE":
            loc, nrm = self.surface_hit(mouse)
            if loc is None:
                return
            self.finish_line()
            self.push()
            self.cur = self.doc.add()
            self.drag = {"mode": "shape", "co": loc, "n": nrm, "start": Vector(mouse), "moved": False}
            return
        line = self.cur_line()
        if line is not None and line.pts:
            h = self.pick_handle(mouse, [(self.cur, self.end_index())])
            if h is not None:
                self.push()
                self.drag = {"mode": "handle", "k": h[0], "i": h[1], "side": h[2]}
                return
        hit = self.pick_point(mouse)
        if hit is not None:   # 点 = 闭合 / 连接 / 接着画；拖 = 移动
            k, i = hit
            self.push()
            co = self.doc.items[k]["line"].pts[i]["co"]
            self.drag = {"mode": "point", "k": k, "i": i, "start": Vector(mouse), "moved": False,
                         "co0": co.copy(), "s0": self.to2d(co), "shift": shift}
            return
        seg = self.pick_segment(mouse, skip=self.cur)
        if seg is not None:   # 点在别的线上：在那里加一个点并连上
            k, i, j, t = seg
            self.push()
            ni = _pen_split(self.doc.items[k]["line"], i, j, t, self.doc.bvh)
            self.doc.resample(self.doc.items[k])
            self.join(k, ni)
            self.commit_keep()
            return
        loc, _ = self.surface_hit(mouse)
        if loc is None:
            return
        self.push()
        i = self.add_point(loc)
        self.drag = {"mode": "new", "k": self.cur, "i": i, "start": Vector(mouse), "moved": False}

    def join(self, k, i):
        """连到别的线的点上。从线上起笔、又落到线上：这条线就画完了（把圈分成两组）"""
        began = self.cur is not None
        self.add_point(self.doc.items[k]["line"].pts[i]["co"], (k, i))
        ln = self.cur_line()
        if began and len(ln.pts) >= 2 and ln.pts[0]["j"] >= 0 and ln.pts[-1]["j"] >= 0:
            self.finish_line()

    def click_point(self, k, i, shift):
        if k == self.cur:
            ln = self.cur_line()
            if i == (len(ln.pts) - 1 if self.at_start else 0) and len(ln.pts) >= 3:   # 点回第一个点：闭合
                ln.closed = True
                self.doc.resample(self.doc.items[k])
                self.finish_line()
            return
        other = self.doc.items[k]["line"]
        if self.cur is None and other.is_end(i) and other.pts[i]["j"] < 0 and not shift:
            self.cur, self.at_start = k, (i == 0)   # 接着那条线画
            return
        self.join(k, i)

    def on_release(self):
        d, self.drag = self.drag, None
        if d is None:
            return
        if d["mode"] == "shape":
            if len(self.cur_line().pts) < 3:
                self.cur_line().pts.clear()
            self.finish_line()
            return
        if d["mode"] == "point" and not d["moved"]:
            self.click_point(d["k"], d["i"], d["shift"])
        self.commit_keep()

    def on_move(self, mouse):
        d = self.drag
        if d is None:
            self.hover = self.pick_point(mouse)
            return
        if d["mode"] == "handle":
            self.drag_handle(mouse, d["k"], d["i"], d["side"])
            return
        if not d["moved"] and (Vector(mouse) - d["start"]).length < 4:
            return
        d["moved"] = True
        if d["mode"] == "shape":
            pts = self.circle_points(d, mouse)
            if pts:
                ln = self.cur_line()
                ln.pts, ln.closed = pts, True
                self.doc.resample(self.doc.items[self.cur])
            return
        if d["mode"] == "point":
            if d["s0"] is None:
                return
            loc, nrm = self.follow(d["s0"] + (Vector(mouse) - d["start"]), d["co0"])
            if loc is not None:
                moved = {}
                self.doc.set_co(d["k"], d["i"], loc, nrm, moved)
                for kk, pts in moved.items():
                    self.doc.resample(self.doc.items[kk], pts)
            return
        it = self.doc.items[d["k"]]   # 刚放下的点按住拖：变成曲线点
        p = it["line"].pts[d["i"]]
        co = p["co"]
        h = self.plane_hit(mouse, co, self.normal_at(co))
        if h is None:
            return
        p["kind"] = SMOOTH
        a, b = ("hl", "hr") if self.at_start else ("hr", "hl")
        p[a], p[b] = h, co - (h - co)
        self.doc.resample(it, {d["i"]})

    def overlay_selected(self):
        return [(self.cur, self.end_index())] if self.cur is not None and self.cur_line().pts else []


class _PenEdit(_PenBase):
    help_text = PEN_HELP_EDIT

    def on_start(self, context):
        self.sel, self.box = set(), None

    def state(self):
        return set(self.sel)

    def set_state(self, st):
        self.sel = {(k, i) for k, i in st if k < len(self.doc.items) and i < len(self.doc.items[k]["line"].pts)}

    def handle_event(self, event, mouse):
        t, v = event.type, event.value
        if t == "MOUSEMOVE":
            self.on_move(mouse)
        elif t == "LEFTMOUSE" and v == "PRESS":
            self.press_hist = len(self.history)
            self.on_press(mouse, event.shift)
        elif t == "LEFTMOUSE" and v == "RELEASE":
            self.on_release(mouse, event.shift)
        elif v == "PRESS" and t == "V":
            hit = self.pick_point(mouse)
            pts = set(self.sel) or ({hit} if hit is not None else set())
            if pts:
                self.push()
                self.toggle_kind(pts)
                self.doc.commit()
        elif v == "PRESS" and t in {"X", "DEL", "BACK_SPACE"}:
            if self.sel:
                self.push()
                self.delete_points(self.sel)
                self.sel = set()
                self.doc.commit()
        elif v == "PRESS" and t == "C":
            self.push()
            for k in {k for k, _ in self.sel}:
                ln = self.doc.items[k]["line"]
                if len(ln.pts) >= 3:
                    ln.closed = not ln.closed
                    self.doc.resample(self.doc.items[k])
            self.doc.commit()
        elif v == "PRESS" and t == "A":
            allp = {(k, i) for k, it in enumerate(self.doc.items) for i in range(len(it["line"].pts))}
            self.sel = set() if self.sel == allp else allp
        elif v == "PRESS" and t in {"RET", "NUMPAD_ENTER"}:
            return "EXIT"
        return None

    def sym_lines(self):
        """选中的线；什么都没选 = 所有线"""
        ks = {k for k, _ in self.sel}
        return [it for k, it in enumerate(self.doc.items) if not ks or k in ks]

    def after_insert(self, k, ni):
        self.sel = {(k, ni)}

    def after_delete(self):
        self.sel = set()

    def menu_points(self):
        hit = self.menu_hit[1:3]
        return set(self.sel) if hit in self.sel else {hit}

    def on_press(self, mouse, shift):
        h = self.pick_handle(mouse, self.sel)
        if h is not None:
            self.push()
            self.drag = {"mode": "handle", "k": h[0], "i": h[1], "side": h[2]}
            return
        hit = self.pick_point(mouse)
        if hit is not None:
            if shift:
                self.sel ^= {hit}
                if hit not in self.sel:
                    return
            elif hit not in self.sel:
                self.sel = {hit}
            self.begin_move(mouse)
            return
        seg = self.pick_segment(mouse)
        if seg is not None:
            pts = {(seg[0], i) for i in range(len(self.doc.items[seg[0]]["line"].pts))}
            self.sel = (self.sel | pts) if shift else pts
            self.begin_move(mouse)
            return
        self.box = {"a": Vector(mouse), "b": Vector(mouse), "shift": shift}

    def begin_move(self, mouse):
        self.push()
        start = {}
        for k, i in self.sel:
            co = self.doc.items[k]["line"].pts[i]["co"]
            s = self.to2d(co)
            if s is not None:
                start[(k, i)] = (co.copy(), s)
        self.drag = {"mode": "move", "start": Vector(mouse), "pts": start, "moved": False}

    def on_move(self, mouse):
        if self.box is not None:
            self.box["b"] = Vector(mouse)
            return
        d = self.drag
        if d is None:
            self.hover = self.pick_point(mouse)
            return
        if d["mode"] == "handle":
            self.drag_handle(mouse, d["k"], d["i"], d["side"])
            return
        delta = Vector(mouse) - d["start"]
        if not d["moved"] and delta.length < 3:
            return
        d["moved"] = True
        moved = {}
        for (k, i), (co0, s0) in d["pts"].items():
            # 头背面看不见的点：在自己的切面里跟着走，不会跳到正面来
            loc, nrm = self.follow(s0 + delta, co0) if self.visible(co0) else (None, None)
            if loc is None:
                n = self.normal_at(co0)
                h = self.plane_hit(s0 + delta, co0, n)
                if h is None:
                    continue
                loc, nrm = _pen_snap(self.doc.bvh, h, n)
            self.doc.set_co(k, i, loc, nrm, moved)
        for k, pts in moved.items():
            self.doc.resample(self.doc.items[k], pts)

    def on_release(self, mouse, shift):
        if self.box is not None:
            a, b, sh = self.box["a"], self.box["b"], self.box["shift"]
            self.box = None
            if (a - b).length < 3:
                if not sh:
                    self.sel = set()
                return
            x0, x1, y0, y1 = min(a.x, b.x), max(a.x, b.x), min(a.y, b.y), max(a.y, b.y)
            ins = set()
            for k, it in enumerate(self.doc.items):
                for i, p in enumerate(it["line"].pts):
                    s = self.to2d(p["co"])
                    if s is not None and x0 <= s.x <= x1 and y0 <= s.y <= y1 and self.visible(p["co"]):
                        ins.add((k, i))
            self.sel = (self.sel | ins) if sh else ins
            return
        if self.drag is not None:
            if self.drag["mode"] == "move" and not self.drag["moved"]:
                self.history.pop()
            self.drag = None
            self.doc.commit()

    def overlay_selected(self):
        return list(self.sel)


def _pen_draw(op):
    """画线、点、手柄、框选（2D 盖在视图上，底座挡不住）"""
    try:
        if bpy.context.region != op.region:
            return
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        line_sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    except (ReferenceError, AttributeError, ValueError):
        return

    def draw(kind, pts, colour, width=2.0):
        pts = [(p[0], p[1], 0.0) for p in pts if p is not None]
        if len(pts) < (3 if kind == "TRIS" else 2):
            return
        s = sh if kind == "TRIS" else line_sh
        b = batch_for_shader(s, kind, {"pos": pts})
        s.bind()
        if s is line_sh:
            s.uniform_float("viewportSize", (op.region.width, op.region.height))
            s.uniform_float("lineWidth", width)
        s.uniform_float("color", colour)
        b.draw(s)

    def square(c, r):
        return [(c.x - r, c.y - r), (c.x + r, c.y - r), (c.x + r, c.y + r),
                (c.x - r, c.y - r), (c.x + r, c.y + r), (c.x - r, c.y + r)]

    def diamond(c, r):
        return [(c.x, c.y - r), (c.x + r, c.y), (c.x, c.y + r), (c.x, c.y - r), (c.x, c.y + r), (c.x - r, c.y)]

    def runs(seg, colour, dim):   # 看得见的实线，被头挡住的淡淡地画
        run, was = [], None
        for p in seg:
            v, s = op.visible(p), op.to2d(p)
            run.append(s)
            if was is not None and v != was:
                draw("LINE_STRIP", run, colour if was else dim)
                run = [s]
            was = v
        draw("LINE_STRIP", run, colour if was else dim)
    gpu.state.blend_set("ALPHA")
    try:
        sel = set(op.overlay_selected())
        for it in op.doc.items:
            for seg in it["segs"]:
                runs(seg, P_ORANGE, P_DIM)
            if it["line"].sym:
                runs(op.doc.mirror_line(it), P_MIR, (.4, .8, 1, .15))
        for k, i in sel:
            if k >= len(op.doc.items) or i >= len(op.doc.items[k]["line"].pts):
                continue
            p = op.doc.items[k]["line"].pts[i]
            if p["kind"] != SMOOTH or not op.visible(p["co"]):
                continue
            c = op.to2d(p["co"])
            for side in ("hl", "hr"):
                h = op.to2d(p[side])
                if c is not None and h is not None:
                    draw("LINES", [c, h], P_BLUE, 1.5)
                    draw("TRIS", diamond(h, 5), P_BLUE)
        for k, it in enumerate(op.doc.items):
            for i, p in enumerate(it["line"].pts):
                c = op.to2d(p["co"])
                if c is None:
                    continue
                if not op.visible(p["co"]):
                    draw("TRIS", square(c, 2.5), P_DIM)
                    continue
                big = 6 if (k, i) == op.hover else 4.5
                fill = P_WHITE if (k, i) in sel else P_ORANGE
                mark, grow = (diamond, 1) if p["kind"] == SMOOTH else (square, 0)
                draw("TRIS", mark(c, big + grow + 1.5), P_DARK)
                draw("TRIS", mark(c, big + grow), fill)
                if p["j"] >= 0:
                    draw("TRIS", square(c, 1.5), P_DARK)
        box = getattr(op, "box", None)
        if box is not None:
            a, b = box["a"], box["b"]
            draw("LINE_STRIP", [(a.x, a.y), (b.x, a.y), (b.x, b.y), (a.x, b.y), (a.x, a.y)], P_WHITE, 1.0)
    except ReferenceError:
        pass
    finally:
        gpu.state.blend_set("NONE")


class HC_OT_pen_draw(_PenDraw, bpy.types.Operator):
    """用立体 pen 在头皮上画圈。单击 = 直线点，按住拖 = 曲线点，点回第一个点 = 闭合成圈；一个圈 = 一组底座 + 发尾"""
    bl_idname = "hc.pen_draw"
    bl_label = "Pen 画圈"
    bl_options = {"REGISTER", "UNDO"}
    shape: bpy.props.EnumProperty(items=[("PEN", "Pen 钢笔", ""), ("CIRCLE", "圆形 Circle", "")])

    @classmethod
    def poll(cls, context):
        return _brush is None and _zone_body(context) is not None


class HC_OT_pen_edit(_PenEdit, bpy.types.Operator):
    """改画好的线：拖点、拖手柄改弧度、加点删点、直线 / 曲线。退出时已经生成的底座自动跟着变"""
    bl_idname = "hc.pen_edit"
    bl_label = "编辑线 Edit Lines"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _brush is None and bool(_pen_lines(_zone_body(context)))


class HC_OT_pen_act(bpy.types.Operator):
    """Pen 右键菜单里的动作"""
    bl_idname = "hc.pen_act"
    bl_label = "Pen Action"
    bl_options = {"INTERNAL"}
    action: bpy.props.StringProperty()

    def execute(self, context):
        if _pen_tool is None:
            return {"CANCELLED"}
        try:
            _pen_tool.do_action(self.action, context)
            _pen_tool.area.tag_redraw()
        except ReferenceError:
            return {"CANCELLED"}
        return {"FINISHED"}


class HC_OT_pen_line(bpy.types.Operator):
    """删掉这个头上所有画的线（已经生成的底座和发尾不动，但以后不能再用线改）"""
    bl_idname = "hc.pen_clear"
    bl_label = "清空线 Clear Lines"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(_pen_lines(_zone_body(context)))

    def execute(self, context):
        body = _zone_body(context)
        for o in _pen_lines(body):
            _pen_remove(o)
        context.view_layer.objects.active = body
        return {"FINISHED"}


# ---- 圈 → 底座 + 发尾 --------------------------------------------------------
def _ring_resample(P, n):
    """闭合的一圈点，按长度均匀重新取 n 个"""
    import numpy as np
    Q = np.vstack([P, P[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    t = np.arange(n) * s[-1] / n
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], 1)


def _ring_len(P):
    import numpy as np
    return float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum())


def _ring_project(P, bvh):
    """贴回表面；返回 (点, 法线)"""
    import numpy as np
    Q, N = P.copy(), np.zeros_like(P)
    for i, p in enumerate(P):
        loc, nrm, _, _ = bvh.find_nearest(p)
        if loc is not None:
            Q[i], N[i] = loc, nrm
    return Q, N


def _ring_out(P, N, hint=None):
    """圈上每个点在头皮切面里朝圈外的方向。hint：大致朝外的方向，用来定正负"""
    import numpy as np
    D = np.cross(np.roll(P, -1, 0) - np.roll(P, 1, 0), N)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    if hint is not None and float((D * hint).sum()) < 0:
        D = -D
    return D


def _zone_patch(context, c, z):
    """圈里的头皮 → 一块干净的网格，边缘正好落在圈上。返回 (点, 法线, 面, 外边一圈点的序号)，不行返回 None"""
    import numpy as np
    from mathutils.kdtree import KDTree
    P, N, O = z["P"], z["N"], z["O"]
    per = _ring_len(P)
    # 1. 圈里加上圈外一小条的面，拿出来按细分曲面加密（小圈要密一点才圆）
    near = np.zeros(c["nv"], dtype=bool)
    near[z["verts"]] = True
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    box = ((c["W"] > P.min(0) - 0.03) & (c["W"] < P.max(0) + 0.03)).all(1)
    for i in np.nonzero(box & ~near)[0]:
        if kd.find(c["W"][i])[2] < 0.025:
            near[i] = True
    polys = [p for p in c["polys"] if all(near[i] for i in p)]
    if not polys:
        return None
    used = sorted({i for p in polys for i in p})
    rm = {i: k for k, i in enumerate(used)}
    X = c["W"][used]
    el = float(np.median([np.linalg.norm(c["W"][p[0]] - c["W"][p[1]]) for p in polys]))
    want = min(0.009, per / 40)
    lvl = min(max(int(math.ceil(math.log2(max(el / want, 1e-6)))), 0), 3)
    tm = bpy.data.meshes.new("_hc_zone")
    to = None
    try:
        tm.from_pydata(X.tolist(), [], [[rm[i] for i in p] for p in polys])
        if lvl:
            to = bpy.data.objects.new("_hc_zone", tm)
            context.scene.collection.objects.link(to)
            md = to.modifiers.new("s", "SUBSURF")
            md.levels = lvl
            context.view_layer.update()
            ev = to.evaluated_get(context.evaluated_depsgraph_get())
            em = ev.to_mesh()
            X = np.array([tuple(v.co) for v in em.vertices])
            F = [p.vertices[:] for p in em.polygons]
            ev.to_mesh_clear()
        else:
            F = [p.vertices[:] for p in tm.polygons]
    finally:
        if to is not None:
            bpy.data.objects.remove(to)
        bpy.data.meshes.remove(tm)
    surf = BVHTree.FromPolygons([Vector(x) for x in X], F)
    P, N = _ring_project(P, surf)
    # 2. 每个点在圈里还是圈外：圈附近的看朝向，远的从附近的点顺着网格传过去
    nv = len(X)
    el = max(el / 2 ** lvl, 1e-5)
    es = {(min(a, b), max(a, b)) for f in F for a, b in zip(f, f[1:] + f[:1])}
    ES = np.array(sorted(es))
    le = np.linalg.norm(X[ES[:, 0]] - X[ES[:, 1]], axis=1) * 1.1
    lim = np.full(nv, 1.5 * el)   # 比这个点最长的边再长一点，圈两边的点才不会互相传错
    np.maximum.at(lim, ES[:, 0], le)
    np.maximum.at(lim, ES[:, 1], le)
    sd, tr = np.zeros(nv), np.zeros(nv, dtype=bool)
    for i, x in enumerate(X):
        _, k, d = kd.find(x)
        v = float((x - P[k]) @ O[k])
        sd[i] = v
        tr[i] = d < lim[i]
    sg = np.where(tr, np.where(sd > 0, 1.0, -1.0), 0.0)
    while (sg == 0).any():
        acc = np.bincount(ES[:, 0], sg[ES[:, 1]], nv) + np.bincount(ES[:, 1], sg[ES[:, 0]], nv)
        new = np.where(sg == 0, np.sign(acc), sg)
        if (new == sg).all():
            break
        sg = new
    sd = np.where(tr, sd, sg * 2.5 * el)
    inside = [float(sum(sd[i] for i in f)) < 0 for f in F]
    e2f = defaultdict(list)
    for k, f in enumerate(F):
        for a, b in zip(f, f[1:] + f[:1]):
            e2f[(min(a, b), max(a, b))].append(k)

    def islands(flag):
        done, out = set(), []
        for k0 in range(len(F)):
            if inside[k0] != flag or k0 in done:
                continue
            reg, st_ = {k0}, [k0]
            while st_:
                f = F[st_.pop()]
                for a, b in zip(f, f[1:] + f[:1]):
                    for j in e2f[(min(a, b), max(a, b))]:
                        if inside[j] == flag and j not in reg:
                            reg.add(j)
                            st_.append(j)
            done |= reg
            out.append(reg)
        return out
    v2f = defaultdict(list)
    for k, f in enumerate(F):
        for i in f:
            v2f[i].append(k)
    rimv = {i for e, fs in e2f.items() if len(fs) == 1 for i in e}
    bd = {}
    for _ in range(12):
        isl = islands(True)
        if not isl:
            return None
        keep = max(isl, key=len)
        for k in range(len(F)):
            inside[k] = k in keep
        for reg in islands(False):   # 圈里面的洞补上
            if not any(i in rimv for k in reg for i in F[k]):
                for k in reg:
                    inside[k] = True
        bd = defaultdict(list)
        for (a, b), fs in e2f.items():
            if sum(inside[k] for k in fs) == 1:
                bd[a].append(b)
                bd[b].append(a)
        bad = [i for i, x in bd.items() if len(x) != 2]   # 边缘只有一个点相连的地方：两边补上
        if not bad:
            break
        for i in bad:
            for k in v2f[i]:
                inside[k] = True
    ids = [k for k in range(len(F)) if inside[k]]
    ch = [x for x in _chains([(a, b) for a, xs in bd.items() for b in xs if a < b]) if len(x) > 3 and x[0] == x[-1]]
    if len(ch) != 1:
        return None
    ring = ch[0][:-1]
    # 3. 边缘的点挪到圈上：按先后顺序、间隔均匀地排开，不会打折
    m, n = len(ring), len(P)
    kd = KDTree(n)
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    r = np.array([kd.find(X[i])[1] for i in ring], dtype=float) / n
    d = (np.diff(np.append(r, r[0])) + 0.5) % 1.0 - 0.5
    turn = 1.0 if d.sum() > 0 else -1.0
    u = r[0] + np.concatenate([[0.0], np.cumsum(d[:-1])])
    off = u - turn * np.arange(m) / m         # 和“完全均匀”差多少：抹平以后就是顺序不乱、间隔均匀的
    for _ in range(max(m // 6, 8)):
        off = 0.5 * off + 0.25 * (np.roll(off, 1) + np.roll(off, -1))
    u = off + turn * np.arange(m) / m
    if (np.diff(u) * turn <= 0).any():
        u = off.mean() + turn * np.arange(m) / m
    PP = np.vstack([P, P[:1]])
    u = (u % 1.0) * n
    for q in z.get("corners", ()):   # 画的直角点：离它最近的边缘点正好放上去，尖角不会被削掉
        kq = float(kd.find(q)[1])
        dq = np.abs((u - kq + n / 2) % n - n / 2)
        u[int(np.argmin(dq))] = kq
    for j, i in enumerate(ring):
        k = min(int(u[j]), n - 1)
        X[i] = PP[k] + (PP[k + 1] - PP[k]) * (u[j] - k)
    # 4. 里面的点跟着匀一下（越往里动得越少），贴着头皮
    G = [list(F[k]) for k in ids]
    use = sorted({i for f in G for i in f})
    onring = set(ring)
    es2 = [(a, b) for (a, b), fs in e2f.items() if any(inside[k] for k in fs)]
    nb = defaultdict(list)
    for a, b in es2:
        nb[a].append(b)
        nb[b].append(a)
    depth, fr = {i: 0 for i in ring}, list(ring)
    while fr:
        nx = []
        for i in fr:
            for j in nb[i]:
                if j not in depth:
                    depth[j] = depth[i] + 1
                    nx.append(j)
        fr = nx
    mv = [(i, 0.5 * max(1.0 - (depth.get(i, 99) - 1) / 5.0, 0.0)) for i in use if i not in onring]
    mv = [(i, w) for i, w in mv if w > 0]
    for _ in range(12):
        new = {i: X[i] + (np.mean([X[j] for j in nb[i]], axis=0) - X[i]) * w for i, w in mv}
        for i, q in new.items():
            h = surf.find_nearest(q)
            X[i] = h[0] if h[0] is not None else q
    # 5. 阶梯拐角上的四边形，拉直以后有一个角接近 180 度：从那个角切成两个三角面
    cnt = defaultdict(int)
    for f in G:
        for i in f:
            cnt[i] += 1
    out = []
    for f in G:
        cut = next((j for j, i in enumerate(f) if len(f) == 4 and i in onring and cnt[i] == 1), None)
        if cut is None or f[(cut + 2) % 4] in onring:
            out.append(f)
        else:
            a, b, c_, e = f[cut:] + f[:cut]
            out += [[a, b, c_], [a, c_, e]]
    rm = {i: k for k, i in enumerate(use)}
    co = [Vector(X[i]) for i in use]
    nr = [surf.find_nearest(p)[1] for p in co]
    return co, nr, [[rm[i] for i in f] for f in out], [rm[i] for i in ring]


def _zone_body(context):
    """要画的头：选中的网格（不是头发），否则选中的头发所在的头 / 上次用的头"""
    o = context.active_object
    if o is not None and o.get(PEN_KEY) is not None:   # 选中的是画的线：线贴着的那个头
        o = o.parent
    if o is not None and o.type == "MESH" and hair_kind(o) is None and guide_src(o) is None:
        return o
    b = _body_of(_focus(context))
    b = b if _alive(b) else S(context).body
    return b if _alive(b) and b.type == "MESH" else None


def _zone_cache(ob, context):
    """头模现在的形状（世界坐标）"""
    import numpy as np
    co, nr, polys = _world_vertex_data(ob, context)
    E = np.array(sorted({(min(a, b), max(a, b)) for p in polys for a, b in zip(p, p[1:] + p[:1])}), dtype=np.int64)
    return dict(nv=len(co), co=co, nr=nr, polys=polys, W=np.array([tuple(p) for p in co]), E=E,
                bvh=BVHTree.FromPolygons(co, polys))


def _pen_rings(doc):
    """画的线 → 圈：[{key, P 头模坐标里的点, corners 尖角}]，和没用上的线有几条。
    两头都落在圈上的线把那个圈分成两个；开着对称时补上另一边"""
    ms = doc.target.matrix_world.median_scale
    mir = lambda P: [_pen_snap(doc.bvh, Vector((-p.x, p.y, p.z)))[0] for p in P]
    rings, opened = [], []
    for it in doc.items:
        ln = it["line"]
        if len(ln.pts) < 2 or not it["segs"]:
            continue
        P = doc.poly(it)
        cor = []
        for i, p in enumerate(ln.pts):
            a, b = ln.neighbours(i)
            if p["kind"] == CORNER and a is not None and b is not None and (p["co"] - a).length > 1e-9 \
                    and (b - p["co"]).length > 1e-9 and (p["co"] - a).angle(b - p["co"]) > 0.5:
                cor.append(p["co"].copy())
        closed = ln.closed or (len(ln.pts) >= 3 and (P[0] - P[-1]).length * ms < 0.01)
        (rings if closed and len(ln.pts) >= 3 else opened).append(dict(key=ln.uid, P=P, corners=cor, sym=ln.sym))

    def near(R, q):
        k = min(range(len(R)), key=lambda i: (R[i] - q).length_squared)
        return k, (R[k] - q).length * ms

    def cut(line):
        L = line["P"]
        for r in rings:
            R = r["P"]
            (ia, da), (ib, db) = near(R, L[0]), near(R, L[-1])
            if da > 0.006 or db > 0.006 or ia == ib:
                continue
            if ia > ib:
                ia, ib, L = ib, ia, L[::-1]
            A, B = R[ia:ib + 1], R[ib:] + R[:ia + 1]
            cor = r["corners"] + line["corners"] + [R[ia].copy(), R[ib].copy()]
            rings.remove(r)
            for tag, arc, mid in (("a", A, L[::-1][1:-1]), ("b", B, L[1:-1])):
                Q = arc + mid
                rings.append(dict(key=r["key"] + tag, P=Q, sym=r["sym"],
                                  corners=[c for c in cor if near(Q, c)[1] < 0.002]))
            return True
        return False
    # 半圈：两头停在中线上，另一半对称出来
    rest = []
    for l_ in opened:
        if any(near(r["P"], l_["P"][0])[1] < 0.006 and near(r["P"], l_["P"][-1])[1] < 0.006 for r in rings):
            rest.append(l_)
        elif l_["sym"] and _pen_mirrors(l_["P"], False, ms):
            P = [p.copy() for p in l_["P"]]
            for i in (0, -1):
                P[i].x = 0.0
                P[i] = _pen_snap(doc.bvh, P[i])[0]
            rings.append(dict(key=l_["key"], sym=True, P=P + mir(P)[::-1][1:-1], corners=l_["corners"] + mir(l_["corners"])))
        else:
            rest.append(l_)
    # 分割线；整条在一边的，另一边也对称着分一刀
    left = 0
    todo = list(rest)
    for l_ in rest:
        if l_["sym"]:
            xs = [p.x * ms for p in l_["P"]]
            if max(map(abs, xs)) > 0.02 and (min(xs) > -0.008 or max(xs) < 0.008):
                todo.append(dict(key=None, sym=True, P=mir(l_["P"]), corners=mir(l_["corners"])))
    again = True
    while again and todo:
        again = False
        for l_ in list(todo):
            if cut(l_):
                todo.remove(l_)
                again = True
    left = sum(1 for l_ in todo if l_["key"])
    # 另一边：整个在一边、对面还没有圈的
    out = list(rings)
    cen = lambda P: sum(P, Vector()) / len(P)
    if rings:
        for r in rings:
            if not r["sym"] or not _pen_mirrors(r["P"], True, ms):
                continue
            c = cen(r["P"])
            m = Vector((-c.x, c.y, c.z))
            size = max((p - c).length for p in r["P"])
            pair = next((o for o in rings if o is not r and (cen(o["P"]) - m).length < 0.35 * size), None)
            if pair is not None:   # 两边都有了（中分的两半）：不再补，只让两边的汇合点对称
                if "twin" not in r:
                    pair["twin"] = r["key"]
                continue
            s = 1.0 if c.x > 0 else -1.0
            P, lim = r["P"], 0.0002 / ms   # 两边各离中线 0.2 毫米：不重叠，也不留一条空的
            run = sum((b - a).length for a, b in zip(P, P[1:] + P[:1]) if max(a.x * s, b.x * s) * ms < 0.004) * ms
            for p in P:
                x = p.x * s * ms
                if run > 0.03 and x < 0.01:   # 有一段沿着中线走（中分）：4 毫米以内的贴到中线上，再远的慢慢过渡
                    p.x = s * max(0.01 * max(x - 0.004, 0.0) / 0.006 / ms, lim)
                elif p.x * s < lim:
                    p.x = s * lim
            out.append(dict(key=r["key"] + "~m", P=mir(r["P"]), corners=mir(r["corners"]), twin=r["key"]))
    return out, left


def _pen_zone(c, M, ring):
    """一个圈 → _zone_patch 要的东西：边线、朝外的方向、圈里的头模顶点。圈里 = 面积小的那一边"""
    import numpy as np
    from mathutils.kdtree import KDTree
    P = np.array([tuple(M @ p) for p in ring["P"]])
    L = _ring_len(P)
    if L < 0.02:
        return None
    n = int(min(max(L / 0.0015, 96), 512))
    P, N = _ring_project(_ring_resample(P, n), c["bvh"])
    O = _ring_out(P, N)
    W, E, nv = c["W"], c["E"], c["nv"]
    kd = KDTree(n)
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    box = ((W > P.min(0) - 0.02) & (W < P.max(0) + 0.02)).all(1)
    el = np.linalg.norm(W[E[:, 0]] - W[E[:, 1]], axis=1)
    lim = np.zeros(nv)   # 圈附近算多近：比这个点最长的边再长一点，圈两边的点才不会直接连着、互相传错
    np.maximum.at(lim, E[:, 0], el * 1.1)
    np.maximum.at(lim, E[:, 1], el * 1.1)
    sg = np.zeros(nv)
    for i in np.nonzero(box)[0]:
        _, k, d = kd.find(W[i])
        if d < lim[i]:
            sg[i] = 1.0 if (W[i] - P[k]) @ O[k] > 0 else -1.0
    # 往两边传开，直到整个头都分好
    while True:
        acc = np.bincount(E[:, 0], sg[E[:, 1]], nv) + np.bincount(E[:, 1], sg[E[:, 0]], nv)
        new = np.where(sg == 0, np.sign(acc), sg)
        if (new == sg).all():
            break
        sg = new
    ar = np.bincount(E.ravel(), np.repeat(el * el, 2), nv)   # 每个点大概代表多大面积
    if ar[sg > 0].sum() < ar[sg < 0].sum():
        O, sg = -O, -sg
    return dict(P=P, N=N, O=O, verts=np.nonzero(sg < 0)[0], corners=[M @ q for q in ring["corners"]])


def _set_name():
    k = 1
    while any(bpy.data.objects.get("HairSet%d_%s" % (k, x)) for x in ("Base", "Tail")):
        k += 1
    return "HairSet%d" % k


def _set_gather(base, co, nr, used, ed, body, mode, want=None):
    """汇合点放哪：差不多整个头的一圈 → 后脑；头上的一块 → 这块正中间。want：对称那组的汇合点"""
    deep = max(ed)
    if want is not None:
        gi = min(used, key=lambda i: (co[i] - want).length)
    elif deep > 0.085:
        cen = sum((co[i] for i in used), Vector()) / len(used)
        fwd = (body.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized()
        d = -fwd + Vector((0, 0, -0.2 if mode == "PONYTAIL" else 0.3))
        gi = max(used, key=lambda i: (co[i] - cen).dot(d))
    else:
        mid = sum(co, Vector()) / len(co)
        gi = min((i for i in used if ed[i] > 0.7 * deep), key=lambda i: (co[i] - mid).length)
    return co[gi], nr[gi]


def _set_add_tail(context, base, body, g, n, mode, mat, bvh, arm, bone):
    """给底座加一个发尾，大小跟着底座走；另一边的反着盘"""
    st = S(context)
    G = g + n * 0.004
    base["hc_gather"] = list(G)
    base["hc_gather_n"] = list(n)
    if mode == "NONE":
        base_flow(base, G)
        return None
    area = sum(p.area for p in base.data.polygons)
    size = min(max(math.sqrt(area / math.pi) / 0.06, 0.3), 1.0) * st.zone_bun
    if mode == "BOW":
        tail = _add_bow_tail(context, base, G, n, size, base.name.replace("_Base", "") + "_Tail")
        base_flow(base, tail_gather(tail))
        return tail
    x = (body.matrix_world.inverted() @ G).x * body.matrix_world.median_scale
    tail = make_tail(context, body, G, n, mode, mat, bvh, arm, bone, size=size, side=-1 if x < -0.005 else 1,
                     name=base.name.replace("_Base", "") + "_Tail")
    base["hc_tail"], tail["hc_set"] = tail, base
    base_flow(base, tail_gather(tail))
    return tail


# ---- 左右对称的两组：参数一起改 ----------------------------------------------
# 改了其中一组（底座、发尾）的任何参数，或者拖了发尾的形状，另一组跟着变（左右镜像）。
# 做法：记住每个参数上次的值，谁变了就抄给另一边；只抄变了的那一项，其他故意调得不一样的不动
_TWIST = ("发丝拧转 Strand Twist", "左右翻转 Flip Side")   # 左右方向相反的参数
_twin_seen = {}                      # 物体名字 → {参数: 上次的值}
_twin_lead = {}                      # (物体名字, 参数) → 上次是谁带头改的
_twin_geo = {}                       # 物体名字 → 上次的形状（两边不一样时，只把变化传过去）
_twin_busy = [0]


class _TwinHold:
    """成组地新建、换发尾、升级的时候先不要同步，做完重新记一遍"""

    def __enter__(self):
        _twin_busy[0] += 1

    def __exit__(self, *_):
        _twin_busy[0] -= 1
        if not _twin_busy[0]:
            _twin_reset()


def _twin_pairs(scene):
    """[(左, 右)]：同一条线做出来的、正好左右对称的两组底座（对称出来的，或者中分的两半）"""
    B = [o for o in scene.objects if o.get("hc_pen_cen") is not None and hair_kind(o) == "base" and _alive(o.get("hc_body"))]
    out, used = [], set()
    for i, a in enumerate(B):
        if a.name in used:
            continue
        ms, c = a["hc_body"].matrix_world.median_scale, a["hc_pen_cen"]
        for b in B[i + 1:]:
            d = b["hc_pen_cen"]
            if b.name not in used and b["hc_body"] == a["hc_body"] and b["hc_pen_key"][:8] == a["hc_pen_key"][:8] \
                    and abs(c[0]) * ms > 0.003 and (Vector((-c[0], c[1], c[2])) - Vector(d)).length * ms < 0.008:
                out.append((a, b))
                used |= {a.name, b.name}
                break
    seen = set()
    for o in scene.objects:   # 单独的两簇 / 两束
        m = o.get("hc_mir")
        if m is not None and o.name not in seen and _alive(m) and m.get("hc_mir") == o and m.users_collection:
            out.append((o, m))
            seen |= {o.name, m.name}
    return out


def _twin_parts(a, b):
    """一对底座 → 要一起改的每一对物体"""
    out = [(a, b)]
    s, t = a.get("hc_tail"), b.get("hc_tail")
    if _alive(s) and _alive(t) and _set_mode(a) == _set_mode(b):
        out.append((s, t))
    E = {o["hc_tube_id"]: o for o in extra_tubes(b) if o.get("hc_tube_id")}
    for o in extra_tubes(a):   # 附加的 tube 按编号配对
        t = E.pop(o.get("hc_tube_id"), None)
        if t is not None:
            out.append((o, t))
    return out


def twin_of(o):
    """对称的另一边（底座对底座、发尾对发尾）；没有、或者关了一起调 = None"""
    try:
        if not _is_hair(o) or not bpy.context.scene.hc_settings.pair_sync:
            return None
        m = o.get("hc_mir")
        if _alive(m) and m.get("hc_mir") == o and m.users_collection:
            return m
        for a, b in _twin_pairs(bpy.context.scene):
            for x, y in ((a, b), (b, a)):
                if o == x:
                    return y
                if o == x.get("hc_tail"):
                    t = y.get("hc_tail")
                    return t if _alive(t) else None
                if o.get("hc_set") == x and o.get("hc_tube_id"):
                    return next((t for t in extra_tubes(y) if t.get("hc_tube_id") == o["hc_tube_id"]), None)
    except (AttributeError, KeyError, ReferenceError):
        pass
    return None


def _with_twins(objs):
    out = []
    for o in objs:
        out += [x for x in (o, twin_of(o)) if x is not None]
    return list(dict.fromkeys(out))


def _twin_frame(o):
    """对称平面所在的坐标 → 世界：头模自己的坐标；绑在骨头上的跟着骨头转"""
    body = gn_input(o, "身体 Body")
    M = body.matrix_world.copy() if body is not None else Matrix.Identity(4)
    if o.parent and o.parent_type == "BONE" and o.parent_bone in o.parent.pose.bones:
        pb, A = o.parent.pose.bones[o.parent_bone], o.parent.matrix_world
        M = A @ pb.matrix @ pb.bone.matrix_local.inverted_safe() @ A.inverted_safe() @ M
    return M


def _twin_read(o):
    """这个物体上所有要左右一起改的参数"""
    d = {}
    mod = next((m for m in o.modifiers if m.type == "NODES" and m.node_group), None)
    if mod is not None:
        for it in mod.node_group.interface.items_tree:
            if getattr(it, "item_type", "") != "SOCKET" or it.in_out != "INPUT" \
                    or it.socket_type in ("NodeSocketGeometry", "NodeSocketObject", "NodeSocketCollection"):
                continue
            try:
                v = mod_input(mod, it.name)
            except (KeyError, AttributeError):
                continue
            d[it.name] = v if v is None or isinstance(v, (bool, int, float, str, bpy.types.ID)) else tuple(v)
    if hair_kind(o) == "base":
        for k in BASE_PROPS:
            d["#" + k] = getattr(o, k)
    if hair_kind(o) == "tail" and o.type == "CURVE" and len(o.data.splines):
        L = o.matrix_basis
        d["#shape"] = tuple(round(x, 6) for r in L for x in r) + tuple(
            round(x, 6) for e in read_spine(o)
            for x in (*e["co"], *(e["hl"] or ()), *(e["hr"] or ()), e["r"], e["t"], e.get("th", 1.0), float(e["man"]),
                      -1.0 if e["att"] is None else e["att"]))
        d["#extra"] = o.data.get("hc_xv", 0)
    return d


def _twin_shape(o):
    """现在的形状，留着算下次变了多少"""
    if not o.get("hc_tube") or o.type != "CURVE" or not len(o.data.splines):
        return None
    return dict(M=o.matrix_world.copy(), S=read_spine(o), F=list(o.get("hc_free", [])), W=list(o.get("hc_hugw", [])), form=extra_get(o.data)[1])


def _twin_same(a, b):
    """两边的形状是不是正好左右对称"""
    if a is None or b is None or len(a["S"]) != len(b["S"]):
        return False
    flip = Vector((1, 1, -1))
    return all((p["co"] * flip - q["co"]).length < 2e-5 and abs(p["r"] - q["r"]) < 1e-4 and abs(p["t"] + q["t"]) < 1e-4
               and abs(p.get("th", 1.0) - q.get("th", 1.0)) < 1e-4 for p, q in zip(a["S"], b["S"]))


def _twin_add(src, dst, gx, gy):
    """两边本来就不一样：把 src 从 gx 到现在的变化，左右反过来加到 dst 原来的样子 gy 上"""
    flip, F, now = Vector((1, 1, -1)), _twin_frame(src), read_spine(src)
    D = src.matrix_world @ gx["M"].inverted_safe()
    X = F @ FLIP @ F.inverted_safe()
    dst.matrix_world = X @ D @ X.inverted_safe() @ gy["M"]
    out = []
    for n, a, b in zip(now, gx["S"], gy["S"]):
        e = dict(b, co=b["co"] + (n["co"] - a["co"]) * flip, man=n["man"], att=n["att"],
                 r=max(b["r"] + n["r"] - a["r"], 0.02), t=b["t"] - n["t"] + a["t"], th=max(b.get("th", 1.0) + n.get("th", 1.0) - a.get("th", 1.0), 0.02))
        for k in ("hl", "hr"):
            if n[k] is None:
                e[k] = None
            elif a[k] is not None and b[k] is not None:
                e[k] = b[k] + (n[k] - a[k]) * flip
            else:
                e[k] = e["co"] + (n[k] - n["co"]) * flip
        out.append(e)
    write_spine(dst.data, out)
    Fn, Wn = list(src.get("hc_free", [])), list(src.get("hc_hugw", []))
    if len(Fn) == len(gx["F"]) == len(gy["F"]) == 3 * len(out) and len(Wn) == len(gx["W"]) == len(gy["W"]):
        hug_save(dst, [dict(d, f=Vector(gy["F"][3 * i:3 * i + 3]) + (Vector(Fn[3 * i:3 * i + 3]) - Vector(gx["F"][3 * i:3 * i + 3])) * flip,
                            h=gy["W"][i] + Wn[i] - gx["W"][i]) for i, d in enumerate(out)])
    dst.update_tag()
    len_note(dst)


def _twin_num(key, new, was, other):
    """一项参数：另一边原来是 other，这边从 was 变成 new，另一边该是多少（None = 照抄）"""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if isinstance(new, tuple) and isinstance(was, tuple) and isinstance(other, tuple) and len(new) == len(was) == len(other) and all(map(num, new)):
        return None if all(abs(a - b) < 1e-6 for a, b in zip(was, other)) else tuple(o + n - w for n, w, o in zip(new, was, other))
    if not (num(new) and num(was) and num(other)):
        return None
    if key in _TWIST:   # 左右方向相反的
        return None if abs(was + other) < 1e-6 else -(other - new + was)
    return None if abs(was - other) < 1e-6 else type(new)(other + new - was)


def _twin_write(src, dst, key, val):
    """把 src 的一项参数抄到对称的另一边"""
    if key[1:] in BASE_PROPS:
        setattr(dst, key[1:], val)
    elif key == "#extra":   # 发根轮廓、表面雕刻：左右反过来
        import numpy as np
        ring, form = extra_get(src.data)
        if ring is not None:
            ring = (ring * (1.0, 1.0, -1.0))[::-1]
        if form is not None:
            u = (FORM_N // 2 - np.arange(FORM_N)) % FORM_N
            form = form[:, u] * (-1.0, 1.0, 1.0)
        extra_set(dst.data, ring, form)
        dst.data["hc_xv"] = val
    elif key == "#shape":
        F = _twin_frame(src)
        if dst.get("hc_tube"):   # tube：位置、旋转、缩放一起镜像（发环的宽面朝哪跟着物体的 Z 轴）
            dst.matrix_world = F @ FLIP @ F.inverted_safe() @ src.matrix_world @ Matrix.Diagonal((1, 1, -1, 1))
            S_ = read_spine(src)
            for e in S_:
                for k in ("co", "hl", "hr"):
                    if e[k] is not None:
                        e[k].z = -e[k].z
                e["t"] = -e["t"]
            if dst.data.twist_mode != src.data.twist_mode:
                dst.data.twist_mode = src.data.twist_mode
            write_spine(dst.data, S_)
            F_ = list(src.get("hc_free", []))
            if len(F_) == 3 * len(S_):   # 贴头：放开时的位置也镜像过去
                hug_save(dst, [dict(d, f=Vector((F_[3 * i], F_[3 * i + 1], -F_[3 * i + 2])), h=h) for (i, d), h in zip(enumerate(S_), src["hc_hugw"])])
            dst.update_tag()
            len_note(dst)
            return
        X = dst.matrix_world.inverted_safe() @ F @ FLIP @ F.inverted_safe() @ src.matrix_world
        S_ = read_spine(src)
        for e in S_:
            for k in ("co", "hl", "hr"):
                if e[k] is not None:
                    e[k] = X @ e[k]
            e["t"] = -e["t"]
        write_spine(dst.data, S_)
    else:
        mod = next(m for m in dst.modifiers if m.type == "NODES" and m.node_group)
        try:
            it = next((x for x in mod.node_group.interface.items_tree if getattr(x, "name", "") == key), None)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and hasattr(it, "min_value"):
                val = min(max(val, it.min_value), it.max_value)
            mod_input(mod, key, -val if key in _TWIST else val)
        except (KeyError, TypeError, AttributeError):
            return
    dst.update_tag()
    if key == "#shape":
        len_note(dst)


def _twin_sync(undone=False):
    """谁变了就抄给另一边。undone：刚撤回 / 重做完（两边都变了，但撤回的记录里可能只有带头的那边是对的）"""
    if _twin_busy[0]:
        return
    sc = bpy.context.scene
    if sc is None or not sc.hc_settings.pair_sync:
        _twin_seen.clear()
        _twin_geo.clear()
        return
    _twin_busy[0] += 1
    try:
        names = set()
        for a, b in _twin_pairs(sc):
            for x, y in _twin_parts(a, b):
                names |= {x.name, y.name}
                vx, vy, ox, oy = _twin_read(x), _twin_read(y), _twin_seen.get(x.name), _twin_seen.get(y.name)
                wrote = None
                if ox is not None and oy is not None:
                    for k in vx:
                        if k not in vy or k not in ox or k not in oy:
                            continue
                        cx, cy = vx[k] != ox[k], vy[k] != oy[k]
                        if cx and cy:
                            lead = _twin_lead.get((x.name, k)) if undone else None
                            cx, cy = lead == x.name, lead == y.name
                        if cx or cy:
                            p, q, v = (x, y, vx[k]) if cx else (y, x, vy[k])
                            op, oq = (ox, oy) if cx else (oy, ox)
                            gp, gq = _twin_geo.get(p.name), _twin_geo.get(q.name)
                            if k == "#shape" and gp and gq and p.get("hc_apart") and len(read_spine(p)) == len(gp["S"]) == len(gq["S"]):
                                _twin_add(p, q, gp, gq)
                            elif k == "#extra" and gp and gq and p.get("hc_apart"):   # 表面雕刻：把这次刷的加过去
                                import numpy as np
                                ring, form = extra_get(p.data)
                                zero = np.zeros((FORM_N, FORM_N, 3))
                                add = (form if form is not None else zero) - (gp["form"] if gp["form"] is not None else zero)
                                u = (FORM_N // 2 - np.arange(FORM_N)) % FORM_N
                                new = (gq["form"] if gq["form"] is not None else zero) + add[:, u] * (-1.0, 1.0, 1.0)
                                extra_set(q.data, (ring * (1.0, 1.0, -1.0))[::-1] if ring is not None else None, new if np.abs(new).max() > 1e-7 else None)
                                q.data["hc_xv"] = v
                                q.update_tag()
                            else:
                                keep = _twin_num(k, v, op[k], oq[k]) if k[0] != "#" or k[1:] in BASE_PROPS else None
                                _twin_write(p, q, k, v if keep is None else keep)
                            _twin_lead[(x.name, k)] = _twin_lead[(y.name, k)] = p.name
                            wrote = q
                if wrote is not None:
                    vx, vy = _twin_read(x), _twin_read(y)
                for o, v, was in ((x, vx, ox), (y, vy, oy)):
                    if was is None or wrote is not None or v.get("#shape") != was.get("#shape") or v.get("#extra") != was.get("#extra") or o.name not in _twin_geo:
                        _twin_geo[o.name] = _twin_shape(o)
                _twin_seen[x.name], _twin_seen[y.name] = vx, vy
        for n in set(_twin_seen) - names:
            del _twin_seen[n]
            _twin_geo.pop(n, None)
    finally:
        _twin_busy[0] -= 1


def _twin_switch():
    """左右对称刚关掉 / 打开。打开时看哪几对被单独改过形状：只有这些以后留着差别，其余的一直是完全镜像"""
    _twin_reset()
    if not bpy.context.scene.hc_settings.pair_sync:
        return
    for a, b in _twin_pairs(bpy.context.scene):
        for x, y in _twin_parts(a, b):
            p, q = _twin_shape(x), _twin_shape(y)
            if p is None or q is None:
                continue
            twin_apart(x, y, not _twin_same(p, q) or not _twin_same_form(p["form"], q["form"]))


def twin_apart(x, y, on):
    for o in (x, y):
        if on:
            o["hc_apart"] = 1
        elif "hc_apart" in o:
            del o["hc_apart"]


def _twin_same_form(f, g):
    import numpy as np
    zero = np.zeros((FORM_N, FORM_N, 3))
    f, g = f if f is not None else zero, g if g is not None else zero
    return np.abs(f[:, (FORM_N // 2 - np.arange(FORM_N)) % FORM_N] * (-1.0, 1.0, 1.0) - g).max() < 2e-5


def _twin_reset():
    """重新记住现在的样子（不同步）"""
    _twin_seen.clear()
    _twin_geo.clear()
    try:
        _twin_sync()
    except (AttributeError, KeyError, ReferenceError, RuntimeError) as e:
        print("HG Hair Cards: pairs", e)


def _twin_copy(src, dst):
    """新补出来的另一边：把这边调过的参数、形状整套抄过去"""
    groom_mirror(src, dst)
    pairs = [(src, dst)]
    s, t = src.get("hc_tail"), dst.get("hc_tail")
    if _alive(s) and _alive(t):
        pairs.append((s, t))
    for o in extra_tubes(src):
        pairs.append((o, _tube_copy_to(bpy.context, o, dst)))
    for p, q in pairs:
        for k, v in _twin_read(p).items():
            _twin_write(p, q, k, v)


@persistent
def _twin_depsgraph(scene, depsgraph):
    if _twin_busy[0] or _undo_busy[0] or _REVEAL[0] or depsgraph.mode != "VIEWPORT":
        return
    if not (depsgraph.id_type_updated("OBJECT") or depsgraph.id_type_updated("CURVE")):
        return
    try:
        _twin_sync()
    except (AttributeError, KeyError, ReferenceError, RuntimeError, StopIteration) as e:
        print("HG Hair Cards: pairs", e)


def _twin_after_undo():
    """等 Blender 把撤回后的位置算好再对一遍（刚撤回时物体位置还是旧的）"""
    if not bpy.app.timers.is_registered(_twin_undone):
        bpy.app.timers.register(_twin_undone, first_interval=0.02)


def _twin_undone():
    try:
        bpy.context.view_layer.update()
        _twin_sync(undone=True)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, StopIteration) as e:
        print("HG Hair Cards: pairs", e)


@persistent
def _twin_load_post(*_):
    _twin_busy[0] = 0
    _twin_lead.clear()
    _twin_reset()


def _pen_forget(b):
    """手动删掉一组时：它的线也不再管这一块。这条线别的组都没了，就把线也删掉"""
    key, body = b.get("hc_pen_key"), b.get("hc_body")
    if not key or not _alive(body):
        return
    others = [o for o in bpy.data.objects if o != b and hair_kind(o) == "base" and o.get("hc_body") == body
              and str(o.get("hc_pen_key", ""))[:8] == key[:8]]
    for ob in _pen_lines(body):
        ln = _PenLine.from_json(ob[PEN_KEY])
        if ln.uid == key[:8]:
            if not others:
                _pen_remove(ob)
            else:
                ln.skip.add(key[8:])
                ob[PEN_KEY] = ln.to_json()


def _delete_set(b):
    """删掉一整组：底座、发尾"""
    for o in tubes_of(b) + [b]:
        remove_hair(o)


def delete_set(b):
    """用户手动删一整组：连它画的线一起处理，旁边那组的中缝变回普通发际线"""
    _pen_forget(b)
    _delete_set(b)
    _mark_partings()


def _pen_make(op, context, body, create=True, only=None):
    with _TwinHold():
        clump = S(context).make == "CLUMP"
        out = clump_make(op, context, body, create and clump, only)
        return (_pen_make_(op, context, body, create and not clump, only) if not clump or not create else False) or out


def _pen_make_(op, context, body, create=True, only=None):
    """按现在的线生成 / 更新。已经有的组：线没变就完全不碰；变了只换底座的形状，发尾、参数都留着。
    create=False：只更新已经生成的；only：只有这条线（编号）能新建"""
    import hashlib
    import numpy as np
    st = S(context)
    context.view_layer.update()
    doc = _PenDoc(context, body)
    rings, left = _pen_rings(doc)
    mine = {o.get("hc_pen_key") for o in clumps_of(body)}
    rings = [r for r in rings if r["key"] not in mine]
    M, Mi = body.matrix_world.copy(), body.matrix_world.inverted()
    have = {o["hc_pen_key"]: o for o in context.scene.objects
            if hair_kind(o) == "base" and o.get("hc_pen_key") and o.get("hc_body") == body}
    cen = lambda P: sum(P, Vector()) / len(P)
    for r in rings:
        r["sig"] = hashlib.md5(np.round(np.array([tuple(p) for p in r["P"]]), 5).tobytes()).hexdigest()
        r["base"] = have.pop(r["key"], None)
    # 圈被分开 / 合起来以后编号会变：剩下的按位置认领
    for r in rings:
        if r["base"] is None and have:
            c0, size = cen(r["P"]), max((p - cen(r["P"])).length for p in r["P"])
            k = min(have, key=lambda k: (Vector(have[k]["hc_pen_cen"]) - c0).length)
            if (Vector(have[k]["hc_pen_cen"]) - c0).length < 0.6 * size and k[:8] == r["key"][:8]:
                r["base"] = have.pop(k)
    skip = {it["line"].uid: it["line"].skip for it in doc.items}
    by_key = {r["key"]: r for r in rings}
    c = None
    made, changed, bad = [], 0, 0
    gathers = {}
    for r in rings:
        base = r["base"]
        if base is None and (not create or only is not None and r["key"][:8] != only or r["key"][8:] in skip.get(r["key"][:8], ())) or base is not None and base.get("hc_pen_sig") == r["sig"]:
            if base is not None:
                base["hc_pen_key"] = r["key"]
                if "hc_gather" in base:
                    gathers[r["key"]] = Vector(base["hc_gather"])
            continue
        c = c or _zone_cache(body, context)
        z = _pen_zone(c, M, r)
        pat = _zone_patch(context, c, z) if z else None
        if pat is None:
            bad += 1
            continue
        co, nr, faces, ring = pat
        nb, used, cen_, mat, arm, bone = _new_base(context, body, co, nr, faces, ring,
                                                   (_set_name() if base is None else "_tmp") + "_Base")
        ed = [0.0] * len(used)
        nb.data.attributes["hc_edge"].data.foreach_get("value", ed)
        deep = max(ed)
        tw = gathers.get(r.get("twin"))
        want = M @ Vector((-(Mi @ tw).x, (Mi @ tw).y, (Mi @ tw).z)) if tw is not None else None
        if base is None:
            base = nb
            gn_input(base, "发际线过渡 Hairline Blend", min(0.025, 0.6 * deep))   # 小圈：变薄、虚化的那一条也窄一点
            gn_input(base, "发际线虚化 Hairline Fade", min(0.02, 0.35 * deep))
            tb = by_key.get(r.get("twin"), {}).get("base")
            mode = _set_mode(tb) if _alive(tb) else st.tail   # 补另一边的：和这边用一样的发尾
            g, n = _set_gather(base, co, nr, used, ed, body, mode, want)
            tail = _set_add_tail(context, base, body, g, n, mode, mat, c["bvh"], arm, bone)
            made.append((base, tail))
            if _alive(tb) and tb not in [m[0] for m in made] and st.pair_sync:
                context.view_layer.update()
                _twin_copy(tb, base)
            elif _alive(tb) and mode == "BOW" and st.pair_sync:   # 两边一起新做的蝴蝶结：照着先做的那边，完全对称
                context.view_layer.update()
                _twin_copy(tb, base)
                base_flow(base, tail_gather(base["hc_tail"]))
            r["base"] = base
        else:   # 换形状：新的网格放进原来的底座里
            gr = groom_of(base) if groomed(base) else None
            fine = _median_edge(base)
            zones = zone_grab(base)
            old = base.data
            base.data = nb.data
            base["hc_loop"] = [list(co[i] - cen_) for i in ring]
            bpy.data.objects.remove(nb)
            if old.users == 0:
                bpy.data.meshes.remove(old)
            base.data.name = base.name
            base.matrix_world = Matrix.Translation(cen_)
            context.view_layer.update()
            zone_put(base, zones)
            if gr is not None:   # 雕过的形状、发流、边缘搬到新网格上
                if fine < 0.6 * _median_edge(base):
                    groom_refine(base, keep_look=False)
                groom_transfer(gr, base, gr.bvh)
            t = base.get("hc_tail")
            mode = _set_mode(base)
            g, n = _set_gather(base, co, nr, used, ed, body, mode, want)
            if base.get("hc_pen_key") != r["key"]:   # 圈被分成两组 / 合成一组：发尾重新做，放到新的正中间
                old_g = Vector(base["hc_gather"]) if "hc_gather" in base else None
                _drop_tail(base)
                if old_g is not None:   # 自己另外加的 tube 跟着搬过去
                    for x in extra_tubes(base):
                        x.matrix_world = Matrix.Translation(g + n * 0.004 - old_g) @ x.matrix_world
                t = _set_add_tail(context, base, body, g, n, mode, mat, c["bvh"], arm, bone)
            elif _alive(t):
                G = tail_gather(t)
                if min((p - G).length for p in co) > 0.045:   # 圈挪走了，发尾已经不在上面：整个搬过去
                    X = Matrix.Translation(g + n * 0.004 - Vector(base.get("hc_gather", G)))
                    for x in tubes_of(base):
                        x.matrix_world = X @ x.matrix_world
                    context.view_layer.update()
                    G = tail_gather(t)
                    base["hc_gather"], base["hc_gather_n"] = list(g + n * 0.004), list(n)
                base_flow(base, G)
            else:
                G = Vector(base["hc_gather"]) if "hc_gather" in base else g + n * 0.004
                if min((p - G).length for p in co) > 0.01:
                    X = Matrix.Translation(g + n * 0.004 - G)
                    for x in extra_tubes(base):
                        x.matrix_world = X @ x.matrix_world
                    G = g + n * 0.004
                    base["hc_gather"], base["hc_gather_n"] = list(G), list(n)
                base_flow(base, G)
            base.update_tag()
            changed += 1
        base["hc_pen_key"], base["hc_pen_sig"] = r["key"], r["sig"]
        base["hc_pen_cen"] = list(cen(r["P"]))
        gathers[r["key"]] = Vector(base["hc_gather"])
    # 圈还在、但这一块已经没有了（分割线删掉了、对称关掉了）：多出来的那组删掉；整条线都删了的留着
    ids = {it["line"].uid for it in doc.items}
    gone = 0
    for k, b in have.items():
        if k[:8] in ids and not bad:
            _delete_set(b)
            gone += 1
    context.view_layer.update()
    _mark_partings()
    if made:
        st.pen_show = False
        for o in context.selected_objects:
            o.select_set(False)
        for b, t in made:
            b.select_set(True)
        context.view_layer.objects.active = made[0][0]
        st.last_batch = "|".join(t.name for b, _ in made for t in tubes_of(b))
    msg = []
    if made:
        msg.append("新做了 %d 组底座%s" % (len(made), "" if st.tail == "NONE" else " + 发尾"))
    if changed:
        msg.append("更新了 %d 组" % changed)
    if gone:
        msg.append("去掉了 %d 组（线上已经没有这一块）" % gone)
    if create and left:
        msg.append("有 %d 条线没闭合，没用上（点回第一个点闭合）" % left)
    if bad:
        msg.append("有 %d 个圈太小或太弯，没做出来" % bad)
    if create and not msg:
        msg.append("线没有变化，不用更新" if rings else "还没有圈：点 Pen 在头皮上画一个闭合的圈")
    if msg:
        op.report({"WARNING"} if bad or (create and left) or (create and not rings) else {"INFO"}, "；".join(msg))
    return bool(made or changed or gone)


class HC_OT_pen_make(bpy.types.Operator):
    """每个闭合的圈生成一组：底座 + 发包 / 马尾（或只要底座）。已经有的组不会重做，只有线改过的才更新形状"""
    bl_idname = "hc.pen_make"
    bl_label = "生成底座 + 发尾 Make Hair Sets"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(_pen_lines(_zone_body(context)))

    def execute(self, context):
        body = _zone_body(context)
        S(context).body = body
        return {"FINISHED"} if _pen_make(self, context, body) else {"CANCELLED"}


def _swap_tail(context, b, mode):
    """换掉这一组的发尾，汇合点保留"""
    body = b["hc_body"]
    t = b.get("hc_tail")
    lines, keep = [], {}
    if _alive(t):
        lines, keep = guide_all(t), dict(_guide_values(t.hgg))
        lines += [x for g_ in lines for x in guide_layers(g_)]
        for x in lines:   # 发流线（连同上面的发片、效果）留给新的发尾
            del x["hg_guides_of"]
            x.parent = None
        g = tail_gather(t)
    else:
        g = Vector(b["hc_gather"]) if "hc_gather" in b else b.matrix_world.translation
    _drop_tail(b)
    bvh = build_body_bvh(body, context)
    g, n, _, _ = bvh.find_nearest(g)
    arm = body.find_armature()
    tail = _set_add_tail(context, b, body, g, n, mode, gn_input(b, "材质 Material"), bvh, arm, find_head_bone(arm))
    for x in lines:
        if tail is None:
            if _alive(x) and not x.get("hgg_layer_of"):
                x["hg_guides_of"] = b
                guide_drop(x)
            continue
        x["hg_guides_of"] = tail
        _guide_follow(x, tail)
        _GUIDE_STALE.add(x.name)
    if tail is not None and lines:
        _GUIDE_SYNC[0] = True
        for k, v in keep.items():
            if v is not None:
                setattr(tail.hgg, k, v)
        _GUIDE_SYNC[0] = False


class HC_OT_set_tail(bpy.types.Operator):
    """把这一组的发尾换成发包 / 马尾 / 不要（底座不变）；开着“左右一起调”时，对称的另一组一起换"""
    bl_idname = "hc.set_tail"
    bl_label = "换发尾 Change Tail"
    bl_options = {"REGISTER", "UNDO"}
    name: bpy.props.StringProperty()
    mode: bpy.props.EnumProperty(items=[("BUN", "发包", ""), ("PONYTAIL", "马尾", ""), ("BOW", "蝴蝶结", ""), ("NONE", "无", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        b = bpy.data.objects.get(self.name)
        if hair_kind(b) != "base" or not _alive(b.get("hc_body")):
            return {"CANCELLED"}
        with _TwinHold():
            for x in _with_twins([b]):
                _swap_tail(context, x, self.mode)
            t = twin_of(b)
            if t is not None and self.mode == "BOW":   # 完全对称
                context.view_layer.update()
                _twin_copy(b, t)
                base_flow(t, tail_gather(t["hc_tail"]))
        for o in context.selected_objects:
            o.select_set(False)
        b.select_set(True)
        context.view_layer.objects.active = b
        return {"FINISHED"}


def _set_line(b):
    """这组底座是哪条线做的：(线物体, 线)；线已经删了 = (None, None)"""
    body, key = b.get("hc_body"), str(b.get("hc_pen_key") or "")
    for ob in _pen_lines(body) if key and _alive(body) else []:
        ln = _PenLine.from_json(ob[PEN_KEY])
        if ln.uid == key[:8]:
            return ob, ln
    return None, None


class HC_OT_set_sym(bpy.types.Operator):
    """这一组开 / 关左右对称。开：另一边补上一组一样的；关：去掉对称出来的那一组"""
    bl_idname = "hc.set_sym"
    bl_label = "左右对称 Symmetry"
    bl_options = {"REGISTER", "UNDO"}
    name: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _pen_tool is None

    def execute(self, context):
        b = bpy.data.objects.get(self.name)
        ob, ln = _set_line(b) if hair_kind(b) == "base" else (None, None)
        if ob is None:
            self.report({"WARNING"}, "这组的线已经删掉了，不能再开关对称")
            return {"CANCELLED"}
        ln.sym, ln.skip = not ln.sym, set()
        ob[PEN_KEY] = ln.to_json()
        _pen_make(self, context, b["hc_body"], create=ln.sym, only=ln.uid)
        return {"FINISHED"}


def _mark_partings(bases=None):
    """底座的边哪些是中缝：紧挨着另一组底座的边（5 毫米以内）。写到 hc_part（1 = 中缝，0 = 普通发际线）"""
    import numpy as np
    from mathutils.kdtree import KDTree
    allb = [o for o in bpy.data.objects if hair_kind(o) == "base" and "hc_loop" in o and o.users_collection]
    ring = {o.name: [o.matrix_world @ Vector(p) for p in o["hc_loop"]] for o in allb}
    for o in allb:
        if bases is not None and o not in bases:
            continue
        pts, segs, segn = [], [], []   # 旁边那几组的边：点、每个点往后的那一小段、前后是哪两段
        for x in allb:
            if x != o and x.get("hc_body") == o.get("hc_body"):
                R = ring[x.name]
                n0 = len(pts)
                for a, c in zip(R, R[1:] + R[:1]):   # 边上加密，两边的点不用正好对上
                    k = max(int((c - a).length / 0.002), 1)
                    pts += [a.lerp(c, t / k) for t in range(k)]
                n = len(pts) - n0
                segs += [(pts[n0 + i], pts[n0 + (i + 1) % n]) for i in range(n)]
                segn += [(n0 + (i - 1) % n, n0 + (i + 1) % n) for i in range(n)]
        me = o.data
        nv = len(me.vertices)
        val, rim = np.zeros(nv), _attr_get(me, "hc_edge")
        if pts:
            kd = KDTree(len(pts))
            for i, p in enumerate(pts):
                kd.insert(p, i)
            kd.balance()
            R = ring[o.name]
            on = []
            for a, p, c in zip(R[-1:] + R[:-1], R, R[1:] + R[:1]):   # 对面在线的侧面才是中缝；在线的前方 = 发际线走到中缝这一头了，不算
                k = kd.find(p)[1]
                near = min((e + (f - e) * min(max((p - e).dot(f - e) / max((f - e).length_squared, 1e-18), 0.0), 1.0) for e, f in (segs[k], segs[segn[k][0]], segs[segn[k][1]])),
                           key=lambda x: (x - p).length)
                to = near - p
                side = all(abs(to.dot((v - u).normalized())) <= 0.35 * to.length for u, v in ((a, p), (p, c)))
                on.append(1.0 if to.length < 0.005 and side else 0.0)
            on = [min(x, max(on[i - 1], on[(i + 1) % len(on)])) for i, x in enumerate(on)]   # 单独一个点的不算
            if any(on):
                kr = KDTree(len(R))
                for i, p in enumerate(R):
                    kr.insert(p, i)
                kr.balance()
                M = o.matrix_world
                W = [M @ v.co for v in me.vertices]
                kv = KDTree(nv)
                for i, p in enumerate(W):
                    kv.insert(p, i)
                kv.balance()
                free = [kv.find(p)[1] for p, x in zip(R, on) if not x]
                far = edge_distance(W, [tuple(f.vertices) for f in me.polygons], free)   # 离真正的发际线（不算中缝）多远
                rim = np.array([far.get(i, 1.0) for i in range(nv)])
                val = np.array([on[kr.find(M @ v.co)[1]] for v in me.vertices])
                E = np.empty(len(me.edges) * 2, dtype=np.int64)
                me.edges.foreach_get("vertices", E)
                E = E.reshape(-1, 2)
                deg = np.maximum(np.bincount(E.ravel(), minlength=nv), 1)
                for _ in range(6):   # 中缝和发际线相接的地方慢慢过渡
                    val = 0.5 * val + 0.5 * (np.bincount(E[:, 0], val[E[:, 1]], nv) + np.bincount(E[:, 1], val[E[:, 0]], nv)) / deg
        for name, x in (("hc_part", val), ("hc_rim", rim if rim is not None else np.ones(nv))):
            old = _attr_get(me, name)
            if old is None or np.abs(old - x).max(initial=0.0) > 1e-5:
                _attr_set(me, name, x)
                me.update()
                o.update_tag()


class HC_OT_zone_item(bpy.types.Operator):
    """选中 / 删掉这一整组（底座、发尾一起）"""
    bl_idname = "hc.zone_item"
    bl_label = "组合 Hair Set"
    bl_options = {"REGISTER", "UNDO"}
    name: bpy.props.StringProperty()
    delete: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        b = bpy.data.objects.get(self.name)
        if hair_kind(b) != "base":
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        objs = [b] + tubes_of(b)
        if self.delete:
            delete_set(b)
            return {"FINISHED"}
        for o in context.selected_objects:
            o.select_set(False)
        for o in objs:
            if o.visible_get():
                o.select_set(True)
        context.view_layer.objects.active = b
        return {"FINISHED"}


def _set_mode(b):
    t = b.get("hc_tail")
    if not _alive(t):
        return "NONE"
    if t.get("hc_tube") == "STEM":
        return "BOW"
    try:
        return "PONYTAIL" if gn_input(t, "马尾 Ponytail") else "BUN"
    except (KeyError, AttributeError):
        return "BUN"


# ---------------------------------------------------------------------------
# 头发的形体：一条中心线 + 截面。另外两份数据存在同一条曲线里（跟着物体复制、撤回、保存）：
#   发根的轮廓（闭合的一圈，画的范围）；表面雕刻（FORM_N × FORM_N 的格子，每格往外 / 往旁边推了多少，记在当地的坐标里，
#   所以改长短、粗细、弯曲、贴头以后，雕过的起伏跟着走）
# ---------------------------------------------------------------------------
FORM_N = 48
UNDER = ("压在这簇上 Over 1", "压在这簇上 Over 2", "压在这簇上 Over 3", "压在这簇上 Over 4")
LOCK_N = 12   # 每一撮的截面分几格
LOCK_FLAT = 0.62   # 每一撮有多扁


def extra_get(cu):
    """(发根轮廓 N×3 或 None, 表面雕刻 48×48×3 或 None)"""
    import numpy as np
    ring = form = None
    for sp in list(cu.splines)[2:]:
        a = np.empty(len(sp.points) * 4, np.float32)
        sp.points.foreach_get("co", a)
        a = a.reshape(-1, 4)[:, :3].astype(np.float64)
        if sp.use_cyclic_u:
            ring = a
        elif len(a) == FORM_N ** 2:
            form = a.reshape(FORM_N, FORM_N, 3)
    return ring, form


def extra_set(cu, ring, form):
    import numpy as np
    want = [(True, ring)] if ring is not None else []
    want += [(False, form.reshape(-1, 3))] if form is not None and np.abs(form).max() > 1e-9 else []
    have = list(cu.splines)[2:]
    if [(sp.use_cyclic_u, len(sp.points)) for sp in have] != [(c, len(a)) for c, a in want]:
        for i in range(len(cu.splines) - 1, 1, -1):
            cu.splines.remove(cu.splines[i])
        for c, a in want:
            sp = cu.splines.new("POLY")
            sp.points.add(len(a) - 1)
            sp.use_cyclic_u = c
    for (c, a), sp in zip(want, list(cu.splines)[2:]):
        sp.points.foreach_set("co", np.concatenate([a, np.ones((len(a), 1))], 1).astype("f").ravel())
    cu["hc_xv"] = (cu.get("hc_xv", 0) + 1) % 1000000


# ---- 贴头：每个控制点有一个“放开时的位置”和自己的加减；实际位置 = 往头皮拉近多少。
#      用别的办法挪过的点（拖点、撤回）：以现在的位置为准，不会被拉回去
def hug_load(o, S_):
    H, P = o.hc_hug, list(o.get("hc_hugp", []))
    F, W = list(o.get("hc_free", [])), list(o.get("hc_hugw", []))
    ok = len(W) == len(S_) and len(F) == len(P) == 3 * len(S_)
    for i, d in enumerate(S_):
        if ok and (d["co"] - Vector(P[3 * i:3 * i + 3])).length < 2e-5:
            d["f"], d["h"] = Vector(F[3 * i:3 * i + 3]), W[i]
        else:
            d["f"], d["h"] = d["co"].copy(), -H
    return S_


def hug_save(o, S_):
    o["hc_free"] = [x for d in S_ for x in d["f"]]
    o["hc_hugp"] = [x for d in S_ for x in d["co"]]
    o["hc_hugw"] = [float(d["h"]) for d in S_]


def hug_solve(o, S_, bvh, ids=None):
    """按贴头的程度重新放这些点（第一个点是发根，不动）"""
    M, Mi = o.matrix_world, o.matrix_world.inverted_safe()
    R = gn_input(o, "粗细 Radius") * gn_input(o, "截面扁平 Flatten")
    for i in ids if ids is not None else range(1, len(S_)):
        if i == 0:
            continue
        d = S_[i]
        t = min(max(o.hc_hug + d["h"], -1.0), 1.0)
        p = M @ d["f"]
        loc, n, _, dist = bvh.find_nearest(p)
        if loc is None:
            continue
        if t >= 0:
            t *= 1.0 - min(max((dist - 0.10) / 0.08, 0.0), 1.0)   # 垂在半空、离身体很远的那段不硬拽
            p = p.lerp(loc + n * (R * d["r"] * d.get("th", 1.0) * 0.55 + 0.001), t)
        else:
            p = p + n * (-t * 0.04)
        if t > 0 and o.get("hc_tube") == "CLUMP":   # 越过头最宽的地方以后直着垂下来，不跟着下巴、脖子往里收（贴到 100% 才完全跟着）
            prev, side = M @ S_[i - 1]["co"], Vector((n.x, n.y, 0.0))
            if side.length > 0.3 and p.z < prev.z:
                side.normalize()
                over = (prev - p).dot(side) - (prev.z - p.z) * (0.12 + 1.2 * t ** 3)
                if over > 0:
                    p = p + side * min(over, max((M @ d["f"] - p).dot(side), 0.0) + 0.01)
        d["co"] = Mi @ p
        d["man"] = False
    auto_handles(S_)


def _hug_changed(self, context):
    _form_changed(self, False)


def _len_changed(self, context):
    _form_changed(self, True)


def _form_changed(self, cut):
    """“贴头”“长度”（cut）滑杆：左右两边一起"""
    if _FORM_BUSY[0] or hair_kind(self) != "tail":
        return
    _FORM_BUSY[0] = True
    try:
        was = list(self.get("hc_was") or ()) or None   # 改之前的贴头、长度
        with _TwinHold():
            for x in _with_twins([self]):
                if x != self:
                    for i, k in enumerate(("hc_hug", "hc_len")):
                        mine, its = getattr(self, k), getattr(x, k)
                        if was is None or abs(its - was[i]) < 1e-4:
                            setattr(x, k, mine)
                        elif i == 0 or cut:
                            setattr(x, k, its + mine - was[i])
                    if not self.get("hc_apart"):   # 照着这边镜像。各算各的，靠近中线的地方左右会算得不一样
                        _twin_write(self, x, "#shape", None)
                        x.hc_hug, x.hc_len = self.hc_hug, self.hc_len
                        continue
                body = _body_of(x)
                if body is None:
                    continue
                T = TubeSculpt(x, build_body_bvh(body, bpy.context))
                if cut and abs(T.length() - x.hc_len) > 5e-4:
                    T.set_length(x.hc_len)
                hug_solve(x, T.S, T.bvh)
                T.write()
                if not cut:
                    len_note(x)
            for x in _with_twins([self]):
                x["hc_was"] = [x.hc_hug, x.hc_len]
    finally:
        _FORM_BUSY[0] = False


_FORM_BUSY = [False]


def len_note(o):
    """形状改过：把“长度”滑杆对上现在的长度"""
    was, _FORM_BUSY[0] = _FORM_BUSY[0], True
    try:
        o.hc_len = TubeSculpt(o, None).length()
        o["hc_was"] = [o.hc_hug, o.hc_len]
    finally:
        _FORM_BUSY[0] = was


def _spine_split(S, i, u):
    """在第 i 段的 u 处加一个控制点，形状基本不变"""
    a, b, w = S[i], S[i + 1], 1 - u
    p = a["co"] * w ** 3 + a["hr"] * (3 * w * w * u) + b["hl"] * (3 * w * u * u) + b["co"] * u ** 3
    d = dict(co=p, hl=None, hr=None, man=False, att=None, **{k: a[k] * w + b[k] * u for k in ("r", "t", "th", "f", "h") if k in a})
    S.insert(i + 1, d)
    a["man"] = b["man"] = False
    auto_handles(S)


def tube_lattices(o, dg):
    """算好的形体拆成一根根管子：[{P 一圈圈的点（世界坐标，末列 = 首列）, v 自己的几成, ev 在整块里的几成, lock 第几撮（0 = 一整块）, lu 朝哪边, N / B 坐标轴}]"""
    import numpy as np
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        n = len(me.vertices)
        P = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", P)
        u, v, e = (_attr_get(me, k) for k in ("hc_gu", "hc_gv", "hc_ev"))
        lock, lu = (_attr_get(me, k) if k in me.attributes else np.zeros(n) for k in ("hc_lock", "hc_lu"))
        N, B_ = _attr_get(me, "hc_fn", 3), _attr_get(me, "hc_fb", 3)
    finally:
        ev.to_mesh_clear()
    M = np.array(o.matrix_world)
    P = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    rot = (M[:3, :3] / o.matrix_world.median_scale).T
    out = []
    lock = np.round(lock).astype(int)
    for k in np.unique(lock[lock >= 0]):   # -1 = 发根下面垫的那层
        ids = np.nonzero(lock == k)[0]
        ids = ids[np.lexsort((np.round(u[ids], 5), np.round(v[ids], 6)))]
        K = (LOCK_N if k else FORM_N) + 1
        g = ids.reshape(-1, K)
        out.append(dict(P=P[g], v=v[g[:, 0]], ev=e[g[:, 0]], lock=int(k), lu=float(lu[ids[0]]), N=N[g[:, 0]] @ rot, B=B_[g[:, 0]] @ rot))
    return out


class TubeSculpt:
    """一块头发（一簇、马尾、发包、发束）的雕刻数据：中心线 + 表面的起伏"""

    def __init__(self, o, bvh):
        self.o, self.bvh = o, bvh
        self.M = o.matrix_world.copy()
        self.Mi = self.M.inverted_safe()
        self.S = hug_load(o, auto_handles(read_spine(o)))
        self.ring, self.form = extra_get(o.data)
        self.X = None
        self.formed = False
        b = base_of_tube(o)
        self.pin = o.get("hc_tube") == "CLUMP" or b is not None and b.get("hc_tail") == o   # 发根不动

    def copy_S(self, S):
        return [{k: (v.copy() if isinstance(v, Vector) else v) for k, v in d.items()} for d in S]

    def snapshot(self):
        return self.copy_S(self.S), None if self.form is None else self.form.copy()

    def restore(self, s):
        self.S, self.form, self.formed = self.copy_S(s[0]), None if s[1] is None else s[1].copy(), True
        self.write()

    def write(self):
        write_spine(self.o.data, self.S)
        hug_save(self.o, self.S)
        if self.formed:
            extra_set(self.o.data, self.ring, self.form)
        self.o.update_tag()

    def length(self):
        D = bezier_dense(self.S)
        return sum((b[0] - a[0]).length for a, b in zip(D, D[1:])) * self.M.median_scale

    def set_length(self, L):
        """变短 = 从发梢剪；变长 = 顺着发梢接着往下垂"""
        now = self.length()
        if L < now:
            D, acc = bezier_dense(self.S), 0.0
            for a, b in zip(D, D[1:]):
                step = (b[0] - a[0]).length * self.M.median_scale
                if acc + step >= L:
                    self.trim(self.M @ a[0].lerp(b[0], (L - acc) / max(step, 1e-9)))
                    break
                acc += step
            return
        p = self.M @ self.S[-1]["co"]
        d = (p - self.M @ self.S[-2]["co"]).normalized()
        R = gn_input(self.o, "粗细 Radius") * 0.5
        left = L - now
        n = max(int(left / 0.025), 1)
        for _ in range(min(n, 40)):
            d = (d + Vector((0, 0, -0.5))).normalized()
            p = p + d * (left / n)
            if self.bvh is not None:
                loc, nn, _, _ = self.bvh.find_nearest(p)
                if loc is not None and (p - loc).dot(nn) < R:
                    p = loc + nn * R
            q = self.Mi @ p
            self.S.append(dict(self.S[-1], co=q, f=q.copy(), h=-self.o.hc_hug, hl=None, hr=None, man=False, att=None))
        auto_handles(self.S)

    def locate(self, p):
        """离 p 最近的中心线位置：(世界坐标, 第几段, 段内比例)"""
        q = self.Mi @ p
        c, i, u = min(bezier_dense(self.S), key=lambda d: (d[0] - q).length_squared)
        return self.M @ c, i, u

    def refine(self, p, size):
        """笔刷底下的点太稀就先加密：小笔刷也弯得动"""
        S, W = self.S, lambda d: self.M @ d["co"]
        c, i, u = self.locate(p)
        if len(S) < 48 and min((W(S[i]) - c).length, (W(S[i + 1]) - c).length) > max(size * 0.45, 0.004):
            _spine_split(S, i, u)
        i = 0
        while i < len(S) - 1 and len(S) < 48:
            a, b = W(S[i]), W(S[i + 1])
            if (b - a).length > max(size * 0.8, 0.008) and min((a - c).length, (b - c).length, ((a + b) / 2 - c).length) < size * 1.2:
                _spine_split(S, i, 0.5)
            else:
                i += 1
        return c

    def weight(self, c, size):
        w = []
        for i, d in enumerate(self.S):
            x = max(1.0 - (self.M @ d["co"] - c).length / size, 0.0)
            w.append(0.0 if self.pin and i == 0 else x * x * (3 - 2 * x))
        return w

    # ---- 中心线
    def bend(self, w, d):
        R = gn_input(self.o, "粗细 Radius")
        v = self.Mi.to_3x3() @ d
        for q, x in zip(self.S, w):
            if x <= 1e-4:
                continue
            was = self.depth(q["co"])
            move = v * x
            if self.o.get("hc_tube") == "CLUMP":   # 贴着头的那段只沿着头皮滑过去；想离开头用“拉 Lift”或“贴头”
                thick = R * q["r"] * gn_input(self.o, "截面扁平 Flatten") * 1.6 + 0.004
                stay = min(max(2.0 - was[0] / thick, 0.0), 1.0)
                now = self.depth(q["co"] + move)
                move = move - self.Mi.to_3x3() @ (now[1] * (max(now[0] - was[0], 0.0) * stay))
            now, lim = self.depth(q["co"] + move), min(R * q["r"] * 0.4, was[0])
            if was[0] > 0 and now[0] < lim:   # 不弯进头里
                move = move + self.Mi.to_3x3() @ (now[1] * (lim - now[0]))
            for k in ("co", "f", "hl", "hr"):
                q[k] = q[k] + move
        auto_handles(self.S)

    def depth(self, q):
        """离头皮多远（负 = 在里面）和头皮的朝向"""
        p = self.M @ q
        loc, n, _, _ = self.bvh.find_nearest(p)
        return ((p - loc).dot(n), n) if loc is not None else (1.0, Vector((0, 0, 1)))

    def smooth_line(self, w, k):
        old = [(q["co"].copy(), q["r"], q["t"], q["th"]) for q in self.S]
        for i in range(1, len(old) - 1):
            f, a, b, g = 0.6 * k * w[i], old[i - 1], old[i], old[i + 1]
            if f < 1e-4:
                continue
            q, step = self.S[i], ((a[0] + g[0]) / 2 - b[0]) * f
            q["co"], q["f"], q["man"] = q["co"] + step, q["f"] + step, False
            for h, key in ((1, "r"), (2, "t"), (3, "th")):
                q[key] = b[h] + ((a[h] + g[h]) / 2 - b[h]) * f
        auto_handles(self.S)

    def hug(self, w, step):
        """刷过 / 选中的点：贴近一点（正）、离开一点（负）"""
        ids = []
        for i, x in enumerate(w):
            if x > 1e-4 and i:
                self.S[i]["h"] = min(max(self.S[i]["h"] + step * x, -1.0 - self.o.hc_hug), 1.0 - self.o.hc_hug)
                ids.append(i)
        hug_solve(self.o, self.S, self.bvh, ids)

    def trim(self, p):
        """剪到 p 那里"""
        _, i, u = self.locate(p)
        if i == 0 and u < 0.2:
            return
        if u > 0.04:
            _spine_split(self.S, i, min(u, 0.999))
            i += 1
        del self.S[max(i, 1) + 1:]
        auto_handles(self.S)

    def extend(self, p):
        """末端接到 p"""
        q, S = self.Mi @ p, self.S
        if (q - S[-1]["co"]).length * self.M.median_scale > 0.018 and len(S) < 60:
            S.append(dict(S[-1], co=q, f=q.copy(), h=-self.o.hc_hug, hl=None, hr=None, man=False, att=None))
        elif len(S) > 2:
            S[-1]["co"], S[-1]["f"] = q, q.copy()
        auto_handles(S)

    # ---- 表面
    def lattice(self):
        """现在的表面 → 雕刻格子每一格的世界坐标，和当地的坐标轴。分了撮的：每一格对应朝着那个方向的那一撮"""
        import numpy as np
        T = tube_lattices(self.o, bpy.context.evaluated_depsgraph_get())
        t = np.linspace(0, 1, FORM_N)
        if T[0]["lock"] == 0:
            P, v = T[0]["P"][:, :FORM_N], T[0]["ev"]
            k = np.clip(np.searchsorted(v, t) - 1, 0, len(v) - 2)
            f = np.clip((t - v[k]) / np.maximum(v[k + 1] - v[k], 1e-9), 0, 1)
            X = P[k] * (1 - f)[:, None, None] + P[k + 1] * f[:, None, None]
        else:
            T = sorted(T, key=lambda d: d["lock"])[len(T) // 3:]   # 编号大的在外面一圈
            lu = np.array([d["lu"] for d in T])
            C = [np.stack([np.interp(t, d["ev"], d["P"].mean(1)[:, k]) for k in range(3)], 1) for d in T]
            u = np.arange(FORM_N) / FORM_N
            X = np.stack([C[int(np.argmin(np.abs((lu - x + 0.5) % 1.0 - 0.5)))] for x in u], 1)
        d = T[0]
        ax = lambda a: (lambda r: r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-12))(np.stack([np.interp(t, d["ev"], a[:, k]) for k in range(3)], 1))
        N, B_ = ax(d["N"]), ax(d["B"])
        self.X, self.ax = X, np.stack([N, B_, np.cross(N, B_)], 1)   # X[v, u]；ax[v] = 三个轴
        if self.form is None:
            self.form = np.zeros((FORM_N, FORM_N, 3))

    def form_weight(self, p, size):
        import numpy as np
        if self.X is None:
            self.lattice()
        x = np.clip(1.0 - np.linalg.norm(self.X - np.array(p), axis=2) / size, 0, 1)
        w = x * x * (3 - 2 * x)
        t = np.linspace(0, 1, FORM_N)[:, None]
        return w * np.clip(t / 0.06, 0, 1)   # 发根钉在头皮上

    def push(self, w, d):
        """每一格挪 w × d（世界坐标；d 可以每格不一样）"""
        import numpy as np
        step = w[..., None] * d
        step[-1] = step[-1].mean(0)   # 发梢收成一点：不让它裂开
        self.X = self.X + step
        self.form += np.einsum("vuk,vak->vua", step, self.ax) / self.M.median_scale
        self.formed = True

    def lift(self, w, amount):
        import numpy as np
        X = self.X
        du = np.roll(X, -1, 1) - np.roll(X, 1, 1)
        dv = np.gradient(X, axis=0)
        n = np.cross(du, dv)
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
        out = X - X.mean(1, keepdims=True)
        n *= np.where((n * out).sum(2).mean() < 0, -1.0, 1.0)
        self.push(w, n * amount)

    def smooth_form(self, w, k):
        import numpy as np
        X = self.X
        m = 0.25 * (np.roll(X, 1, 1) + np.roll(X, -1, 1) + np.concatenate([X[:1], X[:-1]]) + np.concatenate([X[1:], X[-1:]]))
        w = w.copy()
        w[0] = w[-1] = 0
        self.push(w * 0.7 * k, m - X)


# ---- 一簇：头皮上画的范围里长出来的一整块头发 ----
def tube_mate(o):
    """左右对称的另一块：另一组底座里对应的，或者单独的两簇 / 两束"""
    m = o.get("hc_mir") if o is not None else None
    if _alive(m) and m.get("hc_mir") == o:
        return m
    b = base_of_tube(o)
    if b is None or twin_of(b) is None:
        return None
    return twin_of(o) if b.get("hc_tail") == o else _tube_mate(o)


def _ring_local(P, M, n):
    """范围的边（世界坐标）→ 发根轮廓：64 个点，从外面看逆时针"""
    import numpy as np
    A = np.array([tuple(p) for p in P + P[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))])
    t = np.linspace(0, s[-1], 65)[:-1]
    A = np.stack([np.interp(t, s, A[:, k]) for k in range(3)], 1)
    c = A.mean(0)
    if np.cross(A - c, np.roll(A, -1, 0) - c).sum(0) @ np.array(n) < 0:
        A = A[::-1]
    Mi = np.array(M.inverted_safe())
    return A @ Mi[:3, :3].T + Mi[:3, 3]


def _ring_area(P, c, n):
    return abs(sum(((a - c).cross(b - c)).dot(n) for a, b in zip(P, P[1:] + P[:1]))) / 2


def clump_path(bvh, c, n, back, length, gap):
    """中心线：从范围正中斜着长出来，越过头顶以后渐渐垂下来，整条是一道顺的弧线"""
    import numpy as np
    down = Vector((0, 0, -1)) + back * max(n.z, 0.0) ** 2 * 1.5
    d = down - n * down.dot(n)
    d = d.normalized() if d.length > 0.05 else back
    p, dirv, path, steps = c.copy(), (d + n * 0.12).normalized(), [c.copy()], 48
    h = length / steps
    for i in range(steps):
        p = p + dirv * h
        loc, nn, _, _ = bvh.find_nearest(p)
        if loc is not None and (p - loc).dot(nn) < gap * 1.5:   # 还在头上：顺着头的弧度走
            flat = dirv - nn * dirv.dot(nn)
            dirv = (dirv * 0.8 + flat.normalized() * 0.2) if flat.length > 1e-6 else dirv
        dirv = (dirv + Vector((0, 0, -1)) * (h / 0.07)).normalized()
        path.append(p.copy())
    A = np.array([tuple(q) for q in path])
    for _ in range(6):   # 让开头，再抹顺，几遍以后又顺又不穿
        for i in range(1, steps + 1):
            loc, nn, _, _ = bvh.find_nearest(Vector(A[i]))
            want = gap * min(i * h / max(gap * 2.5, 1e-6), 1.0)
            dep = float((A[i] - np.array(loc)) @ np.array(nn))
            if dep < want:
                A[i] += np.array(nn) * (want - dep)
        for _ in range(12):
            A[1:-1] = 0.25 * (A[:-2] + A[2:]) + 0.5 * A[1:-1]
    k = min(max(int(length / 0.03) + 2, 4), 12)
    return [Vector(A[round(i * steps / (k - 1))]) for i in range(k)]


def clump_new(context, body, P, key, bvh):
    """在这个范围里长一簇。P：范围的边（世界坐标）"""
    st = S(context)
    mid = sum(P, Vector()) / len(P)
    c, n, _, _ = bvh.find_nearest(mid)
    R = min(max(math.sqrt(_ring_area(P, c, n) / math.pi) * 0.9, 0.004), 0.09)
    back = (body.matrix_world.to_3x3() @ Vector((0, 1, 0))).normalized()
    flat = min(max(0.012 / R, 0.3), 0.75)   # 范围再大，头发也只有一两厘米厚
    Q = clump_path(bvh, c, n, back, st.clump_len, R * flat)
    k = 1
    while bpy.data.objects.get("HairClump%d" % k) is not None:
        k += 1
    o = _new_tube(context, None, "CLUMP", Matrix.Translation(c), [(q - c, 1.0, 1.0, 0.0) for q in Q], name="HairClump%d" % k, body=body)
    gn_input(o, "粗细 Radius", R)
    gn_input(o, "截面扁平 Flatten", flat)
    o["hc_pen_key"], o["hc_body"] = key, body
    T = TubeSculpt(o, bvh)
    T.ring, T.formed = _ring_local(P, o.matrix_world, n), True
    T.write()
    len_note(o)
    return o


def clump_rerange(context, o, P, bvh):
    """范围改了：发根换成新的轮廓，整簇跟着范围的中心走；雕过的、调过的都留着"""
    c, n, _, _ = bvh.find_nearest(sum(P, Vector()) / len(P))
    old = o.matrix_world @ read_spine(o)[0]["co"]
    ring = extra_get(o.data)[0]
    was = _ring_area([o.matrix_world @ Vector(p) for p in ring], old, bvh.find_nearest(old)[1]) if ring is not None else 0.0
    if (c - old).length > 1e-5:
        o.matrix_world = Matrix.Translation(c - old) @ o.matrix_world
        context.view_layer.update()
    if was > 1e-9:
        k = math.sqrt(_ring_area(P, c, n) / was)
        gn_input(o, "粗细 Radius", min(max(gn_input(o, "粗细 Radius") * k, 0.002), 0.2))
    T = TubeSculpt(o, bvh)
    T.ring, T.formed = _ring_local(P, o.matrix_world, n), True
    T.write()


def clumps_of(body):
    return [o for o in bpy.context.scene.objects if o.get("hc_tube") == "CLUMP" and o.get("hc_body") == body]


def restack(body):
    """同一边的几簇排好上下：发根高的盖在发根低的上面（“叠放层次”可以改），每簇记住自己压着哪几簇"""
    L = [o for o in clumps_of(body) if _gn_mod(o) is not None]
    Mi = body.matrix_world.inverted_safe()
    at = {o: Mi @ (o.matrix_world @ read_spine(o)[0]["co"]) for o in L}
    rank = {o: (o.hc_layer, round(at[o].z, 4), o.name) for o in L}
    for o in L:
        low = [x for x in L if rank[x][:2] < rank[o][:2] and x != tube_mate(o) and (at[x].x >= 0) == (at[o].x >= 0)]
        low = sorted(low, key=lambda x: (at[x] - at[o]).length)[:len(UNDER)]
        for k, x in zip(UNDER, low + [None] * len(UNDER)):
            if gn_input(o, k) != x:
                owner, path = _input_slot(_gn_mod(o), socket_ids(_gn_mod(o).node_group)[k])   # 清空也要写进去
                if path == "value":
                    owner.value = x
                else:
                    owner[socket_ids(owner.node_group)[k]] = x
                o.update_tag()


def _layer_changed(self, context):
    t = tube_mate(self)
    if t is not None and t.hc_layer != self.hc_layer:
        t.hc_layer = self.hc_layer   # 那一边会接着排
    elif self.get("hc_tube") == "CLUMP" and _alive(self.get("hc_body")):
        restack(self["hc_body"])


def clump_make(op, context, body, create=True, only=None):
    """闭合的圈 → 一簇头发。已经有的：圈没变就不碰，变了只换发根的范围。圈如果已经是底座就跳过"""
    import hashlib
    import numpy as np
    context.view_layer.update()
    doc = _PenDoc(context, body)
    rings, left = _pen_rings(doc)
    M, bvh = body.matrix_world.copy(), build_body_bvh(body, context)
    have = {o["hc_pen_key"]: o for o in clumps_of(body)}
    bases = {o.get("hc_pen_key") for o in context.scene.objects if hair_kind(o) == "base" and o.get("hc_body") == body}
    skip = {it["line"].uid: it["line"].skip for it in doc.items}
    made, changed, done = [], 0, {}
    for r in rings:
        o = have.pop(r["key"], None)
        sig = hashlib.md5(np.round(np.array([tuple(p) for p in r["P"]]), 5).tobytes()).hexdigest()
        if o is None and (not create or r["key"] in bases or only is not None and r["key"][:8] != only
                          or r["key"][8:] in skip.get(r["key"][:8], ())):
            continue
        P = [M @ p for p in r["P"]]
        if o is None:
            o = clump_new(context, body, P, r["key"], bvh)
            made.append(o)
            t = done.get(r.get("twin"))
            if t is not None:   # 对称的另一簇：照着这边镜像
                t["hc_mir"], o["hc_mir"] = o, t
                twin_push(t, o)
        elif o.get("hc_pen_sig") != sig:
            clump_rerange(context, o, P, bvh)
            changed += 1
        o["hc_pen_sig"] = sig
        done[r["key"]] = o
    ids = {it["line"].uid for it in doc.items}
    gone = [o for k, o in have.items() if k[:8] in ids]   # 圈还在，但这一半已经不要了（对称关掉了）
    for o in gone:
        remove_hair(o)
    if made or changed or gone:
        restack(body)
    if made:
        S(context).pen_show = False
        _pick(context, made)
        S(context).last_batch = "|".join(o.name for o in made)
    msg = ["长了 %d 簇" % len(made)] * bool(made) + ["更新了 %d 簇的范围" % changed] * bool(changed)
    if create and left:
        msg.append("有 %d 条线没闭合，没用上（点回第一个点闭合）" % left)
    if create and not msg:
        msg.append("没有新的范围：先画一个闭合的圈，或者用涂鸦涂一块")
    if msg:
        op.report({"INFO"} if made or changed else {"WARNING"}, "；".join(msg))
    return bool(made or changed or gone)


def twin_push(p, q):
    """把 p 的形状、参数整套镜像给 q"""
    twin_apart(p, q, False)
    bpy.context.view_layer.update()
    for k, v in _twin_read(p).items():
        _twin_write(p, q, k, v)
    was, _FORM_BUSY[0] = _FORM_BUSY[0], True
    q.hc_hug, q.hc_len = p.hc_hug, p.hc_len
    _FORM_BUSY[0] = was


def hair_drop(o):
    """删掉一块：单独的一簇连它画的范围一起处理，不会再点生成又冒出来"""
    key, body = o.get("hc_pen_key"), o.get("hc_body")
    if o.get("hc_tube") == "CLUMP" and key and _alive(body):
        others = [x for x in clumps_of(body) if x != o and x.get("hc_pen_key", "")[:8] == key[:8]]
        for ob in _pen_lines(body):
            ln = _PenLine.from_json(ob[PEN_KEY])
            if ln.uid == key[:8]:
                if others:
                    ln.skip.add(key[8:])
                    ob[PEN_KEY] = ln.to_json()
                else:
                    _pen_remove(ob)
    _drop_tube(o)


# ---- 涂鸦：直接在头皮上涂一块范围 ----
class HC_OT_region_paint(bpy.types.Operator):
    """在头皮上涂一块范围，结束时就在里面长出一簇头发。选着一簇的时候点它 = 接着改这一簇的范围（按住 Shift 擦）"""
    bl_idname = "hc.region_paint"
    bl_label = "涂鸦 Paint"
    bl_options = {"REGISTER", "UNDO"}
    NEED, CELL = 220, 0.0012   # 格子数、每格多大（米）

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and context.mode == "OBJECT" \
            and _pen_tool is None and _brush is None and _zone_body(context) is not None

    def invoke(self, context, event):
        global _brush
        import numpy as np
        if _adjust:
            _adjust.done(context)
        a = context.active_object
        self.clump = a if a is not None and a.get("hc_tube") == "CLUMP" and _alive(a.get("hc_body")) else None
        self.body = self.clump["hc_body"] if self.clump else _zone_body(context)
        S(context).body = self.body
        self.bvh = build_body_bvh(self.body, context)
        self.mask, self.c, self.edge = np.zeros((self.NEED, self.NEED), bool), None, []
        self.down, self.hit, self.hist, self.fut, self.dirty = False, None, [], [], False
        if self.clump:
            ring = extra_get(self.clump.data)[0]
            if ring is not None:
                P = [self.clump.matrix_world @ Vector(p) for p in ring]
                self.center(sum(P, Vector()) / len(P))
                self.fill([self.flat(p) for p in P])
                self.trace()
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_cb, (context,), "WINDOW", "POST_VIEW")
        context.window_manager.modal_handler_add(self)
        _brush = self
        context.workspace.status_text_set("涂鸦：按住左键涂范围 ｜ Shift 擦掉 ｜ [ ] 笔刷大小 ｜ Ctrl+Z 撤回，加 Shift 重做 ｜ 中键 转视角 ｜ "
                                          "回车、右键、Esc 结束并长出头发")
        return {"RUNNING_MODAL"}

    # ---- 头皮 ↔ 平面（离中心多远、往哪个方向不变）
    def center(self, p):
        self.c, self.n, _, _ = self.bvh.find_nearest(p)
        self.x = self.n.orthogonal().normalized()
        self.y = self.n.cross(self.x)

    def flat(self, p):
        q = p - self.c
        x, y = q.dot(self.x), q.dot(self.y)
        r = math.hypot(x, y)
        k = q.length / r if r > 1e-9 else 0.0
        return x * k, y * k

    def round(self, x, y):
        """平面上的点 → 头皮上"""
        r, gx, gy = math.hypot(x, y), x, y
        p = self.c
        for _ in range(5):
            p = self.bvh.find_nearest(self.c + self.x * gx + self.y * gy - self.n * (r * r / 0.18))[0]
            a, b = self.flat(p)
            gx, gy = gx + (x - a) * 0.8, gy + (y - b) * 0.8
        return p

    def cell(self, x, y):
        return x / self.CELL + self.NEED / 2, y / self.CELL + self.NEED / 2

    def fill(self, P):
        """多边形里面涂满"""
        import numpy as np
        Y, X = np.mgrid[0:self.NEED, 0:self.NEED]
        ins = np.zeros_like(self.mask)
        Q = [self.cell(*p) for p in P]
        for (x0, y0), (x1, y1) in zip(Q, Q[1:] + Q[:1]):
            if y0 != y1:
                ins ^= ((Y >= min(y0, y1)) & (Y < max(y0, y1))) & (X < x0 + (Y - y0) * (x1 - x0) / (y1 - y0))
        self.mask |= ins

    def stamp(self, context, p, erase):
        import numpy as np
        if self.c is None:
            self.center(p)
        x, y = self.cell(*self.flat(p))
        r = S(context).region_size / self.CELL
        if not (r < x < self.NEED - r and r < y < self.NEED - r):
            return
        Y, X = np.mgrid[0:self.NEED, 0:self.NEED]
        d = (X - x) ** 2 + (Y - y) ** 2 <= r * r
        self.mask = self.mask & ~d if erase else self.mask | d
        self.dirty = True

    def trace(self):
        """涂的范围 → 一圈圆顺的边（只要最大的一块，洞填掉）"""
        import numpy as np
        self.edge = []
        m = self.mask.copy()
        m[0] = m[-1] = m[:, 0] = m[:, -1] = False
        best, seen = None, np.zeros_like(m)
        for s in np.argwhere(m):
            if seen[tuple(s)]:
                continue
            part, grow = np.zeros_like(m), np.zeros_like(m)
            grow[tuple(s)] = True
            while grow.any():
                part |= grow
                g = grow.copy()
                g[1:] |= grow[:-1]
                g[:-1] |= grow[1:]
                g[:, 1:] |= grow[:, :-1]
                g[:, :-1] |= grow[:, 1:]
                grow = g & m & ~part
            seen |= part
            if best is None or part.sum() > best.sum():
                best = part
        if best is None or best.sum() < 30:
            return
        # 沿着外边走一圈
        at = lambda y, x: bool(best[y, x])
        y0, x0 = np.argwhere(best)[0]
        ring, p, d = [], (int(y0), int(x0)), 0
        D = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
        for _ in range(20000):
            ring.append(p)
            for k in range(8):
                e = (d + 6 + k) % 8
                q = (p[0] + D[e][0], p[1] + D[e][1])
                if at(*q):
                    p, d = q, e
                    break
            else:
                break
            if p == ring[0] and len(ring) > 2:
                break
        A = np.array(ring, float)[:, ::-1]
        for _ in range(12):
            A = 0.5 * A + 0.25 * (np.roll(A, 1, 0) + np.roll(A, -1, 0))
        per = np.linalg.norm(np.diff(A, axis=0, append=A[:1]), axis=1).sum() * self.CELL
        A = A[np.linspace(0, len(A), int(min(max(per / 0.004, 24), 160)), endpoint=False).astype(int)]
        self.edge = [self.round((x - self.NEED / 2) * self.CELL, (y - self.NEED / 2) * self.CELL) for x, y in A]

    # ---- 视图
    def draw_cb(self, context):
        global _sh
        if self.handle is None:
            return
        if _sh is None:
            _sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        gpu.state.line_width_set(3.0)
        _sh.bind()

        def line(P, col):
            _sh.uniform_float("color", col)
            batch_for_shader(_sh, "LINE_STRIP", {"pos": [tuple(p) for p in P]}).draw(_sh)
        if len(self.edge) > 2:
            up = [p + self.bvh.find_nearest(p)[1] * 0.0015 for p in self.edge]
            line(up + up[:1], (1.0, 0.55, 0.1, 1.0))
        if self.hit is not None:
            p, n = self.hit
            x = n.orthogonal().normalized()
            y, r = n.cross(x), S(context).region_size
            line([p + n * 0.002 + (x * math.cos(a) + y * math.sin(a)) * r for a in (i * math.pi / 20 for i in range(41))],
                 (1.0, 0.3, 0.25, 1.0) if self.rub else (0.3, 1.0, 0.4, 1.0))
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")

    rub = False

    def finish(self, context):
        global _brush
        if _brush is self:
            _brush = None
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        _tool_quiet(context)

    def cancel(self, context):
        self.finish(context)

    def done(self, context):
        """涂好的范围存成一条普通的 Pen 线：之后用 Pen 编辑线也能改"""
        self.finish(context)
        if not self.changed or len(self.edge) < 8:
            return {"CANCELLED"}
        body = self.body
        doc = _PenDoc(context, body)
        Mi = body.matrix_world.inverted_safe()
        per = sum((a - b).length for a, b in zip(self.edge, self.edge[1:] + self.edge[:1]))
        k = min(max(int(per / 0.014), 8), 40)
        P = _resample_line(self.edge + self.edge[:1], k + 1)[:-1]
        it = None
        if self.clump:
            it = next((x for x in doc.items if x["line"].uid == self.clump.get("hc_pen_key", "")[:8]), None)
            if it is not None and self.clump["hc_pen_key"][8:] == "~m":   # 选的是镜像出来的那一簇：改的是原来那边的线
                W = body.matrix_world @ FLIP @ Mi
                P = [W @ p for p in P][::-1]
        if it is None:
            it = doc.items[doc.add()]
        ln = it["line"]
        snap = [_pen_snap(doc.bvh, Mi @ p) for p in P]
        ln.pts, ln.closed = [_pen_point(q) for q, _ in snap], True
        for i, (_, n) in enumerate(snap):
            ln.pts[i]["kind"] = SMOOTH
            _pen_auto_handles(ln, i, n)
        doc.resample(it)
        doc.commit()
        with _TwinHold():
            clump_make(self, context, body, only=ln.uid)
        return {"FINISHED"}

    changed = False

    def modal(self, context, event):
        try:
            return self.step(context, event)
        except Exception as err:
            import traceback
            traceback.print_exc()
            self.finish(context)
            self.report({"ERROR"}, f"涂范围出错，已结束：{err}")
            return {"CANCELLED"}

    def step(self, context, event):
        r, st = context.region, S(context)
        m = Vector((event.mouse_region_x, event.mouse_region_y))
        inside = 0 <= m.x < r.width and 0 <= m.y < r.height
        if not self.down and (not inside or HC_OT_adjust.over_ui(context, event)):
            return {"PASS_THROUGH"}
        if event.type in HC_OT_adjust.PASS or event.type.startswith(("NUMPAD_", "TIMER")) or event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE", "RET"} and event.value == "PRESS":
            return self.done(context)
        self.rub = event.shift
        if event.type == "Z" and event.value == "PRESS" and (event.ctrl or event.oskey) and not self.down:
            a, b = (self.fut, self.hist) if event.shift else (self.hist, self.fut)
            if a:
                b.append(self.mask)
                self.mask = a.pop()
                self.trace()
        elif event.value == "PRESS" and event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"}:
            st.region_size *= 1.15 if event.type == "RIGHT_BRACKET" else 1 / 1.15
        elif event.type in {"MOUSEMOVE", "LEFTMOUSE"}:
            o, d = view3d_utils.region_2d_to_origin_3d(r, context.region_data, m), view3d_utils.region_2d_to_vector_3d(r, context.region_data, m)
            loc, n, _, _ = self.bvh.ray_cast(o, d)
            last, self.hit = self.hit, (loc, -n if n.dot(d) > 0 else n) if loc is not None else None
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                if self.hit:
                    self.down, last = True, None
                    self.hist.append(self.mask.copy())
                    self.fut.clear()
            elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.down:
                self.down = False
                self.trace()
            if self.down and self.hit:
                a = last[0] if last else self.hit[0]
                k = max(int((self.hit[0] - a).length / (st.region_size * 0.4)), 1)
                for i in range(k):
                    p = self.bvh.find_nearest(a.lerp(self.hit[0], (i + 1) / k))[0]
                    self.stamp(context, p, event.shift)
                self.changed = True
                if self.dirty and time.monotonic() - self.shown > 0.08:
                    self.trace()
                    self.shown = time.monotonic()
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    shown = 0.0


class HC_OT_hug(bpy.types.Operator):
    """贴头：贴近一点 / 离开一点。拖点调整里选中了点就只动那几个点，没选就整块一起"""
    bl_idname = "hc.hug"
    bl_label = "贴头 Hug Head"
    bl_options = {"REGISTER", "UNDO"}
    step: bpy.props.FloatProperty(default=0.15)

    @classmethod
    def poll(cls, context):
        return _adjust is not None and bool(_adjust.sel) or hair_kind(_focus(context)) == "tail"

    def execute(self, context):
        if _adjust is not None and _adjust.sel:
            _adjust.hug(self.step)
        else:
            o = _focus(context)
            o.hc_hug = min(max(o.hc_hug + self.step, -1.0), 1.0)
        return {"FINISHED"}


VARY = {"随机种子 Lock Seed": 0.0, "弯曲程度 Curl Amount": 0.3, "卷的大小 Curl Size": 0.25, "从哪开始弯 Curl From": 0.4, "长短参差 Uneven Tips": 0.6}   # 参数: 最多差多少（按现在的值的比例）


def _vary_changed(self, context):
    """左右差异：0.5 以内一撮撮的位置仍然对称，只是卷和发尾稍有不同；超过 0.5 才重新排"""
    t = tube_mate(self)
    if _FORM_BUSY[0] or t is None:
        return
    _FORM_BUSY[0] = True
    try:
        import random
        with _TwinHold():
            t.hc_vary = self.hc_vary
            o = self if gn_input(self, "左右翻转 Flip Side") < 0 else t
            rnd = random.Random(str(o.get("hc_pen_key", o.name))[:8])
            old, new = dict(o.get("hc_varied", {})), {}
            for i, (k, amp) in enumerate(VARY.items()):
                was, ref = gn_input(o, k) - old.get(str(i), 0.0), gn_input(self if o != self else t, k)
                was = ref if abs(was - ref) < 1e-5 else was   # 去掉来回加减的小误差，调回 0 才是真的对称
                side = rnd.choice((-1, 1)) * rnd.uniform(0.6, 1.0)
                add = (7.0 if self.hc_vary > 0.5 else 0.0) if not amp else side * amp * self.hc_vary ** 2 * was
                gn_input(o, k, max(was + add, 0.0))
                new[str(i)] = gn_input(o, k) - was
            o["hc_varied"] = new
            o.update_tag()
    finally:
        _FORM_BUSY[0] = False


class HC_OT_side_match(bpy.types.Operator):
    """把另一边变得和选中的这一边完全对称；另一边单独改过的都会没有"""
    bl_idname = "hc.side_match"
    bl_label = "恢复完全对称 Make Symmetric"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        o = _focus(context)
        return context.mode == "OBJECT" and hair_kind(o) == "tail" and tube_mate(o) is not None

    def execute(self, context):
        o = _focus(context)
        t = tube_mate(o)
        with _TwinHold():
            twin_push(o, t)
            _FORM_BUSY[0] = True
            try:
                for x in (o, t):
                    x.hc_vary = 0.0
                    if "hc_varied" in x:
                        del x["hc_varied"]
                    x["hc_was"] = [x.hc_hug, x.hc_len]
            finally:
                _FORM_BUSY[0] = False
        return {"FINISHED"}


class HC_OT_form_reset(bpy.types.Operator):
    """去掉表面雕过的起伏；长短、粗细、弯曲、走向都不动"""
    bl_idname = "hc.form_reset"
    bl_label = "还原表面雕刻 Reset Surface"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and hair_kind(_focus(context)) == "tail"

    def execute(self, context):
        with _TwinHold():
            for o in _with_twins([_focus(context)]):
                extra_set(o.data, extra_get(o.data)[0], None)
                o.update_tag()
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Tube 自由组合：一组底座上可以有任意多个 tube（发环、结、发束、发包、马尾、手画的），拼成一个造型
# 每个 tube 都是一个普通的发尾物体（曲线 + 几何节点）：能 G/R/S、能雕、能拖点、能取发流线。
# 底座的 hc_tail = 主 tube（第一个点 = 汇合点，底座发流往那里走）；其余的用 hc_set 记着自己属于哪组底座
# ---------------------------------------------------------------------------
TUBE_KINDS = {   # 种类: (名字, 说明, 和发包默认不一样的参数)；粗细按 1 倍大小写，建的时候再乘
    "LOOP": ("发环", "从中心出去、绕一圈回到中心的发环（蝴蝶结的一瓣）；连着加会自动换方向",
             {"粗细 Radius": 0.036, "截面扁平 Flatten": 0.3, "发丝拧转 Strand Twist": 0.0, "尾部收窄 Tip Taper": 0.0}),
    "KNOT": ("结", "绕在中间的一圈头发，把别的 tube 扎住、盖住接口",
             {"粗细 Radius": 0.019, "截面扁平 Flatten": 0.4, "发丝拧转 Strand Twist": 0.0, "尾部收窄 Tip Taper": 0.0}),
    "BAND": ("发束", "一束普通的头发，想弯成什么样就拖成什么样",
             {"粗细 Radius": 0.014, "截面扁平 Flatten": 0.6, "发丝拧转 Strand Twist": 0.3, "尾部收窄 Tip Taper": 0.5, "尾部范围 Tip Length": 0.4}),
    "COIL": ("发包", "再盘一个发包", None),
    "PONY": ("马尾", "再加一束往下垂的马尾", None),
    "CLUMP": ("一簇", "从头皮上画的范围里长出来的一整块头发",
              {"截面扁平 Flatten": 0.55, "发丝拧转 Strand Twist": 0.0, "尾部收窄 Tip Taper": 0.6, "尾部范围 Tip Length": 0.6}),
    "STEM": ("发根", "从头皮的汇合点扎起来、连到结的一小段",
             {"粗细 Radius": 0.013, "截面扁平 Flatten": 0.9, "发丝拧转 Strand Twist": 0.2, "尾部收窄 Tip Taper": 0.0}),
}


def _tube_label(o):
    k = o.get("hc_tube")
    if k in TUBE_KINDS:
        return TUBE_KINDS[k][0]
    try:
        return "马尾" if gn_input(o, "马尾 Ponytail") else "发包"
    except (KeyError, AttributeError, StopIteration):
        return "发尾"


def base_of_tube(o):
    """这个 tube 属于哪组底座"""
    if hair_kind(o) != "tail":
        return None
    b = o.get("hc_set")
    if _alive(b) and b.users_collection:
        return b
    return next((x for x in bpy.data.objects if hair_kind(x) == "base" and x.get("hc_tail") == o), None)


def extra_tubes(b):
    """这组底座上除了主 tube 以外的 tube"""
    t = b.get("hc_tail")
    return sorted((o for o in bpy.data.objects if hair_kind(o) == "tail" and o != t and o.get("hc_set") == b
                   and o.users_collection), key=lambda o: o.name)


def tubes_of(b):
    t = b.get("hc_tail")
    return ([t] if _alive(t) else []) + extra_tubes(b)


def _tube_mate(o):
    """左右对称的另一组里，对应的那个附加 tube"""
    b = base_of_tube(o)
    c = twin_of(b) if b is not None else None
    if c is None or not o.get("hc_tube_id"):
        return None
    return next((x for x in extra_tubes(c) if x.get("hc_tube_id") == o["hc_tube_id"]), None)


def _tube_defaults(kind):
    d = dict(TAIL_DEFAULTS["PONYTAIL" if kind == "PONY" else "BUN"])
    d[ROOTED] = kind == "COIL"
    d.update(TUBE_KINDS[kind][2] or {})
    return d


def _new_tube(context, base, kind, M, pts, size=1.0, tid=None, name=None, body=None):
    """新建一个 tube。M：物体的世界矩阵；pts：局部坐标的控制点 [(位置, 宽, 厚, 转角)]。
    发环和结是平面里的一圈，宽的那面要一直朝着平面外：法线用“Z 朝上”，物体的 Z 就是圈的轴"""
    if base is not None:
        body = base["hc_body"]
    cu = bpy.data.curves.new(name or (base.name if base is not None else "Hair").replace("_Base", "") + "_" + {"LOOP": "Loop", "KNOT": "Knot", "BAND": "Band",
                             "COIL": "Bun", "PONY": "Pony", "STEM": "Tail", "CLUMP": "Clump"}[kind], "CURVE")
    cu.dimensions = "3D"
    if kind in ("LOOP", "KNOT"):
        cu.twist_mode = "Z_UP"
    cu["hc_shape_line"] = 1
    write_spine(cu, [dict(co=Vector(p), hl=None, hr=None, r=r, t=t, th=th, man=False, att=None) for p, r, th, t in pts])
    o = bpy.data.objects.new(cu.name, cu)
    (base.users_collection[0] if base is not None and base.users_collection else hair_collection(context)).objects.link(o)
    o["hc_kind"], o["hc_tube"], o["hc_tube_id"], o["hc_body"] = "tail", kind, tid or _pen_uid(), body
    if base is not None:
        o["hc_set"] = base
    mod = o.modifiers.new("HairTail", "NODES")
    mod.node_group = get_tail_tree()
    reset_inputs(mod)
    for k, v in _tube_defaults(kind).items():
        gn_input(o, k, v * size if k == "粗细 Radius" else v)
    gn_input(o, "身体 Body", body)
    st = S(context)
    gn_input(o, "材质 Material", gn_input(base, "材质 Material") if base is not None else shared_hair_material(st.color, st.gloss))
    gn_input(o, "随机种子 Seed", float(random.randint(0, 9999)))
    gn_input(o, "随机种子 Lock Seed", float(random.randint(0, 999)))
    if base is not None and base.parent is not None:
        o.parent, o.parent_type, o.parent_bone = base.parent, base.parent_type, base.parent_bone
    elif base is None and body.find_armature() and find_head_bone(body.find_armature()):
        arm = body.find_armature()
        o.parent, o.parent_type, o.parent_bone = arm, "BONE", find_head_bone(arm)
    context.view_layer.update()
    o.matrix_world = M
    context.view_layer.update()
    len_note(o)
    return o


def _axes(x, y, z, p):
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = p
    return M


def _tube_size(base):
    area = sum(p.area for p in base.data.polygons)
    return min(max(math.sqrt(area / math.pi) / 0.06, 0.3), 1.0)


def _set_frame(context, base):
    """这组造型的坐标：(中心, 向上, 朝外, 向侧面, 汇合点, 头皮法线)。
    头顶上的朝脸的方向，后脑、侧面的朝外；侧面方向在头的左半边是反的，左右两组才对称"""
    body = base["hc_body"]
    t = base.get("hc_tail")
    g = tail_gather(t) if _alive(t) else Vector(base["hc_gather"]) if "hc_gather" in base else base.matrix_world.translation.copy()
    _, n, _, _ = build_body_bvh(body, context).find_nearest(g)
    R = body.matrix_world.to_3x3()
    front = (R @ Vector((0, -1, 0))).normalized()
    f = Vector((n.x, n.y, 0.0)) * 1.4
    f = f + front * (0.6 if f.dot(front) > -0.5 else 0.0)
    up = Vector((0, 0, 1))
    f = (f - up * f.dot(up)).normalized() if f.length > 1e-4 else front
    side = up.cross(f).normalized()
    x = (body.matrix_world.inverted() @ g).x * body.matrix_world.median_scale
    if x < -0.005:
        side = -side
    k = t.data.splines[0].bezier_points if _alive(t) and t.get("hc_tube") == "STEM" else None
    c = t.matrix_world @ k[-1].co if k else None
    return c, up, f, side, g, n


def _loop_pts(L, D):
    """发环：平面里的一圈（x 往外，y 朝外面），中间细、外面宽"""
    P = [((0.0, 0.10), 0.36, 1.3), ((0.17, 0.55), 0.62, 1.1), ((0.50, 1.0), 0.98, 0.95), ((0.86, 0.74), 0.92, 0.9),
         ((1.0, 0.0), 0.76, 0.95), ((0.86, -0.74), 0.92, 0.9), ((0.50, -0.95), 0.96, 0.95), ((0.17, -0.50), 0.60, 1.1),
         ((0.0, -0.10), 0.36, 1.3)]
    return [(Vector((x * L, y * D, 0.0)), r, th, math.pi / 2) for (x, y), r, th in P]


def _add_loop(context, base, c, out, face, size, tid=None):
    out = out.normalized()
    face = (face - out * face.dot(out)).normalized()
    return _new_tube(context, base, "LOOP", _axes(out, face, out.cross(face), c), _loop_pts(0.078 * size, 0.027 * size), size, tid)


def _add_knot(context, base, c, axis, up, size, tid=None):
    """结：绕着 axis 一圈多，接头藏在下面"""
    axis = axis.normalized()
    y = (up - axis * up.dot(axis)).normalized()
    x = y.cross(axis)
    pts = []
    for i in range(10):
        a = math.radians(-120 + 430 * i / 9)
        pts.append((Vector((math.cos(a) * 0.0145, math.sin(a) * 0.0165, (i / 9 - 0.5) * 0.006)) * size, 0.8 if i in (0, 9) else 1.0, 1.0, math.pi / 2))
    return _new_tube(context, base, "KNOT", _axes(x, y, axis, c), pts, size, tid)


def _combo_id(base, i):
    """组合里每个 tube 的编号：左右两组各自做的时候也对得上"""
    used = {o.get("hc_tube_id") for o in extra_tubes(base)}
    k = 0
    while "bow%d_%d" % (k, i) in used:
        k += 1
    return "bow%d_%d" % (k, i)


def _add_bow(context, base, size, c, up, f, side):
    """蝴蝶结 = 大发环 + 小发环 + 中间的结。c：结的中心"""
    ids = [_combo_id(base, i) for i in range(3)]
    s, a = math.sin, math.radians
    big = _add_loop(context, base, c, side * math.cos(a(42)) + up * s(a(42)), f, size * 1.1, ids[0])
    small = _add_loop(context, base, c, -side * math.cos(a(12)) + up * s(a(12)), f, size * 0.8, ids[1])
    knot = _add_knot(context, base, c + f * 0.002 * size, side * math.cos(a(15)) + up * s(a(15)), up, size, ids[2])
    return [big, small, knot]


def _bow_centre(g, n, up, size):
    return g + n * 0.017 * size + up * 0.004 * size


def _add_bow_tail(context, base, G, n, size, name):
    """发尾选“蝴蝶结”：发根（主 tube，汇合点在它的第一个点）+ 蝴蝶结"""
    base["hc_gather"] = list(G)
    _, up, f, side, _, _ = _set_frame(context, base)
    c = _bow_centre(G, n, up, size)
    v = c - G
    stem = _new_tube(context, base, "STEM", Matrix.Translation(G),
                     [(v * k, r, 1.0, 0.0) for k, r in ((0.0, 1.35), (0.5, 0.95), (1.0, 0.8))], size, "stem", name)
    base["hc_tail"] = stem
    for o in _add_bow(context, base, size, c, up, f, side):
        o["hc_combo"] = 1   # 发尾自带的：换成别的发尾时一起去掉
    return stem


def _tube_to_twin(context, o):
    """对称的另一组也有一个一样的（左右镜像）"""
    b = base_of_tube(o)
    c = twin_of(b) if b is not None else None
    if c is None:
        return None
    return _tube_copy_to(context, o, c)


def _tube_copy_to(context, o, c):
    m = next((x for x in extra_tubes(c) if x.get("hc_tube_id") == o["hc_tube_id"]), None) if o.get("hc_tube_id") else None
    if m is None:
        o["hc_tube_id"] = o.get("hc_tube_id") or _pen_uid()
        m = _clone_tube(context, o, c, o["hc_tube_id"])
        if o.get("hc_combo"):
            m["hc_combo"] = 1
    for k, v in _twin_read(o).items():
        _twin_write(o, m, k, v)
    context.view_layer.update()
    return m


def _clone_tube(context, o, base, tid=None):
    """照着 o 再做一个（形状、参数都一样）"""
    kind = o.get("hc_tube") or ("PONY" if gn_input(o, "马尾 Ponytail") else "COIL")
    S_ = read_spine(o)
    n = _new_tube(context, base, kind, o.matrix_world.copy(), [(d["co"], d["r"], d["th"], d["t"]) for d in S_], 1.0, tid, body=_body_of(o))
    n.data.twist_mode = o.data.twist_mode
    write_spine(n.data, [dict(d, att=None) for d in S_])
    extra_set(n.data, *extra_get(o.data))
    _copy_look(o, n)
    context.view_layer.update()
    return n


def _copy_look(x, y):
    """参数照抄（形状不动）"""
    for k, v in _twin_read(x).items():
        if not k.startswith("#"):
            gn_input(y, k, v)
    y.update_tag()


def _drop_tube(o):
    """删掉一个 tube；删的是主 tube 时，底座记住原来的汇合点，发流不变"""
    b = base_of_tube(o)
    if b is not None and b.get("hc_tail") == o:
        b["hc_gather"] = list(tail_gather(o))
        del b["hc_tail"]
    remove_hair(o)


def _drop_tail(b):
    """换发尾之前：去掉主 tube 和“蝴蝶结”发尾带的那几个；自己另外加的 tube 留着"""
    combo = _set_mode(b) == "BOW"
    for o in tubes_of(b):
        if o == b.get("hc_tail") or combo and o.get("hc_combo"):
            remove_hair(o)
    if "hc_tail" in b:
        del b["hc_tail"]


def _tube_set(context):
    """现在在编辑哪一组：选中的底座 / tube / 它们的发流线；都没选、头上只有一组就用那组"""
    o = context.active_object
    o = guide_src(o) or o
    b = o if hair_kind(o) == "base" else base_of_tube(o)
    if b is None:
        B = [x for x in context.scene.objects if hair_kind(x) == "base"]
        b = B[0] if len(B) == 1 else None
    return b if b is not None and _alive(b.get("hc_body")) else None


def _pick(context, objs):
    for o in context.selected_objects:
        o.select_set(False)
    objs = [o for o in objs if o.visible_get()]
    for o in objs:
        o.select_set(True)
    if objs:
        context.view_layer.objects.active = objs[0]


class HC_OT_tube_add(bpy.types.Operator):
    """给这一组再加一个 tube（数量不限）。加完可以直接 G 移动 / R 旋转 / S 缩放，或者点“调整”拖点"""
    bl_idname = "hc.tube_add"
    bl_label = "添加 Tube Add Tube"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(name="种类", items=[(k, TUBE_KINDS[k][0], TUBE_KINDS[k][1]) for k in ("LOOP", "KNOT", "BAND", "COIL", "PONY")]
                                 + [("BOW", "蝴蝶结", "一次加好大发环 + 小发环 + 结，之后每个都能单独改")], default="LOOP", options={"SKIP_SAVE"})
    size: bpy.props.FloatProperty(name="大小 Size", default=1.0, min=0.1, max=5.0, options={"SKIP_SAVE"})
    angle: bpy.props.FloatProperty(name="方向 Angle", default=0.0, subtype="ANGLE", options={"SKIP_SAVE"}, description="绕着头皮的朝向转多少")

    @classmethod
    def description(cls, context, p):
        return "一次加好大发环 + 小发环 + 结，之后每个都能单独改" if p.kind == "BOW" else TUBE_KINDS[p.kind][1]

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        b = _tube_set(context)
        if b is None:
            self.report({"WARNING"}, "先选中一组底座（或者它的发包、马尾）Select a hair base first")
            return {"CANCELLED"}
        with _TwinHold():
            context.view_layer.update()
            c, up, f, side, g, n = _set_frame(context, b)
            s = _tube_size(b) * self.size
            Q = Matrix.Rotation(self.angle, 3, n)
            up_, f, side = Q @ up, Q @ f, Q @ side
            c = c if c is not None else _bow_centre(g, n, up, s)
            if self.kind == "BOW":
                new = _add_bow(context, b, s, c, up_, f, side)
            elif self.kind == "LOOP":   # 第几个发环 → 朝哪边（右上、左、左上、右……），不会叠在一起
                k = sum(o.get("hc_tube") == "LOOP" for o in tubes_of(b))
                a = math.radians((42, 168, 105, -8, 188, 74, 136, 20)[k % 8])
                new = [_add_loop(context, b, c, side * math.cos(a) + up_ * math.sin(a), f, s)]
            elif self.kind == "KNOT":
                new = [_add_knot(context, b, c + f * 0.002 * s, side, up_, s)]
            elif self.kind == "BAND":
                v = [(0.0, 0.0, 0.0), (0.025, 0.012, 0.012), (0.055, 0.016, 0.006), (0.085, 0.012, -0.022), (0.105, 0.006, -0.06)]
                new = [_new_tube(context, b, "BAND", Matrix.Translation(c),
                                 [((side * x + f * y + up_ * z) * s, 1.0, 1.0, 0.0) for x, y, z in v], s)]
            elif self.kind == "COIL":
                G = g + n * 0.004
                new = [_new_tube(context, b, "COIL", Matrix.Translation(G),
                                 [(p - G, 1.0, 1.0, 0.0) for p in bun_coil(G, n, 0.04 * s, 0.014 * s, side=1)], s)]
            else:
                G = g + n * 0.004
                d = Vector((0, 0, -1)) - n * -n.z
                d = Q @ (d.normalized() if d.length > 1e-6 else -f)
                P = follow_surface(build_body_bvh(b["hc_body"], context), G, d, 0.30 * self.size, 6, gap=0.02)
                new = [_new_tube(context, b, "PONY", Matrix.Translation(G), [(p - G, 1.0, 1.0, 0.0) for p in P], s)]
            for o in new:
                _tube_to_twin(context, o)
        _pick(context, new)
        S(context).last_batch = "|".join(o.name for o in new)
        return {"FINISHED"}


class HC_OT_tube_item(bpy.types.Operator):
    """选中 / 复制 / 删除一个 tube"""
    bl_idname = "hc.tube_item"
    bl_label = "Tube"
    bl_options = {"REGISTER", "UNDO"}
    name: bpy.props.StringProperty(options={"SKIP_SAVE"})
    action: bpy.props.EnumProperty(items=[("SELECT", "选中（Shift 加选）", ""), ("ALL", "选中这一组全部 tube", ""), ("COPY", "复制一个", ""),
                                          ("FLIP", "复制一个到对面（绕中心转 180°）", ""), ("DELETE", "删掉这个 tube", ""), ("HIDE", "显示 / 隐藏", "")],
                                   options={"SKIP_SAVE"})
    add: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def description(cls, context, p):
        return {"SELECT": "选中这个 tube（按住 Shift 点 = 加选）", "ALL": "选中这一组的全部 tube，可以整体移动、旋转、缩放",
                "COPY": "复制一个，放在旁边", "FLIP": "复制一个到对面（绕中心转 180°）", "DELETE": "删掉这个 tube",
                "HIDE": "显示 / 隐藏"}[p.action]

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, event):
        self.add = event.shift
        return self.execute(context)

    def execute(self, context):
        o = bpy.data.objects.get(self.name)
        if self.action == "ALL":
            if hair_kind(o) != "base":
                return {"CANCELLED"}
            _pick(context, tubes_of(o))
            return {"FINISHED"}
        b = base_of_tube(o)
        if hair_kind(o) != "tail" or b is None and self.action in ("COPY", "FLIP"):
            return {"CANCELLED"}
        if self.action == "SELECT":
            if self.add:
                o.select_set(True)
                context.view_layer.objects.active = o
            else:
                _pick(context, [o])
        elif self.action == "HIDE":
            hide = not o.hide_get()
            o.hide_set(hide)
        elif self.action == "DELETE":
            with _TwinHold():
                for x in (tube_mate(o), o):
                    if x is not None:
                        hair_drop(x)
        else:
            with _TwinHold():
                context.view_layer.update()
                c, up, f, side, g, n = _set_frame(context, b)
                new = _clone_tube(context, o, b)
                if self.action == "FLIP":
                    p = c if c is not None else o.matrix_world @ o.data.splines[0].bezier_points[0].co
                    X = Matrix.Translation(p) @ Matrix.Rotation(math.pi, 4, n) @ Matrix.Translation(-p)
                else:
                    X = Matrix.Translation(side * 0.02 + up * 0.01)
                new.matrix_world = X @ o.matrix_world
                context.view_layer.update()
                _tube_to_twin(context, new)
            _pick(context, [new])
        return {"FINISHED"}


def _draw_simplify(P):
    """手抖抹平，再按长度均匀取 4~12 个控制点"""
    P = _resample_line(P, 96)
    for _ in range(24):
        P = [P[0]] + [(a + b * 2 + c) / 4 for a, b, c in zip(P, P[1:], P[2:])] + [P[-1]]
    L = sum((b - a).length for a, b in zip(P, P[1:]))
    return _resample_line(P, min(max(int(L / 0.022) + 1, 4), 12))


def _resample_line(P, k):
    """折线按长度均匀取 k 个点（两头不变）"""
    acc = [0.0]
    for a, b in zip(P, P[1:]):
        acc.append(acc[-1] + (b - a).length)
    out, j = [], 0
    for i in range(k):
        s = acc[-1] * i / (k - 1)
        while j < len(P) - 2 and acc[j + 1] < s:
            j += 1
        out.append(P[j].lerp(P[j + 1], min(max((s - acc[j]) / max(acc[j + 1] - acc[j], 1e-12), 0.0), 1.0)))
    return out


class HC_OT_update_flow(bpy.types.Operator):
    """按发尾现在的位置重新算底座的发流"""
    bl_idname = "hc.update_flow"
    bl_label = "更新发流 Update Flow"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        o = context.active_object
        done, miss = 0, []
        for b in (_with_twins([o]) if hair_kind(o) == "base" else [x for x in bpy.data.objects if hair_kind(x) == "base"]):
            _upgrade_base(b)
            t = b.get("hc_tail")
            if not _alive(t):
                # 发尾换过 / 复制过（比如 HairTail.001）：底座记着的那个已经没了，找离原来汇合点最近的发尾重新接上
                old = Vector(b["hc_gather"]) if "hc_gather" in b else b.matrix_world.translation
                taken = {x["hc_tail"].name for x in bpy.data.objects
                         if x != b and hair_kind(x) == "base" and _alive(x.get("hc_tail"))}   # 别的发包的发尾不抢
                tails = [x for x in bpy.data.objects if hair_kind(x) == "tail" and x.type == "CURVE" and x.name not in taken
                         and not x.get("hc_tube") and x.get("hc_set") in (None, b)]   # 附加的 tube 不当汇合点
                t = min(tails, key=lambda x: (tail_gather(x) - old).length) if tails else None
                if t is not None:
                    b["hc_tail"] = t
            if _alive(t):
                base_flow(b, tail_gather(t))
                done += 1
            elif "hc_gather" in b:
                base_flow(b, Vector(b["hc_gather"]))
                done += 1
            else:
                miss.append(b.name)
            b.update_tag()
        if done:
            self.report({"INFO"}, "已更新 %d 块底座的发流（插件 %s）Flow updated" % (
                done, ".".join(str(x) for x in bl_info["version"])))
        if miss:
            self.report({"WARNING"}, "找不到汇合点，没有更新：%s" % ", ".join(miss))
        return {"FINISHED"} if done else {"CANCELLED"}


class HC_OT_delete_selected(bpy.types.Operator):
    """删掉选中的头发（左右对称的另一边一起）；底座和主发尾在列表里删，免得误删；选中的别的物体不动"""
    bl_idname = "hc.delete_selected"
    bl_label = "删除选中的头发 Delete Selected Hair"
    bl_options = {"REGISTER", "UNDO"}

    @staticmethod
    def can(o):
        b = base_of_tube(o)
        return hair_kind(o) == "tail" and (b is None or b.get("hc_tail") != o)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(cls.can(o) for o in context.selected_objects)

    def execute(self, context):
        objs = [o for o in context.selected_objects if self.can(o)]
        with _TwinHold():
            for o in dict.fromkeys(objs + [m for m in map(tube_mate, objs) if m is not None]):
                if _alive(o):
                    hair_drop(o)
        return {"FINISHED"}


_hc_keymaps = []


# ---------------------------------------------------------------------------
# 雕底座 Groom：生成以后，用笔刷直接改底座的发际线、体积、发流、边缘
# 改动都记在底座网格的点属性上，和自动算出来的东西分开存，所以改线、挪马尾以后还在：
# 分两层：参数（形态、发际线、发流的滑杆，随时能改）在下，雕刻叠在上面，改参数不会丢掉雕过的
#   hc_rest   刚生成时点的位置
#   hc_par    发际线参数推了多少；现在的位置 - hc_rest - hc_par = 手推了多少
#   hc_sculpt 雕出来的形状（在自动厚度上再加的位移，几何节点里加，之后照样防穿模）
#   hc_du     梳过的发流：在自动算的 u（属于哪一缕）上加多少
#   hc_thick  边缘厚薄：0 = 不变，正 = 从发际线很快就厚起来，负 = 慢慢才厚
#   hc_soft   边缘虚实：0 = 不变，正 = 更虚更参差，负 = 更齐更实
# ---------------------------------------------------------------------------
GROOM_ATTRS = (("hc_rest", "FLOAT_VECTOR", 3), ("hc_par", "FLOAT_VECTOR", 3), ("hc_sculpt", "FLOAT_VECTOR", 3), ("hc_du", "FLOAT", 1), ("hc_soft", "FLOAT", 1), ("hc_thick", "FLOAT", 1))


def _attr_get(me, name, dim=1):
    """点属性 → 数组；没有这个属性 = None"""
    import numpy as np
    at = me.attributes.get(name)
    if at is None:
        return None
    a = np.zeros(len(me.vertices) * dim, np.float32)
    at.data.foreach_get("vector" if dim == 3 else "value", a)
    a = a.astype(np.float64)
    return a.reshape(-1, 3) if dim == 3 else a


def _attr_set(me, name, val, dim=1):
    at = me.attributes.get(name) or me.attributes.new(name, "FLOAT_VECTOR" if dim == 3 else "FLOAT", "POINT")
    at.data.foreach_set("vector" if dim == 3 else "value", val.astype("f").ravel())


def groomed(base):
    return base is not None and base.type == "MESH" and any(base.data.attributes.get(n) for n, *_ in GROOM_ATTRS)


def edge_distance(co, faces, loop):
    """每个点沿着网格走到发际线有多远"""
    import heapq
    nb = defaultdict(list)
    for f in faces:
        for a, c in zip(f, f[1:] + f[:1]):
            d = (co[a] - co[c]).length
            nb[a].append((c, d))
            nb[c].append((a, d))
    dist = {i: 0.0 for i in loop}
    heap = [(0.0, i) for i in loop]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist.get(i, 1e9):
            continue
        for j, w in nb[i]:
            if d + w < dist.get(j, 1e9):
                dist[j] = d + w
                heapq.heappush(heap, (d + w, j))
    return dist


def _wrap(x):
    """u 的差：绕一圈是 1，取最近的那边"""
    return (x + 0.5) % 1.0 - 0.5


def _mesh_mean(E, x):
    """每个点取相邻点的平均"""
    import numpy as np
    n = len(x)
    if x.ndim > 1:
        return np.stack([_mesh_mean(E, x[:, k]) for k in range(x.shape[1])], 1)
    deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)
    return (np.bincount(E[:, 0], x[E[:, 1]], n) + np.bincount(E[:, 1], x[E[:, 0]], n)) / deg


def flow_flips(u, v, tri, g0):
    """发流翻折：UV 里有三角形翻过来，那里的发丝就会断、打结。返回翻了的三角形"""
    import numpy as np
    a, b, c = tri.T
    ar = _wrap(u[b] - u[a]) * (v[c] - v[a]) - _wrap(u[c] - u[a]) * (v[b] - v[a])
    ar[(tri == g0).any(1)] = 0.0   # 汇合点那一圈本来就挤在一起
    sg = np.sign(np.median(np.sign(ar[ar != 0]))) if (ar != 0).any() else 1.0
    return ar * sg < -1e-12


def limit_flip(flow, add, v, tri, E, g0):
    """flow 上加 add：会打结的地方加少一点。没有打结就原样返回 add"""
    import numpy as np
    ok = flow_flips(flow, v, tri, g0)
    for k in range(40):
        bad = flow_flips((flow + add) % 1.0, v, tri, g0) & ~ok
        if not bad.any():
            break
        if k > 15:   # 局部让不开：整体少加一点
            add = add * 0.85
            continue
        m = np.ones(len(flow))
        m[tri[bad].ravel()] = 0.3
        for _ in range(4):   # 让的范围放宽、过渡放缓，旁边才不会又挤出新的结
            m = np.minimum(m, _mesh_mean(E, m))
        add = _mesh_mean(E, add * m)
    return add


def limit_fold(co, off, tri, E, ref):
    """点推了 off 以后，网格折过去、叠在自己身上的地方少推一点（窄窄的鬓角两边对着挤时）"""
    import numpy as np
    a, b, c = tri.T

    def area(P):
        return np.einsum("ij,ij->i", np.cross(P[b] - P[a], P[c] - P[a]), ref[a] + ref[b] + ref[c])
    A0 = area(co)
    good = np.abs(A0) > 1e-14
    for _ in range(25):
        bad = good & (area(co + off) / np.where(good, A0, 1.0) < 0.12)
        if not bad.any():
            break
        m = np.ones(len(co))
        m[tri[bad].ravel()] = 0.6
        m = np.minimum(m, _mesh_mean(E, m))
        for _ in range(3):
            m = _mesh_mean(E, m)
        off = off * m[:, None]
    return off


def flow_grad(co, tri, u, g0):
    """每个点上 u 的梯度（往哪边、每米变多少）"""
    import numpy as np
    a, b, c = tri.T
    e1, e2 = co[b] - co[a], co[c] - co[a]
    u1, u2 = _wrap(u[b] - u[a]), _wrap(u[c] - u[a])
    N = np.cross(e1, e2)
    ar = np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
    G = np.cross(N / ar, e2 * u1[:, None] - e1 * u2[:, None]) / -ar
    G[(tri == g0).any(1)] = 0.0
    n = len(co)
    cnt = np.maximum(np.bincount(tri.ravel(), minlength=n), 1)[:, None]
    return np.stack([np.bincount(tri.ravel(), np.repeat(G[:, k], 3), n) for k in range(3)], 1) / cnt


# ---- 参数层 1：整体形态（几何节点里的几个输入，拖滑杆马上变）
class HC_OT_form(bpy.types.Operator):
    """一次设好整体形态的几个滑杆，之后随便改；雕过的不受影响"""
    bl_idname = "hc.form"
    bl_label = "形态预设 Form Preset"
    bl_options = {"REGISTER", "UNDO"}
    key: bpy.props.EnumProperty(items=[(k, v[0], "") for k, v in FORM_PRESETS.items()])

    @classmethod
    def poll(cls, context):
        return hair_kind(_focus(context)) == "base"

    def execute(self, context):
        for b in _with_twins([_focus(context)]):
            for n, v in zip(FORM_INPUTS, FORM_PRESETS[self.key][1]):
                gn_input(b, n, v)
            b.update_tag()
        return {"FINISHED"}


def write_dir(base):
    """每个点在头的哪一面（头模自己的方向，抹平过）：形态滑杆按它分区"""
    import numpy as np
    me, body = base.data, base.get("hc_body")
    n = len(me.vertices)
    N = np.empty(n * 3, np.float32)
    me.vertex_normals.foreach_get("vector", N)
    R = np.array(base.matrix_world.to_3x3().normalized())
    B = np.array(body.matrix_world.to_3x3().normalized()) if _alive(body) else np.eye(3)
    N = N.reshape(-1, 3).astype(np.float64) @ R.T @ B
    E = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    for _ in range(25):
        N = 0.5 * N + 0.5 * _mesh_mean(E, N)
    _attr_set(me, "hc_dir", N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12), 3)


def part_ends(me, L, P):
    """中缝的每一头：(角上那个点, 沿中缝朝外的方向, 旁边发际线上的点, [(中缝上往里的点, 朝外的方向, 离角多远)])。编号都是在 L 里的第几个"""
    import numpy as np
    rim, n = _attr_get(me, "hc_rim"), len(L)
    if rim is None:
        return []
    free, out = rim[L] < 1e-7, []
    if free.all() or not free.any():
        return out
    unit = lambda v: v / (np.linalg.norm(v) + 1e-12)
    for c in np.nonzero(free)[0]:
        for s in (1, -1):
            if free[(c + s) % n]:
                continue
            run, i, far = [], (c + s) % n, 0.0
            while not free[i]:
                a = (i - s) % n
                far += np.linalg.norm(P[i] - P[a])
                run.append((i, unit(P[a] - P[i]), far))
                i = (i + s) % n
            k = run[min(2, len(run) - 1)][0]
            out.append((int(c), unit(P[c] - P[k]), int((c - s) % n), run))
    return out


def part_slide(off, ends, follow=True):
    """中缝首尾的角只沿着中缝滑（不会离开中线、和另一边裂开）；follow：中缝上 4 厘米内的点跟着匀开"""
    for c, t, _, run in ends:
        a = off[c] @ t
        off[c] = t * a
        for i, ti, far in run:
            if follow:
                f = max(1.0 - far / 0.04, 0.0)
                off[i] = off[i] + ti * (a * f * f * (3 - 2 * f))
            else:
                off[i] = ti * (off[i] @ ti)


# ---- 参数层 2：发际线
def hairline_offset(g):
    """发际线滑杆 → 每个点要推多少（世界坐标）。发际线上推满，往里 4 厘米慢慢没有；中缝不动"""
    import numpy as np
    from mathutils.kdtree import KDTree
    b, L = g.base, np.array(g.loop)
    move, temple, burn, nape, smooth = (getattr(b, k) for k in HAIRLINE_PROPS)
    out = np.zeros((len(g.co), 3))
    if not (move or temple or burn or nape or smooth):
        return out
    body = b["hc_body"]
    B = np.array(body.matrix_world.to_3x3().normalized())   # 头模自己的方向：x 左右、-y 朝脸、z 上
    P = g.rest[L]
    N = np.array([tuple(g.bvh.find_nearest(Vector(p))[1]) for p in P])
    cen = g.rest.mean(0)
    O = _ring_out(P, N, P - cen)
    ox = np.array(body.matrix_world.translation) @ B[:, 0]    # 中线在哪
    D = P @ B - np.array([ox, cen @ B[:, 1], cen @ B[:, 2]])
    az = np.degrees(np.arctan2(np.abs(D[:, 0]), -D[:, 1]))    # 0 = 额头正中，90 = 耳朵，180 = 后颈正中
    amt = move - temple * np.exp(-((az - 38.0) / 16.0) ** 2) + nape * np.clip((az - 125.0) / 25.0, 0, 1)
    ends = part_ends(b.data, L, P)
    for c, t, *_ in ends:
        O[c] = t
    off = O * amt[:, None]
    if burn:   # 鬓角：耳朵前面往下最尖的地方，左右各找一个
        h = P @ B[:, 2]
        for s in (1.0, -1.0):
            ok = (az > 45) & (az < 105) & (D[:, 0] * s > 0.02)
            tip = ok & (h <= np.roll(h, 1)) & (h <= np.roll(h, -1))
            if not ok.any():
                continue
            k = int(np.argmin(np.where(tip if tip.any() else ok, h + np.maximum(az - 85.0, 0) * 0.002, 1e9)))
            down = -B[:, 2] - N * (N @ -B[:, 2])[:, None]
            off += down * (burn * np.exp(-(np.linalg.norm(P - P[k], axis=1) / 0.016) ** 2))[:, None]
    if smooth:
        Q = P + off
        for _ in range(int(60 * smooth) + 1):
            Q = 0.5 * Q + 0.25 * (np.roll(Q, 1, 0) + np.roll(Q, -1, 0))
        off = Q - P
    part = _attr_get(b.data, "hc_part")
    if part is not None:
        rim = _attr_get(b.data, "hc_rim")
        off *= ((rim[L] < 1e-7) if rim is not None else part[L] < 0.5)[:, None]
    part_slide(off, ends)
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    for i, p in enumerate(g.rest):
        near = kd.find_n(p, 4)
        d = near[0][2]
        if d < 0.04:
            w = np.array([1.0 / (x[2] + 1e-5) for x in near])
            f = 1.0 - d / 0.04
            out[i] = (off[[x[1] for x in near]] * (w / w.sum())[:, None]).sum(0) * f * f * (3 - 2 * f)
    out[L] = off
    return limit_fold(g.rest, out, g.tri, g.E, g.ref)


# ---- 参数层 3：发流
def flow_shift(base, U, V, co, tri, E):
    """发流滑杆：下垂 / 上拱（发丝中段往下、往上弯）、旋（绕着汇合点拧）→ u 要加多少"""
    import numpy as np
    sag, swirl = base.hc_flow_sag, base.hc_flow_swirl
    add = np.zeros(len(U))
    if not (sag or swirl):
        return add
    body = base.get("hc_body")
    body = body if _alive(body) else None
    g0 = int(np.argmax(V))
    if sag:
        up = body.matrix_world.to_3x3().normalized().col[2] if body else Vector((0, 0, 1))
        up = np.array(base.matrix_world.to_3x3().inverted_safe() @ up)
        gr = np.clip(flow_grad(co, tri, U, g0) @ up, -6.0, 6.0)
        for _ in range(30):   # 头顶中间梯度忽左忽右，抹顺了才不会起乱纹
            gr = _mesh_mean(E, gr)
        add += gr * sag * 4.0 * V * (1.0 - V)
    if swirl:
        x = (body.matrix_world.inverted() @ base.matrix_world.translation).x * body.matrix_world.median_scale if body else 0.0
        add += swirl * _loop_turn(base) * (-1.0 if x < -0.005 else 1.0) * V ** 1.5   # 左右两组往相反方向拧
    return limit_flip(U, add, V, tri, E, g0)


# 发际线、发流的滑杆：先记下来，停一下再算（重算一次发流要零点几秒，跟着滑杆算会卡）
_param_todo = {}
_param_live = [True]


def _param_changed(kind):
    def upd(self, context):
        if hair_kind(self) != "base" or not _param_live[0]:
            return
        _param_queue(self, kind)
    return upd


def _param_queue(base, kind):
    _param_todo.setdefault(base.name, set()).add(kind)
    if not bpy.app.timers.is_registered(_param_tick):
        bpy.app.timers.register(_param_tick, first_interval=0.12)


def apply_params():
    """把记下来的参数变化算到底座上"""
    todo = dict(_param_todo)
    _param_todo.clear()
    done = False
    with _TwinHold():
        for nm, kinds in todo.items():
            b = bpy.data.objects.get(nm)
            if hair_kind(b) != "base" or "hc_loop" not in b or not _alive(b.get("hc_body")):
                continue
            done = True
            if "HAIRLINE" in kinds:
                g = groom_of(b)
                if g.set_par():
                    g.write(final=True, flow=False)
                    if "FLOW" not in kinds:
                        continue
            refresh_flow(b)
            b.update_tag()
    if done:
        _mark_partings()
    return done


def _param_tick():
    if _undo_busy[0] or _brush is not None:
        return 0.2
    try:
        if bpy.context.mode != "OBJECT":
            return 0.3
        if apply_params():
            bpy.ops.ed.undo_push(message="Hair Base Params")   # 算完的结果也进撤回记录
    except (AttributeError, RuntimeError, ReferenceError, KeyError) as e:
        print("HG Hair Cards: params", e)
    return None


_mm = dict(default=0.0, unit="LENGTH", precision=4)
BASE_PROPS = {   # 底座物体上的滑杆
    "hc_hl_move": dict(name="整体前后 Hairline Offset", min=-0.02, max=0.02, update=_param_changed("HAIRLINE"),
                       description="整条发际线往外（正）或往里（负）", **_mm),
    "hc_hl_temple": dict(name="额角深浅 Temple Recess", min=-0.02, max=0.03, update=_param_changed("HAIRLINE"),
                         description="两边额角往里凹多少（M 形）；负 = 往外补", **_mm),
    "hc_hl_burn": dict(name="鬓角长短 Sideburn Length", min=-0.02, max=0.05, update=_param_changed("HAIRLINE"),
                       description="耳朵前面的鬓角往下多长；负 = 收短", **_mm),
    "hc_hl_nape": dict(name="后颈高低 Nape Line", min=-0.02, max=0.03, update=_param_changed("HAIRLINE"),
                       description="后颈发际线往下（正）或往上（负）", **_mm),
    "hc_hl_smooth": dict(name="线条圆顺 Line Smoothing", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                         update=_param_changed("HAIRLINE"), description="把画的发际线抹顺多少"),
    "hc_flow_smooth": dict(name="发流平顺 Flow Smoothing", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                           update=_param_changed("FLOW"),
                           description="底座发流有多平顺：越大，发际线拐弯处（耳朵后面）的发丝越顺、不拧成一团"),
    "hc_flow_sag": dict(name="中段下垂 Sag", min=-0.05, max=0.05, update=_param_changed("FLOW"),
                        description="发丝中段往下弯（正）或往上拱（负），两头不动", **_mm),
    "hc_flow_swirl": dict(name="旋 Swirl", default=0.0, min=-0.3, max=0.3, update=_param_changed("FLOW"),
                          description="头发绕着汇合点拧着过去，左右两组方向相反"),
}
HAIRLINE_PROPS = tuple(k for k in BASE_PROPS if k.startswith("hc_hl_"))
FLOW_PROPS = tuple(k for k in BASE_PROPS if k.startswith("hc_flow_"))


def _loop_turn(base):
    """发际线从外面看是顺时针还是逆时针（决定 u 往哪边增加）"""
    L = [Vector(p) for p in base["hc_loop"]]
    c = sum(L, Vector()) / len(L)
    ar = sum(((a - c).cross(b - c) for a, b in zip(L, L[1:] + L[:1])), Vector())
    return 1.0 if ar.dot(sum((p.normal * p.area for p in base.data.polygons), Vector())) > 0 else -1.0


class Groom:
    """一个底座的雕刻数据（世界坐标的数组）和所有笔刷。不碰界面，工具、改线、对称都用它"""

    def __init__(self, base, bvh):
        import numpy as np
        self.base, self.bvh = base, bvh
        self.load()
        self.ref = np.array([tuple(bvh.find_nearest(Vector(p))[1]) for p in self.co])   # 头皮朝外的方向

    # ---- 读写
    def load(self):
        import numpy as np
        base, me = self.base, self.base.data
        M = np.array(base.matrix_world)
        self.R, self.T = M[:3, :3], M[:3, 3]
        self.Ri = np.linalg.inv(self.R)
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        local = co.reshape(-1, 3).astype(np.float64)
        self.co = local @ self.R.T + self.T
        rest = _attr_get(me, "hc_rest", 3)
        self.rest = self.co.copy() if rest is None else rest @ self.R.T + self.T
        par = _attr_get(me, "hc_par", 3)
        self.par = np.zeros((n, 3)) if par is None else par @ self.R.T
        sc = _attr_get(me, "hc_sculpt", 3)
        self.sculpt = np.zeros((n, 3)) if sc is None else sc @ self.R.T
        zero = lambda x: np.zeros(n) if x is None else x
        self.du, self.soft = zero(_attr_get(me, "hc_du")), zero(_attr_get(me, "hc_soft"))
        self.thick = zero(_attr_get(me, "hc_thick"))
        if me.attributes.get("hc_flow_u") is None:   # 旧文件的底座：补算一次发流
            refresh_flow(base)
        self.u, self.v = _attr_get(me, "hc_flow_u"), _attr_get(me, "hc_flow_v")
        self.edge = _attr_get(me, "hc_edge")
        self.faces = [tuple(p.vertices) for p in me.polygons]
        me.calc_loop_triangles()
        tr = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tr)
        self.tri = tr.reshape(-1, 3)
        E = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", E)
        self.E = E.reshape(-1, 2)
        L = np.array([tuple(p) for p in base["hc_loop"]])
        self.loop = [int(np.argmin(((local - p) ** 2).sum(1))) for p in L]
        self.prev, self.next = np.roll(self.loop, 1), np.roll(self.loop, -1)
        self.g0 = int(np.argmax(self.v))
        self.moved = False   # 点挪过：要重新算离发际线的距离和发流
        self.tree = None

    def snapshot(self):
        return tuple(x.copy() for x in (self.co, self.sculpt, self.du, self.soft, self.thick, self.u, self.v, self.rest, self.par)) + (self.others(),)

    def others(self):
        """“重排发流”摊匀网格时一起搬动的点属性：撤回要用"""
        me = self.base.data
        names = [("hc_part", 1), ("hc_rim", 1), ("hc_band", 1), ("hc_dir", 3)] + [(n + str(z.uid), d) for z in self.base.hc_zones for n, d in (("hz", 1), ("hzd", 3))]
        return {n: (d, _attr_get(me, n, d)) for n, d in names if me.attributes.get(n)}

    def restore(self, s):
        moved = abs(self.co - s[0]).max() > 1e-9
        self.co, self.sculpt, self.du, self.soft, self.thick, self.u, self.v, self.rest, self.par = (x.copy() for x in s[:-1])
        for n, (d, a) in s[-1].items():
            _attr_set(self.base.data, n, a, d)
        self.moved, self.tree, self.g0 = moved, None, int(self.v.argmax())
        self.write(final=True, flow=False)

    def write(self, final=False, flow=True):
        """写回网格。final：一笔画完，离发际线多远也重新算好；flow = False：发流先不动，等点“重排发流”"""
        import numpy as np
        me = self.base.data
        local = (self.co - self.T) @ self.Ri.T
        if self.moved:
            me.vertices.foreach_set("co", local.astype("f").ravel())
            self.base["hc_loop"] = local[self.loop].tolist()
        _attr_set(me, "hc_rest", (self.rest - self.T) @ self.Ri.T, 3)
        _attr_set(me, "hc_par", self.par @ self.Ri.T, 3)
        _attr_set(me, "hc_sculpt", self.sculpt @ self.Ri.T, 3)
        _attr_set(me, "hc_du", self.du)
        _attr_set(me, "hc_soft", self.soft)
        _attr_set(me, "hc_thick", self.thick)
        if final and self.moved:
            C = [Vector(p) for p in self.co]
            d = edge_distance(C, self.faces, self.loop)
            self.edge = np.array([d.get(i, 0.0) for i in range(len(C))])
            _attr_set(me, "hc_edge", self.edge)
            per = sum((C[a] - C[b]).length for a, b in zip(self.loop, self.next))
            _attr_set(me, "hc_perim", self.edge * 0 + per)
            self.moved, self.tree = False, None
            if flow:
                refresh_flow(self.base)
                self.u, self.v = _attr_get(me, "hc_flow_u"), _attr_get(me, "hc_flow_v")
                self.g0 = int(self.v.argmax())
                self.settle()
            else:
                write_flow_uv(me, self.u, self.v)
                self.base["hc_flow_old"] = True
        else:
            write_flow_uv(me, self.u, self.v)
        me.update()
        self.base.update_tag()

    def settle(self):
        """发际线、汇合点变了以后，原来梳过的可能有几处会打结：那几处梳得轻一点"""
        flow = (self.u - self.du) % 1.0
        du = limit_flip(flow, self.du, self.v, self.tri, self.E, self.g0)
        if du is not self.du:
            self.du, self.u = du, (flow + du) % 1.0
            _attr_set(self.base.data, "hc_du", du)
            write_flow_uv(self.base.data, self.u, self.v)

    def set_par(self):
        """按发际线的滑杆重新推；手推过的叠在上面不变。返回有没有动"""
        import numpy as np
        new = hairline_offset(self)
        if np.abs(new - self.par).max() < 1e-6:
            return False
        push = self.co - self.rest - self.par   # 手推的
        self.co = self.rest + new + push
        self.snap(range(len(self.co)))
        self.par = self.co - self.rest - push   # 贴回头皮的那一点点也算在参数里
        return True

    # ---- 笔刷
    def nmean(self, x):
        return _mesh_mean(self.E, x)

    def weight(self, p, r, n):
        """离笔刷中心越近越强；耳朵背面那种朝反方向的面不算"""
        import numpy as np
        w = np.clip(1.0 - np.linalg.norm(self.co + self.sculpt - p, axis=1) / r, 0.0, 1.0)
        return w * w * (3 - 2 * w) * (self.ref @ n > 0.0)

    def rim_near(self, p, r):
        """p 离发际线（不算中缝）不到 r：返回最近的那一点"""
        import numpy as np
        L, rim = np.array(self.loop), _attr_get(self.base.data, "hc_rim")
        L = L if rim is None else L[rim[L] < 1e-7]
        if not len(L):
            return None
        d = np.linalg.norm(self.co[L] - np.array(p), axis=1)
        return Vector(self.co[L[d.argmin()]]) if d.min() < r else None

    def snap(self, ids):
        import numpy as np
        for i in ids:
            q, nn = _pen_snap(self.bvh, Vector(self.co[i]), Vector(self.ref[i]), 0.02)
            self.co[i], self.ref[i] = q, nn
        self.moved, self.tree = True, None

    def dab(self, mode, p, d, n, r, k, inv=False, w=None):
        """刷一下。p 中心，d 这一下移动了多少，n 表面朝向，r 半径，k 强度 0~1，inv = 按着 Shift。
        w：拉 / 推时固定用按下那一刻抓住的点"""
        import numpy as np
        p, d, n = np.array(p), np.array(d), np.array(n)
        if w is None:
            w = self.weight(p, r, n)
        ids = np.nonzero(w > 1e-4)[0]
        if not len(ids):
            return
        s = -1.0 if inv else 1.0
        if mode in ("PULL", "LIFT"):
            if mode == "PULL":
                self.sculpt[ids] += w[ids, None] * d
            else:
                self.sculpt[ids] += (s * k * 0.06 * r * w[ids])[:, None] * self.ref[ids]
            self.sculpt += (self.nmean(self.sculpt) - self.sculpt) * (0.5 * w)[:, None]   # 边刷边抹匀：只留大的起伏，不起褶
        elif mode == "COMB":
            self.comb(ids, w, d)
        elif mode == "EDGE":
            d = d - n * (d @ n)
            off, L = w[:, None] * d, np.array(self.loop)
            rim = off[L]
            part_slide(rim, part_ends(self.base.data, L, self.co[L]), False)
            off[L] = rim
            self.co += limit_fold(self.co, off, self.tri, self.E, self.ref)
            self.snap(ids)
        elif mode == "HAIR":
            self.grow(w, s * k * 0.12 * r)
        elif mode == "SOFT":
            self.soft[ids] = np.clip(self.soft[ids] + s * k * 0.25 * w[ids], -1.0, 3.0)
        elif mode == "THICK":
            self.thick[ids] = np.clip(self.thick[ids] + s * k * 0.25 * w[ids], -0.8, 3.0)
        elif mode == "SMOOTH":
            f = 0.6 * k * w
            self.sculpt += (self.nmean(self.sculpt) - self.sculpt) * f[:, None]
            self.soft += (self.nmean(self.soft) - self.soft) * f
            self.thick += (self.nmean(self.thick) - self.thick) * f
            self.set_du(self.du + (self.nmean(self.du) - self.du) * f)
            rim = [(i, a, b) for i, a, b in zip(self.loop, self.prev, self.next) if f[i] > 1e-4]
            if rim:   # 发际线：沿着线抹顺，里面的点跟着匀一下
                tgt = self.nmean(self.co)
                i_, a_, b_ = map(np.array, zip(*rim))
                tgt[self.loop] = self.co[self.loop]
                tgt[i_] = (self.co[a_] + self.co[b_]) / 2
                L = np.array(self.loop)
                P, move = self.co[L], (tgt - self.co)[L]
                ends = part_ends(self.base.data, L, P)
                for c, t, side, _ in ends:   # 首尾的角：和旁边的发际线齐平，尖角就抹圆了
                    move[c] = P[side] - P[c]
                part_slide(move, ends, False)
                tgt[L] = P + move
                self.co += (tgt - self.co) * f[:, None]
                self.snap(ids)
        elif mode == "ERASE":
            f = np.clip(0.5 * k * w, 0, 1)
            self.sculpt *= 1 - f[:, None]
            self.soft *= 1 - f
            self.thick *= 1 - f
            self.set_du(self.du * (1 - f))
            home = self.rest + self.par   # 还原到参数定的样子
            if np.abs(self.co - home)[ids].max() > 1e-3:
                self.co += (home - self.co) * f[:, None]
                self.snap(ids)

    def grow(self, w, amount):
        """发际线在笔刷里的那一段往外长（负 = 往里退），里面 4 厘米内的点跟着匀开；中缝不动，首尾的角沿着中缝滑"""
        import numpy as np
        L = np.array(self.loop)
        a = w[L] * amount
        part = _attr_get(self.base.data, "hc_part")
        rim = _attr_get(self.base.data, "hc_rim")
        ends = part_ends(self.base.data, L, self.co[L])
        free = np.ones(len(L), bool) if part is None else rim[L] < 1e-7 if rim is not None else part[L] < 0.5
        for _ in range(3):
            pre, nxt = np.roll(a, 1), np.roll(a, -1)
            a = 0.5 * a + 0.25 * (np.where(np.roll(free, 1), pre, a) + np.where(np.roll(free, -1), nxt, a))
        a = a * free
        if np.abs(a).max() < 1e-7:
            return
        P = self.co[L]
        O = _ring_out(P, self.ref[L], P - self.co.mean(0))
        for _ in range(4):   # 朝外的方向也抹顺，拐角处不会散开打折
            O = 0.5 * O + 0.25 * (np.roll(O, 1, 0) + np.roll(O, -1, 0))
        O /= np.linalg.norm(O, axis=1, keepdims=True) + 1e-12
        for c, t, *_ in ends:
            O[c] = t
        push = O * a[:, None]
        part_slide(push, ends)
        off = np.zeros_like(self.co)
        near = np.nonzero(self.edge < 0.04)[0]
        D = np.linalg.norm(self.co[near][:, None] - P[None], axis=2)
        W = 1.0 / (D + 1e-5) ** 4
        f = np.clip(1.0 - D.min(1) / 0.04, 0, 1)
        off[near] = (W @ push) / W.sum(1, keepdims=True) * (f * f * (3 - 2 * f))[:, None]
        off[L] = push
        self.co += limit_fold(self.co, off, self.tri, self.E, self.ref)
        self.snap(np.nonzero(np.abs(off).max(1) > 1e-9)[0])

    def flips(self, u):
        return flow_flips(u, self.v, self.tri, self.g0)

    def set_du(self, du):
        """换一份梳过的发流；会让发流翻折的地方不改"""
        import numpy as np
        step = du - self.du
        if np.abs(step).max(initial=0.0) < 1e-9:
            return
        old = self.flips(self.u)
        for _ in range(10):
            u = (self.u + step) % 1.0
            bad = self.flips(u) & ~old
            if not bad.any():
                break
            m = np.ones(len(step))
            m[self.tri[bad].ravel()] = 0.4
            step = step * np.minimum(m, self.nmean(m))
        else:
            return
        self.du = self.du + step
        self.u = (self.u + step) % 1.0

    def comb(self, ids, w, d):
        """梳：每个点改成“刚才在它后面那一点”的那一缕，头发就像被梳子带过去。
        发根（发际线上）钉住，汇合点附近也钉住，中间随便梳"""
        import numpy as np
        if self.tree is None:
            self.tree = BVHTree.FromPolygons([Vector(p) for p in self.co], self.tri.tolist(), all_triangles=True)
        pin = np.clip(self.edge / 0.008, 0, 1) * np.clip((0.97 - self.v) / 0.12, 0, 1)
        step = np.zeros(len(self.u))
        for i in ids:
            f = w[i] * pin[i]
            if f <= 1e-4:
                continue
            q, _, t, _ = self.tree.find_nearest(Vector(self.co[i] - d * f))
            if q is None:
                continue
            tv = self.tri[t]
            a, b, c = self.co[tv]
            v0, v1, v2 = b - a, c - a, np.array(q) - a
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-20:
                continue
            x, y = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
            du = (self.u[tv] - self.u[i] + 0.5) % 1.0 - 0.5
            step[i] = (1 - x - y) * du[0] + x * du[1] + y * du[2]
        self.set_du(self.du + step)

    def flow_lines(self, p, r):
        """笔刷附近的发流小线段（画提示用）：每个面中间一条，朝发梢"""
        import numpy as np
        P = self.co + self.sculpt
        a, b, c = self.tri.T
        cen = (P[a] + P[b] + P[c]) / 3
        ok = np.nonzero((np.linalg.norm(cen - np.array(p), axis=1) < r) & ~(self.tri == self.g0).any(1))[0]
        a, b, c = self.tri[ok].T
        w = lambda x: (x + 0.5) % 1.0 - 0.5
        e1, e2 = P[b] - P[a], P[c] - P[a]
        u1, u2, v1, v2 = w(self.u[b] - self.u[a]), w(self.u[c] - self.u[a]), self.v[b] - self.v[a], self.v[c] - self.v[a]
        det = u1 * v2 - u2 * v1
        g = np.abs(det) > 1e-12
        D = (e2[g] * u1[g, None] - e1[g] * u2[g, None]) / det[g, None]
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
        C = cen[ok][g] + self.ref[a[g]] * 0.004
        return np.stack([C - D * 0.003, C + D * 0.003], 1).reshape(-1, 3)


def groom_transfer(old, base, bvh, X=None):
    """把 old（Groom）上雕过的东西搬到 base：改线以后换了新网格 / 复制到对面（X = 镜像矩阵）"""
    import numpy as np
    new = Groom(base, bvh)
    X = X or Matrix.Identity(4)
    R3 = np.array(X.to_3x3())
    mir = X.to_3x3().determinant() < 0
    src = [X @ Vector(p) for p in old.rest]
    tree = BVHTree.FromPolygons(src, old.tri.tolist(), all_triangles=True)
    n = len(new.co)
    A = {k: np.zeros((n,) + getattr(old, k).shape[1:]) for k in ("sculpt", "du", "soft", "thick")}
    off, push = np.zeros((n, 3)), old.co - old.rest - old.par   # 参数在新网格上重新算，只搬手推的
    for i in range(n):
        q, _, t, dist = tree.find_nearest(Vector(new.rest[i]))
        if q is None:
            continue
        tv = old.tri[t]
        d = np.array([1.0 / ((q - src[j]).length + 1e-6) for j in tv])
        d /= d.sum()
        fade = min(max(1.5 - dist / 0.02, 0.0), 1.0)   # 新画出来、原来没有头发的地方：慢慢没有改动
        for k in A:
            A[k][i] = np.tensordot(d, getattr(old, k)[tv], 1) * fade
        off[i] = d @ push[tv] * fade
    new.sculpt, new.soft, new.thick = A["sculpt"] @ R3.T, A["soft"], A["thick"]
    par = hairline_offset(new)
    if max(np.abs(off).max(), np.abs(par).max(), np.abs(new.co - new.rest).max()) > 1e-5:
        new.par = par
        new.co = new.rest + par + off @ R3.T
        new.snap(range(n))
        new.write(final=True)
    turn = old.turn * _loop_turn(base) * (-1.0 if mir else 1.0)   # 两边的发际线绕的方向可能不一样
    new.set_du(A["du"] * turn)
    new.write(final=True)


def groom_of(base):
    """准备好一个底座的雕刻数据"""
    g = Groom(base, build_body_bvh(base["hc_body"], bpy.context))
    g.turn = _loop_turn(base)
    return g


def groom_refine(base, keep_look=True):
    """底座的网格太稀雕不出细节：每个面分成四个，雕过的东西搬过去；几何节点里的细分少一级，看起来一样"""
    old, had = groom_of(base), groomed(base)
    me, lvl = base.data, gn_input(base, "细分 Subdivisions")
    M, Mi = base.matrix_world, base.matrix_world.inverted()
    co = [Mi @ Vector(p) for p in old.rest]   # 从没推过的形状加密，推过多少随后搬过去（“还原”才还得回去）
    mid, F = {}, []

    def m_(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            mid[k] = len(co)
            co.append((co[a] + co[b]) / 2)
        return mid[k]
    for f in old.faces:
        c = len(co)
        co.append(sum((co[i] for i in f), Vector()) / len(f))
        E = [m_(a, b) for a, b in zip(f, f[1:] + f[:1])]
        F += [(f[k], E[k], c, E[k - 1]) for k in range(len(f))]
    loop = [i for a, b in zip(old.loop, list(old.loop[1:]) + [old.loop[0]]) for i in (a, m_(a, b))]
    for i in range(len(old.co), len(co)):
        co[i] = Mi @ _pen_snap(old.bvh, M @ co[i])[0]
    nm = bpy.data.meshes.new(me.name)
    nm.from_pydata(co, [], F)
    nm.update()
    d = edge_distance([M @ p for p in co], F, loop)
    per = sum((M @ co[a] - M @ co[b]).length for a, b in zip(loop, loop[1:] + loop[:1]))
    import numpy as np
    _attr_set(nm, "hc_edge", np.array([d.get(i, 0.0) for i in range(len(co))]))
    _attr_set(nm, "hc_perim", np.full(len(co), per))
    G = Vector(base["hc_gather"]) if "hc_gather" in base else M @ me.vertices[old.g0].co
    zones = zone_grab(base)
    base.data = nm
    zone_put(base, zones)
    base["hc_loop"] = [list(co[i]) for i in loop]
    if me.users == 0:
        bpy.data.meshes.remove(me)
    nm.name = base.name
    base_flow(base, tail_gather(base["hc_tail"]) if _alive(base.get("hc_tail")) else G)
    if had:
        groom_transfer(old, base, old.bvh)
    if keep_look and lvl > 0:
        gn_input(base, "细分 Subdivisions", lvl - 1)
    _mark_partings()


class _GroomTool:
    """在底座上刷的工具共用的部分：射线、画圈、对称、撤回、快捷键。雕底座、画局部层都用它"""
    MODES, SIGNED, PROP, HELP = GROOM_MODES, GROOM_SIGNED, "groom_mode", ""

    @property
    def brush(self):
        return getattr(S(bpy.context), self.PROP)

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and context.mode == "OBJECT" \
            and _pen_tool is None and _brush is None and hair_kind(_focus(context)) in ("base", "tail")

    def ready(self, b, t):
        return True

    def data(self, b):
        return groom_of(b)

    def overlay(self, lines, st):
        pass

    def invoke(self, context, event):
        global _brush
        if _adjust:
            _adjust.done(context)
        o = _focus(context)
        b = o if hair_kind(o) == "base" else base_of_tube(o)
        if b is None or not _alive(b.get("hc_body")) or "hc_loop" not in b:
            self.report({"WARNING"}, "先选中一个底座 Select a hair base first")
            return {"CANCELLED"}
        _upgrade_base(b)
        t = twin_of(b)
        for x in (b, t):   # 网格一格大于 4.5 毫米的：先加密一次，不然雕不出细节
            if x is not None and _median_edge(x) > 0.0045:
                groom_refine(x)
        context.view_layer.update()
        if not self.ready(b, t):
            return {"CANCELLED"}
        self.base, self.G = b, self.data(b)
        self.twin = self.data(t) if t is not None else None
        self.F = _twin_frame(b)
        self.X = self.F @ FLIP @ self.F.inverted_safe()
        self.hist, self.fut = [], []
        self.stroke, self.hit, self.last, self.flushed = None, None, None, 0.0
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_cb, (context,), "WINDOW", "POST_VIEW")
        context.window_manager.modal_handler_add(self)
        _brush = self
        context.workspace.status_text_set(self.HELP)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    # ---- 视图
    def ray(self, context, m):
        """鼠标下的头皮点：(位置, 朝外的方向)"""
        r, rv = context.region, context.region_data
        o, d = view3d_utils.region_2d_to_origin_3d(r, rv, m), view3d_utils.region_2d_to_vector_3d(r, rv, m)
        loc, n, _, _ = self.G.bvh.ray_cast(o, d)
        if loc is None:
            return None
        return loc, (-n if n.dot(d) > 0 else n)

    def on_plane(self, context, m, p):
        return view3d_utils.region_2d_to_location_3d(context.region, context.region_data, m, p)

    def draw_cb(self, context):
        global _sh
        if self.handle is None or self.hit is None:
            return
        try:
            st, (p, n) = S(context), self.hit
        except (ReferenceError, AttributeError):
            return
        if _sh is None:
            _sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        x = n.orthogonal().normalized()
        y = n.cross(x)
        ring = [p + n * 0.004 + (x * math.cos(a) + y * math.sin(a)) * st.groom_size for a in (i * math.pi / 24 for i in range(49))]
        gpu.state.line_width_set(2.5)
        _sh.bind()
        size = st.groom_size

        def lines(kind, pts, col):
            _sh.uniform_float("color", col)
            batch_for_shader(_sh, kind, {"pos": [tuple(q) for q in pts]}).draw(_sh)
        if self.brush in {"HAIR", "EDGE", "SOFT", "THICK"} and self.G is not None:   # 发际线：涂过的地方绿 = 加，红 = 减
            for col, seg in self.rim_lines(self.brush):
                if seg:
                    lines("LINES", seg, col)
        self.overlay(lines, st)
        if self.brush in self.SIGNED:   # 加 = 绿圈带 +，减 = 红圈带 -
            sub = getattr(self, "shift", False) != (st.groom_sign == "SUB")
            col = (1.0, 0.3, 0.25, 1.0) if sub else (0.3, 1.0, 0.4, 1.0)
            up, rt = (context.region_data.view_rotation @ Vector(v) for v in ((0, 1, 0), (1, 0, 0)))
            c = p + n * 0.004
            mark = [c - rt * size * 0.25, c + rt * size * 0.25] + ([] if sub else [c - up * size * 0.25, c + up * size * 0.25])
            lines("LINES", mark, col)
        else:
            col = (1.0, 0.75, 0.2, 0.95)
        lines("LINE_STRIP", ring, col)
        if self.brush == "COMB" and self.G is not None:
            L = self.G.flow_lines(p, st.groom_size * 1.6)
            if len(L):
                gpu.state.line_width_set(1.5)
                _sh.uniform_float("color", (0.4, 0.9, 1.0, 0.8))
                batch_for_shader(_sh, "LINES", {"pos": L.astype("f").tolist()}).draw(_sh)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")

    def rim_lines(self, mode):
        """发际线分三种颜色画：没动过、加过、减过"""
        out = {0: [], 1: [], -1: []}
        for g in dict.fromkeys((self.G, self.twin or self.G)):
            L = g.loop
            if mode in {"SOFT", "THICK"}:
                a = (g.soft if mode == "SOFT" else g.thick)[L] / 0.15
            else:
                push = (g.co - g.rest - g.par)[L]
                a = (push * _ring_out(g.co[L], g.ref[L], g.co[L] - g.co.mean(0))).sum(1) / 0.001
            P = [Vector(q) for q in g.co[L] + g.ref[L] * 0.002]
            for i in range(len(L)):
                out[0 if abs(a[i]) < 1 else (1 if a[i] > 0 else -1)] += [P[i], P[(i + 1) % len(L)]]
        return [((1.0, 1.0, 1.0, 0.5), out[0]), ((0.3, 1.0, 0.4, 1.0), out[1]), ((1.0, 0.3, 0.25, 1.0), out[-1])]

    # ---- 一笔
    def sides(self):
        """要刷的底座：[(数据, 镜像矩阵或 None)]。开着对称：有另一组就刷另一组，跨中线的整个底座就两边都刷"""
        out = [(self.G, None)]
        if S(bpy.context).groom_sym:
            out.append((self.twin or self.G, self.X))
        return out

    def begin(self, context, event, m):
        hit = self.ray(context, m)
        if hit is None:
            return
        st = S(context)
        mode = "SMOOTH" if event.ctrl else self.brush
        self.hist.append([(g, g.snapshot()) for g in dict.fromkeys(g for g, _ in self.sides())])
        del self.hist[:-60]
        self.fut.clear()
        W = []
        if mode in ("PULL", "EDGE"):   # 抓住的就是按下那一刻笔刷里的点，一路跟着走
            for g, X in self.sides():
                p, n = (hit if X is None else (X @ hit[0], (X.to_3x3() @ hit[1]).normalized()))
                W.append(g.weight(p, st.groom_size, n))
        self.stroke = dict(mode=mode, inv=event.shift != (st.groom_sign == "SUB"), W=W, p0=hit[0].copy(), n=hit[1].copy())
        self.last = hit[0].copy()
        self.hit = hit
        if mode not in ("PULL", "EDGE", "COMB", "WAY"):
            self.apply(context, event, hit[0], hit[1], Vector())

    def apply(self, context, event, p, n, d):
        st, s = S(context), self.stroke
        k = st.groom_strength * (event.pressure if getattr(event, "is_tablet", False) else 1.0)
        for i, (g, X) in enumerate(self.sides()):
            P, N_, D = (p, n, d) if X is None else (X @ p, (X.to_3x3() @ n).normalized(), X.to_3x3() @ d)
            g.dab(s["mode"], P, D, N_, st.groom_size, k, s["inv"], s["W"][i] if s["W"] else None)
        self.keep_side()
        if time.monotonic() - self.flushed > 0.04:   # 画面跟得上就行，不用每一下都写
            self.flush()

    def keep_side(self):
        """左右两组：发际线推过中线的收回来，两边不重叠"""
        import numpy as np
        if self.twin is None or not (self.G.moved or self.twin.moved):
            return
        A = np.array(self.F.inverted_safe())
        for g in (self.G, self.twin):
            x = g.co @ A[0, :3] + A[0, 3]
            s = np.sign(np.median(x))
            lim = 0.0002 / self.F.median_scale
            over = np.maximum(lim - x * s, 0.0)
            ax = np.array(self.F.to_3x3().col[0])
            g.co += (over * s)[:, None] * ax

    def flush(self, final=False):
        with _TwinHold():
            for g in dict.fromkeys(g for g, _ in self.sides()):
                g.write(final, flow=False)   # 发流等点“重排发流”再算
        self.flushed = time.monotonic()

    def move(self, context, event, m):
        s = self.stroke
        st = S(context)
        if s["mode"] == "PULL":   # 跟着鼠标在正对视图的平面里走
            q = self.on_plane(context, m, s["p0"])
            d, self.last = q - self.last, q
            self.apply(context, event, q, s["n"], d)
            self.hit = (q, s["n"])
            return
        hit = self.ray(context, m)
        if hit is None:
            return
        d = hit[0] - self.last
        if s["mode"] != "EDGE" and d.length < st.groom_size * 0.12:   # 走够一小段再刷下一下，快慢刷出来一样
            return
        n = max(1, min(int(math.ceil(d.length / (st.groom_size * 0.3))), 12)) if s["mode"] != "EDGE" else 1
        a = self.last
        for i in range(n):
            self.apply(context, event, a.lerp(hit[0], (i + 1) / n), hit[1], d / n)
        self.last, self.hit = hit[0].copy(), hit

    def end(self, context):
        self.stroke = None
        moved = self.G.moved or (self.twin is not None and self.twin.moved)
        self.flush(final=True)
        if moved:
            _mark_partings()

    def undo(self, context, redo=False):
        src, dst = (self.fut, self.hist) if redo else (self.hist, self.fut)
        if not src:
            return
        step = src.pop()
        dst.append([(g, g.snapshot()) for g, _ in step])
        with _TwinHold():
            for g, s in step:
                g.restore(s)

    # ---- 收尾
    def finish(self, context):
        global _brush
        if _brush is self:
            _brush = None
        if self.stroke is not None:
            self.end(context)
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        _tool_quiet(context)

    def cancel(self, context):
        self.stroke = None
        self.finish(context)

    def modal(self, context, event):
        try:
            if not _alive(self.base) or context.mode != "OBJECT":
                self.stroke = None
                self.finish(context)
                return {"CANCELLED"}
            return self.step(context, event)
        except Exception as err:
            import traceback
            traceback.print_exc()
            self.stroke = None
            self.finish(context)
            self.report({"ERROR"}, f"雕底座出错，已结束：{err}")
            return {"CANCELLED"}

    def step(self, context, event):
        r, st = context.region, S(context)
        m = Vector((event.mouse_region_x, event.mouse_region_y))
        inside = 0 <= m.x < r.width and 0 <= m.y < r.height
        if self.stroke is None and event.type == "Z" and event.value == "PRESS" and (event.ctrl or event.oskey):
            self.undo(context, event.shift)
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if self.stroke is None and (not inside or HC_OT_adjust.over_ui(context, event)):
            return {"PASS_THROUGH"}
        if event.type in HC_OT_adjust.PASS or event.type.startswith(("NUMPAD_", "TIMER")) \
                or event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE", "RET"} and event.value == "PRESS":
            self.finish(context)
            return {"FINISHED"}
        keys = ("ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE")
        self.shift = event.shift
        if event.type == "X" and event.value == "PRESS":
            st.groom_sign = "ADD" if st.groom_sign == "SUB" else "SUB"
        elif event.value == "PRESS" and event.type in keys[:len(self.MODES)]:
            setattr(st, self.PROP, self.MODES[keys.index(event.type)][0])
        elif event.type == "R" and event.value == "PRESS" and self.stroke is None:
            self.reflow(context)
        elif event.value == "PRESS" and event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"}:
            st.groom_size *= 1.15 if event.type == "RIGHT_BRACKET" else 1 / 1.15
        elif event.value == "PRESS" and event.type in {"MINUS", "EQUAL"}:
            st.groom_strength += 0.1 if event.type == "EQUAL" else -0.1
        elif event.type == "MOUSEMOVE":
            if self.stroke is not None:
                self.move(context, event, m)
            else:
                self.hit = self.ray(context, m)
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.begin(context, event, m)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.stroke is not None:
            self.end(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}


class HC_OT_groom(_GroomTool, bpy.types.Operator):
    """用笔刷雕这个底座：拉轮廓、鼓起、梳发流、推发际线、边缘虚实、抹平、还原。改线、挪马尾以后还在"""
    bl_idname = "hc.groom"
    bl_label = "雕底座 Groom Base"
    bl_options = {"REGISTER", "UNDO"}
    mode: bpy.props.StringProperty(options={"SKIP_SAVE", "HIDDEN"})   # 打开时直接用哪个笔刷；空 = 上次的
    HELP = ("雕底座：左键刷 ｜ 1~9 换笔刷 ｜ X 切换加 / 减（按住 Shift 临时反过来）｜ R 重排发流 ｜ Ctrl 抹平 ｜ [ ] 笔刷大小 ｜ "
            "- = 强度 ｜ Ctrl+Z 撤回，加 Shift 重做 ｜ 中键 转视角 ｜ Esc、右键、回车 结束")

    def ready(self, b, t):
        if self.mode:
            S(bpy.context).groom_mode = self.mode
        return True

    def reflow(self, context):
        """按现在的发际线重排发流（可以在工具里撤回）"""
        G = [g for g in dict.fromkeys((self.G, self.twin)) if g is not None]
        self.hist.append([(g, g.snapshot()) for g in G])
        self.fut.clear()
        with _TwinHold():
            for g in G:
                flow_reset(context, g.base, S(context).flow_keep)
                g.load()
        self.flowed = True   # 退出工具以后再更新发流线

    def finish(self, context):
        bases = [g.base for g in dict.fromkeys((self.G, self.twin)) if g is not None and _alive(g.base)]
        _GroomTool.finish(self, context)
        if getattr(self, "flowed", False):
            context.view_layer.update()
            flow_lines_update(context, bases)


# ---- 自由雕刻：鼠标碰到哪块头发就雕哪块（底座、一簇、马尾、发包、每一束），也能直接画新的、剪短、删掉 ----
class _TubeLife:
    """画出来 / 删掉的发束：工具开着时只是藏起来，所以能撤回；退出时才真的删"""

    def __init__(self, tool, objs):
        self.tool, self.objs = tool, objs

    def snapshot(self):
        return self.objs[0].name not in self.tool.dead

    def restore(self, alive):
        for o in self.objs:
            (self.tool.dead.discard if alive else self.tool.dead.add)(o.name)
            o.hide_set(not alive)
            self.tool.trees.pop(o.name, None)


class HC_OT_sculpt(_GroomTool, bpy.types.Operator):
    """一个笔刷雕所有头发：鼠标碰到底座就雕底座，碰到马尾、发包、发束就雕那一束；还能直接画新的一束、剪短、删掉。随时打开，参数和之前雕的都留着"""
    bl_idname = "hc.sculpt"
    bl_label = "自由雕刻 Free Sculpt"
    bl_options = {"REGISTER", "UNDO"}
    mode: bpy.props.StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    MODES, SIGNED, PROP = SCULPT_MODES, SCULPT_SIGNED, "sculpt_mode"
    TITLE = "自由雕刻中（Esc 结束）"
    HELP = ("自由雕刻：碰到哪块雕哪块 ｜ 1~9 换笔刷 ｜ X 切换加 / 减（Shift 临时反过来）｜ Ctrl 抹顺 ｜ [ ] 大小 ｜ - = 强度 ｜ "
            "Ctrl+Z 撤回，加 Shift 重做 ｜ 中键 转视角 ｜ Esc、右键、回车 结束")
    force = None

    @property
    def brush(self):
        return self.force or S(bpy.context).sculpt_mode

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and context.mode == "OBJECT" \
            and _pen_tool is None and _brush is None and any(_is_hair(o) for o in context.scene.objects)

    def reflow(self, context):
        if self.G is not None:
            HC_OT_groom.reflow(self, context)

    def invoke(self, context, event):
        global _brush
        if _adjust:
            _adjust.done(context)
        o = _focus(context) or next((o for o in context.scene.objects if _is_hair(o)), None)
        body = _body_of(o) if o is not None else None
        if body is None:
            self.report({"WARNING"}, "这块头发找不到头模 No head model")
            return {"CANCELLED"}
        if _focus(context) is None:
            _pick(context, [o])
        if self.mode:
            S(context).sculpt_mode = self.mode
        self.trees, self.dead, self.pts, self.press, self.sets = {}, set(), [], [], {}
        self.body, self.head = body, build_body_bvh(body, context)
        self.base = body   # 头模还在，工具就还能用
        self.set = self.G = self.twin = None   # 正在雕的底座；碰到底座才准备
        self.F = _twin_frame(o)
        self.X = self.F @ FLIP @ self.F.inverted_safe()
        self.hist, self.fut = [], []
        self.stroke, self.hit, self.last, self.flushed = None, None, None, 0.0
        b = o if hair_kind(o) == "base" else base_of_tube(o)
        if b is not None and "hc_loop" in b:
            self.use(context, b)
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw_cb, (context,), "WINDOW", "POST_VIEW")
        context.window_manager.modal_handler_add(self)
        _brush = self
        context.workspace.status_text_set(self.HELP)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def use(self, context, b):
        """换到另一组底座"""
        if b == self.set:
            return
        if b.name not in self.sets:
            _upgrade_base(b)
            t = twin_of(b)
            for x in (b, t):
                if x is not None and _median_edge(x) > 0.0045:
                    groom_refine(x)
            context.view_layer.update()
            for x in (b, t):
                if x is not None:
                    self.trees.pop(x.name, None)
            F = _twin_frame(b)
            G, T, X = self.data(b), self.data(t) if t is not None else None, F @ FLIP @ F.inverted_safe()
            self.sets[b.name] = (b, G, T, F, X)
            if t is not None:
                self.sets[t.name] = (t, T, G, F, X)
        self.set, self.G, self.twin, self.F, self.X = self.sets[b.name]

    # ---- 鼠标底下是哪块头发
    def hairs(self, context):
        return [o for o in context.scene.objects if hair_kind(o) in ("base", "tail") and o.name not in self.dead and o.visible_get()
                and (hair_kind(o) == "tail" or "hc_loop" in o and _alive(o.get("hc_body")))]

    def pick(self, context, m):
        """(物体, 位置, 朝向)；没碰到头发、或者被头挡住 = None"""
        r, rv = context.region, context.region_data
        o_, d_ = view3d_utils.region_2d_to_origin_3d(r, rv, m), view3d_utils.region_2d_to_vector_3d(r, rv, m)
        best, far = None, 1e9
        dg = context.evaluated_depsgraph_get()
        for o in self.hairs(context):
            if o.name not in self.trees:
                self.trees[o.name] = BVHTree.FromObject(o, dg)
            Mi = o.matrix_world.inverted_safe()
            loc, n, _, _ = self.trees[o.name].ray_cast(Mi @ o_, (Mi.to_3x3() @ d_).normalized())
            if loc is None:
                continue
            p = o.matrix_world @ loc
            t = (p - o_).dot(d_)
            if t < far:
                n = (Mi.to_3x3().transposed() @ n).normalized()
                best, far = (o, p, -n if n.dot(d_) > 0 else n), t
        head = self.head.ray_cast(o_, d_)
        if best is not None and head[0] is not None and (head[0] - o_).dot(d_) < far - 0.004:
            return None
        return best

    def ray(self, context, m):
        """画圈用：先看头发，再看头皮"""
        if self.stroke is None:
            k = self.pick(context, m)
            if k is not None:
                return k[1], k[2]
        return self.skin(context, m)

    def skin(self, context, m):
        r, rv = context.region, context.region_data
        o, d = view3d_utils.region_2d_to_origin_3d(r, rv, m), view3d_utils.region_2d_to_vector_3d(r, rv, m)
        loc, n, _, _ = self.head.ray_cast(o, d)
        return (loc, -n if n.dot(d) > 0 else n) if loc is not None else None

    def place(self, context, m):
        """画新的一束：贴着头发 / 头皮走；离开表面以后在正对视图的平面里走"""
        r, rv = context.region, context.region_data
        d = view3d_utils.region_2d_to_vector_3d(r, rv, m)
        k = self.pick(context, m)
        q = (k[1], k[2]) if k is not None else self.skin(context, m)
        on = q[0] + q[1] * S(context).tube_radius * 0.35 if q is not None else None
        if not self.pts:
            return on if on is not None else self.on_plane(context, m, self.body.matrix_world.translation)
        w = self.on_plane(context, m, self.pts[-1])
        if on is not None and (abs((on - self.pts[-1]).dot(d)) < 0.05 or (w - on).dot(d) > 0):
            return on
        return w

    def overlay(self, lines, st):
        if len(self.pts) > 1:
            gpu.state.line_width_set(4.0)
            lines("LINE_STRIP", self.pts, (0.3, 0.85, 1.0, 0.95))
            gpu.state.line_width_set(2.5)

    # ---- 一笔
    def tubes(self, o):
        out = [(TubeSculpt(o, self.head), None)]
        m = tube_mate(o) if S(bpy.context).groom_sym else None
        if m is not None and m.name not in self.dead:
            out.append((TubeSculpt(m, self.head), self.X))
        return out

    def remember(self, step):
        self.hist.append(step)
        del self.hist[:-60]
        self.fut.clear()

    def begin(self, context, event, m):
        st = S(context)
        mode = "SMOOTH" if event.ctrl else self.brush
        if mode == "ADD":
            self.pts = []
            self.pts, self.press = [self.place(context, m)], [self.pen(event)]
            self.stroke = dict(mode="ADD")
            return
        k = self.pick(context, m)
        if k is None:
            return
        o, p, n = k
        if hair_kind(o) == "base":
            if mode in ("HUG", "DEL"):
                self.report({"INFO"}, "这个笔刷不用在底座上：用在一簇、马尾、发包、发束上")
                return
            self.use(context, o)
            rim = self.G.rim_near(p, max(0.6 * gn_input(o, "发际线虚化 Hairline Fade"), 0.008)) if mode in ("PULL", "BEND") else None
            self.force = "EDGE" if rim is not None else {"CUT": "HAIR", "BEND": "PULL"}.get(mode, mode)
            _GroomTool.begin(self, context, event, m)
            if rim is not None and self.stroke is not None:   # 看得见的边比真正的发际线靠里：按最近的那段发际线抓
                self.stroke["W"] = [g.weight(rim if X is None else X @ rim, st.groom_size, n if X is None else (X.to_3x3() @ n).normalized())
                                    for g, X in self.sides()]
            if self.stroke is None:
                self.force = None
            return
        if mode == "COMB":
            self.report({"INFO"}, "“梳”改的是底座的发流；这一块请用“弯”改走向")
            return
        if mode == "DEL":
            mate = tube_mate(o) if st.groom_sym else None
            life = _TubeLife(self, [o] + ([mate] if mate is not None and mate.name not in self.dead else []))
            self.remember([(life, True)])
            life.restore(False)
            return
        T = self.tubes(o)
        self.remember([(t, t.snapshot()) for t, _ in T])
        inv = event.shift != (st.groom_sign == "SUB")
        self.stroke = dict(mode=mode, tube=T, inv=inv, p0=p.copy(), n=n.copy(), W=None)
        self.last, self.hit = p.copy(), (p, n)
        at = lambda X, q: q if X is None else X @ q
        if mode == "CUT":
            if inv:
                for t, X in T:
                    t.trim(at(X, p))
            else:
                self.stroke["p0"] = T[0][0].M @ T[0][0].S[-1]["co"]
            self.write(True)
            return
        if mode in ("BEND", "HUG"):
            cs = [t.refine(at(X, p), st.groom_size) for t, X in T]
        if mode == "BEND":   # 抓住的那一段一路跟着走
            self.stroke["W"] = [t.weight(c, st.groom_size) for (t, _), c in zip(T, cs)]
        elif mode == "PULL":
            self.stroke["W"] = [t.form_weight(at(X, p), st.groom_size) for t, X in T]
        else:
            self.brush_tube(context, event, p, Vector())

    @staticmethod
    def pen(event):
        return max(event.pressure, 0.1) if getattr(event, "is_tablet", False) else 1.0

    def brush_tube(self, context, event, p, d):
        st, s = S(context), self.stroke
        k = st.groom_strength * self.pen(event)
        size, sgn = st.groom_size, -1.0 if s["inv"] else 1.0
        for i, (t, X) in enumerate(s["tube"]):
            q, v = (p, d) if X is None else (X @ p, X.to_3x3() @ d)
            if s["mode"] == "PULL":
                t.push(s["W"][i], tuple(v))
            elif s["mode"] == "BEND":
                t.bend(s["W"][i], v)
            elif s["mode"] == "LIFT":
                t.lift(t.form_weight(q, size), sgn * k * 0.10 * size)
            elif s["mode"] == "HUG":
                t.hug(t.weight(t.locate(q)[0], size), sgn * k * 0.12)
            elif s["mode"] == "SMOOTH":
                t.smooth_form(t.form_weight(q, size), k)
                t.smooth_line(t.weight(t.locate(q)[0], size), k * 0.4)
        self.write()

    def write(self, final=False):
        if not final and time.monotonic() - self.flushed < 0.03:
            return
        with _TwinHold():
            for t, _ in self.stroke["tube"]:
                t.write()
                self.trees.pop(t.o.name, None)
        self.flushed = time.monotonic()

    def move(self, context, event, m):
        s = self.stroke
        if s["mode"] == "ADD":
            p = self.place(context, m)
            if (p - self.pts[-1]).length > 0.0015:
                self.pts.append(p)
                self.press.append(self.pen(event))
            self.hit = (p, self.hit[1] if self.hit else Vector((0, 0, 1)))
            return
        if "tube" not in s:
            _GroomTool.move(self, context, event, m)
            return
        q = self.on_plane(context, m, s["p0"])
        if s["mode"] in ("LIFT", "HUG", "SMOOTH"):   # 贴着表面刷
            hit = self.pick(context, m)
            q = hit[1] if hit is not None else q
        if s["mode"] == "CUT":
            if not s["inv"]:
                for t, X in s["tube"]:
                    t.extend(q if X is None else X @ q)
                self.write()
                self.hit = (q, s["n"])
            return
        d = q - self.last
        if s["mode"] not in ("PULL", "BEND") and d.length < S(context).groom_size * 0.12:
            return
        self.last, self.hit = q, (q, s["n"])
        self.brush_tube(context, event, q, d)

    def end(self, context):
        s = self.stroke
        if s["mode"] == "ADD":
            self.stroke, P, W, self.pts = None, self.pts, self.press, []
            if sum((b - a).length for a, b in zip(P, P[1:])) > 0.01:
                self.make(context, P, W)
            return
        if "tube" in s:
            self.write(True)
            if s["mode"] in ("CUT", "BEND", "SMOOTH"):
                for t, _ in s["tube"]:
                    len_note(t.o)
            if len(s["tube"]) == 2 and not s["tube"][0][0].o.get("hc_apart"):   # 另一边照着这边整个镜像一遍：完全对称（单独改过的那几对各刷各的，差别留着）
                with _TwinHold():
                    twin_push(s["tube"][0][0].o, s["tube"][1][0].o)
            self.stroke = None
            return
        _GroomTool.end(self, context)
        self.force = None
        for g in (self.G, self.twin):
            if g is not None:
                self.trees.pop(g.base.name, None)

    def make(self, context, P, W):
        """画完的线 → 一束头发（开着对称时另一边也有）"""
        st, n = S(context), len(P)
        Q = _draw_simplify(P)
        k = len(Q)
        rad = [W[min(int(i / (k - 1) * (n - 1)), n - 1)] * (0.6 if i == 0 else 1.0) for i in range(k)]
        with _TwinHold():
            o = _new_tube(context, self.set, "BAND", Matrix.Translation(Q[0]), [(q - Q[0], r, 1.0, 0.0) for q, r in zip(Q, rad)], body=self.body)
            gn_input(o, "粗细 Radius", st.tube_radius)
            o.update_tag()
            len_note(o)
            context.view_layer.update()
            m = None
            if self.twin is not None:
                m = _tube_to_twin(context, o)
            elif st.groom_sym and max(abs((self.F.inverted_safe() @ q).x) * self.F.median_scale for q in Q) > st.tube_radius:
                m = _clone_tube(context, o, self.set)
                o["hc_mir"], m["hc_mir"] = m, o
            if m is not None:
                twin_push(o, m)
        life = _TubeLife(self, [o] + ([m] if m is not None else []))
        self.remember([(life, False)])
        context.view_layer.update()

    def undo(self, context, redo=False):
        _GroomTool.undo(self, context, redo)
        self.trees.clear()

    def finish(self, context):
        self.pts = []
        if self.stroke is not None and self.stroke["mode"] == "ADD":
            self.stroke = None
        bases = [v[0] for v in self.sets.values() if _alive(v[0])]
        _GroomTool.finish(self, context)
        with _TwinHold():
            for n in self.dead:   # 藏起来的现在真的删
                o = bpy.data.objects.get(n)
                if o is not None:
                    hair_drop(o)
        self.dead = set()
        if _focus(context) is None:
            _pick(context, [o for o in context.scene.objects if _is_hair(o)][:1])
        if getattr(self, "flowed", False):
            context.view_layer.update()
            flow_lines_update(context, bases)

    def step(self, context, event):
        st = S(context)
        if self.brush == "ADD" and event.value == "PRESS" and event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"}:
            st.tube_radius *= 1.15 if event.type == "RIGHT_BRACKET" else 1 / 1.15
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        return _GroomTool.step(self, context, event)


def _median_edge(base):
    M = base.matrix_world
    L = sorted((M @ base.data.vertices[e.vertices[0]].co - M @ base.data.vertices[e.vertices[1]].co).length for e in base.data.edges)
    return L[len(L) // 2] if L else 0.0


class HC_OT_groom_act(bpy.types.Operator):
    """雕过的底座：复制到对面 / 全部还原 / 网格再加密一级（能雕更细）"""
    bl_idname = "hc.groom_act"
    bl_label = "雕刻 Groom Action"
    bl_options = {"REGISTER", "UNDO"}
    action: bpy.props.EnumProperty(items=[("MIRROR", "复制到对面 Copy to Other Side", ""), ("RESET", "全部还原 Reset All", ""),
                                          ("REFINE", "网格加密 Refine Mesh", "")])

    @classmethod
    def description(cls, context, p):
        return {"MIRROR": "把这一边雕过的形状、发流、发际线整套镜像到对称的另一组",
                "RESET": "去掉所有雕刻，滑杆的参数留着（可以 Ctrl+Z）",
                "REFINE": "网格每个面分成四个，能雕更细的形；头发会变重一点"}[p.action]

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _brush is None and _pen_tool is None and hair_kind(_focus(context)) == "base"

    def execute(self, context):
        b = _focus(context)
        t = twin_of(b)
        context.view_layer.update()
        with _TwinHold():
            if self.action == "MIRROR":
                if t is None:
                    self.report({"WARNING"}, "没有对称的另一组，或者“左右一起调”关着 No twin set")
                    return {"CANCELLED"}
                groom_mirror(b, t)
            else:
                for x in [b] + ([t] if t is not None else []):
                    if self.action == "REFINE":
                        if len(x.data.vertices) > 30000:
                            self.report({"WARNING"}, "已经很密了，不再加密 Already very dense")
                            return {"CANCELLED"}
                        groom_refine(x)
                    elif groomed(x):
                        groom_reset(x)
        _mark_partings()
        return {"FINISHED"}


def groom_reset(base):
    g = groom_of(base)
    home = g.rest + g.par   # 滑杆定的样子留着
    g.moved = abs(g.co - home).max() > 1e-4
    g.co = home if g.moved else g.co
    g.sculpt[:], g.soft[:], g.thick[:] = 0.0, 0.0, 0.0
    g.u, g.du = (g.u - g.du) % 1.0, g.du * 0.0
    g.write(final=True)
    for n, *_ in () if abs(g.par).max() > 0 else GROOM_ATTRS:
        at = base.data.attributes.get(n)
        if at is not None:
            base.data.attributes.remove(at)


def groom_mirror(src, dst):
    """src 雕过的东西镜像到 dst（dst 原来雕过的换掉）"""
    _param_live[0] = False
    try:
        for k in BASE_PROPS:
            setattr(dst, k, getattr(src, k))
    finally:
        _param_live[0] = True
    if not groomed(src):
        refresh_flow(dst)
        return
    if groomed(dst):
        groom_reset(dst)
    F = _twin_frame(src)
    old = groom_of(src)
    groom_transfer(old, dst, old.bvh, F @ FLIP @ F.inverted_safe())


# ---------------------------------------------------------------------------
# 发流线 Hair Guides：从头发的表面沿发流取出一根根线（毛发曲线），接 Hair Lab 之类的发片节点
# 原来是单独的插件 HG Hair Guides，物体上的设置（hgg）、记号（hg_guides_of…）、节点组名字都没改，旧文件直接能用
#   取线：_GuideSurf（表面）+ extract_lines（铺线）→ build_guides（写成曲线物体）
#   效果：线物体上的修改器，顺序固定 = 层 → 线条起伏 → 发片 → 蓬松度 → 防穿模 → 遮罩（_fx_sort）
#   更新：头发改过（_guide_depsgraph 记下来，_guide_tick 比形状）→ 面板提醒 / 自动重取
# ---------------------------------------------------------------------------
GUIDE_COL = "HairGuides"
GUIDE_SUFFIX = "_Guides"


def _guide_ref(o, key):
    """线物体上记的另一个物体（旧文件记的是名字，改过名就断了；现在直接记物体）"""
    v = o.get(key) if o else None
    if isinstance(v, str):
        v = bpy.data.objects.get(v)
    return v if isinstance(v, bpy.types.Object) and _alive(v) else None


def guide_src(o):
    """选中的是发流线：它是从哪块头发取的"""
    return _guide_ref(o, "hg_guides_of") if o is not None and o.type == "CURVES" else None


def guide_main(o):
    """选中的是一层：它的主线；主线自己就返回自己"""
    return _guide_ref(o, "hgg_layer_of") or o


def guide_layers(g):
    return [x for x in bpy.data.objects if x.type == "CURVES" and _guide_ref(x, "hgg_layer_of") == g]


def guide_all(src):
    """从这块头发取的所有线：主线的几份形态、局部层（不算加的层）"""
    return sorted((x for x in bpy.data.objects if x.type == "CURVES" and x.users_collection and not x.get("hgg_layer_of")
                   and guide_src(x) == src), key=lambda x: x.name)


def guide_forms(src):
    """主线取过的几份"""
    return [x for x in guide_all(src) if not x.get("hgg_zone")]


def guide_of(src):
    """现在在调哪一份：选中的那份；没选线 = 正显示着的那份"""
    a = bpy.context.active_object
    if a is not None and guide_src(a) == src and a.type == "CURVES" and not a.get("hgg_zone"):
        return guide_main(a)
    fs = guide_forms(src)
    return next((x for x in fs if not x.hide_viewport and not x.hide_get()), fs[0] if fs else None)


def _guide_midsurface(P, N, UV, TL, TV, body):
    """有厚度/双面的片（正反两面共用同一套 UV）：同一个 UV 位置在 3D 里有两个点，
    按 UV 找点会随机落到正面或反面 → 线乱跳、挤到两边。
    自动识别：很多顶点和别的顶点 UV 完全重合 → 把重合的点合成中间面（位置取平均，
    法线取朝外那一面）。原地改 P、N，返回合并了多少个点。"""
    import numpy as np
    nv = len(P)
    if nv < 8:
        return 0
    LV = np.empty(len(UV), np.int64)
    LV[TL.reshape(-1)] = TV.reshape(-1)
    key = np.round(UV / 1e-5).astype(np.int64)
    k1 = key[:, 0] * 1000003 + key[:, 1]
    order = np.lexsort((LV, k1))
    k1s, lvs = k1[order], LV[order]
    groups = {}
    for kk, vv in zip(k1s.tolist(), lvs.tolist()):
        groups.setdefault(kk, set()).add(vv)
    multi = [sorted(g) for g in groups.values() if len(g) > 1]
    nd = len(set(v for g in multi for v in g))
    if nd < 0.25 * nv:
        return 0
    ext = float(np.linalg.norm(P.max(0) - P.min(0)))
    c0 = P.mean(0)
    done = 0
    for g in multi:
        Q = P[g]
        if float(np.linalg.norm(Q.max(0) - Q.min(0))) > max(0.02 * ext, 0.002) * 4:
            continue
        m = Q.mean(0)
        ref = None
        if body is not None and getattr(body, "ok", False):
            h_ = body.nearest(m)
            if h_ is not None:
                ref = np.asarray(h_[1], np.float64)
        if ref is None or float(np.linalg.norm(ref)) < 1e-9:
            ref = m - c0
        ref = ref + 1e-6 * (m - c0)
        nn = N[g]
        n_ = nn[int(np.argmax(nn @ ref))]
        P[g] = m
        N[g] = n_
        done += len(g)
    return done

class _GuideSurf:
    """按 UV 找表面上的点（u 绕一圈 = 1，接缝两边都能找到）"""

    def __init__(self, o, dg, body=None, kind=None):
        import numpy as np
        self.ok = False
        self.periodic, self.swapped, self.flipped = False, False, False
        ev = o.evaluated_get(dg)
        try:
            me = ev.to_mesh()
        except RuntimeError:
            return
        try:
            if me is None or not me.polygons:
                return
            uvname = "UVMap" if "UVMap" in me.attributes else (me.uv_layers.active.name if me.uv_layers.active else None)
            if uvname is None:
                return
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            M = np.array(o.matrix_world, np.float64)
            P = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", P)
            P = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            N = np.empty(len(me.vertices) * 3)
            me.vertex_normals.foreach_get("vector", N)
            N = N.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
            UV = np.empty(len(me.loops) * 2)
            me.attributes[uvname].data.foreach_get("vector", UV)
            UV = UV.reshape(-1, 2)
            TL = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", TL)
            TV = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", TV)
        finally:
            ev.to_mesh_clear()
        if kind not in ("base", "tail"):
            _guide_midsurface(P, N, UV, TL, TV, body)
        self.P, self.N = P, N
        self.T2, self.TV = UV[TL.reshape(-1, 3)], TV.reshape(-1, 3)
        self._build(P)
        self._orient(P, body, kind)
        self.ok = True

    def _build(self, P):
        import numpy as np
        T2, TVv = self.T2, self.TV
        e1, e2 = P[TVv[:, 1]] - P[TVv[:, 0]], P[TVv[:, 2]] - P[TVv[:, 0]]
        d1, d2 = T2[:, 1] - T2[:, 0], T2[:, 2] - T2[:, 0]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        good = np.abs(det) > 1e-12
        det = np.where(good, det, 1.0)[:, None]
        self.dPdu = np.where(good[:, None], (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det, 0.0)
        self.dPdv = np.where(good[:, None], (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det, 0.0)
        # 物体沿发流方向的边长（顺着发流的那些边的中位数）= 物体沿发流的“一段”有多长
        lv_ = np.linalg.norm(self.dPdv, axis=1)
        tdir = self.dPdv / (lv_[:, None] + 1e-12)
        segs = []
        for a_, b_ in ((0, 1), (0, 2), (1, 2)):
            E = P[TVv[:, b_]] - P[TVv[:, a_]]
            el = np.linalg.norm(E, axis=1)
            cs = np.abs((E * tdir).sum(1)) / (el + 1e-12)
            segs.append(el[(cs > 0.85) & good & (el > 1e-7)])
        segs = np.concatenate(segs)   # 一段的长度
        self.seg_len = float(np.median(segs)) if len(segs) > 8 else 0.0
        self.umin, self.umax = float(T2[:, :, 0].min()), float(T2[:, :, 0].max())
        self.vmin, self.vmax = float(T2[:, :, 1].min()), float(T2[:, :, 1].max())
        self.lo, self.hi = T2.min(1), T2.max(1)
        self.top = self.hi.max(0)
        flat = [Vector((x, y, 0.0)) for x, y in self.T2.reshape(-1, 2)]
        k = len(self.TV)
        self.uvtree = BVHTree.FromPolygons(flat, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(k)], all_triangles=True)

    def _orient(self, P, body, kind):
        """这块头发的 UV 怎么用。
        底座、发尾：自己生成的，一定是 u 绕一圈、v 从发根到发梢，不用猜。
        别的（发片、外来的单片）：
        1. u 或 v 两头在 3D 里接在一起 = 绕一圈，接起来的那个方向当 u；
        2. 不绕圈的单片：离身体最近的那条边是发根，发根边在 u 方向上就把 u、v 对调；
        3. 发根在 v 的大头就把 v 反过来（发流一律 v = 0 发根 → 1 发梢）"""
        import numpy as np
        if kind in ("base", "tail"):
            self.periodic = True
            return
        C2 = self.T2.reshape(-1, 2).copy()
        Pc = P[self.TV.reshape(-1)]

        def side(ax, hi):
            lo_, hi_ = C2[:, ax].min(), C2[:, ax].max()
            r_ = max(hi_ - lo_, 1e-9)
            return np.nonzero(C2[:, ax] > hi_ - 0.01 * r_)[0] if hi else np.nonzero(C2[:, ax] < lo_ + 0.01 * r_)[0]

        def closed(ax):
            """这个方向两头在 3D 里是不是接在一起（绕一圈）。在另一个方向固定的那一圈上量：
            UV 斜着走的（发丝拧转）每一圈的起止都不一样，不能用整张 UV 的两头"""
            olo, ohi = (self.vmin, self.vmax) if ax == 0 else (self.umin, self.umax)
            de, dm = [], []
            for f in (0.2, 0.35, 0.5, 0.65, 0.8):
                R = self.ring(olo + f * (ohi - olo), ax)
                if R is None or len(R["a"]) < 4:
                    continue
                e = int(np.argmax(R["b"]))
                k = len(R["a"])
                de.append(np.linalg.norm(R["Pa"][0] - R["Pb"][e]))
                dm.append(np.linalg.norm(R["Pa"][k // 4] - R["Pa"][3 * k // 4]))
            return bool(de) and float(np.median(de)) < 0.3 * max(float(np.median(dm)), 1e-9)

        pu, pv = closed(0), closed(1)
        if pv and not pu:
            C2 = C2[:, ::-1].copy()
            self.swapped = True
        self.periodic = pu or pv

        def bdist(idx):
            if body is None or not getattr(body, "ok", False) or not len(idx):
                return None
            sel = idx[np.linspace(0, len(idx) - 1, min(len(idx), 40)).astype(int)]
            ds = []
            for i in sel:
                h_ = body.nearest(Pc[i])
                if h_ is not None:
                    ds.append(np.linalg.norm(Pc[i] - np.asarray(h_[0])))
            return float(np.median(ds)) if ds else None

        if body is not None and getattr(body, "ok", False):
            if not self.periodic:
                d = {k: bdist(side(ax, hi)) for k, (ax, hi) in
                     {"u0": (0, False), "u1": (0, True), "v0": (1, False), "v1": (1, True)}.items()}
                if all(x is not None for x in d.values()):
                    root = min(d, key=d.get)
                    if root[0] == "u" and d[root] < 0.6 * min(d["v0"], d["v1"]):
                        C2 = C2[:, ::-1].copy()
                        self.swapped = not self.swapped
                        d = {"v0": d["u0"], "v1": d["u1"]}
                    if d["v1"] < 0.6 * d["v0"]:
                        self.flipped = True
            else:
                d0, d1 = bdist(side(1, False)), bdist(side(1, True))
                if d0 is not None and d1 is not None and d1 < 0.5 * d0:
                    self.flipped = True
            if self.flipped:
                C2[:, 1] = C2[:, 1].min() + C2[:, 1].max() - C2[:, 1]
        if self.swapped or self.flipped:
            self.T2 = C2.reshape(-1, 3, 2)
            self._build(P)

    def ring(self, v, ax=0):
        """v 固定的一整圈：切到的每个三角形给一小段（u 从 a 到 b，两头的点、法线），按 u 排好"""
        import numpy as np
        U, V = self.T2[..., ax], self.T2[..., 1 - ax]
        lo, hi = self.lo[:, 1 - ax], self.hi[:, 1 - ax]
        v = min(v, self.top[1 - ax] - 1e-7)   # 正好在末端：取末端那一圈
        hit = np.nonzero((lo <= v) & (hi > v))[0]
        if not len(hit):
            return None
        s, U, tv = V[hit] - v, U[hit], self.TV[hit]
        up = s > 0
        lone = np.where(up.sum(1) == 1, np.argmax(up, 1), np.argmin(up, 1))   # 单独在一边的那个角
        r = np.arange(len(hit))
        ends = []
        for k in (1, 2):
            o = (lone + k) % 3
            t = (s[r, lone] / (s[r, lone] - s[r, o]))[:, None]
            A, B = tv[r, lone], tv[r, o]
            ends.append((U[r, lone] + (U[r, o] - U[r, lone]) * t[:, 0], self.P[A] + (self.P[B] - self.P[A]) * t,
                         self.N[A] + (self.N[B] - self.N[A]) * t))
        (u1, p1, n1), (u2, p2, n2) = ends
        w = (u1 > u2)[:, None]
        a, b = np.minimum(u1, u2), np.maximum(u1, u2)
        q = np.argsort(a, kind="stable")
        return dict(a=a[q], b=b[q], Pa=np.where(w, p2, p1)[q], Pb=np.where(w, p1, p2)[q],
                    Na=np.where(w, n2, n1)[q], Nb=np.where(w, n1, n2)[q], tri=hit[q])

    def along(self, us, v):
        """一圈上一次取很多点（和一个个 at 一样，快几十倍）→ (点, 法线, UV 上差多远, 三角形)"""
        import numpy as np
        us = np.asarray(us, float)
        R = self.ring(v)
        best = np.full(len(us), np.inf)
        idx, uu = np.zeros(len(us), int), us.copy()
        if R is None:
            return np.zeros((len(us), 3)), np.zeros((len(us), 3)), best, idx
        a, b = R["a"], R["b"]
        reach = np.maximum.accumulate(b)   # 重叠的小段（双面的片）：往前多看几段
        for k in (0, -1, 1, -2, 2):
            q = us + k
            i0 = np.searchsorted(a, q, side="right") - 1
            for back in (0, 1, 2, -1):
                i = np.clip(i0 - back, 0, len(a) - 1)
                d = np.maximum(np.maximum(a[i] - q, q - b[i]), 0.0)
                m = d < best - 1e-12
                best[m], idx[m], uu[m] = d[m], i[m], q[m]
            if not (best > 1e-7).any():
                break
        # 刚好在一圈里，但前面有更长的一段盖着：按盖住的那段算
        far = np.nonzero((best > 1e-7) & (reach[idx] > uu))[0]
        for j in far:
            c = np.nonzero((a <= uu[j]) & (b >= uu[j]))[0]
            if len(c):
                best[j], idx[j] = 0.0, c[-1]
        t = np.clip((uu - a[idx]) / np.maximum(b[idx] - a[idx], 1e-12), 0.0, 1.0)[:, None]
        N = R["Na"][idx] * (1 - t) + R["Nb"][idx] * t
        return (R["Pa"][idx] * (1 - t) + R["Pb"][idx] * t, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12),
                best, R["tri"][idx])

    def at(self, u, v):
        """(u, v) → (点, 法线, UV 上差多远)"""
        import numpy as np
        best = None
        for k in (0, -1, 1, -2, 2):
            q, _, i, d = self.uvtree.find_nearest(Vector((u + k, v, 0.0)))
            if q is not None and (best is None or d < best[2]):
                best = (q, i, d)
            if best is not None and best[2] < 1e-7:
                break
        if best is None:
            return None
        q, i, d = best
        a, b, c = self.T2[i]
        v0, v1, v2 = b - a, c - a, np.array((q.x, q.y)) - a
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-14:
            w = np.array((1.0, 0.0, 0.0))
        else:
            s = (v2[0] * v1[1] - v1[0] * v2[1]) / den
            t = (v0[0] * v2[1] - v2[0] * v0[1]) / den
            w = np.array((1.0 - s - t, s, t))
        tv = self.TV[i]
        n = w @ self.N[tv]
        return w @ self.P[tv], n / (np.linalg.norm(n) + 1e-12), d, i

    def step(self, tri, n, ang, h):
        """在三角形 tri 上，按发流方向偏转 ang（弧度）走 h 米：返回 UV 里的 (du, dv)，走不动返回 None"""
        import numpy as np
        pu, pv = self.dPdu[tri], self.dPdv[tri]
        lv = np.linalg.norm(pv)
        if lv < 1e-12:
            return None
        tv = pv / lv
        tu = pu - (pu @ tv) * tv
        tu = tu - (tu @ n) * n
        lu = np.linalg.norm(tu)
        tu = tu / lu if lu > 1e-12 else np.cross(n, tv)
        d3 = (math.cos(ang) * tv + math.sin(ang) * tu) * h
        J = np.stack([pu, pv], 1)
        duv, *_ = np.linalg.lstsq(J, d3, rcond=None)
        return duv

class _GuideBody:
    """身体表面：发根贴头皮 + 给毛发曲线写 surface_uv_coordinate（毛发跟着身体变形要用）"""

    def __init__(self, body, dg):
        import numpy as np
        self.ok, self.uvname = False, None
        if body is None or body.type != "MESH":
            return
        ev = body.evaluated_get(dg)   # 用看到的身体（形态键、细分之后），UV 和原始网格一致
        try:
            me = ev.to_mesh()
        except RuntimeError:
            return
        try:
            self._load(body, me)
        finally:
            ev.to_mesh_clear()

    def _load(self, body, me):
        import numpy as np
        if not me.polygons:
            return
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        M = np.array(body.matrix_world, np.float64)
        P = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", P)
        P = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        TV = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", TV)
        TL = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", TL)
        self.P, self.TV = P, TV.reshape(-1, 3)
        uvl = me.uv_layers.active
        if uvl is not None:
            UV = np.empty(len(me.loops) * 2)
            uvl.data.foreach_get("uv", UV)
            self.T2 = UV.reshape(-1, 2)[TL.reshape(-1, 3)]
            self.uvname = uvl.name
        self.tree = BVHTree.FromPolygons([Vector(p) for p in P], [tuple(t) for t in self.TV], all_triangles=True)
        self.ok = True

    def nearest(self, p):
        import numpy as np
        q, n, i, d = self.tree.find_nearest(Vector(p))
        if q is None:
            return None
        uv = (0.0, 0.0)
        if self.uvname:
            a, b, c = self.P[self.TV[i]]
            v0, v1, v2 = b - a, c - a, np.array(q) - a
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            d20, d21 = v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) > 1e-18:
                s = (d11 * d20 - d01 * d21) / den
                t = (d00 * d21 - d01 * d20) / den
                uv = tuple((1 - s - t) * self.T2[i][0] + s * self.T2[i][1] + t * self.T2[i][2])
        return np.array(q), np.array(n), uv

def _guide_resample(pts, n):
    import numpy as np
    pts = np.asarray(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return None, 0.0
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], 1), float(s[-1])


def _guide_resample_x(pts, ext, n):
    """按 pts 的弧长重采样，ext（每点的附加量，比如法线）跟着一起插值"""
    import numpy as np
    pts = np.asarray(pts)
    ext = np.asarray(ext)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return None, None, 0.0
    t = np.linspace(0.0, s[-1], n)
    P = np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], 1)
    E = np.stack([np.interp(t, s, ext[:, k]) for k in range(ext.shape[1])], 1)
    return P, E, float(s[-1])


def _guide_kind(sf, periodic):
    """看形状自动分：绕一圈且越走越窄、最后收成一点 = 底座；绕一圈不收 = 管子；不绕圈 = 单片"""
    import numpy as np
    if not periodic:
        return "sheet"
    vs = np.linspace(sf.vmin, sf.vmax, 24)[1:-1]
    W = []
    for v in vs:
        q = [sf.at(uu, v) for uu in np.linspace(0.0, 1.0, 25)[:-1]]
        q = np.array([r[0] for r in q if r is not None])
        W.append(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1).sum() if len(q) > 3 else 0.0)
    W = np.array(W)
    if not len(W) or W[:3].mean() <= 0:
        return "tube"
    return "converge" if W[-4:].min() < 0.25 * W[:3].mean() else "tube"


def extract_lines(o, gs, dg, body):
    """返回 ([(点列, 发根在身体上的 UV, 法线, 沿发流的共用位置)], 种类, 出错原因)，每根线一条。
    按间距铺线：发根处按“线间距”排开，沿发流（可偏转“朝向”）一步步走；
    走到离别的线不到“最小距离”就停（不汇集、不粘连）；线散开、中间空出两倍间距时补一根新线"""
    import numpy as np
    own = hair_kind(o)
    sf = _GuideSurf(o, dg, body, own)
    if not sf.ok:
        return None, "", "没有可用的 UV（发流）"
    sep = max(gs.spacing, 0.0003)
    dtest = max(gs.min_gap, 0.05) * sep
    h = min(max(sep / 4.0, 0.0004), 0.002)   # 每一步走多远
    periodic = sf.periodic
    u0, u1 = (0.0, 1.0) if periodic else (sf.umin, sf.umax)
    vlo, vhi = sf.vmin, sf.vmax
    va = vlo + (vhi - vlo) * gs.v_start
    vb = vlo + (vhi - vlo) * gs.v_end
    tol = 0.02 * max(vhi - vlo, 1e-6)
    kind = {"base": "converge", "tail": "tube"}.get(own) or _guide_kind(sf, periodic)
    tail = kind == "tube"   # 发尾这类的管子：收口、末端压扁摊开、发梢长短、拧转这些只对管子

    def wrap(u):
        return (u - u0) % 1.0 + u0 if periodic else u

    tied = False
    if own == "tail":
        try:
            tied = bool(gn_input(o, "马尾 Ponytail"))
        except (KeyError, StopIteration, AttributeError):
            pass
    # 发尾两头是圆头收口：截面明显变细的两端不铺线
    if periodic and gs.trim_caps and tail:
        # 收口在整根管子上找（和起点/终点无关），起点/终点再在去掉收口后的这一段里取比例 ——
        # 这样调终点只改长度，不会连带改发根的位置和线的根数
        vs = np.linspace(vlo, vhi, 200)
        rad = []
        for v in vs:
            q = sf.along(np.linspace(0.0, 1.0, 9)[:-1], v)[0]
            rad.append(np.linalg.norm(q - q.mean(0), axis=1).mean())
        rad = np.array(rad)
        ok = np.nonzero(rad > 0.7 * np.median(rad))[0]
        if o.get("hc_tube") in ("CLUMP", "BAND"):   # 越往发梢越细是正常的，线一直铺到最后的圆头跟前
            i0, i1 = 0 if o["hc_tube"] == "CLUMP" else 6, 193
            va, vb = (vs[i0] + (vs[i1] - vs[i0]) * t for t in (max(gs.v_start, 0.0), min(gs.v_end, 1.0)))
        elif len(ok) > 4:
            i0, i1 = 0 if tied else ok[0], ok[-1]   # 马尾的根部是扎口（本来就细、藏在头皮里），不是收口
            # 末端散开、压扁后再收成圆头：从最宽处往后，一变窄就算收口（不然线会在尖上打弯勾回来）
            j0 = i0 + int(0.7 * (i1 - i0))
            jm = j0 + int(np.argmax(rad[j0:i1 + 1]))
            low = np.nonzero(rad[jm:i1 + 1] < 0.9 * rad[jm])[0]
            if len(low):
                i1 = jm + low[0]
            c0_, c1_ = vs[i0], vs[i1]
            va = c0_ if gs.v_start <= 0.0 else c0_ + (c1_ - c0_) * gs.v_start
            vb = c1_ if gs.v_end >= 1.0 else c0_ + (c1_ - c0_) * gs.v_end

    # 发根：沿起点那一圈按长度每隔“线间距”放一根
    v_seed = va + 1e-4 * (vhi - vlo)
    us = np.linspace(u0, u1, 4000, endpoint=not periodic)
    Pp, _, d_, _ = sf.along(us, v_seed)
    good = d_ <= tol
    st = np.linalg.norm(np.diff(Pp, axis=0), axis=1)
    med = np.median(st[good[1:] & good[:-1]]) if (good[1:] & good[:-1]).any() else 0.0
    st = np.where(good[1:] & good[:-1] & (st < 10 * med + 1e-12), st, 0.0)   # 耳朵那里对不上的跳跃不算长度
    s = np.concatenate([[0.0], np.cumsum(st)])
    total = s[-1] + (np.linalg.norm(Pp[-1] - Pp[0]) if periodic and good[0] and good[-1] else 0.0)
    wide = total
    if tied:   # 扎口很细：根数按蓬开以后的粗细算，不然中段会太稀
        for f_ in (0.3, 0.5):
            q = sf.along(np.linspace(0.0, 1.0, 65), va + f_ * (vb - va))[0]
            wide = max(wide, float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()))
    n = max(int(round(wide / sep)), 1)
    rng = np.random.default_rng(gs.seed)
    targets = (np.arange(n) + 0.5 + (rng.random(n) - 0.5) * gs.jitter) * total / n
    seeds = []
    for t in targets:
        k = int(np.clip(np.searchsorted(s, t), 0, len(us) - 1))
        if good[k]:
            seeds.append((us[k], v_seed))
    if not seeds:
        return None, kind, "发根一圈上取不到点"

    a0, a1 = math.radians(gs.angle_root), math.radians(gs.angle_tip)
    # 一圈一圈往前推（每根线 v 一样），每一圈只看相邻两根线的距离：
    # 太近（< 最小距离）去掉一根；太稀（> 2 倍线间距）中间补一根。线不会汇到一起，也不会空出一大块
    med_pv = np.median(np.linalg.norm(sf.dPdv, axis=1))
    h_v = max(h / max(med_pv, 1e-9), 1e-5)   # 每圈 v 走多少（3D 里约 h）
    nsteps = int(min(max((vb - va) / h_v, 20), 8000))
    vs = np.linspace(v_seed, vb, nsteps + 1)
    lines = []   # dict(u, pts, nrm, alive, tri)

    full = kind != "converge" and gs.full_lines   # 不往一点收的（发尾、单片发片）：每根线从发根一直长到末端
    ph = rng.random() * 2.0 * math.pi

    def vend(u):
        """末端长短起伏（发尾管子、刘海这类单片都有；往一点收的底座没有）：
        一部分是沿一圈 / 沿宽度慢慢起伏（一簇簇长短），一部分是每根随机"""
        if kind == "converge" or gs.tip_var <= 0:
            return vb + 1.0
        if not periodic:   # 单片：u 按宽度归一到 0..1
            u = (u - u0) / max(u1 - u0, 1e-9)
        g = 0.6 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 3.0 * u + ph)) + 0.4 * rng.random()
        return vb - gs.tip_var * gs.tip_range * (vb - va) * g

    def start(u, v):
        r = sf.at(wrap(u), v)
        if r is None or r[2] > tol:
            return None
        L = {"u": float(u), "pts": [r[0]], "nrm": [r[1]], "alive": True, "tri": r[3], "du": 0.0,
             "raw": r[0], "vend": vend(u), "k0": cur_k[0], "u0": float(u)}
        lines.append(L)
        return L

    cur_k = [0]
    for u, v in seeds:
        start(u, v)

    # 发尾的 UV 是随长度拧转的（u = 截面一圈的位置 + v × 发丝拧转），顺着 UV 走线会绕着管子转圈、
    # 末端扁的地方从上面绕到底面去。“跟随拧转”= 0 时抵消掉：每根线一直待在截面的同一侧
    tw = 0.0
    if tail:
        try:
            tw = float(gn_input(o, "发丝拧转 Strand Twist")) * (1.0 - gs.follow_twist)
        except (KeyError, StopIteration, AttributeError, TypeError):   # 不是自己的发尾：没有这个参数
            pass

    def tilt(L, v):
        """朝向：这一圈 u 要跟着偏多少（偏转角度换算成 du/dv）"""
        f = (v - va) / max(vb - va, 1e-9)
        ang = a0 + (a1 - a0) * min(max(f, 0.0), 1.0)
        if abs(ang) < 1e-6:
            return tw
        duv = sf.step(L["tri"], L["nrm"][-1], ang, 1.0)
        if duv is None or duv[1] <= 1e-9:
            return tw
        return tw + duv[0] / duv[1]

    def key(L):
        return (L["u"] - u0) % 1.0 if periodic else L["u"]

    def gaps(al):
        P_ = np.array([L["pts"][-1] for L in al])
        g = np.linalg.norm(np.roll(P_, -1, axis=0) - P_, axis=1)   # 第 i 根和第 i+1 根
        if not periodic:
            g[-1] = np.inf
        return g

    # 发尾末端压扁的地方（尾部散开）：线不绕过边缘包到底面去 ——
    # 底面（朝头的那一面）的线在这里停下，上面的线往截面中间压平，摊成一片扇形
    flat_on = tail and periodic and gs.flat_tip > 0
    mprev = [None]
    mjprev = [None]
    fanq = [None]

    def flat_ring(v):
        q = sf.along(np.linspace(0.0, 1.0, 17)[:-1], v)[0]
        c = q.mean(0)
        w, V = np.linalg.eigh(np.cov((q - c).T))
        if w[2] <= 1e-12:
            return
        aspect = math.sqrt(max(w[1], 0.0) / w[2])
        mn = V[:, 1]
        if mprev[0] is not None:   # 截面的“上下”方向沿长度保持连续
            if mn @ mprev[0] < 0:
                mn = -mn
        elif body is not None and body.ok:
            hb = body.nearest(c)
            if hb is not None and mn @ (c - hb[0]) < 0:
                mn = -mn   # 朝外（离开头）的一面算上面
        mprev[0] = mn
        thr = gs.flat_from
        f = min(max((thr - aspect) / max(thr * 0.5, 1e-6), 0.0), 1.0)
        if f <= 0:
            return
        mj = V[:, 2]
        if mjprev[0] is not None and mj @ mjprev[0] < 0:
            mj = -mj
        mjprev[0] = mj
        W_ = math.sqrt(max(w[2], 0.0)) * 1.41
        t_ = gs.flat_tip * f
        if fanq[0] is None:   # 开始压扁时：按每根线在宽度方向的位置排好顺序，均匀分到扇面上（顺序不变，线不交叉）
            al_ = [L for L in lines if L["alive"]]
            xs = [((L["pts"][-1] - c) @ mj, (L["pts"][-1] - c) @ mn) for L in al_]
            order = sorted(range(len(al_)), key=lambda i: (xs[i][0], xs[i][1]))
            fanq[0] = True
            for r_, i in enumerate(order):
                al_[i]["fanq"] = (r_ + 0.5) / max(len(al_), 1)
        for L in lines:
            if not L["alive"] or "fanq" not in L:
                continue
            p_ = L["pts"][-1]
            # 一圈线摊成一片扇形：上下两层的线按宽度方向交错排开，每根线都还在（完整），不再上下两层包着
            fan = c + mj * (-W_ + 2.0 * W_ * L["fanq"])
            L["pts"][-1] = p_ * (1.0 - t_) + fan * t_
            # 发片朝向：摊平的地方统一朝扇面的法线（底面那层不翻过去）
            n_ = np.asarray(L["nrm"][-1], float)
            if n_ @ mn < 0:
                n_ = -n_
            n_ = n_ * (1.0 - t_) + mn * t_
            L["nrm"][-1] = n_ / (np.linalg.norm(n_) + 1e-12)

    for k in range(1, len(vs)):
        cur_k[0] = k
        v = vs[k]
        dv = v - vs[k - 1]
        go = [L for L in lines if L["alive"]]
        un = [L["u"] + tilt(L, vs[k - 1]) * dv for L in go]
        rP, rN, rd, rt = sf.along([wrap(u) for u in un], v)
        jump = np.linalg.norm(rP - np.array([L["raw"] for L in go]), axis=1) if go else ()
        for L, u, r, j_ in zip(go, un, zip(rP, rN, rd, rt), jump):
            if r[2] > tol or j_ > 8 * h:
                L["alive"] = False   # 走出表面 / UV 跳到别处
                continue
            if v > L["vend"]:
                L["alive"] = False   # 发尾末端长短起伏：这根到这里就结束
                continue
            L["u"], L["tri"], L["raw"] = u, r[3], r[0]
            L["pts"].append(r[0])
            L["nrm"].append(r[1])
        if flat_on:
            flat_ring(v)
        al = sorted([L for L in lines if L["alive"]], key=key)
        if len(al) < 2:
            if not al:
                break
            continue
        # 太近：去掉一根（去掉另一边也挤的那根，留下的更均匀）
        while len(al) > 2 and not full:
            g = gaps(al)
            i = int(np.argmin(g))
            if g[i] >= dtest:
                break
            j = (i + 1) % len(al)
            gl, gr = g[i - 1], g[j]   # i 左边的间隔、j 右边的间隔
            kill = i if gl < gr else j
            if len(al[kill]["pts"]) > 1:
                al[kill]["pts"].pop()   # 这一圈的点不要了（已经挤上去）
                al[kill]["nrm"].pop()
            al[kill]["alive"] = False
            al[kill]["dropped"] = True
            al.pop(kill)
        # 太稀：中间补一根
        if gs.fill_gaps and not full and k % 3 == 0 and len(al) >= 2:
            g = gaps(al)
            for i in np.nonzero(g > 2.0 * sep)[0]:
                A_, B_ = al[i], al[(i + 1) % len(al)]
                ua, ub = A_["u"], B_["u"]
                if periodic:
                    d = ((ub - ua) - (-0.5)) % 1.0 + (-0.5)
                    d = d if d > 0 else d + 1.0
                    um = ua + 0.5 * d
                else:
                    um = 0.5 * (ua + ub)
                r = sf.at(wrap(um), v)
                if r is None or r[2] > tol:
                    continue
                if min(np.linalg.norm(r[0] - A_["pts"][-1]), np.linalg.norm(r[0] - B_["pts"][-1])) < 0.8 * sep:
                    continue
                start(um, v)

    # 中途补的线：往发根方向倒着长回去，直到挤到两边的线中间（从两根线之间自然冒出来，不是凭空一个头）
    if not full and any(L["k0"] > 0 for L in lines):
        rings = {}
        for li, L in enumerate(lines):
            for j, p_ in enumerate(L["pts"]):
                rings.setdefault(L["k0"] + j, []).append((li, p_))
        ra = {j: (np.array([a for a, _ in v_]), np.array([b for _, b in v_])) for j, v_ in rings.items()}
        for li, L in enumerate(lines):
            k0 = L["k0"]
            if k0 <= 0:
                continue
            pre, pren = [], []
            for j in range(k0 - 1, -1, -1):
                ub = L["u0"] - tw * (vs[k0] - vs[j])
                r = sf.at(wrap(ub), vs[j])
                if r is None or r[2] > tol:
                    break
                if pre and np.linalg.norm(r[0] - pre[-1]) > 8 * h:
                    break
                if j in ra:
                    ids, Q = ra[j]
                    dd = np.linalg.norm(Q - r[0], axis=1)
                    dd = dd[ids != li]
                    if len(dd) and dd.min() < dtest:
                        break
                pre.append(r[0])
                pren.append(r[1])
            if pre:
                L["pts"] = pre[::-1] + L["pts"]
                L["nrm"] = pren[::-1] + L["nrm"]
                L["k0"] = k0 - len(pre)   # 起点那一圈跟着往前挪（点和圈号对得上）
    # 去掉突兀的短线：挤掉的线如果比旁边的线短很多，整根不要
    if gs.stub_ratio > 0 and len(lines) > 8:
        roots = np.array([L["pts"][0] for L in lines])
        lens = np.array([len(L["pts"]) for L in lines], float)
        full_ = np.array([not L.get("dropped") for L in lines])
        keep = []
        for li, L in enumerate(lines):
            if L.get("dropped") and full_.sum() > 4:
                d_ = np.linalg.norm(roots - roots[li], axis=1)
                d_[~full_] = np.inf   # 跟旁边一直长到头的线比
                nb = np.argsort(d_)[:6]
                if lens[li] < gs.stub_ratio * np.median(lens[nb]):
                    continue
            keep.append(L)
        lines[:] = keep

    # 单片（刘海、鬓角）：发片表面有小起伏，逐点法线会让发片朝向一扭一扭。
    # 改用整片在这一圈的平均法线，再沿长度平滑（约 3cm），发片平顺地贴着这一片
    if kind == "sheet" and lines and gs.flat_tip > 0:
        # 单片的截面拉平：每一圈的点压到这一圈的主方向（发片宽度方向）那条直线上，
        # 发片表面的小起伏、卷曲不带进线里（整片的弯曲走向保留）
        rings_ = {}
        for L in lines:
            for j, p_ in enumerate(L["pts"]):
                rings_.setdefault(L["k0"] + j, []).append((L, j))
        for k_, items in rings_.items():
            if len(items) < 3:
                continue
            Q = np.array([np.asarray(L_["pts"][j_]) for L_, j_ in items])
            c_ = Q.mean(0)
            w_, V_ = np.linalg.eigh(np.cov((Q - c_).T))
            mj_ = V_[:, 2]
            t_ = min(gs.flat_tip, 1.0)
            for (L_, j_), q_ in zip(items, Q):
                L_["pts"][j_] = q_ * (1.0 - t_) + (c_ + mj_ * ((q_ - c_) @ mj_)) * t_

    if kind == "sheet" and lines:
        # 每一圈：发片的“横向”= 最左那根到最右那根，“顺向”= 各线切线的平均，法线 = 两者叉乘（不受表面小起伏、双面网格影响）
        lines_u = sorted(lines, key=lambda L: L["u0"])
        nr_ = {}
        for L in lines_u:
            for j, n_ in enumerate(L["nrm"]):
                nr_.setdefault(L["k0"] + j, []).append((L, j))
        geo = {}
        for k_, items in nr_.items():
            if len(items) < 2:
                continue
            (La, ja), (Lb, jb) = items[0], items[-1]
            across = np.asarray(Lb["pts"][jb]) - np.asarray(La["pts"][ja])
            T_ = np.zeros(3)
            ref = np.zeros(3)
            for L_, j_ in items:
                P_ = L_["pts"]
                a_, b_ = max(j_ - 2, 0), min(j_ + 2, len(P_) - 1)
                T_ += np.asarray(P_[b_]) - np.asarray(P_[a_])
                ref += np.asarray(L_["nrm"][j_])
            n_ = np.cross(T_, across)
            ln_ = np.linalg.norm(n_)
            if ln_ < 1e-12:
                continue
            n_ /= ln_
            if n_ @ ref < 0:
                n_ = -n_
            geo[k_] = n_
        nr_ = {k_: geo[k_] if k_ in geo else np.mean([np.asarray(L_["nrm"][j_]) for L_, j_ in v_], 0)
               for k_, v_ in nr_.items()}
        ks = sorted(nr_)
        A = np.array([nr_[k] for k in ks])
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
        for i_ in range(1, len(A)):
            if A[i_] @ A[i_ - 1] < 0:
                A[i_] = -A[i_]
        sig = max(0.015 / max(h, 1e-6), 1.0)
        rad_ = int(3 * sig)
        wk = np.exp(-0.5 * (np.arange(-rad_, rad_ + 1) / sig) ** 2)
        Ap = np.pad(A, ((rad_, rad_), (0, 0)), mode="edge")
        S_ = np.stack([np.convolve(Ap[:, c], wk / wk.sum(), mode="valid") for c in range(3)], 1)
        S_ /= np.linalg.norm(S_, axis=1, keepdims=True) + 1e-12
        ring_n = {k: S_[i] for i, k in enumerate(ks)}
        for L in lines:
            L["nrm"] = [ring_n[L["k0"] + j] for j in range(len(L["nrm"]))]

    out = []
    qs = []
    # 每一圈在发流方向上离起点多远（所有线共用：同一圈的点这个值一样）—— 给「线条起伏」对齐节奏用
    ring_s = (np.asarray(vs) - vs[0]) * med_pv
    for L in lines:
        pts = L["pts"]
        if len(pts) < 4:
            continue
        nq = np.array(L["nrm"], float)
        sr_ = ring_s[np.clip(L["k0"] + np.arange(len(pts)), 0, len(ring_s) - 1)]
        for i_ in range(1, len(nq)):   # 法线正负沿线连续
            if nq[i_] @ nq[i_ - 1] < 0:
                nq[i_] = -nq[i_]
        q = np.array(pts) + nq * gs.offset   # 沿表面法线抬起
        if gs.smooth > 0:   # 抹平小折角（两头不动）
            for _ in range(int(gs.smooth)):
                q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
                nq[1:-1] = 0.5 * nq[1:-1] + 0.25 * (nq[:-2] + nq[2:])
        nq = np.column_stack([nq, sr_])
        # 末段突然拐弯（表面收尖）：按 3mm 尺度量，最后 30% 里超过“最大拐角”就截掉
        _, Lq = _guide_resample(q, 2)
        r3, n3, _ = _guide_resample_x(q, nq, max(int(Lq / 0.003), 4) + 1)
        if r3 is not None:
            q, nq = r3, n3
        if r3 is not None and len(r3) > 6:
            d = np.diff(r3, axis=0)
            t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
            bend = np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1.0, 1.0)))
            bad = np.nonzero((np.arange(len(bend)) >= 0.7 * len(bend)) & (bend > gs.max_bend))[0]
            if len(bad):
                q, nq = r3[:bad[0] + 1], n3[:bad[0] + 1]
        if len(q) < 4:
            continue
        _, L0 = _guide_resample(q, 2)
        if L0 < gs.min_len:
            continue
        qs.append((q, nq, L0))
    # 上面 nq 多带了一列（圈位置），下面重采样后再分开

    # 按物体分段：每根线的点数跟物体沿发流的分段一致（线长 ÷ 物体一段的长度）
    seg = 0.0
    if gs.auto_seg and qs:
        seg = sf.seg_len / max(gs.seg_mult, 0.01) if sf.seg_len > 0 else 0.0
        if seg <= 0:   # 量不出来就按整根线 v 方向的平均长度估
            seg = 0.01
        seg = max(seg, 0.001)
    lmax = max((L0 for _, _, L0 in qs), default=0.0)
    for q, nq, L0 in qs:
        if seg > 0:
            if gs.hairlab:   # Hair Lab 格式每根点数一样：按最长那根算
                npt = int(round(lmax / seg)) + 1
            else:
                npt = int(round(L0 / seg)) + 1
            npt = min(max(npt, 4), 500)
        else:
            npt = int(gs.points)
            if gs.pt_spacing > 0 and not gs.hairlab:
                npt = max(npt, int(math.ceil(L0 / gs.pt_spacing)) + 1)
        rs, ns, _ = _guide_resample_x(q, nq, npt)
        if rs is None:
            continue
        out.append((rs, ns))

    res = []
    srefs = []
    for rs, ns in out:
        sref = ns[:, 3].copy()
        ns = ns[:, :3].copy()
        # 朝外：每根线的法线（给蓬松度、发片朝向用）要背着身体。单片的法线是按截面算的，正负不一定，
        # 按身体表面法线投票，大多数朝里就整根翻过来
        if body is not None and body.ok:
            vote = 0.0
            for i_ in np.linspace(0, len(rs) - 1, min(len(rs), 9)).astype(int):
                h_ = body.nearest(rs[i_])
                if h_ is not None:
                    vote += float(np.asarray(h_[1]) @ ns[i_])
            if vote < 0:
                ns = -ns
        uv = None
        if body is not None and body.ok:
            hit = body.nearest(rs[0])
            if hit is not None and gs.root_snap and not tail and np.linalg.norm(rs[0] - hit[0]) <= gs.snap_dist:
                d = rs[0] - np.asarray(hit[0])
                n0 = ns[0] / (np.linalg.norm(ns[0]) + 1e-12)
                d = n0 * (d @ n0)   # 只沿表面法线贴下去（不往旁边拽，发根不会勾成一团）
                k = np.linspace(1.0, 0.0, len(rs)) ** 3   # 只有发根附近跟着挪
                rs = rs - d[None, :] * k[:, None]
        if gs.flip:
            rs = rs[::-1].copy()
            ns = ns[::-1].copy()
            sref = (ring_s[-1] - sref)[::-1].copy()
        if body is not None and body.ok:
            hit = body.nearest(rs[0])
            if hit is not None:
                uv = hit[2]
        res.append((rs, uv, ns))
        srefs.append(sref)
    return [(r, uv, n, s) for (r, uv, n), s in zip(res, srefs)], kind, None


def _guide_normals(lines):
    """法线：垂直于线、正负沿线连续"""
    import numpy as np
    out = []
    for r_, uv, n_, s_ in lines:
        T = np.gradient(r_, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        n_ = n_ - (n_ * T).sum(1, keepdims=True) * T
        n_ /= np.linalg.norm(n_, axis=1, keepdims=True) + 1e-12
        for i in range(1, len(n_)):
            if n_[i] @ n_[i - 1] < 0:
                n_[i] = -n_[i]
        out.append((r_, uv, n_, s_))
    return out


def _guide_children(lines, gs, tail):
    """副线：每一点都在主线自己的表面坐标（左右 = 法线×切线，上下 = 法线）里偏移，
    所以沿着弯曲、打结的管子一直贴着走（Hair Children 是整根平移，绕过来就离开表面了）"""
    import numpy as np
    rng = np.random.default_rng(gs.seed + 7919)
    sp = max(gs.spacing, 1e-4)
    out = []
    for r_, uv, n_, s_ in lines:
        T = np.gradient(r_, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        B = np.cross(n_, T)
        B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r_, axis=0), axis=1))])
        Lt = max(s[-1], 1e-9)
        t = s / Lt
        hold = np.clip(t / 0.12, 0.0, 1.0)
        hold = hold * hold * (3.0 - 2.0 * hold)      # 发根处贴着主线，慢慢分开
        clump = np.clip(1.0 - gs.child_clump * t, 0.0, 2.0)
        for k in range(gs.child_count):
            side = (k + 0.5) / gs.child_count * 2.0 - 1.0 + (rng.random() - 0.5) * 0.6 / gs.child_count
            lat = side * gs.child_spread * sp
            lift = rng.random() * gs.child_lift
            ph1, ph2 = rng.random() * 6.283, rng.random() * 6.283
            wl = gs.child_wave_len * (0.7 + 0.6 * rng.random())
            w = gs.child_wave * sp
            wl_ = w * np.sin(2.0 * np.pi * s / wl + ph1)
            wu_ = 0.5 * w * np.sin(2.0 * np.pi * s / (wl * 1.37) + ph2)
            dl = (lat * clump + wl_) * hold
            du = np.maximum(lift * clump * hold + wu_ * hold, 0.0)   # 只往外抬，不钻进表面
            q = r_ + B * dl[:, None] + n_ * du[:, None]
            if not tail and gs.root_snap:
                q[0] = r_[0]
            out.append((q, uv, n_.copy(), None))
    return out


def fibrous(o):
    """这块用“实心”的取线：一簇、发束，和分了撮 / 弯了的"""
    return hair_kind(o) == "tail" and (o.get("hc_tube") in ("CLUMP", "BAND") or gn_input(o, "弯曲程度 Curl Amount") > 0.001
                                       or gn_input(o, "分成几撮 Locks") > 1.5)


def rooted_lines(o, gs, T, ring, body, rng):
    """一簇分成几撮的：发根均匀铺满画的范围（一直到边），每一根归离它最近的那一撮，
    先贴着头皮顺着走向并拢，再进到那一撮里，在里面的位置从头到尾不换，所以不互相打结。返回 [(线, 朝外, 弧长)]"""
    import numpy as np
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
    W = np.array([o.matrix_world @ Vector(p) for p in ring])
    c0 = W.mean(0)
    n_ = unit(np.cross(W - c0, np.roll(W, -1, 0) - c0).sum(0))
    Cs = [d["P"][:, :-1].mean(1) for d in T]
    run = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]) for c in Cs]
    at = lambda i, s: np.array([np.interp(s, run[i], Cs[i][:, k]) for k in range(3)])
    # 头发往哪边走（贴着头皮的方向），和它的左右；镜像的那一边左右反过来，两边的线就对称
    fw = np.mean([at(i, min(0.04, run[i][-1] * 0.6)) - Cs[i][0] for i in range(len(T))], axis=0)
    fw = unit(fw - n_ * (fw @ n_))
    sd = np.cross(fw, n_) * (1.0 if gn_input(o, "左右翻转 Flip Side") > 0 else -1.0)
    flat = lambda p: np.stack([(p - c0) @ sd, (p - c0) @ fw], -1)
    # 1. 发根：均匀铺满，最外面一圈正好在范围的边上
    E = flat(W)
    ang = np.arctan2(E[:, 1], E[:, 0])
    k = np.argsort(ang)
    far = np.linalg.norm(E, axis=1)[k]
    area = 0.5 * abs((E[:, 0] * np.roll(E[:, 1], -1) - E[:, 1] * np.roll(E[:, 0], -1)).sum())
    n = int(np.clip(max(area / (gs.spacing * 1.4) ** 2, 6 * len(T)), 12, 1500))
    i = np.arange(n)
    th = (i * 2.399963 + rng.random(n) * 0.5 / math.sqrt(n) + math.pi) % (2 * math.pi) - math.pi
    r = np.sqrt((i + 0.3 + 0.4 * rng.random(n)) / n) * 0.985
    r = np.interp(th, ang[k], far, period=2 * math.pi) * r
    F = np.stack([np.cos(th) * r, np.sin(th) * r], 1)
    roots, norms = np.empty((n, 3)), np.empty((n, 3))
    for j in range(n):
        p = c0 + sd * F[j, 0] + fw * F[j, 1]
        roots[j], norms[j] = body.nearest(p)[:2] if body is not None and body.ok else (p, n_)
    # 2. 归哪一撮：横着看远近更要紧（头发是往前走的）；哪一撮太挤就让给旁边的
    cell = math.sqrt(area / len(T))
    G = flat(np.array([c[0] for c in Cs]))
    dx, dy = F[:, None, 0] - G[None, :, 0], F[:, None, 1] - G[None, :, 1]
    cost = np.hypot(dx * 1.6, np.where(dy > 0, dy * 1.5, dy)) / cell
    size = np.array([np.linalg.norm(d["P"][len(d["P"]) // 2, :-1] - Cs[a][len(d["P"]) // 2], axis=1).mean() * run[a][-1] ** 0.5 for a, d in enumerate(T)])
    want = np.maximum(n * size / size.sum(), 2.0)
    price = np.zeros(len(T))
    for _ in range(60):
        own = np.argmin(cost + price, axis=1)
        price += 0.06 * np.clip(np.bincount(own, minlength=len(T)) / want - 1.0, -1.0, 1.5)
    # 3. 每一根：贴着头皮走一段弧，接到那一撮里自己的位置上
    raw = []
    for a, d in enumerate(T):
        mine = np.nonzero(own == a)[0]
        if not len(mine):
            continue
        P, C, L, v = d["P"][:, :-1], Cs[a], run[a], d["v"]
        K, m = P.shape[1], len(mine)
        ahead = F[mine, 1] - G[a, 1]
        near = np.abs(F[mine, 0] - G[a, 0])
        # 在这一撮里站哪：左边的站左边，后面长出来的在外层
        qx, qy = F[mine, 0] - F[mine, 0].mean(), -(F[mine, 1] - F[mine, 1].mean())
        rank = lambda x: (np.argsort(np.argsort(x)) + 0.5) / m * 2 - 1
        xy = np.stack([rank(qx), rank(qy)], 1) if m > 1 else np.zeros((1, 2))
        big = np.maximum(np.abs(xy).max(1), 1e-6)
        xy *= (big / np.maximum(np.linalg.norm(xy, axis=1), 1e-6))[:, None] * 0.95   # 方的排成圆的
        cut = gs.tip_var * gs.tip_range * 0.8
        end = 0.985 - cut * rng.random(m)
        for j, g in enumerate(mine):
            s0 = min(max(ahead[j], 0.0) + 0.012 + 1.1 * near[j] + 0.5 * max(-ahead[j], 0.0) * 0.3, L[-1] * 0.45)   # 沿这一撮走多远的时候并进去
            b_ = min(int(np.searchsorted(L, s0)), len(C) - 3)
            t_ = unit(C[b_ + 1] - C[max(b_ - 1, 0)])
            _, nb = body.nearest(C[b_])[:2] if body is not None and body.ok else (None, n_)
            out = unit(np.asarray(nb) - t_ * (np.asarray(nb) @ t_))
            side = np.cross(t_, out)
            side = side if side @ sd > 0 else -side
            e = side * xy[j, 0] + out * xy[j, 1]
            rho = np.linalg.norm(xy[j])
            tt = np.argmax(unit(P[b_] - C[b_]) @ unit(e))   # 截面上朝这个方向的那一点；往后一直跟着它
            f = sm((v[b_:] - 0.15) / 0.75)[:, None] * 0.3   # 越往发梢聚得越紧
            S_ = P[b_:, tt] - C[b_:]
            q = C[b_:] + S_ * (rho * (1 - f))
            keep = v[b_:] <= max(gs.v_end, 0.05) * end[j]
            q, S_ = q[keep], S_[keep]
            if len(q) < 4:
                continue
            p, nn = roots[g], norms[g]
            to = q[0] - p
            dist = np.linalg.norm(to)
            t0 = unit(unit(to - nn * (to @ nn)) * 0.6 + fw * 0.4 + nn * 0.18)
            t1 = unit(q[min(3, len(q) - 1)] - q[0])
            u = np.linspace(0, 1, max(int(dist / 0.0015), 5))[:-1, None]
            arc = (2 * u ** 3 - 3 * u ** 2 + 1) * p + (u ** 3 - 2 * u ** 2 + u) * t0 * dist + (3 * u ** 2 - 2 * u ** 3) * q[0] + (u ** 3 - u ** 2) * t1 * dist
            up = np.concatenate([unit(nn * (1 - u) + unit(S_[0]) * u), unit(S_)])
            z = len(arc)
            q = np.concatenate([arc, q])
            for _ in range(6):   # 接口抹顺
                lo, hi = max(z - 8, 1), min(z + 9, len(q) - 1)
                q[lo:hi] = 0.25 * (q[lo - 1:hi - 1] + q[lo + 1:hi + 1]) + 0.5 * q[lo:hi]
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
            if arc[-1] >= gs.min_len:
                raw.append((q, up, arc))
    return raw


def fibre_lines(o, gs, dg, body):
    """一块头发里的发丝：发根铺满整个范围（不只是边上一圈），上面长出来的在外层、下面的在里层，
    往发梢聚成一小束一小束，有长有短。返回的格式和 extract_lines 一样"""
    import numpy as np
    rng = np.random.default_rng(gs.seed + 5)
    T = tube_lattices(o, dg)
    curl = gn_input(o, "弯曲程度 Curl Amount") > 0.001
    sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    raw = []
    ring = extra_get(o.data)[0]
    full = 0.0   # 发根铺满范围：每一撮在头皮上占多大一块
    if ring is not None and len(T) > 1:
        raw, T = rooted_lines(o, gs, T, ring, body, rng), []
    if ring is not None and T:
        A_ = [o.matrix_world @ Vector(p) for p in ring]
        c_ = sum(A_, Vector()) / len(A_)
        n_ = sum(((a - c_).cross(b_ - c_) for a, b_ in zip(A_, A_[1:] + A_[:1])), Vector()).normalized()
        full = math.sqrt(_ring_area(A_, c_, n_) / math.pi / len(T)) * 1.15
    for d in T:
        P = d["P"][:, :-1]
        K = P.shape[1]
        C = P.mean(1)
        if d["lock"] and full:   # 撮和撮之间不露头皮：发根散开，往下才聚成一撮
            run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
            rad = np.maximum(np.linalg.norm(P - C[:, None], axis=2).mean(1), 1e-5)
            g = 1 + (np.maximum(full / rad, 1.0) - 1) * (1 - sm(run / (full * 6)))
            O_ = (P - C[:, None]) * g[:, None, None]
            t0 = C[min(3, len(C) - 1)] - C[0]
            t0 = t0 / (np.linalg.norm(t0) + 1e-9)
            nv = np.array(n_)   # 头皮朝外（轮廓从外面看是逆时针的）
            k = (O_ @ nv) / max(1.0 + t0 @ nv, 0.2)
            lie = O_ - k[..., None] * (t0 + nv)   # 发根在头皮上铺开：上面的那几根从后面一点长出来，不往回勾
            w = (1 - sm(run / (full * 6)))[:, None, None]
            P = C[:, None] + O_ * (1 - w) + lie * w
        D = P - C[:, None]
        area = 0.5 * np.linalg.norm(np.cross(D, np.roll(D, -1, 1)).sum(1), axis=1)
        a = np.percentile(area[: max(len(area) // 2, 2)], 70)
        n = int(np.clip(a / (gs.spacing ** 2 * 1.1), 3 if d["lock"] else 12, 1500))
        i = np.arange(n)
        r = np.sqrt((i + rng.random(n)) / n) * 0.98
        th = (i * 0.381966 + rng.random(n) * 0.25 / math.sqrt(n)) % 1.0
        nb = max(n // 6, 1)   # 几根聚成一小束
        xy = np.stack([r * np.cos(2 * np.pi * th), r * np.sin(2 * np.pi * th)], 1)
        cen = xy[rng.choice(n, nb, replace=False)]
        b = np.argmin(((xy[:, None] - cen[None]) ** 2).sum(2), axis=1)
        cut = gs.tip_var * gs.tip_range * (2.6 if not d["lock"] else 0.8)
        end = 0.985 - cut * (0.7 * rng.random(nb)[b] + 0.3 * rng.random(n))
        v = d["v"]
        for j in range(n):
            f = sm((v - 0.15) / 0.75)[:, None] * (0.5 if not d["lock"] else 0.25)   # 越往发梢聚得越紧
            q2 = xy[j] * (1 - f) + cen[b[j]] * f
            rr = np.linalg.norm(q2, axis=1)
            tt = (np.arctan2(q2[:, 1], q2[:, 0]) / (2 * np.pi)) % 1.0 * K
            k = np.floor(tt).astype(int) % K
            w = (tt - np.floor(tt))[:, None]
            at = np.arange(len(v))
            S_ = P[at, k] * (1 - w) + P[at, (k + 1) % K] * w
            q = C + (S_ - C) * rr[:, None]
            keep = v <= max(gs.v_end, 0.05) * end[j]
            q, up = q[keep], (S_ - C)[keep]
            if len(q) < 4:
                continue
            q[1:-1] = 0.25 * (q[:-2] + q[2:]) + 0.5 * q[1:-1]
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
            if arc[-1] < gs.min_len:
                continue
            raw.append((q, up, arc))
    if not raw:
        return None, "tube", "没有取到线：线间距太大，或者头发太短"
    if gs.hairlab and not gs.auto_seg:
        npt = int(gs.points)
    else:
        step = min(0.008, gn_input(o, "卷的大小 Curl Size") * 0.22) if curl else 0.008
        npt = int(np.clip(max(a[-1] for _, _, a in raw) / step * gs.seg_mult, 12, 200))
    out = []
    ok = body is not None and body.ok
    for q, up, arc in raw:
        s = np.linspace(0, arc[-1], npt)
        q = np.stack([np.interp(s, arc, q[:, k]) for k in range(3)], 1)
        up = np.stack([np.interp(s, arc, up[:, k]) for k in range(3)], 1)
        hit = None
        if ok:   # 不穿进头里
            for i in range(npt):
                h, nn = body.nearest(q[i])[:2]
                dep = float((q[i] - h) @ nn)
                if dep < 0.0006 and np.linalg.norm(q[i] - h) < 0.05:
                    q[i] += np.asarray(nn) * (0.0006 - dep)
            h, _, hit = body.nearest(q[0])[:3]
            if ring is not None:   # 发根正好落在头皮上
                q += (np.asarray(h) - q[0]) * (1 - sm(s / 0.03))[:, None]
        up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-12
        if gs.flip:
            q, up = q[::-1], up[::-1]
        out.append((q, hit, up, s))
    return out, "tube", None


def bundle_lines(o, gs, dg, body):
    """底座的“成束”取线：和真头发一样，发根在一条过渡带里前后错开（太阳穴、鬓角最宽，额头正中和后颈窄，中缝是齐的），
    几根几根聚成一束，靠近发际线的压在后面的上面。返回的格式和 extract_lines 一样"""
    import numpy as np
    sf = _GuideSurf(o, dg, body, "base")
    if not sf.ok:
        return None, "", "没有可用的 UV（发流）"
    rng = np.random.default_rng(gs.seed + 4)
    us = np.linspace(0.0, 1.0, 1501)
    rim = sf.along(us, 0.004)[0]
    acc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rim, axis=0), axis=1))])
    total = float(acc[-1])
    if total < 0.01:
        return None, "converge", "发际线太短"
    band = _bundle_band(o, gs, rim)
    # 一束一束地放：束的位置、每束几根、每根在束里偏多少
    size = max(int(gs.hb_size), 1)
    nc = max(int(round(total / (gs.hb_gap * size))), 3)
    sc = (np.arange(nc) + 0.5 + (rng.random(nc) - 0.5) * 0.7) * total / nc
    cnt = np.maximum(rng.poisson(size - 1, nc) + 1, 1)
    c = np.repeat(np.arange(nc), cnt)
    n = len(c)
    half = np.minimum(cnt * gs.hb_gap * 0.6, 0.012)
    off = (rng.random(n) * 2.0 - 1.0) * half[c]          # 发根处在束里偏多少（米）
    s0 = (sc[c] + off) % total

    def wave(x, step):   # 沿发际线的平滑随机：相邻的束也有远有近，不是整齐的锯齿
        k = max(int(total / step), 4)
        r = rng.random(k)
        return np.interp(x / total * k, np.arange(k + 1), np.append(r, r[0]))
    bw = np.interp(s0, acc, band)
    far = np.clip((0.6 * wave(sc, 0.004) + 0.4 * wave(sc, 0.012) - 0.25) * 1.3, 0.0, 1.0)   # 这一束从多靠里开始
    e = np.clip(far[c] * 0.7 + rng.random(n) * 0.45, 0.0, 1.1)
    e = np.where(rng.random(n) < 0.18, rng.random(n) * 0.35, e) * gs.hb_stagger   # 少数几根散的，早早就冒出来
    d0 = 0.0008 + bw * e
    # 沿发流走：一圈一圈取点
    V = np.linspace(sf.vmin, sf.vmin + (sf.vmax - sf.vmin) * 0.965 * gs.v_end, 80)
    u_of = lambda s: np.interp(s % total, acc, us)
    uc, ur = u_of(sc[c]), u_of(s0)
    du = (ur - uc + 0.5) % 1.0 - 0.5
    P = np.empty((len(V), n, 3))
    N = np.empty((len(V), n, 3))
    pole = sf.P[sf.TV.reshape(-1)[int(np.argmax(sf.T2.reshape(-1, 2)[:, 1]))]]
    # 汇合点旁边，展开图上是一圈尖齿，齿缝里没有面：live = 还没走进齿缝
    live = np.ones(n, bool)
    dist = np.zeros(n)
    prev = None
    for k, v in enumerate(V):
        # 聚拢：离发根 5 厘米左右收得最紧，往后又慢慢松开
        d = np.maximum(dist - d0, 0.0)
        tight = 1.0 - gs.hb_clump * np.clip(d / 0.05, 0.0, 1.0) ** 0.7 * (1.0 - 0.45 * np.clip((d - 0.05) / 0.1, 0.0, 1.0))
        p, nn, far_, _ = sf.along((uc + du * tight) % 1.0, v)
        live &= (far_ <= 0.004) | (v < 0.5)
        if k:   # 齿缝里：从上一处直直走向汇合点（本来就是平的三角面，直线正好在面上）
            t = np.clip((v - V[k - 1]) / max(sf.vmax - V[k - 1], 1e-6), 0.0, 1.0)
            p = np.where(live[:, None], p, P[k - 1] + (pole - P[k - 1]) * t)
            nn = np.where(live[:, None], nn, N[k - 1])
        P[k], N[k] = p, nn
        if prev is not None:
            dist = dist + np.linalg.norm(p - prev, axis=1)
        prev = p
    A = np.concatenate([np.zeros((1, n)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=0)])
    ok = A[-1] - d0 > max(gs.min_len, 0.03)
    if not ok.any():
        return None, "converge", "一根线都没取到"
    seg = max(sf.seg_len / max(gs.seg_mult, 0.01), 0.001) if gs.auto_seg and sf.seg_len > 0 else 0.0
    npt = min(max(int(round(float((A[-1] - d0)[ok].max()) / seg)) + 1, 8), 200) if seg else int(gs.points)
    med = float(np.median(np.linalg.norm(sf.dPdv, axis=1)))
    out = []
    for i in np.nonzero(ok)[0]:
        L = A[-1, i] - d0[i] - rng.random() * 0.015
        d = np.linspace(0.0, L, npt)
        q = np.stack([np.interp(d0[i] + d, A[:, i], P[:, i, k]) for k in range(3)], 1)
        m = np.stack([np.interp(d0[i] + d, A[:, i], N[:, i, k]) for k in range(3)], 1)
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
        sref = np.interp(d0[i] + d, A[:, i], V - V[0]) * med
        for _ in range(3):
            q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
        T = np.gradient(q, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        B = np.cross(m, T)
        smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        ends = smooth(d / 0.04) * smooth((L - d) / 0.05)
        # 每根自己轻轻摆一点；越靠前长出来的压得越上面，发根和汇合处贴着
        sway = gs.hb_wander * (0.6 * np.sin(d * 22.0 + c[i] * 2.1) + 0.4 * np.sin(d * 41.0 + i * 1.7)) * ends
        lift = gs.offset + gs.hb_lift * (0.75 * (1.0 - min(e[i], 1.0)) + 0.25 * rng.random()) * ends
        q = q + B * sway[:, None] + m * np.asarray(lift)[..., None]
        uv = None
        if body is not None and body.ok:
            h = body.nearest(q[0])
            if h is not None:
                g = q[0] - h[0]
                if gs.root_snap and np.linalg.norm(g) <= gs.snap_dist:   # 发根贴头皮
                    q = q - g[None] * np.clip(1.0 - d / 0.02, 0.0, 1.0)[:, None] ** 2
                uv = h[2]
        out.append((q[::-1].copy(), uv, m[::-1].copy(), sref[-1] - sref[::-1]) if gs.flip else (q, uv, m, sref))
    return out, "converge", None


def _bundle_band(o, gs, P):
    """世界坐标的这些点上，发际线过渡带多宽（米）：太阳穴、鬓角最宽；“涂虚实”刷过的更宽 / 更窄；中缝没有"""
    import numpy as np
    from mathutils.kdtree import KDTree
    src = o
    body = _guide_body(o, gs)
    me, M = src.data, src.matrix_world
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    W = co.reshape(-1, 3) @ np.array(M.to_3x3()).T + np.array(M.translation)
    R = np.array((body or src).matrix_world.to_3x3().normalized())
    c = W.mean(0)
    if body is not None:   # 半边头的底座：左右的中间用身体的正中
        x = R[:, 0]
        c = c + x * ((np.array(body.matrix_world.translation) - c) @ x)
    q = (P - c) @ R
    a = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]))   # 0 = 正前，90 = 耳朵，180 = 后面
    temple = np.exp(-((a - 58.0) / 24.0) ** 2)
    kd = KDTree(len(W))
    for i, w in enumerate(W):
        kd.insert(w, i)
    kd.balance()
    near = [kd.find(p)[1] for p in P]
    get = lambda n: np.zeros(len(P)) if _attr_get(me, n) is None else _attr_get(me, n)[near]
    band = gs.hb_band * (0.24 + 0.76 * temple) * np.clip(1.0 + get("hc_soft"), 0.05, 3.0)
    rim = get("hc_rim") if me.attributes.get("hc_rim") else 1.0   # 中缝首尾那两头：和旁边的发际线一样往里退
    return np.maximum(band * (1.0 - np.clip(get("hc_part"), 0, 1)), band - rim) + 0.0004


def _bundle_shell(g):
    """头壳的边缘让出来：线上接了发片、正显示着的时候，过渡带里的头壳变透明，不然发束后面还是一条硬边"""
    src = guide_src(g)
    if hair_kind(src) != "base" or g.get("hgg_layer_of"):
        return
    import numpy as np
    on = [x for x in guide_forms(src) if x.get("hgg_style") == "BUNDLE" and not x.hide_viewport and fx_mods(x, "MAKER")]
    me = src.data
    if not on or not src.hgg.hb_shell:
        if me.attributes.get("hc_band"):
            me.attributes.remove(me.attributes["hc_band"])
            src.update_tag()
        return
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    M = src.matrix_world
    _attr_set(me, "hc_band", _bundle_band(src, src.hgg, co.reshape(-1, 3) @ np.array(M.to_3x3()).T + np.array(M.translation)))
    src.update_tag()


def _guide_follow(ob, src):
    """线（世界坐标的点）跟着头发走：摆姿势、挪发尾时一起动"""
    ob.parent, ob.parent_type = src, "OBJECT"
    ob.matrix_parent_inverse = src.matrix_world.inverted_safe()
    ob.location, ob.rotation_euler, ob.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)


def _guide_tilt_mesh(ob, src, lines):
    """发片朝向参考面：沿每根线一条很窄的带子，面朝表面法线。
    给 Hair Lab 的 Tilt Object 用：每个点找到的最近面就是自己这根线的带子，
    不会在打结处找到别的管子、也不会在压扁的发尾末端上下两面来回跳（那样发片会扭碎）"""
    import numpy as np
    V, F, base = [], [], 0
    for r_, _, n_, _ in lines:
        T = np.gradient(r_, axis=0)
        b = np.cross(n_, T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)) * 0.0005   # 半宽 0.5 毫米
        k = len(r_)
        V.append(np.concatenate([r_ - b, r_ + b]))
        F += [(base + i, base + i + 1, base + k + i + 1, base + k + i) for i in range(k - 1)]
        base += 2 * k
    me = bpy.data.meshes.new(ob.name + "_Tilt")
    me.from_pydata(np.concatenate(V).tolist(), [], F)
    me.update()
    if len(me.polygons) and np.dot(np.array(me.polygons[0].normal), lines[0][2][0]) < 0:
        me.flip_normals()
    to = _guide_ref(ob, "hgg_tilt")
    if to is None or to.type != "MESH":
        to = bpy.data.objects.new(me.name, me)
        ob.users_collection[0].objects.link(to)
    else:
        old, to.data = to.data, me
        if old.users == 0:
            bpy.data.meshes.remove(old)
    _guide_follow(to, src)
    to.hide_render = to.hide_select = True
    to.display_type = "WIRE"
    try:
        to.hide_set(True)
    except RuntimeError:   # 在关掉的集合里
        pass
    ob["hgg_tilt"] = to


def _guide_body(o, gs):
    b = gs.body or _body_of(o) or o.get("hc_body")
    return b if isinstance(b, bpy.types.Object) and b.type == "MESH" and _alive(b) else None


def _guide_attr(hc, name, typ, dom, key, val):
    a = hc.attributes.get(name)
    if a is not None and (a.data_type != typ or a.domain != dom):
        hc.attributes.remove(a)
        a = None
    a = a or hc.attributes.new(name, typ, dom)
    a.data.foreach_set(key, val.reshape(-1))


def build_guides(context, o, ob=None, new=False, zone=0):
    """按 o（底座 / 发尾 / 一簇）的设置取线。ob = 更新哪一份；new = 另存一份。返回 (线物体, 说明)"""
    import numpy as np
    gs = o.hgg
    zone = ob.get("hgg_zone", 0) if ob is not None else zone
    z = zone_get(o, zone) if zone else None   # 局部层
    if zone and z is None:
        return None, "%s：这块局部层已经删掉了" % o.name
    saved = _reveal(context, [o])   # 藏起来的头发 Blender 不计算：临时显示
    try:
        dg = context.evaluated_depsgraph_get()
        body = _guide_body(o, gs)
        bs = _GuideBody(body, dg) if body is not None else None
        natural = guide_natural(o) and z is None
        lines, kind, err = zone_lines(o, z, gs, dg, bs) if z else (bundle_lines if natural else fibre_lines if fibrous(o) else extract_lines)(o, gs, dg, bs)
        geo = _guide_shape(o, dg)
    finally:
        _unreveal(context, saved)
    if err or not lines:
        return None, "%s：%s" % (o.name, err or "一根线都没取到")
    lines = _guide_normals(lines)
    nmain = len(lines)
    if gs.child_count > 0 and not natural and z is None:
        lines += _guide_children(lines, gs, kind == "tube")
    if ob is None:
        name = o.name + ("_局部%d" % zone if zone else GUIDE_SUFFIX)
        if new:
            k = 2
            while bpy.data.objects.get("%s_形态%d" % (name, k)) is not None:
                k += 1
            name = "%s_形态%d" % (name, k)
    else:
        name = ob.name
    hc = bpy.data.hair_curves.new(name)
    sizes = [len(x[0]) for x in lines]
    hc.add_curves(sizes)
    P = np.concatenate([x[0] for x in lines]).astype(np.float32)
    hc.position_data.foreach_set("vector", P.reshape(-1))
    # 给后面的「蓬松度」「线条起伏」用：每点朝外的方向、每根一个随机数、沿线位置 0→1、线长、沿发流的共用位置
    arc = [np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x[0], axis=0), axis=1))]) for x in lines]
    f32 = lambda seq: np.concatenate([np.asarray(x, np.float32) for x in seq])
    rng = np.random.default_rng(gs.seed + 101)
    up = f32([x[2] for x in lines])
    _guide_attr(hc, "hg_up", "FLOAT_VECTOR", "POINT", "vector", up)
    _guide_attr(hc, "hg_cid", "FLOAT", "POINT", "value", f32([np.full(n, rng.random()) for n in sizes]))
    _guide_attr(hc, "hg_t", "FLOAT", "POINT", "value", f32([np.linspace(0.0, 1.0, n) for n in sizes]))
    _guide_attr(hc, "hg_len", "FLOAT", "POINT", "value", f32([np.full(len(s), s[-1]) for s in arc]))
    _guide_attr(hc, "hg_s", "FLOAT", "POINT", "value", f32([s if x[3] is None else x[3] for x, s in zip(lines, arc)]))
    _guide_attr(hc, "radius", "FLOAT", "POINT", "value", np.full(len(P), 1.0, np.float32) if gs.hairlab else
                f32([gs.radius * np.linspace(1.7, 0.4, n) for n in sizes]))   # 清楚的细线：发根粗、发梢细，一眼看出方向
    if gs.hairlab:   # 和 Hair Lab 自带的输入线一样：折线、每根点数一样、半径 1
        hc.set_types(type="POLY")
        # 每个点的法线直接给出（自由模式）：发片按它摆朝向，不用去找最近的表面（打结处管子挨得近会找错面 → 发片扭碎）
        _guide_attr(hc, "custom_normal", "FLOAT_VECTOR", "POINT", "vector", up)
        _guide_attr(hc, "tilt", "FLOAT", "POINT", "value", np.zeros(len(P), np.float32))
        _guide_attr(hc, "normal_mode", "INT8", "CURVE", "value", np.full(len(sizes), 2, np.int8))
    if body is not None:
        hc.surface = body
        if bs.ok and bs.uvname:
            hc.surface_uv_map = bs.uvname
            _guide_attr(hc, "surface_uv_coordinate", "FLOAT2", "CURVE", "vector",
                        np.array([x[1] or (0.0, 0.0) for x in lines], np.float32))
    if ob is None:
        ob = bpy.data.objects.new(name, hc)
        col = bpy.data.collections.get(GUIDE_COL) or bpy.data.collections.new(GUIDE_COL)
        if col not in context.scene.collection.children_recursive:
            context.scene.collection.children.link(col)
        col.objects.link(ob)
    else:
        old = ob.data
        for x in [ob] + guide_layers(ob):   # 加的层：用同一份线
            x.data = hc
        if old.users == 0:
            bpy.data.hair_curves.remove(old)
    ob["hg_guides_of"] = o
    for x in [ob] + guide_layers(ob):
        _guide_follow(x, o)
        x["hg_guides_of"] = o
        x.update_tag()
    if gs.hairlab:
        _guide_tilt_mesh(ob, o, lines)
    ob["hgg_segments"], ob["hgg_spacing"], ob["hgg_kind"] = max(sizes) - 1, float(gs.spacing), kind
    if zone:
        ob["hgg_zone"] = zone
    ob["hgg_style"] = "ZONE" if zone else "BUNDLE" if natural else "EVEN"
    ob["hgg_auto_seg"], ob["hgg_sig"], ob["hgg_geo"] = bool(gs.auto_seg), _zone_sig(z) if z else _guide_sig(gs, natural), geo
    ob["hgg_settings"] = {k: ("ID:" + v.name if isinstance(v, bpy.types.ID) else v) for k, v in _guide_values(gs) if v is not None}
    ll = np.array([s[-1] for s in arc[:nmain]])
    ob["hgg_len_stats"] = [float(ll.min()), float(np.median(ll)), float(ll.max())]
    _GUIDE_STALE.discard(ob.name)
    for x in [ob] + guide_layers(ob):
        _maker_setup(x)
        _guide_render(x, gs.hairlab)
        _guide_colour(x, not gs.hairlab)
    return ob, "%s：%d 根线%s" % (ob.name, len(lines), "（主线 %d + 副线 %d）" % (nmain, len(lines) - nmain) if len(lines) > nmain else "")


def _guide_colour(x, on):
    """看线的时候：发根蓝、发梢橙；转成 Hair Lab 以后去掉，不挡它自己的材质"""
    m = bpy.data.materials.get("HC_GuideLine")
    if not on:
        if m is not None and m.name in x.data.materials:
            x.data.materials.clear()
        return
    if m is None:
        m = bpy.data.materials.new("HC_GuideLine")
        m.diffuse_color = (1.0, 0.45, 0.08, 1.0)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        at, ramp, em, out = (nt.nodes.new(t) for t in ("ShaderNodeAttribute", "ShaderNodeValToRGB", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
        at.attribute_name = "hg_t"
        ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (0.02, 0.18, 0.9, 1), (1.0, 0.28, 0.02, 1)
        nt.links.new(at.outputs["Fac"], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], em.inputs[0])
        nt.links.new(em.outputs[0], out.inputs[0])
    if m.name not in x.data.materials:
        x.data.materials.clear()
        x.data.materials.append(m)


def _guide_render(x, thick=True):
    _bundle_shell(x)
    _guide_no_giant(x, thick)


def _guide_no_giant(x, thick):
    """Hair Lab 格式的线半径是 1（1 米粗）：还没接发片就渲染会卡死、满屏都是，先不渲染"""
    if x.hide_viewport:
        return
    x.hide_render = bool(thick and not fx_mods(x, "MAKER") and x.data.attributes.get("custom_normal"))


def _guide_values(gs):
    return [(p.identifier, getattr(gs, p.identifier)) for p in gs.bl_rna.properties if p.identifier not in ("rna_type", "name")]


def guide_natural(o):
    """这块是不是用“自然成束”取线：只有底座有（发尾、一簇一直是均匀铺）"""
    return hair_kind(o) == "base" and o.hgg.style == "BUNDLE"


def _guide_sig(gs, natural):
    """这组设置的“指纹”：取线时记在线物体上，面板拿来比 —— 改了设置还没更新就提醒。用不上的设置不算"""
    return ";".join("%s=%r" % (k, v.name if isinstance(v, bpy.types.ID) else round(v, 6) if isinstance(v, float) else v)
                    for k, v in _guide_values(gs)
                    if k != "hb_shell" and (natural or k != "style" and not k.startswith("hb_")))


def _guide_shape(o, dg):
    """这块头发现在的形状和发流（自己的坐标，挪动不算变）→ 一串数；头发改过、线还是旧的，靠它认出来。
    排好序再取样：Blender 每次算出来的点的先后不一定一样"""
    import numpy as np
    ev = o.evaluated_get(dg)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        return []
    try:
        uv = me.attributes.get("UVMap") or me.uv_layers.active
        if uv is None or not len(me.loops):
            return []
        P, U, L = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops) * 2, np.float32), np.empty(len(me.loops), np.int32)
        me.vertices.foreach_get("co", P)
        uv.data.foreach_get("vector" if hasattr(uv.data[0], "vector") else "uv", U)
        me.loops.foreach_get("vertex_index", L)
        U = U.reshape(-1, 2).astype(float)
        a = 2.0 * np.pi * U[:, 0]
        key = np.sort(P.reshape(-1, 3)[L] @ (1.0, 1.7, 2.3) + 0.03 * np.cos(a) + 0.05 * np.sin(a) + 0.17 * U[:, 1])
        return key[np.linspace(0, len(key) - 1, 1000).astype(int)].tolist()
    finally:
        ev.to_mesh_clear()


def _guide_same(a, b):
    return len(a) == len(b) and all(abs(x - y) < 2e-5 for x, y in zip(a, b))


_GUIDE_STALE = set()   # 头发改过、线还没更新的线物体名字


def guide_stale(ob):
    """线是不是旧的：返回原因，"" = 是新的"""
    src = guide_src(ob)
    if src is None or "hgg_sig" not in ob:
        return ""
    z = zone_get(src, ob.get("hgg_zone", 0))
    if ob["hgg_sig"] != (_zone_sig(z) if z else "") if ob.get("hgg_zone") else ob["hgg_sig"] != _guide_sig(src.hgg, guide_natural(src)):
        return "设置改了，线还是旧的"
    return "头发改过了，线还是旧的" if ob.name in _GUIDE_STALE else ""


# ---- 设置：按物体分开；多选、左右对称的另一组一起改 ----
_GUIDE_SYNC = [False]


def _guide_prop(kind, key, **kw):
    def upd(self, context):
        if _GUIDE_SYNC[0] or context is None:
            return
        if key == "hb_shell":
            for g in guide_forms(self.id_data):
                _bundle_shell(g)
        _GUIDE_SYNC[0] = True
        try:
            for o in {p for p in guide_pieces(context)}:
                if o != self.id_data and getattr(o.hgg, key) != getattr(self, key):
                    setattr(o.hgg, key, getattr(self, key))
        finally:
            _GUIDE_SYNC[0] = False
    return getattr(bpy.props, kind)(update=upd, **kw)


class HC_GuideSettings(bpy.types.PropertyGroup):
    spacing: _guide_prop("FloatProperty", "spacing", name="线间距 Spacing", default=0.004, min=0.0005, max=0.1, unit="LENGTH",
                description="疏密：发根处每隔多远一根线，越小越密")
    min_gap: _guide_prop("FloatProperty", "min_gap", name="最小距离 Min Distance", default=0.5, min=0.05, max=1.0,
                subtype="FACTOR", description="线和线靠到 线间距×这个比例 就停下（不汇集、不粘连）。越大越早停、越稀")
    stub_ratio: _guide_prop("FloatProperty", "stub_ratio", name="去掉短线 Remove Stubs", default=0.35, min=0.0, max=1.0,
                   subtype="FACTOR", description="线挤在一起被停掉时，如果它比旁边的线短很多（不到 这个比例 × 旁边线长），"
                                                 "整根去掉，免得留下突兀的短线头。0 = 不去")
    fill_gaps: _guide_prop("BoolProperty", "fill_gaps", name="稀处补线 Fill Gaps", default=True,
                  description="线散开、中间空出来时，从旁边补一根新线，保持疏密均匀")
    angle_root: _guide_prop("FloatProperty", "angle_root", name="朝向·发根 Angle Root", default=0.0, min=-89.0, max=89.0,
                   description="线条相对发流方向偏转多少度（发根处）")
    angle_tip: _guide_prop("FloatProperty", "angle_tip", name="朝向·末端 Angle Tip", default=0.0, min=-89.0, max=89.0,
                  description="线条相对发流方向偏转多少度（末端），中间平滑过渡")
    follow_twist: _guide_prop("FloatProperty", "follow_twist", name="跟随拧转 Follow Twist", default=0.0, min=0.0, max=1.0,
                     subtype="FACTOR", description="发尾：线条跟着发尾的“发丝拧转”绕管子转多少。"
                     "0 = 不绕，每根线一直在截面同一侧（末端不会绕到底面）；1 = 完全跟着拧")
    flat_tip: _guide_prop("FloatProperty", "flat_tip", name="末端摊平 Flatten Tip", default=1.0, min=0.0, max=1.0,
                 subtype="FACTOR", description="发尾末端压扁的地方：整圈线摊开成一片扇形（不再上下两层绕边包着，每根线都完整）。0 = 关")
    flat_from: _guide_prop("FloatProperty", "flat_from", name="扁到多少开始 Flat From", default=0.6, min=0.1, max=1.0,
                  subtype="FACTOR", description="截面 厚/宽 小于这个值就算压扁了（圆管约 0.8）")
    full_lines: _guide_prop("BoolProperty", "full_lines", name="完整长线 Full Length", default=True,
                   description="发尾：每根线都从发尾根部长到末端，中途不补线、不停（疏密只由“线间距”在根部决定）")
    tip_var: _guide_prop("FloatProperty", "tip_var", name="末端长短 Tip Variation", default=0.35, min=0.0, max=1.0, subtype="FACTOR",
                description="发尾 / 刘海等单片：末端长短起伏（层次）的强度。最短那根比最长的短 约 末端长短 × 长短范围（按整根长度算），"
                "比如 1 × 0.5 = 最短的少一半。0 = 不剪（各根长度只因管子弯曲内外圈略有不同）。改完要重新提取")
    tip_range: _guide_prop("FloatProperty", "tip_range", name="长短范围 Tip Range", default=0.25, min=0.0, max=1.0, subtype="FACTOR",
                  description="发尾 / 刘海等单片：末端长短起伏 最多 能剪掉整根的多少（再乘 末端长短）。改完要重新提取")
    hairlab: _guide_prop("BoolProperty", "hairlab", name="Hair Lab 格式 Hair Lab Format", default=False,
                description="输出成和 Hair Lab 自带输入线一样的格式：折线、每根点数一样（=最少点数）、半径 1（视图里像海胆，接上它的节点才正常）。"
                "平时关着，看到的是清楚的细线")
    flip: _guide_prop("BoolProperty", "flip", name="反转方向 Flip", default=False,
             description="发根和发梢对调（默认发根在发际线 / 发尾根部）")
    v_start: _guide_prop("FloatProperty", "v_start", name="起点 Start", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                description="从发流的哪里开始（0 = 发际线 / 发尾根部）")
    v_end: _guide_prop("FloatProperty", "v_end", name="终点 End", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
              description="到发流的哪里结束（1 = 汇合点 / 发尾末端）。发尾：只改长度，不改根数和发根位置。改完要重新提取")
    trim_caps: _guide_prop("BoolProperty", "trim_caps", name="去掉发尾收口 Trim Tail Caps", default=True,
                  description="发尾两头的圆头收口不铺线")
    jitter: _guide_prop("FloatProperty", "jitter", name="发根错开 Jitter", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
               description="发根位置随机错开一点（0 = 均匀排列）")
    seed: _guide_prop("IntProperty", "seed", name="随机种子 Seed", default=0, min=0)
    offset: _guide_prop("FloatProperty", "offset", name="离表面 Offset", default=0.0, min=-0.02, max=0.05, unit="LENGTH",
               description="线条沿表面法线往外抬多少")
    smooth: _guide_prop("IntProperty", "smooth", name="平滑 Smooth", default=20, min=0, max=500,
               description="把线上的小折角抹平")
    max_bend: _guide_prop("FloatProperty", "max_bend", name="末端最大拐角 Max Bend", default=25.0, min=1.0, max=180.0,
                 description="线的最后一段每 3mm 拐弯超过这个角度（表面收尖的地方），就在那里截掉")
    auto_seg: _guide_prop("BoolProperty", "auto_seg", name="按物体分段 Match Object Segments", default=True,
                 description="每根线的分段数跟着这块物体（底座 / 发尾）沿发流的分段走：线长 ÷ 物体一段的长度。"
                             "接了 Hair Lab 发片后，Grid Count 自动设成同样的段数（后加的发片也会自动设）")
    seg_mult: _guide_prop("FloatProperty", "seg_mult", name="分段倍数 Segment Multiplier", default=1.0, min=0.1, max=8.0,
                 description="在物体分段的基础上再加密 / 减少（2 = 每段再分两段）")
    child_count: _guide_prop("IntProperty", "child_count", name="副线 Child Lines", default=0, min=0, max=10,
                    description="每根线旁边再长几根副线。和 Hair Children 不同：副线每一段都沿着表面偏移，"
                                "弯曲、打结处也贴着走，发片不会扭碎")
    child_spread: _guide_prop("FloatProperty", "child_spread", name="散开 Spread", default=0.6, min=0.0, max=3.0,
                     description="副线离主线多远（× 线间距），沿表面左右")
    child_lift: _guide_prop("FloatProperty", "child_lift", name="抬起 Lift", default=0.003, min=0.0, max=0.05, unit="LENGTH",
                   description="副线离表面最多抬起多高（每根随机），做出上下层次；发根处不抬")
    child_clump: _guide_prop("FloatProperty", "child_clump", name="聚拢 Clump", default=0.3, min=-1.0, max=1.0,
                    description="往发梢副线向主线靠拢（正）或散开（负）")
    child_wave: _guide_prop("FloatProperty", "child_wave", name="波动 Wave", default=0.4, min=0.0, max=3.0,
                   description="副线沿长度左右、上下轻轻起伏的幅度（× 线间距），不那么呆板")
    child_wave_len: _guide_prop("FloatProperty", "child_wave_len", name="波长 Wave Length", default=0.08, min=0.005, max=1.0,
                       unit="LENGTH", description="起伏一个来回多长")
    points: _guide_prop("IntProperty", "points", name="每根点数 Points", default=51, min=4, max=500,
               description="Hair Lab 格式：每根线固定这么多点；否则是最少点数")
    pt_spacing: _guide_prop("FloatProperty", "pt_spacing", name="点间距 Point Spacing", default=0.005, min=0.0, unit="LENGTH",
                   description="每隔多远一个点（长的线自动多分点）；0 = 每根都用最少点数")
    min_len: _guide_prop("FloatProperty", "min_len", name="最短 Min Length", default=0.01, min=0.0, unit="LENGTH",
                description="比这短的线不要")
    radius: _guide_prop("FloatProperty", "radius", name="线粗 Radius", default=0.0004, min=0.0, unit="LENGTH")
    root_snap: _guide_prop("BoolProperty", "root_snap", name="发根贴头皮 Root to Scalp", default=True,
                  description="第一个点吸到身体表面上，往后平滑过渡（只对底座；发尾根部本来就插在头里，不动）")
    snap_dist: _guide_prop("FloatProperty", "snap_dist", name="吸附范围 Snap Range", default=0.01, min=0.0, unit="LENGTH",
                  description="发根离头皮在这个距离以内才吸过去")
    body: bpy.props.PointerProperty(name="身体 Body", type=bpy.types.Object,
                                    poll=lambda s, o: o.type == "MESH",
                                    description="留空 = 用这块头发自己记的身体")
    # 底座的取线方式
    style: _guide_prop("EnumProperty", "style", name="取线方式 Style", default="BUNDLE", items=[
        ("BUNDLE", "自然成束 Natural", "发根在发际线附近前后错开、几根聚成一束、上下叠压：接 Hair Lab 后不会是死的一整块"),
        ("EVEN", "均匀铺满 Even", "线和线等距、互不交叉：适合拿去自己再加工")])
    hb_gap: _guide_prop("FloatProperty", "hb_gap", name="线间距 Spacing", default=0.002, min=0.0005, max=0.02, unit="LENGTH", precision=4,
               description="平均每隔多远一根线，越小越密")
    hb_size: _guide_prop("IntProperty", "hb_size", name="每束几根 Lines per Bundle", default=4, min=1, max=12,
                description="几根线聚成一束（每束会多一两根、少一两根）")
    hb_clump: _guide_prop("FloatProperty", "hb_clump", name="聚拢 Clumping", default=0.7, min=0.0, max=0.95, subtype="FACTOR",
                 description="一束里的线往中间收多紧。越大束和束之间的缝越明显")
    hb_band: _guide_prop("FloatProperty", "hb_band", name="过渡带宽 Hairline Band", default=0.04, min=0.0, max=0.1, unit="LENGTH", precision=3,
                description="太阳穴、鬓角那里发根前后错开的范围有多宽；额头正中、后颈自动窄一些，中缝不错开。"
                            "局部想更宽 / 更窄：在“2 调整”里用“涂虚实”")
    hb_stagger: _guide_prop("FloatProperty", "hb_stagger", name="前后错开 Stagger", default=1.0, min=0.0, max=1.5, subtype="FACTOR",
                   description="发根参差的程度（0 = 都从发际线上齐齐开始）")
    hb_lift: _guide_prop("FloatProperty", "hb_lift", name="上下叠压 Overlap Height", default=0.0025, min=0.0, max=0.02, unit="LENGTH", precision=4,
                description="靠前长出来的线抬高多少，压在后面的上面。0 = 都贴着头壳")
    hb_wander: _guide_prop("FloatProperty", "hb_wander", name="轻微摆动 Wander", default=0.0015, min=0.0, max=0.02, unit="LENGTH", precision=4,
                  description="每根线左右轻轻摆一点，不死板")
    hb_shell: _guide_prop("BoolProperty", "hb_shell", name="头壳边缘让开 Fade Shell Edge", default=True,
                 description="接上 Hair Lab 发片后，过渡带里的头壳变透明，发束之间能看到皮肤")


def _guide_can(o):
    """能取线的：自己的底座、发尾、一簇；别处做的带 UV 的单片网格也行（身体、生成的发片不算）"""
    if o is None or o.type not in ("MESH", "CURVE"):
        return False
    if _is_hair(o):
        return True
    return (o.type == "MESH" and hair_kind(o) is None and bool(o.data.uv_layers) and o.find_armature() is None
            and not o.name.endswith("_Tilt") and o not in {x.get("hc_body") for x in bpy.data.objects})


def _guide_owner(o):
    if o is None:
        return None
    o = guide_src(o) or o
    return o if _guide_can(o) else None


def guide_piece(context):
    """面板现在对着哪块（选中它的线也算）"""
    return _guide_owner(context.active_object)


def guide_pieces(context):
    """选中的几块，连同左右对称的另一边"""
    objs = list(context.selected_objects)
    if context.active_object is not None and context.active_object not in objs:
        objs.append(context.active_object)
    own = [x for x in map(_guide_owner, objs) if x is not None]
    return _with_twins(dict.fromkeys(own))


# ---- 线上的效果（几何节点） ----
WAVE_GN, VOLUME_GN, COLLIDE_GN = "HG_GuideWave_v1", "HG_CardVolume_v3", "HG_CardCollide_v3"
LAYER_GN, HIDE_GN = "HG_GuideLayer_v1", "HG_CardMaskHide_v3"


def _fx_have(name):
    """文件里已经有的节点组；以前搭到一半出错留下的空壳不算"""
    t = bpy.data.node_groups.get(name)
    if t is None or any(n.type == "GROUP_OUTPUT" and n.inputs[0].is_linked for n in t.nodes):
        return t
    t.name = name + "_broken"
    return None


def _fx_out(n):
    """按数据类型只有一个输出能用：5.1 里别的藏着，5.3 里只剩这一个，所以不能按编号拿"""
    return next(o for o in n.outputs if o.enabled)


def _fx_tools(N, L):
    """搭节点用的几个小工具"""
    def node(typ, **kw):
        n = N.new(typ)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def fill(n, vals):
        for i, x in vals:
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            elif x is not None:
                L.new(x, n.inputs[i])

    def math_(op, a, b=None):
        n = node("ShaderNodeMath", operation=op)
        fill(n, ((0, a), (1, b)))
        return n.outputs[0]

    def vmath(op, a, b=None, scale=None):
        n = node("ShaderNodeVectorMath", operation=op)
        fill(n, ((0, a), (1, b), (3, scale)))
        return n.outputs["Value"] if op == "DOT_PRODUCT" else n.outputs["Vector"]

    def attr(name, dt):
        n = node("GeometryNodeInputNamedAttribute", data_type=dt)
        n.inputs["Name"].default_value = name
        return n
    return node, math_, vmath, attr


def _fx_sock(tree, name, typ, default=None, mn=None, mx=None, desc=""):
    s = tree.interface.new_socket(name, in_out="INPUT", socket_type=typ)
    if default is not None:
        s.default_value = default
    if mn is not None:
        s.min_value = mn
    if mx is not None:
        s.max_value = mx
    if desc:
        s.description = desc
    return s


def get_collide_tree():
    """发片 / 毛发碰到身体（耳朵、后颈、发际线）时：
    1. 穿进去或贴得太近的点沿身体表面法线推出来（离表面 = 间隙）；
    2. 离表面不远、翘起来的点往表面压回去一些（贴合）；
    3. 推的量在每片发片上抹匀，不会起折；最后再保底推一次，保证不穿"""
    t = _fx_have(COLLIDE_GN)
    if t:
        return t
    t = bpy.data.node_groups.new(COLLIDE_GN, "GeometryNodeTree")
    I = t.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _fx_sock(t, "身体 Body", "NodeSocketObject", desc="碰撞的身体（耳朵、脖子都在里面）")
    _fx_sock(t, "其他碰撞物 Extra Collider", "NodeSocketObject", desc="可选：另外要避开的物体")
    _fx_sock(t, "间隙 Gap", "NodeSocketFloat", 0.0008, 0.0, 0.05, "发片离身体表面至少多远")
    _fx_sock(t, "贴合 Conform", "NodeSocketFloat", 0.6, 0.0, 1.0, "离表面不远却翘起来的部分，往表面压回去多少")
    _fx_sock(t, "贴合范围 Conform Range", "NodeSocketFloat", 0.008, 0.0, 0.1, "离表面这个距离以内才压（远处的发量不动）")
    _fx_sock(t, "平滑 Smooth", "NodeSocketInt", 6, 0, 100, "推、压的量在发片上抹匀几次（越大越不起折）")
    _fx_sock(t, "影响范围 Reach", "NodeSocketFloat", 0.0, 0.0, 0.5,
            "离碰撞物多远以内的发片才会被动（0 = 不限）")
    for s in t.interface.items_tree:
        if getattr(s, "socket_type", "") == "NodeSocketFloat" and s.name in ("间隙 Gap", "贴合范围 Conform Range", "影响范围 Reach"):
            try:
                s.subtype = "DISTANCE"
            except (TypeError, AttributeError):
                pass
    N, L = t.nodes, t.links
    node, math, vmath, attr = _fx_tools(N, L)
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    # 碰撞物 = 身体 + 其他（取的是变形后的样子，和看到的一致）
    oi = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    L.new(gi.outputs["身体 Body"], oi.inputs["Object"])
    oi2 = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    L.new(gi.outputs["其他碰撞物 Extra Collider"], oi2.inputs["Object"])
    join = node("GeometryNodeJoinGeometry")
    L.new(oi2.outputs["Geometry"], join.inputs[0])
    L.new(oi.outputs["Geometry"], join.inputs[0])
    real = node("GeometryNodeRealizeInstances")
    L.new(join.outputs[0], real.inputs[0])
    col = real.outputs[0]

    def nearest(field):
        n = node("GeometryNodeSampleNearestSurface", data_type="FLOAT_VECTOR")
        L.new(col, n.inputs["Mesh"])
        L.new(field, n.inputs["Value"])
        return n.outputs["Value"]

    def push_terms():
        pos = node("GeometryNodeInputPosition").outputs[0]
        q = nearest(node("GeometryNodeInputPosition").outputs[0])
        nn = vmath("NORMALIZE", nearest(node("GeometryNodeInputNormal").outputs[0]))
        diff = vmath("SUBTRACT", pos, q)
        d = vmath("DOT_PRODUCT", diff, nn)
        # 影响范围：离碰撞物远的点权重 0（0 = 不限）
        dist = node("ShaderNodeVectorMath", operation="LENGTH")
        L.new(diff, dist.inputs[0])
        reach = gi.outputs["影响范围 Reach"]
        mrw = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L.new(dist.outputs["Value"], mrw.inputs[0])
        L.new(math("MULTIPLY", reach, 0.5), mrw.inputs[1])
        L.new(reach, mrw.inputs[2])
        mrw.inputs[3].default_value = 1.0
        mrw.inputs[4].default_value = 0.0
        unl = math("LESS_THAN", reach, 1e-6)          # 0 = 不限
        wgt = math("MAXIMUM", mrw.outputs[0], unl)
        return nn, d, wgt

    # 1+2：推出 + 贴合
    nn, d, wg = push_terms()
    gap = gi.outputs["间隙 Gap"]
    out = math("MAXIMUM", math("SUBTRACT", gap, d), 0.0)          # 穿进去 / 太近：推出来多少
    over = math("MAXIMUM", math("SUBTRACT", d, gap), 0.0)         # 离开表面多少
    mr = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    L.new(over, mr.inputs[0])
    mr.inputs[1].default_value = 0.0
    L.new(gi.outputs["贴合范围 Conform Range"], mr.inputs[2])
    mr.inputs[3].default_value = 1.0
    mr.inputs[4].default_value = 0.0
    pull = math("MULTIPLY", math("MULTIPLY", over, gi.outputs["贴合 Conform"]), mr.outputs[0])
    amt = math("MULTIPLY", math("SUBTRACT", out, pull), wg)
    move = vmath("SCALE", nn, scale=amt)
    st = node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
    L.new(gi.outputs["Geometry"], st.inputs["Geometry"])
    st.inputs["Name"].default_value = "_hgg_move"
    L.new(move, st.inputs["Value"])
    na = node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    na.inputs["Name"].default_value = "_hgg_move"
    blur = node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    L.new(na.outputs["Attribute"], blur.inputs["Value"])
    L.new(gi.outputs["平滑 Smooth"], blur.inputs["Iterations"])
    sp = node("GeometryNodeSetPosition")
    L.new(st.outputs["Geometry"], sp.inputs["Geometry"])
    L.new(blur.outputs[0], sp.inputs["Offset"])
    # 3：抹匀后再保底推一次（保证一点都不穿）
    nn2, d2, wg2 = push_terms()
    out2 = math("MULTIPLY", math("MAXIMUM", math("SUBTRACT", gap, d2), 0.0), wg2)
    sp2 = node("GeometryNodeSetPosition")
    L.new(sp.outputs["Geometry"], sp2.inputs["Geometry"])
    L.new(vmath("SCALE", nn2, scale=out2), sp2.inputs["Offset"])
    rm = node("GeometryNodeRemoveAttribute")
    L.new(sp2.outputs["Geometry"], rm.inputs["Geometry"])
    rm.inputs["Name"].default_value = "_hgg_move"
    L.new(rm.outputs[0], go.inputs[0])
    return t


def get_volume_tree():
    """发片生成之后再调蓬松：每片沿“朝外方向”（发流线带过来的 hg_up）抬起，
    每片随机不同高度 + 沿长度起伏，发根贴着不动。不改发片朝向"""
    t = _fx_have(VOLUME_GN)
    if t:
        return t
    t = bpy.data.node_groups.new(VOLUME_GN, "GeometryNodeTree")
    I = t.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _fx_sock(t, "蓬松 Volume", "NodeSocketFloat", 0.004, 0.0, 0.1, "发片离表面最多抬起多高")
    _fx_sock(t, "随机 Random", "NodeSocketFloat", 0.8, 0.0, 1.0, "每片抬起高度差多少（0 = 都一样高）")
    _fx_sock(t, "发根贴合长度 Root Hold Length", "NodeSocketFloat", 0.02, 0.0, 0.5,
            "从发根起这么长一段（实际长度，不按比例）慢慢抬起；短线整根都在这段里，就几乎不抬")
    _fx_sock(t, "发梢倍数 Tip Factor", "NodeSocketFloat", 1.0, 0.0, 5.0, "发梢抬起是中段的几倍（>1 发梢更蓬）")
    _fx_sock(t, "倍数参考长度 Tip Factor Length", "NodeSocketFloat", 0.12, 0.005, 1.0,
            "离发根这么远才用满「发梢倍数」（实际长度；短线用不到）")
    _fx_sock(t, "起伏 Wave", "NodeSocketFloat", 0.002, 0.0, 0.05, "沿长度上下起伏的幅度")
    _fx_sock(t, "起伏波长 Wave Length", "NodeSocketFloat", 0.05, 0.002, 1.0, "起伏一个来回多长（实际长度）")
    _fx_sock(t, "发梢贴合 Tip Hug", "NodeSocketFloat", 0.0, 0.0, 1.0, "发梢往表面收回去多少（1 = 发梢贴回表面）")
    _fx_sock(t, "发梢贴合长度 Tip Hug Length", "NodeSocketFloat", 0.03, 0.001, 0.5,
            "从发梢往回这么长一段（实际长度）慢慢贴回去")
    _fx_sock(t, "短线压低 Short Hold", "NodeSocketFloat", 0.06, 0.0, 0.5,
            "比这短的发片按长度比例少抬（短线头不会翘起来）；0 = 不管长短")
    _fx_sock(t, "随机种子 Seed", "NodeSocketInt", 0, 0, 10000)
    for it in t.interface.items_tree:
        if getattr(it, "socket_type", "") == "NodeSocketFloat" and it.name in ("蓬松 Volume", "起伏 Wave", "短线压低 Short Hold",
                                                                        "发根贴合长度 Root Hold Length", "倍数参考长度 Tip Factor Length",
                                                                        "起伏波长 Wave Length", "发梢贴合长度 Tip Hug Length"):
            try:
                it.subtype = "DISTANCE"
            except (TypeError, AttributeError):
                pass
    N, L = t.nodes, t.links
    node, math, vmath, attr = _fx_tools(N, L)
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    up = attr("hg_up", "FLOAT_VECTOR")
    cid = attr("hg_cid", "FLOAT")
    tt = attr("hg_t", "FLOAT")
    gin = lambda nm: gi.outputs[nm]
    # 每片一个随机数（同一根线上的点 cid 一样）
    rid = node("FunctionNodeFloatToInt", rounding_mode="FLOOR")
    L.new(math("MULTIPLY", cid.outputs["Attribute"], 1000003.0), rid.inputs[0])
    rv = node("FunctionNodeRandomValue", data_type="FLOAT")
    L.new(rid.outputs[0], rv.inputs["ID"])
    L.new(gin("随机种子 Seed"), rv.inputs["Seed"])
    r = _fx_out(rv)
    # 全按实际长度算：离发根 sd = t × 线长，离发梢 td = (1 - t) × 线长（短线不会因为按比例而被拉得很陡）
    ln0 = attr("hg_len", "FLOAT")
    lenv = math("ADD", math("MULTIPLY", ln0.outputs["Attribute"], ln0.outputs["Exists"]),
                math("MULTIPLY", math("SUBTRACT", 1.0, ln0.outputs["Exists"]), 0.15))
    sd = math("MULTIPLY", tt.outputs["Attribute"], lenv)
    td = math("MULTIPLY", math("SUBTRACT", 1.0, tt.outputs["Attribute"]), lenv)
    # 高度 = 蓬松 × (1 - 随机 + 随机 × r) × (1 + (发梢倍数 - 1) × min(sd / 参考长度, 1))
    k = math("ADD", math("SUBTRACT", 1.0, gin("随机 Random")), math("MULTIPLY", gin("随机 Random"), r))
    fr = math("MINIMUM", math("DIVIDE", sd, math("MAXIMUM", gin("倍数参考长度 Tip Factor Length"), 1e-4)), 1.0)
    tipm = math("ADD", 1.0, math("MULTIPLY", math("SUBTRACT", gin("发梢倍数 Tip Factor"), 1.0), fr))
    amt = math("MULTIPLY", math("MULTIPLY", gin("蓬松 Volume"), k), tipm)
    # 起伏 = 起伏 × sin(2π × (sd / 波长 + r))
    ph = math("ADD", math("DIVIDE", sd, math("MAXIMUM", gin("起伏波长 Wave Length"), 1e-4)), r)
    wav = math("MULTIPLY", gin("起伏 Wave"), math("SINE", math("MULTIPLY", ph, 6.2831853)))
    tot = math("ADD", amt, wav)
    # 发根贴合：离发根 0..长度 之间平滑抬起
    mr = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    L.new(sd, mr.inputs["Value"])
    mr.inputs["From Min"].default_value = 0.0
    L.new(math("MAXIMUM", gin("发根贴合长度 Root Hold Length"), 0.0001), mr.inputs["From Max"])
    tot = math("MULTIPLY", tot, mr.outputs["Result"])
    # 发梢贴合：离发梢 长度..0 之间平滑收回
    mt = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    L.new(td, mt.inputs["Value"])
    mt.inputs["From Min"].default_value = 0.0
    L.new(math("MAXIMUM", gin("发梢贴合长度 Tip Hug Length"), 0.0001), mt.inputs["From Max"])
    hug = math("SUBTRACT", 1.0, math("MULTIPLY", gin("发梢贴合 Tip Hug"), math("SUBTRACT", 1.0, mt.outputs["Result"])))
    tot = math("MULTIPLY", tot, hug)
    # 短线压低：线长 / 短线压低（最多 1）；没有 hg_len 就不管
    ln = attr("hg_len", "FLOAT")
    sh = math("MINIMUM", math("DIVIDE", ln.outputs["Attribute"], math("MAXIMUM", gin("短线压低 Short Hold"), 1e-6)), 1.0)
    sh = math("ADD", math("MULTIPLY", sh, ln.outputs["Exists"]), math("SUBTRACT", 1.0, ln.outputs["Exists"]))
    tot = math("MULTIPLY", tot, sh)
    tot = math("MAXIMUM", tot, 0.0)   # 只往外，不钻进去
    tot = math("MULTIPLY", tot, cid.outputs["Exists"])
    nv = node("ShaderNodeVectorMath", operation="NORMALIZE")
    L.new(up.outputs["Attribute"], nv.inputs[0])
    sc = node("ShaderNodeVectorMath", operation="SCALE")
    L.new(nv.outputs["Vector"], sc.inputs[0])
    L.new(tot, sc.inputs["Scale"])
    sp = node("GeometryNodeSetPosition")
    L.new(gi.outputs[0], sp.inputs["Geometry"])
    L.new(sc.outputs["Vector"], sp.inputs["Offset"])
    L.new(sp.outputs[0], go.inputs[0])
    return t


def get_wave_tree():
    """发流线本身的起伏：每根线沿表面左右摆（hg_up × 切线方向），也可以往外上下起伏。
    全按实际长度算（离发根 sd = hg_t × hg_len），发根一段不动，往发梢可以越摆越大。
    「成簇变化」按发根位置平滑变化：挨着的线摆得一致，像一缕缕头发一起摆，线不会互相交叉"""
    t = _fx_have(WAVE_GN)
    if t:
        return t
    t = bpy.data.node_groups.new(WAVE_GN, "GeometryNodeTree")
    I = t.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _fx_sock(t, "左右起伏 Sway", "NodeSocketFloat", 0.004, 0.0, 0.1, "沿表面左右摆动的幅度")
    _fx_sock(t, "上下起伏 Lift Wave", "NodeSocketFloat", 0.0, 0.0, 0.1, "往外（离开表面）起伏的幅度，只往外不往里钻")
    _fx_sock(t, "波长 Wave Length", "NodeSocketFloat", 0.08, 0.005, 2.0, "起伏一个来回多长（实际长度）")
    _fx_sock(t, "成簇变化 Variation", "NodeSocketFloat", 0.3, 0.0, 2.0,
            "不同位置的一簇簇线摆的节奏、幅度不一样（相邻的线仍然一致，不交叉）。0 = 整片完全同步")
    _fx_sock(t, "簇大小 Clump Size", "NodeSocketFloat", 0.08, 0.005, 1.0,
            "多大范围内的线一起摆（发根之间的实际距离）。越小越碎，太小相邻线会交叉")
    _fx_sock(t, "单根随机 Per-line Random", "NodeSocketFloat", 0.0, 0.0, 1.0,
            "每根线自己再随机错开节奏。>0 时摆幅大于线间距的地方线会交叉，一般保持 0")
    _fx_sock(t, "发根不动长度 Root Hold Length", "NodeSocketFloat", 0.03, 0.0, 0.5, "从发根起这么长一段（实际长度）慢慢开始摆")
    _fx_sock(t, "发梢加大 Tip Factor", "NodeSocketFloat", 1.5, 0.0, 5.0, "离发根远处摆幅是发根附近的几倍")
    _fx_sock(t, "加大参考长度 Tip Factor Length", "NodeSocketFloat", 0.3, 0.005, 2.0,
            "离发根这么远（实际长度）才用满「发梢加大」—— 按实际长度算，长短不同的线在同一位置摆得一样，不会挤到一起")
    _fx_sock(t, "随机种子 Seed", "NodeSocketInt", 0, 0, 10000)
    for it in t.interface.items_tree:
        if getattr(it, "socket_type", "") == "NodeSocketFloat" and it.name in (
                "左右起伏 Sway", "上下起伏 Lift Wave", "波长 Wave Length", "发根不动长度 Root Hold Length",
                "加大参考长度 Tip Factor Length", "簇大小 Clump Size"):
            try:
                it.subtype = "DISTANCE"
            except (TypeError, AttributeError):
                pass
    N, L = t.nodes, t.links
    node, math, vmath, attr = _fx_tools(N, L)
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    gin = lambda nm: gi.outputs[nm]
    up = attr("hg_up", "FLOAT_VECTOR")
    cid = attr("hg_cid", "FLOAT")
    tt = attr("hg_t", "FLOAT")
    ln0 = attr("hg_len", "FLOAT")
    # 每根线的随机数（同一根线的点 cid 一样）
    rid = node("FunctionNodeFloatToInt", rounding_mode="FLOOR")
    L.new(math("MULTIPLY", cid.outputs["Attribute"], 1000003.0), rid.inputs[0])

    def rnd(salt):
        rv = node("FunctionNodeRandomValue", data_type="FLOAT")
        L.new(rid.outputs[0], rv.inputs["ID"])
        L.new(math("ADD", gin("随机种子 Seed"), salt), rv.inputs["Seed"])
        return _fx_out(rv)
    r1 = rnd(0.0)
    lenv = math("ADD", math("MULTIPLY", ln0.outputs["Attribute"], ln0.outputs["Exists"]),
                math("MULTIPLY", math("SUBTRACT", 1.0, ln0.outputs["Exists"]), 0.15))
    sd = math("MULTIPLY", tt.outputs["Attribute"], lenv)
    # 节奏、发根不动、往发梢加大 都按 hg_s（沿发流的共用位置，同一圈的点一样）走：相邻的线在同一处摆的方向一致，
    # 不会因为一根在弯外侧、一根在内侧弧长不同而错开；旧的发流线没有 hg_s 就用到发根的弧长
    hs = attr("hg_s", "FLOAT")
    sp_ = math("ADD", math("MULTIPLY", hs.outputs["Attribute"], hs.outputs["Exists"]),
               math("MULTIPLY", sd, math("SUBTRACT", 1.0, hs.outputs["Exists"])))
    # 成簇：按发根位置取平滑噪声 —— 发根挨着的线噪声几乎一样，摆得一致、不交叉
    poc = node("GeometryNodeCurveOfPoint")
    pts = node("GeometryNodePointsOfCurve")
    L.new(poc.outputs["Curve Index"], pts.inputs["Curve Index"])
    pts.inputs["Sort Index"].default_value = 0
    fai = node("GeometryNodeFieldAtIndex", data_type="FLOAT_VECTOR", domain="POINT")
    L.new(node("GeometryNodeInputPosition").outputs[0], fai.inputs["Value"])
    L.new(pts.outputs["Point Index"], fai.inputs["Index"])
    nzt = node("ShaderNodeTexNoise", noise_dimensions="4D")
    L.new(fai.outputs[0], nzt.inputs["Vector"])
    L.new(math("MULTIPLY", gin("随机种子 Seed"), 7.31), nzt.inputs["W"])
    L.new(math("DIVIDE", 1.0, math("MAXIMUM", gin("簇大小 Clump Size"), 1e-4)), nzt.inputs["Scale"])
    nzt.inputs["Detail"].default_value = 0.0
    sep = node("FunctionNodeSeparateColor")
    L.new(nzt.outputs["Color"], sep.inputs[0])
    n1 = math("MULTIPLY", math("SUBTRACT", nzt.outputs["Factor"], 0.5), 2.0)   # 约 -1..1
    n2 = math("MULTIPLY", math("SUBTRACT", sep.outputs[1], 0.5), 2.0)
    wl = math("MAXIMUM", gin("波长 Wave Length"), 1e-4)
    # 相位 = 成簇变化 × 噪声 + 单根随机 × r1
    phs = math("ADD", math("MULTIPLY", gin("成簇变化 Variation"), n1), math("MULTIPLY", gin("单根随机 Per-line Random"), r1))
    ang = math("MULTIPLY", math("ADD", math("DIVIDE", sp_, wl), phs), 6.2831853)
    # 摆幅系数：发根一段平滑开始 × 往发梢加大 × 每根随机
    mr = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    L.new(sp_, mr.inputs["Value"])
    mr.inputs["From Min"].default_value = 0.0
    L.new(math("MAXIMUM", gin("发根不动长度 Root Hold Length"), 0.0001), mr.inputs["From Max"])
    frl = math("MINIMUM", math("DIVIDE", sp_, math("MAXIMUM", gin("加大参考长度 Tip Factor Length"), 1e-4)), 1.0)
    tipf = math("ADD", 1.0, math("MULTIPLY", math("SUBTRACT", gin("发梢加大 Tip Factor"), 1.0), frl))
    ar = math("MAXIMUM", math("ADD", 1.0, math("MULTIPLY", math("MULTIPLY", gin("成簇变化 Variation"), 0.5), n2)), 0.0)
    k = math("MULTIPLY", math("MULTIPLY", mr.outputs["Result"], tipf), ar)
    k = math("MULTIPLY", k, cid.outputs["Exists"])
    # 左右：沿表面、垂直于线的方向
    tg = node("GeometryNodeInputTangent")
    cr = node("ShaderNodeVectorMath", operation="CROSS_PRODUCT")
    L.new(up.outputs["Attribute"], cr.inputs[0])
    L.new(tg.outputs[0], cr.inputs[1])
    nz = node("ShaderNodeVectorMath", operation="NORMALIZE")
    L.new(cr.outputs["Vector"], nz.inputs[0])
    s1 = node("ShaderNodeVectorMath", operation="SCALE")
    L.new(nz.outputs["Vector"], s1.inputs[0])
    L.new(math("MULTIPLY", math("MULTIPLY", gin("左右起伏 Sway"), math("SINE", ang)), k), s1.inputs["Scale"])
    # 上下：只往外，0.5 × (1 - cos)
    nu = node("ShaderNodeVectorMath", operation="NORMALIZE")
    L.new(up.outputs["Attribute"], nu.inputs[0])
    s2 = node("ShaderNodeVectorMath", operation="SCALE")
    L.new(nu.outputs["Vector"], s2.inputs[0])
    lw = math("MULTIPLY", math("MULTIPLY", gin("上下起伏 Lift Wave"),
                                 math("MULTIPLY", math("SUBTRACT", 1.0, math("COSINE", ang)), 0.5)), k)
    L.new(lw, s2.inputs["Scale"])
    ad = node("ShaderNodeVectorMath", operation="ADD")
    L.new(s1.outputs["Vector"], ad.inputs[0])
    L.new(s2.outputs["Vector"], ad.inputs[1])
    sp = node("GeometryNodeSetPosition")
    L.new(gi.outputs[0], sp.inputs["Geometry"])
    L.new(ad.outputs["Vector"], sp.inputs["Offset"])
    L.new(sp.outputs[0], go.inputs[0])
    return t


def get_layer_tree():
    """一层 = 同一份线：整体左右错开半个线间距（填在原来两根线中间）、每根随机剪短、可以抽稀。
    剪短后重新记 hg_t / hg_len，后面的蓬松度照常按这一层自己的长度算"""
    t = _fx_have(LAYER_GN)
    if t:
        return t
    t = bpy.data.node_groups.new(LAYER_GN, "GeometryNodeTree")
    I = t.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _fx_sock(t, "长度 Length", "NodeSocketFloat", 0.7, 0.02, 1.0, "这一层的线有原来的多长")
    _fx_sock(t, "长度随机 Length Random", "NodeSocketFloat", 0.3, 0.0, 1.0, "每根长短差多少")
    _fx_sock(t, "侧移 Shift", "NodeSocketFloat", 0.00075, -0.02, 0.02, "整层沿表面左右错开多少（半个线间距 = 正好填在两根线中间）")
    _fx_sock(t, "密度 Density", "NodeSocketFloat", 1.0, 0.0, 1.0, "保留多少根（1 = 全部）")
    _fx_sock(t, "随机种子 Seed", "NodeSocketInt", 1, 0, 10000)
    for it in t.interface.items_tree:
        if getattr(it, "socket_type", "") == "NodeSocketFloat" and it.name == "侧移 Shift":
            try:
                it.subtype = "DISTANCE"
            except (TypeError, AttributeError):
                pass
    N, L = t.nodes, t.links
    node, math, vmath, attr = _fx_tools(N, L)
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    gin = lambda nm: gi.outputs[nm]
    # 抽稀
    rb = node("FunctionNodeRandomValue", data_type="BOOLEAN")
    L.new(math("SUBTRACT", 1.0, gin("密度 Density")), rb.inputs["Probability"])
    L.new(gin("随机种子 Seed"), rb.inputs["Seed"])
    dl = node("GeometryNodeDeleteGeometry", domain="CURVE")
    L.new(gi.outputs[0], dl.inputs["Geometry"])
    L.new(_fx_out(rb), dl.inputs["Selection"])
    # 侧移：沿表面（hg_up × 切线）
    up = node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    up.inputs["Name"].default_value = "hg_up"
    tg = node("GeometryNodeInputTangent")
    cr = node("ShaderNodeVectorMath", operation="CROSS_PRODUCT")
    L.new(up.outputs["Attribute"], cr.inputs[0])
    L.new(tg.outputs[0], cr.inputs[1])
    nz = node("ShaderNodeVectorMath", operation="NORMALIZE")
    L.new(cr.outputs["Vector"], nz.inputs[0])
    sc = node("ShaderNodeVectorMath", operation="SCALE")
    L.new(nz.outputs["Vector"], sc.inputs[0])
    L.new(gin("侧移 Shift"), sc.inputs["Scale"])
    sp = node("GeometryNodeSetPosition")
    L.new(dl.outputs[0], sp.inputs["Geometry"])
    L.new(sc.outputs["Vector"], sp.inputs["Offset"])
    # 剪短
    rv = node("FunctionNodeRandomValue", data_type="FLOAT")
    L.new(gin("随机种子 Seed"), rv.inputs["Seed"])
    end = math("MULTIPLY", gin("长度 Length"),
               math("SUBTRACT", 1.0, math("MULTIPLY", gin("长度随机 Length Random"), _fx_out(rv))))
    end = math("MAXIMUM", end, 0.02)
    tr = node("GeometryNodeTrimCurve", mode="FACTOR")
    L.new(sp.outputs[0], tr.inputs["Curve"])
    ends = [x for x in tr.inputs if x.name == "End" and x.enabled]
    L.new(end, ends[0])
    # 重新记沿线位置、线长
    par = node("GeometryNodeSplineParameter")
    st = node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    st.inputs["Name"].default_value = "hg_t"
    L.new(tr.outputs[0], st.inputs["Geometry"])
    L.new(par.outputs["Factor"], st.inputs["Value"])
    sl = node("GeometryNodeSplineLength")
    st2 = node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    st2.inputs["Name"].default_value = "hg_len"
    L.new(st.outputs[0], st2.inputs["Geometry"])
    L.new(sl.outputs["Length"], st2.inputs["Value"])
    L.new(st2.outputs[0], go.inputs[0])
    return t


def get_hide_tree():
    """从头中心往每个发片点看过去：中间先碰到遮罩物体（比如单独分出来的耳朵），说明这个点穿到耳朵外面了，隐去。
    贴在头皮上、耳朵后面那一层不会被删（从头中心看过去碰不到耳朵）。按面删：一个面一半以上被挡住才删"""
    t = _fx_have(HIDE_GN)
    if t:
        return t
    t = bpy.data.node_groups.new(HIDE_GN, "GeometryNodeTree")
    I = t.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _fx_sock(t, "遮罩物体 Mask Object", "NodeSocketObject", desc="比如从身体上复制分离出来的耳朵（不用渲染）")
    _fx_sock(t, "头中心 Head Center", "NodeSocketVector", None, desc="从这里往外看：被遮罩物体挡住的发片部分隐去（自动填）")
    _fx_sock(t, "容差 Tolerance", "NodeSocketFloat", 0.0012, 0.0, 0.05,
            "超出遮罩表面这么多以内的不算穿出（比防穿模的间隙稍大，贴着耳根头皮的发片才不会被误藏）")
    _fx_sock(t, "压到后面 Tuck Depth", "NodeSocketFloat", 0.001, 0.0, 0.02,
            "穿出来的点沿视线压回到遮罩表面后面多深（耳朵后面），发片不断开")
    _fx_sock(t, "删除整面 Delete Faces", "NodeSocketBool", False, desc="改成直接删掉：一个面里有点穿出就删整面")
    for s_ in t.interface.items_tree:
        if getattr(s_, "name", "") in ("容差 Tolerance", "压到后面 Tuck Depth"):
            try:
                s_.subtype = "DISTANCE"
            except (TypeError, AttributeError):
                pass
    N, L = t.nodes, t.links
    node, math, vmath, attr = _fx_tools(N, L)
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    oi = node("GeometryNodeObjectInfo", transform_space="RELATIVE")
    L.new(gi.outputs["遮罩物体 Mask Object"], oi.inputs["Object"])
    real = node("GeometryNodeRealizeInstances")
    L.new(oi.outputs["Geometry"], real.inputs[0])
    pos = node("GeometryNodeInputPosition").outputs[0]
    sub = node("ShaderNodeVectorMath", operation="SUBTRACT")
    L.new(pos, sub.inputs[0])
    L.new(gi.outputs["头中心 Head Center"], sub.inputs[1])
    ln = node("ShaderNodeVectorMath", operation="LENGTH")
    L.new(sub.outputs["Vector"], ln.inputs[0])
    nrm = node("ShaderNodeVectorMath", operation="NORMALIZE")
    L.new(sub.outputs["Vector"], nrm.inputs[0])
    rc = node("GeometryNodeRaycast")
    L.new(real.outputs[0], rc.inputs["Target Geometry"])
    L.new(gi.outputs["头中心 Head Center"], rc.inputs["Source Position"])
    L.new(nrm.outputs["Vector"], rc.inputs["Ray Direction"])
    L.new(ln.outputs["Value"], rc.inputs["Ray Length"])
    lim = node("ShaderNodeMath", operation="SUBTRACT")
    L.new(ln.outputs["Value"], lim.inputs[0])
    L.new(gi.outputs["容差 Tolerance"], lim.inputs[1])
    lt = node("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN")
    L.new(rc.outputs["Hit Distance"], lt.inputs[0])
    L.new(lim.outputs[0], lt.inputs[1])
    occ = node("FunctionNodeBooleanMath", operation="AND")
    L.new(rc.outputs["Is Hit"], occ.inputs[0])
    L.new(lt.outputs[0], occ.inputs[1])
    # 默认：穿出来的点沿视线压回到遮罩表面后面（命中点再往里“压到后面”的深度），发片不断开、只是藏到耳朵后面
    newd = node("ShaderNodeMath", operation="SUBTRACT")
    L.new(rc.outputs["Hit Distance"], newd.inputs[0])
    L.new(gi.outputs["压到后面 Tuck Depth"], newd.inputs[1])
    newd2 = node("ShaderNodeMath", operation="MAXIMUM")
    L.new(newd.outputs[0], newd2.inputs[0])
    newd2.inputs[1].default_value = 0.0
    newp = node("ShaderNodeVectorMath", operation="SCALE")
    L.new(nrm.outputs["Vector"], newp.inputs[0])
    L.new(newd2.outputs[0], newp.inputs[3])
    newp2 = node("ShaderNodeVectorMath", operation="ADD")
    L.new(newp.outputs["Vector"], newp2.inputs[0])
    L.new(gi.outputs["头中心 Head Center"], newp2.inputs[1])
    sp = node("GeometryNodeSetPosition")
    L.new(gi.outputs["Geometry"], sp.inputs["Geometry"])
    L.new(occ.outputs[0], sp.inputs["Selection"])
    L.new(newp2.outputs["Vector"], sp.inputs["Position"])
    # 可选：删掉有点穿出的整面
    st = node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    L.new(gi.outputs["Geometry"], st.inputs["Geometry"])
    st.inputs["Name"].default_value = "_hgg_occ"
    L.new(occ.outputs[0], st.inputs["Value"])
    na = node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    na.inputs["Name"].default_value = "_hgg_occ"
    fge = node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
    L.new(na.outputs["Attribute"], fge.inputs[0])
    fge.inputs[1].default_value = 0.0
    cut = node("GeometryNodeDeleteGeometry", domain="FACE")
    L.new(st.outputs["Geometry"], cut.inputs["Geometry"])
    L.new(fge.outputs[0], cut.inputs["Selection"])
    rm = node("GeometryNodeRemoveAttribute")
    L.new(cut.outputs[0], rm.inputs["Geometry"])
    rm.inputs["Name"].default_value = "_hgg_occ"
    sw = node("GeometryNodeSwitch", input_type="GEOMETRY")
    L.new(gi.outputs["删除整面 Delete Faces"], sw.inputs[0])
    L.new(sp.outputs["Geometry"], sw.inputs[1])
    L.new(rm.outputs[0], sw.inputs[2])
    L.new(sw.outputs[0], go.inputs[0])
    return t


# 种类: (名字, 修改器上的名字, 节点组名（旧版也算）, 建节点组, 图标, 说明)；顺序 = 修改器的先后
GUIDE_FX = {
    "WAVE": ("线条起伏 Line Wave", "线条起伏 Line Wave", (WAVE_GN,), get_wave_tree, "MOD_WAVE",
             "线本身沿表面左右摆、往外起伏，发片跟着走"),
    "MAKER": ("Hair Lab 发片 Card Maker", "Hair Lab", ("N_HairCard Maker",), None, "OUTLINER_OB_CURVES",
              "把 Hair Lab 的发片节点接到线上，段数和朝向自动设好"),
    "VOLUME": ("蓬松度 Volume", "蓬松度 Volume", (VOLUME_GN, "HG_CardVolume_v1", "HG_CardVolume_v2"), get_volume_tree,
               "FORCE_TURBULENCE", "发片一片片离开表面、高低不一"),
    "COLLIDE": ("防穿模 Collision", "防穿模 Collision", (COLLIDE_GN, "HG_CardCollide_v1", "HG_CardCollide_v2"), get_collide_tree,
                "MOD_PHYSICS", "穿进身体的推出来、翘起的压回去，再抹平"),
    "HIDE": ("遮罩 Mask", "遮罩", (HIDE_GN, "HG_CardMaskHide_v2"), get_hide_tree, "MOD_MASK",
             "穿出遮罩物体（比如单独分出来的耳朵）的发片压到它后面。先多选上遮罩物体再点"),
}


def fx_kind(m):
    if m.type != "NODES" or m.node_group is None:
        return None
    n = m.node_group.name
    if n.startswith(LAYER_GN):
        return "LAYER"
    return next((k for k, v in GUIDE_FX.items() if n.startswith(v[2])), None)


def fx_mods(o, kind):
    return [m for m in o.modifiers if fx_kind(m) == kind]


def _fx_sort(o):
    """顺序总是对的：层 → 线条起伏 → 发片（和你自己加的别的修改器）→ 蓬松度 → 防穿模 → 遮罩"""
    rank = {"LAYER": 0, "WAVE": 1, "VOLUME": 3, "COLLIDE": 4, "HIDE": 5}
    want = [m.name for m in sorted(o.modifiers, key=lambda m: rank.get(fx_kind(m), 2))]
    for i, n in enumerate(want):
        j = o.modifiers.find(n)
        if j != i:
            o.modifiers.move(j, i)


def _fx_new(o, kind):
    m = o.modifiers.new(GUIDE_FX[kind][1], "NODES")
    m.node_group = GUIDE_FX[kind][3]()
    reset_inputs(m)
    return m


def _mod_values(m):
    """修改器上每个输入的值（按名字）"""
    out = {}
    for n in socket_ids(m.node_group):
        try:
            out[n] = mod_input(m, n)
        except (KeyError, AttributeError, TypeError):
            pass
    return out


def _mod_fill(m, vals):
    names = socket_ids(m.node_group)
    for n, v in vals.items():
        if n in names and v is not None:
            try:
                mod_input(m, n, tuple(v) if hasattr(v, "to_tuple") or type(v).__name__ == "IDPropertyArray" else v)
            except (TypeError, ValueError, AttributeError):
                pass


def _mods_copy(src, dst):
    """把一份线上的修改器（发片、蓬松度、防穿模…）连参数抄到另一份；层不抄"""
    for m in src.modifiers:
        if m.type != "NODES" or m.node_group is None or fx_kind(m) == "LAYER":
            continue
        n = dst.modifiers.new(m.name, "NODES")
        n.node_group = m.node_group
        _mod_fill(n, _mod_values(m))
        n.show_viewport, n.show_render = m.show_viewport, m.show_render


def _fx_upgrade(o):
    """旧版节点组换成新版，参数按名字照搬；早就不用的顶点组遮罩去掉"""
    for m in list(o.modifiers):
        k = fx_kind(m)
        if m.type == "NODES" and m.node_group and m.node_group.name.startswith("HG_CardMaskHide_v1") \
                or k == "COLLIDE" and _mod_values(m).get("遮罩 Mask"):
            o.modifiers.remove(m)
        elif k in GUIDE_FX and k != "MAKER" and m.node_group.name.split(".")[0] != GUIDE_FX[k][2][0]:
            vals = _mod_values(m)
            if k == "HIDE":
                vals.pop("容差 Tolerance", None)   # 新版默认不一样
            m.node_group = GUIDE_FX[k][3]()
            reset_inputs(m)
            _mod_fill(m, vals)


def _guide_centre(o):
    """头中心（遮罩从这里往外看）：头上底座的正中间；没有底座就用身体上离得最近的一圈"""
    src = guide_src(o)
    b = src if hair_kind(src) == "base" else main_base(src) or base_of_tube(src) if src is not None else None
    b = b or next((x for x in bpy.data.objects if hair_kind(x) == "base" and x.users_collection), None)
    b = b or src or o
    c = sum((b.matrix_world @ Vector(p) for p in b.bound_box), Vector()) / 8.0
    return o.matrix_world.inverted_safe() @ c


def _maker_group():
    return next((g for g in bpy.data.node_groups if g.name.startswith("N_HairCard Maker")), None)


def _maker_setup(o, mods=None):
    """Hair Lab 发片：Grid Count = 线的段数；Tilt Object = 发尾、单片用沿线的朝向带子，底座用身体"""
    mods = fx_mods(o, "MAKER") if mods is None else mods
    g = guide_main(o)
    src = guide_src(o)
    if not mods or src is None or not len(o.data.curves):
        return 0
    if g.get("hgg_auto_seg", True) and g.get("hgg_segments"):
        grid = int(g["hgg_segments"])
    else:   # 关了按物体分段：约每 1 厘米一段
        grid = math.ceil((g.get("hgg_len_stats") or (0, 0, 0.3))[2] / 0.01)
    tilt = _guide_body(src, src.hgg) if g.get("hgg_kind") == "converge" else _guide_ref(g, "hgg_tilt")
    for m in mods:
        _mod_fill(m, {"Grid Count": min(max(grid, 4), 500), "Tilt Object": tilt or src, "Tilt With Factor": 0.0})
    o["hgg_maker_seen"] = sorted({m.name for m in fx_mods(o, "MAKER")})
    o.update_tag()
    return len(mods)


def _guide_outward(o):
    """旧版取的单片线：每根的“朝外方向”如果大多朝着身体，就整根翻过来（新取的不会）。返回翻了几根"""
    import numpy as np
    src = guide_src(o)
    if src is None or o.get("hgg_layer_of") or (o.get("hgg_kind") or ("sheet" if hair_kind(src) == "card" else "")) != "sheet":
        return 0
    at = o.data.attributes.get("hg_up")
    body = _guide_body(src, src.hgg) or o.data.surface
    if at is None or body is None or not len(o.data.curves):
        return 0
    bs = _GuideBody(body, bpy.context.evaluated_depsgraph_get())
    if not bs.ok:
        return 0
    n = len(o.data.points)
    P, U = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
    o.data.position_data.foreach_get("vector", P)
    at.data.foreach_get("vector", U)
    M = np.array(o.matrix_world)
    P, U = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], U.reshape(-1, 3)
    sign = np.ones((n, 1), np.float32)
    a = k = 0
    for c in o.data.curves:
        b = a + len(c.points)
        pick = np.linspace(a, b - 1, min(b - a, 9)).astype(int)
        if sum(float(bs.nearest(P[i])[1] @ M[:3, :3] @ U[i]) for i in pick) < 0:
            sign[a:b] = -1.0
            k += 1
        a = b
    if k:
        at.data.foreach_set("vector", (U * sign).reshape(-1))
        cn = o.data.attributes.get("custom_normal")
        if cn is not None and cn.domain == "POINT":
            cn.data.foreach_get("vector", P := np.empty(n * 3, np.float32))
            cn.data.foreach_set("vector", (P.reshape(-1, 3) * sign).reshape(-1))
        for x in [o] + guide_layers(o):
            x.update_tag()
    return k


def guide_upgrade():
    """打开文件时：旧插件做的线接过来（名字 → 物体，节点组换新版，朝里的翻正）"""
    for o in list(bpy.data.objects):
        if o.type != "CURVES" or not o.get("hg_guides_of"):
            continue
        for k in ("hg_guides_of", "hgg_layer_of", "hgg_tilt"):
            v = _guide_ref(o, k)
            if v is not None and isinstance(o.get(k), str):
                o[k] = v
        _fx_upgrade(o)
        try:
            _guide_outward(o)
        except (RuntimeError, AttributeError, TypeError) as e:
            print("HG Hair Cards: guides", o.name, e)


def guide_drop(ob):
    """删掉一份线（连同它的层、朝向带子）"""
    ob.hide_viewport = True
    _bundle_shell(ob)   # 头壳边缘恢复
    for x in guide_layers(ob) + [_guide_ref(ob, "hgg_tilt"), ob]:
        if x is not None and _alive(x):
            d = x.data
            bpy.data.objects.remove(x)
            if d.users == 0:
                (bpy.data.meshes if isinstance(d, bpy.types.Mesh) else bpy.data.hair_curves).remove(d)


# ---- 头发改了 → 提醒 / 自动更新；后接的 Hair Lab 发片自动设好 ----
_guide_dirty = set()
_GUIDE_BUSY = [False]


@persistent
def _guide_depsgraph(scene, depsgraph):
    if _undo_busy[0] or _REVEAL[0] or _GUIDE_BUSY[0] or not bpy.data.hair_curves:
        return
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.Object) and u.is_updated_geometry:
            _guide_dirty.add(u.id.original.name)
    if _guide_dirty and not bpy.app.timers.is_registered(_guide_tick):
        bpy.app.timers.register(_guide_tick, first_interval=0.5)


def guide_check(names=None):
    """比一比形状：返回这次发现变旧的线"""
    out = []
    dg = bpy.context.evaluated_depsgraph_get()
    shape = {}
    for g in bpy.data.objects:
        src = guide_src(g)
        if src is None or g.get("hgg_layer_of") or not g.get("hgg_geo") or names is not None and src.name not in names \
                or not src.visible_get():
            continue
        if src.name not in shape:
            shape[src.name] = _guide_shape(src, dg)
        if not _guide_same(shape[src.name], g["hgg_geo"]):
            _GUIDE_STALE.add(g.name)
            out.append(g)
        else:
            _GUIDE_STALE.discard(g.name)
    return out


def _guide_tick():
    if _undo_busy[0] or _brush is not None or _adjust is not None or bpy.context.mode != "OBJECT":
        return 0.5   # 还在雕 / 拖：等停下来
    names = set(_guide_dirty)
    _guide_dirty.clear()
    _GUIDE_BUSY[0] = True
    try:
        for n in names:   # 刚接上的 Hair Lab 发片：设一次，之后手动改的不再动
            o = bpy.data.objects.get(n)
            if guide_src(o) is not None:
                seen = o.get("hgg_maker_seen", [])
                new = [m for m in fx_mods(o, "MAKER") if m.name not in seen]
                if new:
                    if not guide_ready(o):   # 直接从资产库拖上来的：格式也转好
                        p = guide_src(o)
                        p.hgg.hairlab = True
                        build_guides(bpy.context, p, guide_main(o))
                    _maker_setup(o, new)
                    _fx_sort(o)
                    _guide_render(o)
        old = guide_check(names)
        if old and S(bpy.context).guide_live:
            for g in old:
                if not g.hide_viewport and not g.hide_get():   # 藏起来的形态是留着对比的，不动
                    build_guides(bpy.context, guide_src(g), g)
            bpy.context.view_layer.update()
            bpy.ops.ed.undo_push(message="Update Hair Guides")
        elif old:
            for a in (a for w in bpy.context.window_manager.windows for a in w.screen.areas if a.type == "VIEW_3D"):
                a.tag_redraw()
    except (AttributeError, RuntimeError, ReferenceError, KeyError) as e:
        print("HG Hair Cards: guides", e)
    finally:
        _GUIDE_BUSY[0] = False
    return None


# ---- 局部层 Local Layers：在头壳上涂一块范围，这一块有自己的走向和弧度，只排线，压在底层上面 ----
# 范围、梳过的走向记在底座的点上：hz<编号>（0~1）、hzd<编号>（方向，长度 = 梳了几成；没梳过 = 跟着底层的发流）
# 设置在底座的 hc_zones 里；线是一个单独的发流线物体（hgg_zone = 编号），接 Hair Lab、加效果都和主线一样
def _zone_changed(self, context):
    b = self.id_data
    if _GUIDE_SYNC[0] or not _alive(b):
        return
    t = zone_get(twin_of(b), self.uid)
    if t is not None:   # 左右对称的另一组一起改
        _GUIDE_SYNC[0] = True
        try:
            for k in ZONE_KEYS:
                if getattr(t, k) != getattr(self, k):
                    setattr(t, k, getattr(self, k))
        finally:
            _GUIDE_SYNC[0] = False


def _zf(name, default, lo, hi, desc, **kw):
    return bpy.props.FloatProperty(name=name, default=default, min=lo, max=hi, description=desc, update=_zone_changed, **kw)


class HC_Zone(bpy.types.PropertyGroup):
    """底座上的一块局部层"""
    uid: bpy.props.IntProperty()
    angle: _zf("整体转向 Turn", 0.0, -180.0, 180.0, "这一块的线相对底层发流整体转多少度（左右两边自动对称）")
    bend: _zf("弧度 Curve", 0.0, -120.0, 120.0, "从发根到发梢一路弯过去多少度：0 = 不另外弯，正负 = 往两边弯")
    smooth: _zf("流线顺滑 Smoothness", 0.4, 0.0, 1.0, "把走向抹顺：越大线条越圆、越流畅", subtype="FACTOR")
    root: _zf("发根往前 Root Extend", 0.0, 0.0, 0.1, "发根从范围的边上再往前延长多少", unit="LENGTH", precision=3)
    join: _zf("尾端接回底层 Blend Out", 0.04, 0.0, 0.3, "线出了范围以后再顺着底层的发流走多远，慢慢贴回去。0 = 到边就停", unit="LENGTH", precision=3)
    lift: _zf("层高 Layer Height", 0.004, 0.0, 0.03, "这一层比底层高多少，压在上面", unit="LENGTH", precision=4)
    gap: _zf("线间距 Spacing", 0.002, 0.0005, 0.02, "每隔多远一根线，越小越密", unit="LENGTH", precision=4)
    stagger: _zf("前后错开 Stagger", 0.5, 0.0, 1.0, "两头参差的程度（0 = 齐齐从范围边上开始）", subtype="FACTOR")
    clump: _zf("聚拢 Clumping", 0.5, 0.0, 0.95, "几根几根往一起收", subtype="FACTOR")
    size: bpy.props.IntProperty(name="每束几根 Lines per Bundle", default=4, min=1, max=12, update=_zone_changed)
    wander: _zf("轻微摆动 Wander", 0.001, 0.0, 0.02, "每根左右轻轻摆一点", unit="LENGTH", precision=4)
    seed: bpy.props.IntProperty(name="随机种子 Seed", default=0, min=0, update=_zone_changed)


ZONE_KEYS = ("angle", "bend", "smooth", "root", "join", "lift", "gap", "stagger", "clump", "size", "wander", "seed")


def zone_get(b, uid):
    return next((z for z in b.hc_zones if z.uid == uid), None) if b is not None and hair_kind(b) == "base" else None


def zone_lines_of(b, uid):
    """这一块局部层的线物体"""
    return next((x for x in guide_all(b) if x.get("hgg_zone") == uid and not x.get("hgg_layer_of")), None)


def _zone_sig(z):
    return ";".join("%s=%r" % (k, round(v, 6) if isinstance(v, float) else v) for k, v in ((k, getattr(z, k)) for k in ZONE_KEYS))


def zone_grab(b):
    """换网格之前：把范围和走向记下来"""
    import numpy as np
    me, M = b.data, np.array(b.matrix_world)
    keep = [(n + str(z.uid), d) for z in b.hc_zones for n, d in (("hz", 1), ("hzd", 3)) if me.attributes.get(n + str(z.uid))]
    if not keep:
        return None
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], {n: (d, _attr_get(me, n, d)) for n, d in keep}


def zone_put(b, kept):
    """换网格之后：按位置搬到新的点上"""
    if kept is None:
        return
    import numpy as np
    from mathutils.kdtree import KDTree
    P, A = kept
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    M = b.matrix_world
    near = [kd.find_n(M @ v.co, 3) for v in b.data.vertices]
    W = np.array([[1.0 / (d + 1e-5) for _, _, d in r] for r in near])
    W /= W.sum(1, keepdims=True)
    I = np.array([[i for _, i, _ in r] for r in near])
    far = np.array([r[0][2] for r in near]) > 0.02
    for n, (d, a) in A.items():
        v = np.einsum("ij,ij->i", a[I], W) if d == 1 else np.einsum("ijk,ij->ik", a[I], W)
        v[far] = 0.0
        _attr_set(b.data, n, v, d)


class ZoneGroom(Groom):
    """涂一块局部层：范围、走向。形状不动，用的是雕底座的同一套工具"""

    def __init__(self, base, bvh, uid):
        self.uid = uid
        super().__init__(base, bvh)
        import numpy as np
        me, n = base.data, len(self.co)
        a, d = _attr_get(me, "hz%d" % uid), _attr_get(me, "hzd%d" % uid, 3)
        self.area = np.zeros(n) if a is None else a
        self.way = np.zeros((n, 3)) if d is None else d @ self.R.T
        self.under = self.flow_field()
        self.seen = None   # 算好的提示；刷过就重算

    def flow_field(self):
        """底层发流的方向：每个点一个（沿着同一缕往发梢）"""
        import numpy as np
        a, b, c = self.tri.T
        w = lambda x: (x + 0.5) % 1.0 - 0.5
        e1, e2 = self.co[b] - self.co[a], self.co[c] - self.co[a]
        u1, u2, v1, v2 = w(self.u[b] - self.u[a]), w(self.u[c] - self.u[a]), self.v[b] - self.v[a], self.v[c] - self.v[a]
        det = u1 * v2 - u2 * v1
        det = np.where(np.abs(det) > 1e-14, det, np.inf)
        D = (e2 * u1[:, None] - e1 * u2[:, None]) / det[:, None]
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
        out = np.zeros_like(self.co)
        for k in (a, b, c):
            np.add.at(out, k, D)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)

    def snapshot(self):
        return self.area.copy(), self.way.copy()

    def restore(self, s):
        self.area, self.way, self.seen = s[0].copy(), s[1].copy(), None
        self.write(True)

    def write(self, final=False, flow=False):
        me = self.base.data
        _attr_set(me, "hz%d" % self.uid, self.area)
        _attr_set(me, "hzd%d" % self.uid, self.way @ self.Ri.T, 3)
        if final:
            self.base.update_tag()

    def dab(self, mode, p, d, n, r, k, inv=False, w=None):
        import numpy as np
        p, d, n = np.array(p), np.array(d), np.array(n)
        w = self.weight(p, r, n)
        self.seen = None
        if mode == "AREA":
            hard = np.clip(w * 3.0, 0.0, 1.0)   # 涂范围：笔刷里大部分直接涂满，边上一点点过渡
            self.area = np.maximum(self.area, hard) if not inv else np.minimum(self.area, 1.0 - hard)
        elif mode == "WAY":
            t = d - self.ref * (self.ref @ d)[:, None]
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
            f = np.clip(w * (0.35 + 0.65 * k), 0.0, 1.0)[:, None]
            self.way = self.way * (1.0 - f) + t * f
        elif mode == "UNWAY":
            self.way *= 1.0 - np.clip(w * (0.35 + 0.65 * k), 0.0, 1.0)[:, None]
        else:   # 抹顺
            f = 0.7 * w
            self.area += (self.nmean(self.area) - self.area) * f * 0.5
            full = zone_blend(self.under, self.way)
            full += (self.nmean(full) - full) * f[:, None]
            m = f[:, None] > 1e-3
            keep = np.maximum(np.linalg.norm(self.way, axis=1, keepdims=True), 0.6 * f[:, None])
            self.way = np.where(m, full / (np.linalg.norm(full, axis=1, keepdims=True) + 1e-12) * keep, self.way)

    def show(self):
        """提示：(范围的面, 走向的小线段)"""
        import numpy as np
        if self.seen is not None:
            return self.seen
        z = zone_get(self.base, self.uid)
        P = self.co + self.sculpt + self.ref * 0.007
        on = self.area[self.tri].mean(1) > 0.45
        T = self.tri[on]
        ids = np.unique(T)
        D = zone_dirs(P, self.ref, self.under, self.way, self.v, self.area, self.E, z, _zone_mid(self.base))[ids] if z else self.under[ids]
        self.seen = P[T].reshape(-1, 3), np.stack([P[ids] - D * 0.0025, P[ids] + D * 0.0025], 1).reshape(-1, 3)
        return self.seen


def zone_blend(under, way):
    """梳过几成就听几成，剩下的跟着底层"""
    import numpy as np
    c = np.clip(np.linalg.norm(way, axis=1, keepdims=True), 0.0, 1.0)
    return under * (1.0 - c) + way


def _zone_mid(b):
    """左右的正中间（身体的中线）：(中线上一点, 朝左的方向)"""
    import numpy as np
    o = b.get("hc_body")
    M = (o if _alive(o) else b).matrix_world
    return np.array(M.translation), np.array(M.to_3x3().normalized().col[0])


def zone_dirs(P, N, under, way, v, area, E, z, mid):
    """这一块每个点最后的走向：底层发流 → 梳过的 → 抹顺 → 整体转向 + 弧度；出了范围慢慢变回底层"""
    import numpy as np
    D = zone_blend(under, way)
    n = len(P)
    a_, b_ = E[:, 0], E[:, 1]
    deg = np.maximum(np.bincount(a_, minlength=n) + np.bincount(b_, minlength=n), 1)
    mean = lambda x: (np.bincount(a_, x[b_], n) + np.bincount(b_, x[a_], n)) / deg
    step = float(np.median(np.linalg.norm(P[a_] - P[b_], axis=1)))
    turns = lambda reach: int(min((reach / max(step, 1e-4)) ** 2, 160))   # 抹多宽（米）→ 抹几遍，和网格多密无关
    for _ in range(turns(z.smooth * 0.05)):
        D = 0.4 * D + 0.6 * np.stack([mean(D[:, k]) for k in range(3)], 1)
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
    on = area > 0.5
    soft = area.astype(float)
    for _ in range(turns(0.006 + z.smooth * 0.02)):
        soft = 0.4 * soft + 0.6 * mean(soft)
    if (z.angle or z.bend) and on.any():
        x = (P - mid[0]) @ mid[1]
        side = np.ones(len(P)) if (np.abs(x[on]) < 0.004).any() else np.where(x < 0, -1.0, 1.0)   # 跨过正中的一块：整块一个方向
        lo, hi = np.percentile(v[on], (3, 97))
        t = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        a = np.radians(z.angle + z.bend * (t - 0.5)) * side
        D = D * np.cos(a)[:, None] + np.cross(N, D) * np.sin(a)[:, None]
    f = np.clip(np.where(on, 0.5, 0.0) * 0.4 + soft * 1.1, 0.0, 1.0)[:, None]
    D = D * f + under * (1.0 - f)
    D -= N * (D * N).sum(1, keepdims=True)
    return D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)


def zone_lines(o, z, gs, dg, body):
    """在一块局部层里排线。返回的格式和 extract_lines 一样"""
    import numpy as np
    ev = o.evaluated_get(dg)   # 看到的壳面；范围和走向跟着细分插值好了
    me = ev.to_mesh()
    try:
        area = _attr_get(me, "hz%d" % z.uid)
        if area is None or not (area > 0.5).any():
            return None, "sheet", "还没涂范围"
        M = np.array(o.matrix_world)
        n = len(me.vertices)
        P, N = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", P)
        me.vertex_normals.foreach_get("vector", N)
        P, N = P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], N.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        way = _attr_get(me, "hzd%d" % z.uid, 3)
        way = np.zeros((n, 3)) if way is None else way @ M[:3, :3].T
        v = _attr_get(me, "hc_flow_v")
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3)
        E = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", E)
        E = E.reshape(-1, 2)
    finally:
        ev.to_mesh_clear()
    if body is not None and body.ok:   # 法线朝外
        h = [body.nearest(P[i]) for i in range(0, n, max(n // 50, 1))]
        if sum(float(np.asarray(x[1]) @ N[i]) for x, i in zip(h, range(0, n, max(n // 50, 1))) if x is not None) < 0:
            N = -N
    sf = _GuideSurf(o, dg, body, "base")
    under = np.zeros((n, 3))
    lv = np.linalg.norm(sf.dPdv, axis=1, keepdims=True)
    for k in range(3):
        np.add.at(under, sf.TV[:, k], sf.dPdv / (lv + 1e-12))
    under /= np.linalg.norm(under, axis=1, keepdims=True) + 1e-12
    D = zone_dirs(P, N, under, way, v, area, E, z, _zone_mid(o))
    tree = BVHTree.FromPolygons([Vector(p) for p in P], tri.tolist(), all_triangles=True)
    h = 0.003

    def sample(X):
        """一批点 → 壳面上最近的点、法线、走向、范围、发流位置"""
        Q, T = np.empty_like(X), np.zeros(len(X), int)
        for i, x in enumerate(X):
            q, _, t, _ = tree.find_nearest(Vector(x))
            Q[i], T[i] = q, t
        tv = tri[T]
        a, b, c = P[tv[:, 0]], P[tv[:, 1]], P[tv[:, 2]]
        e0, e1, e2 = b - a, c - a, Q - a
        d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
        d20, d21 = (e2 * e0).sum(1), (e2 * e1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
        y, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        W = np.clip(np.stack([1 - y - w, y, w], 1), 0, 1)
        W /= W.sum(1, keepdims=True)
        mix = lambda A: (A[tv] * W[..., None]).sum(1) if A.ndim == 2 else (A[tv] * W).sum(1)
        nn, dd = mix(N), mix(D)
        return Q, nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12), \
            dd / (np.linalg.norm(dd, axis=1, keepdims=True) + 1e-12), mix(area), mix(v)

    def walk(X, sign, extra):
        """一批线一起往前（sign = 1）/ 往后走：出了范围再走 extra 米；到头、绕不动就停"""
        k = len(X)
        out = [[] for _ in range(k)]
        live, left = np.arange(k), np.full(k, float(extra))
        Q, _, d, _, _ = sample(X)
        pd = d * sign
        for _ in range(140):
            if not len(live):
                break
            half, _, dm, _, _ = sample(Q + pd * h * 0.5)   # 先探半步，再按半路的方向走：弯的地方不会往外飘
            dm = dm * sign
            goal = Q + dm * h
            q, _, d, ar, vv = sample(goal)
            st = np.linalg.norm(q - Q, axis=1)
            inside = ar > 0.5
            left[live] -= np.where(inside, 0.0, h)
            off = np.linalg.norm(q - goal, axis=1) > 0.3 * h   # 走出了头壳的边：停，不沿着发际线滑
            ok = (st > 0.35 * h) & ~off & (left[live] >= 0) & (vv < 0.965) & ((dm * pd).sum(1) > 0.2)
            for i in np.nonzero(ok)[0]:
                out[live[i]].append(q[i])
            live, Q, pd = live[ok], q[ok], (d * sign)[ok]
        return out
    # 种子：按面积随机撒，一批批试；离已经有的线不到一个线间距的不要
    rng = np.random.default_rng(z.seed * 131 + z.uid)
    am = area[tri].mean(1)
    size = 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1) * (am > 0.5)
    prob = size / size.sum()
    cell, taken, L = z.gap, {}, []
    key = lambda p: (int(p[0] // cell), int(p[1] // cell), int(p[2] // cell))

    def busy(p):
        a, b, c = key(p)
        for i in (a - 1, a, a + 1):
            for j in (b - 1, b, b + 1):
                for k in (c - 1, c, c + 1):
                    for q in taken.get((i, j, k), ()):
                        if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2 < cell * cell * 0.72:
                            return True
        return False
    for turn in range(40):
        t = rng.choice(len(tri), 160, p=prob)
        r = rng.dirichlet((1, 1, 1), 160)
        X = [x for x in (P[tri[t]] * r[..., None]).sum(1) if not busy(x)]
        if len(X) < 4 and turn > 3 or len(L) > 4000:
            break
        if not X:
            continue
        X = np.array(X)
        back, fwd = walk(X, -1.0, z.root), walk(X, 1.0, z.join)
        for x, b_, f_ in zip(X, back, fwd):
            if busy(x):
                continue
            line = np.array(b_[::-1] + [x] + f_)
            if len(line) < 6:
                continue
            L.append(line)
            for a, b in zip(line, line[1:]):   # 两点之间补一个：格子里不漏
                for q in (a, (a + b) / 2):
                    taken.setdefault(key(q), []).append(tuple(q))
    if not L:
        return None, "sheet", "这一块太小，一根线都没排下"
    # 几根几根往一起收：每束挑一根当中心，别的往它身上靠
    m = len(L)
    mids = np.array([x[len(x) // 2] for x in L])
    cen = rng.choice(m, max(m // max(z.size, 1), 1), replace=False)
    own = cen[np.argmin(np.linalg.norm(mids[:, None] - mids[cen][None], axis=2), axis=1)]
    out = []
    lmax = max(np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in L)
    seg = max(sf.seg_len / max(gs.seg_mult, 0.01), 0.001) if gs.auto_seg and sf.seg_len > 0 else 0.0
    npt = min(max(int(round(lmax / seg)) + 1, 8), 200) if seg else int(gs.points)
    smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    # 从发际线上长出来的：和主线一样，在过渡带里前后错开
    rim = sf.along(np.linspace(0.0, 1.0, 400, endpoint=False), 0.004)[0]
    first = np.array([x[0] for x in L])
    at_rim = np.concatenate([np.linalg.norm(first[k:k + 500, None] - rim[None], axis=2).min(1) for k in range(0, m, 500)]) < 0.006
    band = _bundle_band(o, gs, first) * at_rim
    group = rng.random(m)
    for i, x in enumerate(L):
        full = np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        cut = z.stagger * min(0.35 * full, 0.035)
        a = rng.random() ** 1.5 * cut if not at_rim[i] else min(z.stagger * 1.8 * band[i] * (0.55 * group[own[i]] + 0.45 * rng.random()), 0.5 * full)
        b = full - rng.random() ** 1.5 * cut * 1.4
        if b - a < 0.012:
            continue
        d = np.linspace(a, b, npt)
        q = np.stack([np.interp(d, s, x[:, k]) for k in range(3)], 1)
        d = d - a
        ln = b - a
        if own[i] != i and z.clump > 0:
            c = L[own[i]]
            dd = np.linalg.norm(q[:, None] - c[None], axis=2)
            j = dd.argmin(1)
            near = c[j]
            edge = np.clip(1.0 - dd.min(1) / (z.gap * (z.size + 2)), 0.0, 1.0)   # 离远了就不拉
            q = q + (near - q) * (z.clump * edge * smooth(d / 0.03) * (1.0 - 0.4 * smooth((d - 0.05) / 0.08)))[:, None]
        for _ in range(4):
            q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
        q, nn, _, _, _ = sample(q)
        T = np.gradient(q, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        ends = smooth(d / 0.02) * smooth((ln - d) / 0.03)
        sway = z.wander * (0.6 * np.sin(d * 24.0 + own[i] * 2.1) + 0.4 * np.sin(d * 43.0 + i * 1.7)) * ends
        q = q + np.cross(nn, T) * sway[:, None] + nn * (0.0006 + z.lift * (0.7 + 0.3 * rng.random()) * ends)[:, None]
        uv = None
        if body is not None and body.ok:
            hit = body.nearest(q[0])
            if hit is not None:
                g = q[0] - hit[0]
                if gs.root_snap and np.linalg.norm(g) <= 0.004:   # 从发际线上长出来的：发根贴头皮
                    q = q - g[None] * np.clip(1.0 - d / 0.015, 0.0, 1.0)[:, None] ** 2
                uv = hit[2]
        out.append((q, uv, nn, d))
    return (out, "sheet", None) if out else (None, "sheet", "线都太短")


class HC_OT_zone(bpy.types.Operator):
    """局部层：新建、选中、排线、删除、清掉梳过的走向。左右对称的另一组一起"""
    bl_idname = "hc.zone"
    bl_label = "局部层 Local Layer"
    bl_options = {"REGISTER", "UNDO"}
    uid: bpy.props.IntProperty(options={"SKIP_SAVE"})
    action: bpy.props.EnumProperty(items=[("NEW", "新建 New", ""), ("PICK", "选中 Select", ""), ("BUILD", "排线 Update", ""),
                                          ("DELETE", "删除 Delete", ""), ("UNWAY", "清掉梳过的走向 Clear Combing", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _brush is None and _pen_tool is None and hair_kind(_focus(context)) == "base"

    def execute(self, context):
        b = _focus(context)
        both = _with_twins([b])
        if self.action == "NEW":
            uid = max([z.uid for x in both for z in x.hc_zones], default=0) + 1
            for x in both:
                z = x.hc_zones.add()
                z.uid, z.name = uid, "局部 %d" % uid
                x.hc_zone_act = uid
            if context.area is not None:   # 建好直接进画笔
                bpy.ops.hc.zone_paint("INVOKE_DEFAULT")
            return {"FINISHED"}
        for x in both:
            z = zone_get(x, self.uid)
            if z is None:
                continue
            if self.action == "PICK":
                x.hc_zone_act = self.uid
            elif self.action == "UNWAY":
                at = x.data.attributes.get("hzd%d" % self.uid)
                if at is not None:
                    x.data.attributes.remove(at)
                    zone_build(context, x, self.uid)
            elif self.action == "BUILD":
                g, msg = zone_build(context, x, self.uid)
                self.report({"INFO"} if g else {"WARNING"}, msg)
            elif self.action == "DELETE":
                g = zone_lines_of(x, self.uid)
                if g is not None:
                    guide_drop(g)
                for n in ("hz", "hzd"):
                    at = x.data.attributes.get(n + str(self.uid))
                    if at is not None:
                        x.data.attributes.remove(at)
                x.hc_zones.remove(next(i for i, q in enumerate(x.hc_zones) if q.uid == self.uid))
                x.hc_zone_act = x.hc_zones[-1].uid if len(x.hc_zones) else 0
        return {"FINISHED"}


def zone_build(context, b, uid):
    """（重新）排一块局部层的线。第一次排的时候，主线上接好的 Hair Lab 和效果照抄过来"""
    old = zone_lines_of(b, uid)
    was, _GUIDE_BUSY[0] = _GUIDE_BUSY[0], True
    try:
        g, msg = build_guides(context, b, old, zone=uid)
        if g is None and old is not None:   # 范围擦光了：线也没有了
            guide_drop(old)
        if g is not None and old is None:
            main = guide_of(b)
            if main is not None:
                _mods_copy(main, g)
                _maker_setup(g)
                _guide_render(g)
    finally:
        _GUIDE_BUSY[0] = was
    return g, msg


def flow_even(b):
    """涂发际线会把网格拉歪、挤密：里面的点沿着头皮摊匀。头形、雕刻、局部层的范围都按位置搬过去，发际线不动"""
    import numpy as np
    g = groom_of(b)
    me, old = b.data, g.co.copy()
    inner = np.ones(len(old), bool)
    inner[g.loop] = False
    X, up = old.copy(), g.ref.copy()
    for k in range(60):
        d = g.nmean(X) - X
        d -= up * (d * up).sum(1, keepdims=True)
        X += 0.5 * d * inner[:, None]
        if k % 6 == 5:   # 贴回头皮
            for i in np.nonzero(inner)[0]:
                q, n = _pen_snap(g.bvh, Vector(X[i]), Vector(up[i]), 0.02)
                X[i], up[i] = q, n
    if np.linalg.norm(X - old, axis=1).max() < 0.0005:
        return
    # 每个点到了新位置，它带的数据换成原来那个位置上的
    tree = BVHTree.FromPolygons([Vector(p) for p in old], g.tri.tolist(), all_triangles=True)
    hit = [tree.find_nearest(Vector(p)) for p in X]
    tv = g.tri[[h[2] for h in hit]]
    q = np.array([tuple(h[0]) for h in hit])
    a, e0, e1 = old[tv[:, 0]], old[tv[:, 1]] - old[tv[:, 0]], old[tv[:, 2]] - old[tv[:, 0]]
    d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    d20, d21 = ((q - a) * e0).sum(1), ((q - a) * e1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    y, z = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    W = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1)
    W /= W.sum(1, keepdims=True)
    mix = lambda A: np.einsum("ijk,ij->ik", A[tv], W) if A.ndim == 2 else (A[tv] * W).sum(1)
    for n in ("hc_part", "hc_rim", "hc_band"):
        if me.attributes.get(n):
            _attr_set(me, n, mix(_attr_get(me, n)))
    if me.attributes.get("hc_dir"):
        _attr_set(me, "hc_dir", mix(_attr_get(me, "hc_dir", 3)), 3)
    for zz in b.hc_zones:
        for n, d in (("hz", 1), ("hzd", 3)):
            if me.attributes.get(n + str(zz.uid)):
                _attr_set(me, n + str(zz.uid), mix(_attr_get(me, n + str(zz.uid), d)), d)
    push = mix(g.co - g.rest)   # 从“还原”的样子推了多少
    g.par, g.sculpt, g.du, g.soft, g.thick = (mix(x) for x in (g.par, g.sculpt, g.du, g.soft, g.thick))
    keep = ~inner
    X[keep], push[keep] = old[keep], (g.co - g.rest)[keep]
    g.co, g.rest, g.moved = X, X - push, True
    g.write(final=True, flow=False)


def flow_reset(context, b, keep=False):
    """按现在的发际线把这组底座的发流从头排一遍；keep = 手梳过的留着"""
    flow_even(b)
    if not keep and b.data.attributes.get("hc_du"):
        _attr_set(b.data, "hc_du", _attr_get(b.data, "hc_du") * 0.0)
    refresh_flow(b)
    b.update_tag()


class HC_OT_flow_reset(bpy.types.Operator):
    """按现在的发际线，把发流从头重新排一遍；已经取过的发流线、局部层一起更新。涂完发际线再点，不会自己变"""
    bl_idname = "hc.flow_reset"
    bl_label = "重排发流 Reset Flow"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _pen_tool is None and hair_kind(_focus(context)) == "base"

    def execute(self, context):
        if isinstance(_brush, HC_OT_groom):   # 正开着笔刷：在工具里做，能用工具的撤回
            _brush.reflow(context)
            return {"FINISHED"}
        if _brush is not None:
            return {"CANCELLED"}
        n = 0
        both = _with_twins([_focus(context)])
        with _TwinHold():
            for b in both:
                flow_reset(context, b, S(context).flow_keep)
        _mark_partings()
        context.view_layer.update()
        n = flow_lines_update(context, both)
        self.report({"INFO"}, "发流重新排好了" + ("，更新了 %d 份线" % n if n else ""))
        return {"FINISHED"}


def flow_lines_update(context, bases):
    """这几个底座上正显示着的发流线、局部层：按新的发流重取"""
    n = 0
    was, _GUIDE_BUSY[0] = _GUIDE_BUSY[0], True
    try:
        for b in bases:
            for g in guide_all(b):
                if not g.get("hgg_layer_of") and not g.hide_viewport and not g.hide_get():
                    n += build_guides(context, b, g)[0] is not None
    finally:
        _GUIDE_BUSY[0] = was
    return n


class HC_OT_zone_paint(_GroomTool, bpy.types.Operator):
    """在头壳上涂这一块局部层的范围、梳它的走向；结束时自动排好线"""
    bl_idname = "hc.zone_paint"
    bl_label = "画范围和走向 Paint Layer"
    bl_options = {"REGISTER", "UNDO"}
    MODES, SIGNED, PROP = ZONE_MODES, ZONE_SIGNED, "zone_mode"
    HELP = ("局部层：左键刷 ｜ 1 涂范围 2 梳走向 3 还原走向 4 抹顺 ｜ X 切换加 / 减（按住 Shift 临时反过来）｜ Ctrl 抹顺 ｜ "
            "[ ] 笔刷大小 ｜ Ctrl+Z 撤回，加 Shift 重做 ｜ 中键 转视角 ｜ Esc、右键、回车 结束并排线")

    def data(self, b):
        return ZoneGroom(b, build_body_bvh(b["hc_body"], bpy.context), self.uid)

    def ready(self, b, t):
        self.uid = b.hc_zone_act
        if zone_get(b, self.uid) is None:
            self.report({"WARNING"}, "先新建一块局部层 Add a local layer first")
            return False
        if t is not None and zone_get(t, self.uid) is None:   # 后来才有的另一边
            z = t.hc_zones.add()
            z.uid, z.name = self.uid, zone_get(b, self.uid).name
            t.hc_zone_act = self.uid
        return True

    def overlay(self, lines, st):
        import numpy as np
        for g in dict.fromkeys((self.G, self.twin or self.G)):
            tris, ticks = g.show()
            if len(tris):
                lines("TRIS", tris, (0.2, 0.6, 1.0, 0.28))
                lines("LINES", ticks, (1.0, 1.0, 1.0, 0.75))

    def reflow(self, context):
        pass

    def finish(self, context):
        bases = [g.base for g in dict.fromkeys(g for g in (self.G, self.twin) if g is not None)]
        _GroomTool.finish(self, context)
        context.view_layer.update()
        for b in bases:
            if _alive(b):
                zone_build(context, b, self.uid)


# ---- 按钮 ----
def _guide_targets(context):
    """效果加到哪些线上：选中的线 / 层；选中的是头发 = 它正在调的那份。左右对称的另一边一起"""
    out = []
    for p in guide_pieces(context):
        a = [o for o in context.selected_objects if guide_src(o) == p]
        for x in [q_ for q_ in context.selected_objects if q_.get("hgg_zone") and guide_src(q_) not in (None, p)]:   # 选中的是对面的局部层：这边那块一起
            m = zone_lines_of(p, x["hgg_zone"]) if twin_of(p) == guide_src(x) else None
            a += [m] if m is not None else []
        g = guide_of(p)
        out += a or ([g] if g is not None else [])
    return list(dict.fromkeys(out))


class HC_OT_guide_extract(bpy.types.Operator):
    """沿发流取线。选中头发或它的线都行；左右对称的另一边一起取"""
    bl_idname = "hc.guide_extract"
    bl_label = "取发流线 Extract Guides"
    bl_options = {"REGISTER", "UNDO"}
    new: bpy.props.BoolProperty(name="存成新形态 As New", default=False, options={"SKIP_SAVE"},
                                description="原来那份留着（藏起来），上面的发片、效果连参数一起抄到新的一份")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and guide_piece(context) is not None

    def execute(self, context):
        msgs, made = [], []
        _GUIDE_BUSY[0] = True
        try:
            for p in guide_pieces(context):
                cur = guide_of(p)
                ob, msg = build_guides(context, p, None if self.new else cur, self.new and cur is not None)
                msgs.append(msg)
                if ob is None:
                    continue
                if self.new and cur is not None:
                    _mods_copy(cur, ob)
                    _maker_setup(ob)
                    for x in [cur] + guide_layers(cur):
                        x.hide_viewport = x.hide_render = True
                made.append(ob)
                for x in guide_all(p) if hair_kind(p) == "base" and not self.new else ():   # 局部层也一起更新
                    if x.get("hgg_zone") and not x.hide_viewport:
                        build_guides(context, p, x)
        finally:
            _GUIDE_BUSY[0] = False
        if made and (self.new or guide_src(context.active_object) is None):   # 选上新取的线，接着加发片
            for x in context.selected_objects:
                x.select_set(False)
            for ob in reversed(made):   # 最后选上的是你点的这一边（以前会跳到对面）
                if ob.visible_get():
                    ob.select_set(True)
                    context.view_layer.objects.active = ob
        self.report({"INFO"} if made else {"WARNING"}, "；".join(msgs))
        return {"FINISHED"} if made else {"CANCELLED"}


def guide_ready(ob):
    """这份线是不是已经转成 Hair Lab 格式"""
    return ob is not None and ob.type == "CURVES" and ob.data.attributes.get("custom_normal") is not None


class HC_OT_guide_convert(bpy.types.Operator):
    """清楚的细线 ↔ Hair Lab 要的格式（海胆的样子）。随时能转回来，线的走向不变；局部层一起转"""
    bl_idname = "hc.guide_convert"
    bl_label = "转成 Hair Lab 格式 Convert for Hair Lab"
    bl_options = {"REGISTER", "UNDO"}
    back: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, p):
        return "回到清楚的细线继续改；上面接的发片先藏起来，再转过去就回来" if p.back else "线满意了再点：转成 Hair Lab 的输入格式，接它的发片节点"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and guide_piece(context) is not None

    def execute(self, context):
        n = guide_convert(context, guide_pieces(context), not self.back)
        return {"FINISHED"} if n else {"CANCELLED"}


def guide_convert(context, pieces, on):
    n = 0
    _GUIDE_BUSY[0] = True
    try:
        for p in pieces:
            was, _GUIDE_SYNC[0] = _GUIDE_SYNC[0], True
            p.hgg.hairlab = on
            _GUIDE_SYNC[0] = was
            for g in guide_all(p):
                if guide_ready(g) != on:
                    build_guides(context, p, g)
                    n += 1
                for x in [g] + guide_layers(g):   # 细线状态：发片节点先关掉，不然看不见线
                    for m in fx_mods(x, "MAKER"):
                        m.show_viewport = m.show_render = on
    finally:
        _GUIDE_BUSY[0] = False
    return n


class HC_OT_guide_only(bpy.types.Operator):
    """只看线：把头发的形体藏起来；再点一次显示回来"""
    bl_idname = "hc.guide_only"
    bl_label = "只看线 Lines Only"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and guide_piece(context) is not None

    def execute(self, context):
        P = guide_pieces(context)
        hide = not P[0].hide_get()
        for p in P:
            p.hide_set(hide)
        g = guide_of(P[0])
        if hide and g is not None:
            _pick(context, [g])
        return {"FINISHED"}


class HC_OT_guide_settings(bpy.types.Operator):
    """设置：恢复默认 / 读回这份线取的时候用的设置"""
    bl_idname = "hc.guide_settings"
    bl_label = "发流线设置 Guide Settings"
    bl_options = {"REGISTER", "UNDO"}
    action: bpy.props.EnumProperty(items=[("RESET", "恢复默认 Reset", ""), ("LOAD", "用这份的设置 Load", "")])

    @classmethod
    def poll(cls, context):
        return guide_piece(context) is not None

    def execute(self, context):
        p = guide_piece(context)
        g = guide_of(p)
        vals = {}
        if self.action == "LOAD":
            if g is None or "hgg_settings" not in g:
                return {"CANCELLED"}
            vals = g["hgg_settings"].to_dict()
        _GUIDE_SYNC[0] = True
        try:
            for o in {x for x in guide_pieces(context)}:
                for k, _ in _guide_values(o.hgg):
                    o.hgg.property_unset(k)
                    if k in vals:
                        v = vals[k]
                        v = bpy.data.objects.get(v[3:]) if isinstance(v, str) and v.startswith("ID:") else v
                        if v is not None:
                            setattr(o.hgg, k, v)
        finally:
            _GUIDE_SYNC[0] = False
        return {"FINISHED"}


class HC_OT_guide_item(bpy.types.Operator):
    """形态 / 层：选中、显示隐藏、删除"""
    bl_idname = "hc.guide_item"
    bl_label = "发流线 Guides"
    bl_options = {"REGISTER", "UNDO"}
    name: bpy.props.StringProperty()
    action: bpy.props.EnumProperty(items=[("SELECT", "选中 Select", ""), ("EYE", "显示 / 隐藏 Show / Hide", ""), ("DELETE", "删除 Delete", "")])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        o = bpy.data.objects.get(self.name)
        if guide_src(o) is None:
            return {"CANCELLED"}
        src = guide_src(o)
        if self.action == "EYE":
            hide = not (o.hide_viewport or o.hide_get())
            for x in [o] + ([] if o.get("hgg_layer_of") else guide_layers(o)):
                x.hide_viewport = hide
                x.hide_render = hide
                _guide_render(x)
                if not hide:
                    x.hide_set(False)
            return {"FINISHED"}
        for x in context.selected_objects:
            x.select_set(False)
        if self.action == "DELETE":
            guide_drop(o)
            o = src
        else:
            o.hide_viewport = False
            o.hide_set(False)
            _guide_render(o)
        if o.visible_get():
            o.select_set(True)
            context.view_layer.objects.active = o
        return {"FINISHED"}


class HC_OT_guide_fx(bpy.types.Operator):
    """线上的效果：加 / 去掉。修改器的先后顺序自动排好"""
    bl_idname = "hc.guide_fx"
    bl_label = "发流线效果 Guide Effect"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=[(k, v[0], v[5]) for k, v in GUIDE_FX.items()] +
                                 [("LAYER", "加一层 Add Layer", "同一份线再出一层发片：左右错开、随机剪短，用来填内侧")])
    remove: bpy.props.StringProperty(options={"SKIP_SAVE"})   # 要去掉的修改器名字；空 = 加

    @classmethod
    def description(cls, context, p):
        return "去掉 Remove" if p.remove else GUIDE_FX[p.kind][5] if p.kind in GUIDE_FX else "同一份线再出一层发片：左右错开、随机剪短，用来填内侧"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and guide_piece(context) is not None

    def execute(self, context):
        T = _guide_targets(context)
        if not T:
            self.report({"WARNING"}, "先取发流线")
            return {"CANCELLED"}
        if self.remove:
            for o in T:
                m = o.modifiers.get(self.remove)
                if m is not None:
                    o.modifiers.remove(m)
                    _guide_render(o)
            return {"FINISHED"}
        if self.kind == "LAYER":
            return self.layer(context, T)
        if self.kind == "HIDE":
            pieces = guide_pieces(context)
            masks = [o for o in context.selected_objects if o.type == "MESH" and _guide_owner(o) not in pieces or o.type == "MESH" and hair_kind(o) is None]
            masks = [o for o in dict.fromkeys(masks) if guide_src(o) is None and o not in [_guide_body(p, p.hgg) for p in pieces]]
            if not masks:
                self.report({"WARNING"}, "先选遮罩物体（比如分离出来的耳朵），再按住 Shift 点线或头发，然后点这里")
                return {"CANCELLED"}
        if self.kind == "MAKER" and _maker_group() is None:
            self.report({"WARNING"}, "这个文件里还没有 Hair Lab 的发片节点：先从资产库把它拖到线上一次")
            return {"CANCELLED"}
        if self.kind == "MAKER":   # 接发片前先转格式
            guide_convert(context, guide_pieces(context), True)
        for o in T:
            _fx_upgrade(o)
            have = fx_mods(o, self.kind)
            if self.kind == "HIDE":
                for mk in masks:
                    mk.hide_render = True   # 只用来判断，不渲染
                    m = next((m for m in have if mod_input(m, "遮罩物体 Mask Object") == mk), None) or _fx_new(o, "HIDE")
                    m.name = "遮罩 " + mk.name
                    _mod_fill(m, {"遮罩物体 Mask Object": mk, "头中心 Head Center": tuple(_guide_centre(o))})
            elif self.kind == "MAKER":
                if not have:
                    m = o.modifiers.new(GUIDE_FX["MAKER"][1], "NODES")
                    like = next((x for g in bpy.data.objects if g != o and g.type == "CURVES" for x in fx_mods(g, "MAKER")), None)
                    m.node_group = like.node_group if like is not None else _maker_group()
                    reset_inputs(m)
                    if like is not None:   # 别的线上调好的发片：贴图、宽度照着来
                        _mod_fill(m, _mod_values(like))
                _maker_setup(o)
                _guide_render(o)
            elif not have:
                m = _fx_new(o, self.kind)
                if self.kind == "COLLIDE":
                    p = guide_src(o)
                    _mod_fill(m, {"身体 Body": _guide_body(p, p.hgg)})
            _fx_sort(o)
            o.update_tag()
        return {"FINISHED"}

    def layer(self, context, T):
        made = []
        for g in dict.fromkeys(map(guide_main, T)):
            n = 1 + len(guide_layers(g))
            lo = g.copy()   # 同一份线
            lo.name = "%s_层%d" % (g.name, n + 1)
            for c in g.users_collection:
                c.objects.link(lo)
            lo["hgg_layer_of"] = g
            m = lo.modifiers.new("层 Layer", "NODES")
            m.node_group = get_layer_tree()
            reset_inputs(m)
            _mod_fill(m, {"随机种子 Seed": n, "长度 Length": max(0.85 - 0.15 * (n - 1), 0.3),
                          "侧移 Shift": (0.5 if n % 2 else -0.5) * float(g.get("hgg_spacing") or 0.0015) * (1.0 + 0.3 * ((n - 1) // 2))})
            for x in fx_mods(lo, "MAKER"):   # 发片随机抽线换一个种子，和主层错开
                v = _mod_values(x).get("Seed")
                if v is not None:
                    _mod_fill(x, {"Seed": int(v) + 17 * n})
            v = (fx_mods(lo, "VOLUME") or [None])[0] or _fx_new(lo, "VOLUME")
            _mod_fill(v, {"蓬松 Volume": mod_input(v, "蓬松 Volume") * 0.4})   # 内层贴近一些
            _fx_sort(lo)
            made.append(lo)
        for x in context.selected_objects:
            x.select_set(False)
        for lo in made:
            lo.select_set(True)
        context.view_layer.objects.active = made[-1]
        self.report({"INFO"}, "已加层：" + "、".join(x.name for x in made))
        return {"FINISHED"}


# ===========================================================================
# 界面 UI
# 侧栏从上到下：
#   顶栏（一直在）  步骤切换 1 生成 → 2 调整 → 3 发流线 → 4 质感 → 5 导出；当前选中的头发；“拖点调整”；工具开着时换成那个工具的控制
#   这一步的面板    只显示现在用得上的；对着哪块头发由 _focus 决定（选到真发丝、对称那片、真发层发片都算本体）
#   管理器（一直在）分组、显示隐藏、选择、删除
# 约定：常用的直接露出来，少用的收进可折叠段（_sec）；操作说明放在按钮提示和底部状态栏里
# ===========================================================================
class HC_OT_edit_head(bpy.types.Operator):
    """进入头部模型的编辑模式，切到选边 / 选点"""
    bl_idname = "hc.edit_head"
    bl_label = "去头模上选 Select on Head"
    bl_options = {"REGISTER", "UNDO"}
    elem: bpy.props.EnumProperty(items=[("EDGE", "选边 Edges", ""), ("VERT", "选点 Vertices", "")])

    @classmethod
    def poll(cls, context):
        return _pen_tool is None and _brush is None and _zone_body(context) is not None

    def execute(self, context):
        body = _zone_body(context)
        if _adjust:
            _adjust.done(context)
        if context.mode != "OBJECT" and context.edit_object != body:
            bpy.ops.object.mode_set(mode="OBJECT")
        if context.mode == "OBJECT":
            _pick(context, [body])
            if context.active_object != body:
                self.report({"WARNING"}, "头部模型藏起来了，先显示它 The head is hidden")
                return {"CANCELLED"}
            bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type=self.elem)
        return {"FINISHED"}


def _sec(lay, idname, label, closed=True, icon="NONE"):
    """可以折叠的一段（点标题展开 / 收起，Blender 会记住开关）。收起时返回 None"""
    head, body = lay.panel(idname, default_closed=closed)
    head.label(text=label, icon=icon)
    return body


def _big(lay, scale=1.4):
    r = lay.row(align=True)
    r.scale_y = scale
    return r


def _inputs(lay, mod, names):
    """按显示名画修改器的几个输入（没有的跳过）"""
    ids = socket_ids(mod.node_group)
    for n in names:
        if n in ids:
            owner, path = _input_slot(mod, ids[n])
            lay.prop(owner, path, text=n)


def _gn_mod(o):
    return next((m for m in o.modifiers if m.type == "NODES" and m.node_group), None)


def _draw_sym(lay, context, o):
    """左右对称的开关；有对称的另一边时，旁边是“恢复完全对称”"""
    st = S(context)
    col = lay.column(align=True)
    col.prop(st, "sym_edit", icon="MOD_MIRROR", toggle=True)
    if not st.sym_edit:
        col.label(text="对称关着：现在只改选中的这一边", icon="ERROR")
    if hair_kind(o) == "tail" and tube_mate(o) is not None:
        col.operator("hc.side_match", icon="FILE_REFRESH")


def _draw_pair(lay, context, o):
    """有对称的另一组时：显示“左右对称”开关"""
    if any(o in (a, b) or base_of_tube(o) in (a, b) for a, b in _twin_pairs(context.scene)):
        _draw_sym(lay, context, o)


class _HairPanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Hair 头发"
    stage = None        # 属于哪一步；None = 一直显示
    need_focus = False  # 选了头发才显示

    @classmethod
    def poll(cls, context):
        return (cls.stage is None or S(context).stage == cls.stage) and (not cls.need_focus or _focus(context) is not None)


# ---- 顶栏 -------------------------------------------------------------------
class HC_PT_main(_HairPanel, bpy.types.Panel):
    bl_label = "头发形体 Hair Forms"
    bl_order = 0

    def draw_header_preset(self, context):
        self.layout.label(text="v%s" % ".".join(str(x) for x in bl_info["version"]))

    def draw(self, context):
        lay, st = self.layout, S(context)
        if _OLD_KICKED:
            lay.label(text="已关掉同时开着的旧版本：%s" % "、".join(_OLD_KICKED), icon="ERROR")
        _big(lay, 1.3).prop(st, "stage", expand=True)
        if _adjust is not None:
            self.draw_adjust(lay.box())
        elif _pen_tool is not None:
            box = lay.box()
            box.label(text="正在画线 / 改线 Pen", icon="GREASEPENCIL")
            r = _big(box, 1.2)
            r.operator("hc.pen_act", text="长出来 Make", icon="MOD_SOLIDIFY").action = "make"
            r.operator("hc.pen_act", text="退出 Exit", icon="CANCEL").action = "exit"
        elif isinstance(_brush, _GroomTool):
            self.draw_groom(lay.box(), st, _brush)
        elif _brush is not None:
            box = lay.box()
            box.label(text="正在涂范围：回车结束，长出头发", icon="BRUSH_DATA")
            box.prop(st, "region_size")
            box.label(text="按住 Shift = 擦掉", icon="INFO")
        else:
            o = _focus(context)
            col = lay.column(align=True)
            n = len(_selected_hair(context)) if o is not None else 0
            col.label(text="没有选中头发" if o is None else "%s · %s%s" % (_hair_label(o), o.name, "（共 %d 块）" % n if n > 1 else ""),
                      icon="RESTRICT_SELECT_ON" if o is None else "RESTRICT_SELECT_OFF")
            if any(_is_hair(x) for x in context.scene.objects):   # 哪一步都能进
                _big(col, 1.8).operator("hc.sculpt", icon="SCULPTMODE_HLT")
                r = _big(col, 1.2)
                r.operator("hc.sculpt", text="加一束", icon="ADD").mode = "ADD"
                r.operator("hc.sculpt", text="剪短 / 接长", icon="ARROW_LEFTRIGHT").mode = "CUT"
                r.operator("hc.sculpt", text="删", icon="TRASH").mode = "DEL"
                _big(col, 1.2).operator("hc.adjust", text="拖点调整  Ctrl+Alt+A", icon="HAND")

    @staticmethod
    def draw_groom(box, st, tool=None):
        tool = tool or HC_OT_groom
        prop, modes, cur = tool.PROP, tool.MODES, getattr(st, tool.PROP)
        zone = prop == "zone_mode"
        box.label(text=getattr(tool, "TITLE", "画局部层中（Esc 结束并排线）" if zone else "雕底座中（Esc 结束）"), icon="SCULPTMODE_HLT")
        col = box.column(align=True)
        for a in range(0, len(modes), 2):
            r = _big(col, 1.2)
            for i in range(a, min(a + 2, len(modes))):
                r.prop_enum(st, prop, modes[i][0], text="%d %s" % (i + 1, modes[i][1]))
        box.label(text=next(x[2] for x in modes if x[0] == cur), icon="INFO")
        if cur in tool.SIGNED:
            r = _big(box, 1.5)
            for k, tx in zip(("ADD", "SUB"), tool.SIGNED[cur]):
                r.prop_enum(st, "groom_sign", k, text=tx)
        col = box.column(align=True)
        if cur == "ADD":
            col.prop(st, "tube_radius", text="这一束的粗细 Radius")
        else:
            col.prop(st, "groom_size")
            col.prop(st, "groom_strength", slider=True)
        _draw_sym(col, bpy.context, _focus(bpy.context))
        if not zone:
            HC_PT_adjust.reflow(box, _focus(bpy.context))

    @staticmethod
    def draw_adjust(box):
        box.label(text="拖点调整中：选中 %d 个点" % len(_adjust.sel), icon="HAND")
        r = _big(box, 1.3)
        r.enabled = bool(_adjust.sel)
        r.operator("hc.hug", text="贴近头 +", icon="TRIA_DOWN").step = 0.15
        r.operator("hc.hug", text="离开头 -", icon="TRIA_UP").step = -0.15
        c = box.column(align=True)
        c.scale_y = 0.8
        for t in ("Shift+点 = 多选，A = 全选，拖 = 一起动", "滚轮 = 宽窄，Ctrl+滚轮 = 扭转", "Shift+滚轮 = 贴近 / 离开头", "点线上 = 加点，X = 删点，H = 控制柄", "Esc 结束"):
            c.label(text=t)


# ---- 1 生成 -----------------------------------------------------------------
class HC_PT_create(_HairPanel, bpy.types.Panel):
    bl_label = "1 长头发 Grow"
    bl_order = 10
    stage = "CREATE"

    def draw(self, context):
        lay, st = self.layout, S(context)
        body = _zone_body(context)
        if body is None:
            lay.label(text="先点一下头部模型（HG_Body）", icon="ERROR")
        else:
            lay.label(text="头模 Head：" + body.name, icon="MESH_MONKEY")
        _big(lay, 1.4).prop(st, "make", expand=True)
        clump = st.make == "CLUMP"
        col = lay.column(align=True)
        col.label(text="① 在头皮上画范围")
        r = _big(col, 1.5)
        r.operator("hc.pen_draw", text="钢笔 Pen", icon="GREASEPENCIL").shape = "PEN"
        r.operator("hc.pen_draw", text="圆形 Circle", icon="MESH_CIRCLE").shape = "CIRCLE"
        if clump:
            a = context.active_object
            on = a is not None and a.get("hc_tube") == "CLUMP"
            r.operator("hc.region_paint", text="改范围 Edit" if on else "涂鸦 Paint", icon="BRUSH_DATA")
            col.prop(st, "region_size")
        if _pen_tool is not None:   # 画线的时候：走工具自己的撤回记录，Ctrl+Z 能撤掉
            col.operator("hc.pen_act", text="新画的左右对称 Symmetry", icon="MOD_MIRROR", depress=st.zone_sym).action = "zone_sym"
        else:
            col.prop(st, "zone_sym", text="新画的左右对称 Symmetry", icon="MOD_MIRROR")
        if _pen_lines(body):
            r = col.row(align=True)
            r.operator("hc.pen_edit", icon="EDITMODE_HLT")
            r.prop(st, "pen_show", text="", icon="HIDE_OFF" if st.pen_show else "HIDE_ON")
            r.operator("hc.pen_clear", text="", icon="TRASH")
        col = lay.column(align=True)
        if clump:
            col.label(text="② 长出来（涂鸦结束会自动长）")
            col.prop(st, "clump_len")
        else:
            col.label(text="② 发尾做成什么 Tail")
            col.row(align=True).prop(st, "tail", expand=True)
            if st.tail != "NONE":
                col.prop(st, "zone_bun")
        _big(col).operator("hc.pen_make", text="长出头发 Grow" if clump else "生成底座 Make Base", icon="MOD_SOLIDIFY")
        if not clump:
            b = _sec(lay, "hc_u_edge_base", "不画线：用头模上选好的一圈边", icon="MESH_CIRCLE")
            if b:
                if context.mode == "EDIT_MESH":
                    b.operator("hc.make_base", icon="MOD_SOLIDIFY")
                else:
                    b.operator("hc.edit_head", text="先去选一圈闭合的边（Alt+点）", icon="EDGESEL")
        b = _sec(lay, "hc_u_colour", "颜色 Colour", icon="COLOR")
        if b:
            for k, op in (("color", "hc.apply_color"), ("gloss", "hc.apply_gloss")):
                r = b.row(align=True)
                r.prop(st, k, text="")
                r.operator(op, text="套用 Apply")
            b.operator("hc.split_material", text="选中的用自己的颜色 Make Unique", icon="DUPLICATE")
        self.sets(lay, context)

    @staticmethod
    def sets(lay, context):
        """头上现有的头发：点名字选中，后面是拖点、显示、删除"""
        bases = sorted((o for o in context.scene.objects if hair_kind(o) == "base"), key=lambda o: o.name)
        alone = sorted((o for o in context.scene.objects if hair_kind(o) == "tail" and base_of_tube(o) is None), key=lambda o: o.name)
        if not bases and not alone:
            return
        b = _sec(lay, "hc_u_sets", "头上现有的头发 %d 块" % (len(bases) + len(alone)), closed=False, icon="OUTLINER_OB_GROUP_INSTANCE")
        if not b:
            return
        col = b.column(align=True)
        act = _focus(context)
        cur = _tube_set(context)
        for o in alone:
            _tube_row(col, o, act)
        for o in bases:
            r = col.row(align=True)
            r.operator("hc.zone_item", text="底座 %s · %s" % (o.name.replace("_Base", ""), TAIL_LABEL[_set_mode(o)]),
                       icon="RESTRICT_SELECT_OFF", depress=o == cur).name = o.name
            if tubes_of(o):
                r.operator("hc.adjust_tail", text="", icon="HAND").name = o.name
            ln = _sym_line(o)
            if ln is not None:
                r.operator("hc.set_sym", text="", icon="MOD_MIRROR", depress=ln.sym).name = o.name
            q = r.operator("hc.zone_item", text="", icon="TRASH")
            q.name, q.delete = o.name, True


def _tube_row(col, o, act):
    r = col.row(align=True)
    q = r.operator("hc.tube_item", text="%s  %s" % (_tube_label(o), o.name), depress=o == act or o.select_get(), icon="CURVE_BEZCURVE")
    q.name, q.action = o.name, "SELECT"
    acts = [("HIDE", "HIDE_ON" if o.hide_get() else "HIDE_OFF")]
    acts += [("COPY", "DUPLICATE"), ("FLIP", "ARROW_LEFTRIGHT")] if base_of_tube(o) is not None else []
    for a, ic in acts + [("DELETE", "TRASH")]:
        q = r.operator("hc.tube_item", text="", icon=ic)
        q.name, q.action = o.name, a


def _hair_label(o):
    return "底座" if hair_kind(o) == "base" else _tube_label(o)


TAIL_LABEL = {"BUN": "发包", "PONYTAIL": "马尾", "BOW": "蝴蝶结", "NONE": "无"}


def _sym_line(o):
    """这组底座能不能单独开关对称：整个在一边的才有。返回它的线，没有 = None"""
    key, cen = str(o.get("hc_pen_key") or ""), o.get("hc_pen_cen")
    if key[8:] in ("", "~m") and cen is not None and _alive(o.get("hc_body")) \
            and abs(cen[0]) * o["hc_body"].matrix_world.median_scale > 0.005:
        return _set_line(o)[1]
    return None


# ---- 2 调整 -----------------------------------------------------------------
BASE_FORM = FORM_INPUTS + ("厚度 Thickness", "汇合处加厚 Gather Volume", "壳面平滑 Shell Smoothness")
BASE_EDGE = ("发际线过渡 Hairline Blend", "发际线虚化 Hairline Fade", "中缝过渡 Parting Blend", "中缝宽度 Parting Width")
BASE_MAIN = BASE_FORM + BASE_EDGE
TAIL_MAIN = ("粗细 Radius",) + TAIL_TIE + ("截面扁平 Flatten", "发丝拧转 Strand Twist", "根部收紧 Tie Pinch",
             "尾部收窄 Tip Taper", "尾部散开 Tip Flare", "尾部范围 Tip Length")
LOOK_LABELS = tuple(x[1] for x in BASE_LOOK)
GN_HIDDEN = {"马尾 Ponytail", "左右翻转 Flip Side", "材质 Material"}   # 前一个是插件自己认发尾种类用的，改它没有效果；材质在“4 质感”


CURL_IN = ("弯曲程度 Curl Amount", "卷的大小 Curl Size", "从哪开始弯 Curl From", "弯到哪里 Curl To", "压平成波浪 Flat Wave")
LOCK_IN = ("分成几撮 Locks", "长短参差 Uneven Tips", "随机种子 Lock Seed")


class HC_PT_adjust(_HairPanel, bpy.types.Panel):
    bl_label = "2 参数 Parameters"
    bl_order = 20
    stage = "ADJUST"

    def draw(self, context):
        lay, o = self.layout, _focus(context)
        if o is None:
            lay.label(text="点一块头发，这里就是它的参数", icon="INFO")
        elif hair_kind(o) == "base":
            self.base(lay, context, o)
        elif hair_kind(o) == "tail":
            self.tail(lay, context, o)

    @staticmethod
    def points(lay, o, bps, tps, first):
        """每个控制点的宽（厚）、转角；调整里选中的点标红"""
        b = _sec(lay, "hc_u_points", "每个点单独调 Points", icon="CURVE_BEZCURVE")
        if not b:
            return
        sel = {i for (ob, i) in (_adjust.sel if _adjust else ()) if ob == o}
        c = b.column(align=True)
        for i, bp in enumerate(bps):
            r = c.row(align=True)
            r.alert = i in sel
            r.label(text=first if i == 0 else "点 %d" % i)
            r.prop(bp, "radius", text="宽")
            if tps is not None:
                r.prop(tps[i], "radius", text="厚")
            r.prop(bp, "tilt", text="转")

    @staticmethod
    def rest(lay, mod, shown):
        """没归类的输入（分段、身体……）"""
        b = _sec(lay, "hc_u_gn_adv", "防穿模和细分 Body Gap & Detail", icon="MOD_SHRINKWRAP")
        if b:
            _inputs(b.column(align=True), mod, [n for n in socket_ids(mod.node_group)
                                                if n not in shown and n not in LOOK_LABELS and n not in GN_HIDDEN and n != "Geometry"])

    @staticmethod
    def reflow(lay, o):
        """重排发流：发际线改过以后亮起来"""
        if hair_kind(o) != "base":
            return
        old = bool(o.get("hc_flow_old"))
        col = lay.column(align=True)
        if old:
            col.label(text="发际线改过了，发流还是旧的", icon="ERROR")
        r = _big(col, 1.4)
        r.alert = old
        r.operator("hc.flow_reset", text="重排发流 Reset Flow", icon="FILE_REFRESH")
        if o.data.attributes.get("hc_du"):
            col.prop(S(bpy.context), "flow_keep")

    def base(self, lay, context, o):
        mod, cur = _gn_mod(o), _set_mode(o)
        if tubes_of(o):
            _big(lay).operator("hc.adjust_tail", icon="HAND").name = o.name
        col = lay.column(align=True)
        col.label(text="换发尾 Change Tail")
        r = col.row(align=True)
        for k, tx in TAIL_LABEL.items():
            q = r.operator("hc.set_tail", text=tx, depress=cur == k)
            q.name, q.mode = o.name, k
        ln = _sym_line(o)
        if ln is not None:
            lay.operator("hc.set_sym", text="左右对称：开" if ln.sym else "左右对称：关", icon="MOD_MIRROR", depress=ln.sym).name = o.name
        _draw_pair(lay, context, o)
        if mod is None:
            return
        b = _sec(lay, "hc_u_form", "① 形态参数 Form", closed=False, icon="MESH_UVSPHERE")
        if b:
            col, ks = b.column(align=True), list(FORM_PRESETS)
            for a in (0, 2):
                r = col.row(align=True)
                for k in ks[a:a + 2]:
                    r.operator("hc.form", text=FORM_PRESETS[k][0]).key = k
            _inputs(b.column(align=True), mod, BASE_FORM)
        b = _sec(lay, "hc_u_hairline_p", "② 发际线参数 Hairline", closed=False, icon="CURVE_NCURVE")
        if b:
            col = b.column(align=True)
            for k in HAIRLINE_PROPS:
                col.prop(o, k)
            r = _big(b, 1.4)   # 滑杆管整条，涂抹管局部
            r.operator("hc.groom", text="涂进退", icon="BRUSH_DATA").mode = "HAIR"
            r.operator("hc.groom", text="涂虚实", icon="BRUSH_DATA").mode = "SOFT"
            r.operator("hc.groom", text="涂厚薄", icon="BRUSH_DATA").mode = "THICK"
            self.reflow(b, o)
            _inputs(b.column(align=True), mod, BASE_EDGE)
        b = _sec(lay, "hc_u_flow_p", "③ 发流参数 Flow", closed=False, icon="FORCE_VORTEX")
        if b:
            col = b.column(align=True)
            for k in FLOW_PROPS:
                col.prop(o, k)
            col.operator("hc.update_flow", text="重新接上发尾、更新发流", icon="FILE_REFRESH")
        b = _sec(lay, "hc_u_groom", "④ 雕刻 Sculpt（叠在参数上面）", closed=False, icon="SCULPTMODE_HLT")
        if b:
            b.label(text="用最上面的“自由雕刻”；发际线用下面的笔刷", icon="INFO")
            _big(b, 1.2).operator("hc.groom", text="更多底座笔刷 More Brushes", icon="BRUSH_DATA")
            r = b.row(align=True)
            if twin_of(o) is not None:
                r.operator("hc.groom_act", text="复制到对面", icon="MOD_MIRROR").action = "MIRROR"
            r.operator("hc.groom_act", text="网格加密", icon="MESH_GRID").action = "REFINE"
            r.operator("hc.groom_act", text="还原雕刻", icon="LOOP_BACK").action = "RESET"
        self.rest(lay, mod, BASE_MAIN)

    def tail(self, lay, context, o):
        mod = _gn_mod(o)
        _draw_pair(lay, context, o)
        if mod is None:
            return
        try:
            pony = gn_input(o, "马尾 Ponytail")
        except KeyError:
            pony = False
        col = lay.column(align=True)
        col.prop(o, "hc_len")
        _inputs(col, mod, ("粗细 Radius", "截面扁平 Flatten", "尾部收窄 Tip Taper", "尾部散开 Tip Flare", "尾部范围 Tip Length", "发丝拧转 Strand Twist"))
        if o.get("hc_tube") == "CLUMP":
            lay.prop(o, "hc_layer")
            if tube_mate(o) is not None:
                col = lay.column(align=True)
                col.prop(o, "hc_vary", slider=True)
        col = lay.column(align=True)
        col.label(text="贴头 Hug Head", icon="SNAP_FACE")
        col.prop(o, "hc_hug", slider=True)
        r = col.row(align=True)
        r.operator("hc.hug", text="贴近 +").step = 0.15
        r.operator("hc.hug", text="离开 -").step = -0.15
        col.label(text="只动几个点：进“拖点调整”，Shift+点多选")
        col = lay.column(align=True)
        col.label(text="弯曲 Curl", icon="FORCE_VORTEX")
        _inputs(col, mod, CURL_IN if gn_input(o, "弯曲程度 Curl Amount") > 0 else CURL_IN[:1])
        col = lay.column(align=True)
        col.label(text="分撮 Locks（0 = 自动，弯起来才分）", icon="OUTLINER_OB_CURVES")
        cut = gn_input(o, "分成几撮 Locks") > 1.5 or gn_input(o, "弯曲程度 Curl Amount") > 0
        _inputs(col, mod, LOCK_IN if cut else LOCK_IN[:1])
        if extra_get(o.data)[1] is not None:
            lay.operator("hc.form_reset", icon="LOOP_BACK")
        if o.get("hc_tube") != "CLUMP":
            b = _sec(lay, "hc_u_root", "根部 Root", icon="PIVOT_CURSOR")
            if b:
                _inputs(b.column(align=True), mod, TAIL_TIE if pony else (ROOTED, "根部收紧 Tie Pinch"))
        sps = o.data.splines if o.type == "CURVE" else ()
        if len(sps) > 1 and o.data.get("hc_shape_line") and len(sps[0].bezier_points) == len(sps[1].points):
            self.points(lay, o, sps[0].bezier_points, sps[1].points, "汇合点")
        self.rest(lay, mod, TAIL_MAIN + TAIL_TIE + CURL_IN + LOCK_IN + (ROOTED,))


class HC_PT_tubes(_HairPanel, bpy.types.Panel):
    bl_label = "这组底座上的发束 Tubes"
    bl_order = 21
    stage = "ADJUST"

    @classmethod
    def poll(cls, context):
        o = _focus(context)
        return super().poll(context) and o is not None and (hair_kind(o) == "base" or base_of_tube(o) is not None)

    def draw(self, context):
        lay, b, act = self.layout, _tube_set(context), _focus(context)
        lay.label(text="这一组：%s" % b.name.replace("_Base", ""), icon="OUTLINER_OB_CURVE")
        col = lay.column(align=True)
        for ks in (("LOOP", "KNOT", "BAND"), ("COIL", "PONY", "BOW")):
            r = col.row(align=True)
            for k in ks:
                r.operator("hc.tube_add", text="+ " + (TUBE_KINDS[k][0] if k in TUBE_KINDS else "蝴蝶结")).kind = k
        T = tubes_of(b)
        if not T:
            return
        col = lay.column(align=True)
        for o in T:
            _tube_row(col, o, act)
        q = lay.operator("hc.tube_item", text="选中整组（G / R / S 一起动）", icon="RESTRICT_SELECT_OFF")
        q.name, q.action = b.name, "ALL"


def _guide_btn(r, x, action, text, **kw):
    op = r.operator("hc.guide_item", text=text, **kw)
    op.name, op.action = x.name, action


# ---- 3 发流线 ---------------------------------------------------------------
class HC_PT_guides(_HairPanel, bpy.types.Panel):
    bl_label = "3 发流线 Hair Guides"
    bl_order = 25
    stage = "GUIDE"

    def draw(self, context):
        lay, p = self.layout, guide_piece(context)
        if p is None:
            lay.label(text="先点一块头发（一簇、底座、发尾）", icon="INFO")
            return
        gs, g = p.hgg, guide_of(p)
        kind = g.get("hgg_kind") if g else {"base": "converge", "tail": "tube"}.get(hair_kind(p), "sheet")
        col = lay.column(align=True)
        n = len({x for x in guide_pieces(context)})
        col.label(text="%s%s" % (p.name, "（共 %d 块一起调）" % n if n > 1 else ""), icon="OUTLINER_OB_CURVES")
        why = guide_stale(g) if g else ""
        r = _big(col, 1.5)
        r.alert = bool(why)
        r.operator("hc.guide_extract", text="更新 Update" if g else "取发流线 Extract", icon="FILE_REFRESH" if g else "OUTLINER_OB_CURVES")
        if g:
            r.operator("hc.guide_extract", text="存成新形态 As New", icon="ADD").new = True
            if why:
                col.label(text=why, icon="ERROR")
            else:
                st_ = g.get("hgg_len_stats")
                col.label(text="%d 根，每根 %d 段%s" % (len(g.data.curves), g.get("hgg_segments", 0),
                                                    "，长 %.0f~%.0f 厘米" % (st_[0] * 100, st_[2] * 100) if st_ else ""), icon="CHECKMARK")
        if g:
            on = guide_ready(g)
            col.operator("hc.guide_only", text="显示头发 Show Hair" if p.hide_get() else "只看线 Lines Only", icon="HIDE_ON" if p.hide_get() else "HIDE_OFF")
            box = lay.box()
            box.label(text="现在：Hair Lab 格式（海胆的样子是正常的）" if on else "现在：清楚的细线（蓝 = 发根，橙 = 发梢）", icon="INFO")
            _big(box, 1.5).operator("hc.guide_convert", text="回到清楚的线 Back to Lines" if on else "满意了：转成 Hair Lab 格式 Convert",
                                    icon="LOOP_BACK" if on else "EXPORT").back = on
        lay.prop(S(context), "guide_live", icon="LINKED" if S(context).guide_live else "UNLINKED", toggle=True)
        self.forms(lay, p, g)
        natural = guide_natural(p)
        if kind == "converge" and hair_kind(p) == "base":
            _big(lay, 1.2).prop(gs, "style", expand=True)
        c = lay.column(align=True)
        if natural:
            for k in ("hb_gap", "hb_size", "hb_clump"):
                c.prop(gs, k)
            c = lay.column(align=True)
            c.label(text="发际线 Hairline")
            for k in ("hb_band", "hb_stagger", "hb_shell"):
                c.prop(gs, k)
            c = lay.column(align=True)
            c.label(text="层次 Depth")
            c.prop(gs, "hb_lift")
            c.prop(gs, "hb_wander")
            c.prop(gs, "seed")
        else:
            c.prop(gs, "spacing")
        if natural:
            pass
        elif kind == "converge":
            c.prop(gs, "min_gap")
            c.prop(gs, "stub_ratio")
            c.prop(gs, "fill_gaps")
        else:
            c.prop(gs, "tip_var")
            c.prop(gs, "tip_range")
        b = None if natural or fibrous(p) else _sec(lay, "hc_u_g_dir", "走向 Direction", icon="CURVE_PATH")
        if b:
            c = b.column(align=True)
            for k in ("angle_root", "angle_tip") + (("follow_twist", "flat_tip", "flat_from", "full_lines") if kind == "tube" else
                                                    ("flat_tip", "full_lines") if kind == "sheet" else ()) + ("flip",):
                c.prop(gs, k)
        b = _sec(lay, "hc_u_g_child", "副线：每根旁边再长几根 Child Lines", icon="PARTICLES")
        if b:
            c = b.column(align=True)
            c.prop(gs, "child_count")
            if gs.child_count:
                for k in ("child_spread", "child_lift", "child_clump", "child_wave", "child_wave_len"):
                    c.prop(gs, k)
        b = _sec(lay, "hc_u_g_range", "范围和细修 Range & Clean-up", icon="MOD_SMOOTH")
        if b:
            c = b.column(align=True)
            for k in ("v_start", "v_end") + (("trim_caps",) if kind == "tube" else ()) + ("offset", "smooth", "max_bend", "min_len", "jitter", "seed") if not natural else ("v_end", "offset", "min_len", "flip"):
                c.prop(gs, k)
            if kind != "tube":
                r = c.row(align=True)
                r.prop(gs, "root_snap")
                r.prop(gs, "snap_dist", text="")
        b = _sec(lay, "hc_u_g_out", "输出格式 Output", icon="PREFERENCES")
        if b:
            c = b.column(align=True)
            c.prop(gs, "auto_seg")
            for k in (("seg_mult",) if gs.auto_seg else ("points",) if gs.hairlab else ("points", "pt_spacing")) + (() if gs.hairlab else ("radius",)):
                c.prop(gs, k)
            c.prop(gs, "body")
        r = lay.row(align=True)
        r.operator("hc.guide_settings", text="恢复默认 Reset", icon="LOOP_BACK").action = "RESET"
        if why.startswith("设置"):
            r.operator("hc.guide_settings", text="放弃改动 Revert", icon="IMPORT").action = "LOAD"

    @staticmethod
    def forms(lay, p, g):
        fs = guide_forms(p)
        if len(fs) < 2:
            return
        col = lay.column(align=True)
        col.label(text="形态 Versions（眼睛 = 显示，点名字 = 换到这份）")
        for x in fs:
            r = col.row(align=True)
            _guide_btn(r, x, "EYE", "", icon="HIDE_ON" if x.hide_viewport or x.hide_get() else "HIDE_OFF")
            _guide_btn(r, x, "SELECT", x.name, depress=x == g)
            _guide_btn(r, x, "DELETE", "", icon="TRASH")


class HC_PT_zones(_HairPanel, bpy.types.Panel):
    bl_label = "局部层：压在上面的一片片 Local Layers"
    bl_order = 26
    stage = "GUIDE"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and hair_kind(_focus(context)) == "base"

    def draw(self, context):
        lay, b = self.layout, _focus(context)
        r = _big(lay, 1.4)
        r.operator("hc.zone", text="新建一块，去涂范围 New Area", icon="ADD").action = "NEW"
        if not len(b.hc_zones):
            lay.label(text="头发换方向的地方：涂一块，单独定走向", icon="INFO")
            return
        col = lay.column(align=True)
        for z in b.hc_zones:
            g = zone_lines_of(b, z.uid)
            r = col.row(align=True)
            if g is not None:
                _guide_btn(r, g, "EYE", "", icon="HIDE_ON" if g.hide_viewport or g.hide_get() else "HIDE_OFF")
            self.btn(r, z, "PICK", z.name, "RADIOBUT_ON" if z.uid == b.hc_zone_act else "RADIOBUT_OFF", z.uid == b.hc_zone_act)
            if g is not None:
                _guide_btn(r, g, "SELECT", "", icon="RESTRICT_SELECT_OFF")
            self.btn(r, z, "DELETE", "", "TRASH")
        z = zone_get(b, b.hc_zone_act)
        if z is None:
            return
        g = zone_lines_of(b, z.uid)
        lay.prop(z, "name", text="")
        r = _big(lay, 1.4)
        r.operator("hc.zone_paint", text="画范围和走向 Paint", icon="BRUSH_DATA")
        why = guide_stale(g) if g is not None else ""
        r = r.row(align=True)
        r.alert = bool(why)
        self.btn(r, z, "BUILD", "排线 Update", "FILE_REFRESH")
        if why:
            lay.label(text=why, icon="ERROR")
        elif g is not None:
            lay.label(text="%d 根线" % len(g.data.curves), icon="CHECKMARK")
        for title, ks in (("走向和线条 Direction", ("angle", "bend", "smooth")), ("层次 Layering", ("lift", "root", "join")),
                          ("疏密 Density", ("gap", "size", "clump", "stagger", "wander", "seed"))):
            c = lay.column(align=True)
            c.label(text=title)
            for k in ks:
                c.prop(z, k)
        if b.data.attributes.get("hzd%d" % z.uid):
            self.btn(lay, z, "UNWAY", "清掉梳过的走向 Clear Combing", "LOOP_BACK")

    @staticmethod
    def btn(r, z, action, text, icon, on=False):
        op = r.operator("hc.zone", text=text, icon=icon, depress=on)
        op.uid, op.action = z.uid, action


class HC_PT_guide_fx(_HairPanel, bpy.types.Panel):
    bl_label = "接 Hair Lab：线 → 发片 Hair Lab Cards"
    bl_order = 27
    stage = "GUIDE"

    @classmethod
    def poll(cls, context):
        p = guide_piece(context) if super().poll(context) else None
        return p is not None and guide_ready(guide_of(p) or guide_main(context.active_object))

    def draw(self, context):
        lay, a = self.layout, context.active_object
        o = a if guide_src(a) is not None else guide_of(guide_piece(context))   # 选中的是一层 / 一块局部层：调它的
        g = guide_main(o)
        if g.get("hgg_zone"):
            lay.label(text="正在调：" + g.name, icon="OUTLINER_OB_CURVES")
        L = guide_layers(g)
        if L:
            col = lay.column(align=True)
            col.label(text="层 Layers（每层的效果单独调）")
            for x in [g] + L:
                r = col.row(align=True)
                _guide_btn(r, x, "EYE", "", icon="HIDE_ON" if x.hide_viewport or x.hide_get() else "HIDE_OFF")
                _guide_btn(r, x, "SELECT", "主层 Main" if x == g else x.name.replace(g.name + "_", ""), depress=x == o)
                if x != g:
                    _guide_btn(r, x, "DELETE", "", icon="TRASH")
        for m in fx_mods(o, "LAYER"):
            _inputs(lay.column(align=True), m, [n for n in socket_ids(m.node_group) if n != "Geometry"])
        for k, v in GUIDE_FX.items():   # 从上到下 = 修改器的先后
            ms = fx_mods(o, k)
            if not ms or k == "HIDE":
                r = lay.row(align=True)
                r.operator("hc.guide_fx", text="＋ " + v[0], icon=v[4]).kind = k
            for m in ms:
                self.effect(lay, o, k, m)
        if not fx_mods(o, "MAKER") and _maker_group() is None:
            c = lay.column(align=True)
            c.label(text="Hair Lab 发片：第一次先从资产库把", icon="INFO")
            c.label(text="N_HairCard Maker 拖到线上，段数和朝向会自动设好")
        if any(x.type == "NODES" and x.node_group and x.show_viewport and x.node_group.name.startswith("N_Hair_Children") for x in o.modifiers):
            c = lay.column(align=True)
            c.alert = True
            c.label(text="有 Hair Children：弯曲、打结处发片会扭碎", icon="ERROR")
            c.label(text="要更密请调小“线间距”，或者加“副线”")
        lay.operator("hc.guide_fx", text="再加一层 Add Layer", icon="DUPLICATE").kind = "LAYER"
        lay.operator("hc.bake_mesh", text="合并成普通网格 To Mesh", icon="MESH_DATA")

    @staticmethod
    def effect(lay, o, k, m):
        head, body = lay.panel("hc_u_fx_" + m.name, default_closed=k in ("MAKER", "HIDE"))
        head.label(text=m.name, icon=GUIDE_FX[k][4])
        head.prop(m, "show_viewport", text="")
        op = head.operator("hc.guide_fx", text="", icon="X")
        op.kind, op.remove = k, m.name
        if body is None:
            return
        if k == "MAKER":
            body.label(text="贴图、宽度在修改器面板（扳手）里调", icon="INFO")
            _inputs(body.column(align=True), m, ("Grid Count", "Tilt Object", "Seed"))
            return
        c = body.column(align=True)
        _inputs(c, m, [n for n in socket_ids(m.node_group) if n != "Geometry"])
        if k == "VOLUME" and mod_input(m, "蓬松 Volume") <= 0:
            c.label(text="“蓬松”是 0：下面几个都乘在它上面，先调大它", icon="INFO")


# ---- 4 质感 -----------------------------------------------------------------


# ---- 5 导出 -----------------------------------------------------------------


# ---- 管理器 -----------------------------------------------------------------


classes = (
    HC_Settings, HC_GuideSettings, HC_Zone,
    # 长头发
    HC_OT_pen_draw, HC_OT_pen_edit, HC_OT_pen_act, HC_OT_pen_line, HC_OT_pen_make, HC_OT_region_paint, HC_OT_edit_head, HC_OT_make_base,
    HC_OT_set_sym, HC_OT_zone_item, HC_OT_apply_color, HC_OT_apply_gloss, HC_OT_split_material,
    # 雕刻调整
    HC_OT_sculpt, HC_OT_adjust, HC_OT_adjust_tail, HC_OT_hug, HC_OT_side_match, HC_OT_form_reset, HC_OT_form, HC_OT_groom, HC_OT_groom_act, HC_OT_flow_reset,
    HC_OT_set_tail, HC_OT_update_flow, HC_OT_tube_add, HC_OT_tube_item, HC_OT_delete_selected,
    # 发流线
    HC_OT_guide_extract, HC_OT_guide_convert, HC_OT_guide_only, HC_OT_guide_settings, HC_OT_guide_item, HC_OT_guide_fx, HC_OT_zone, HC_OT_zone_paint,
    HC_OT_bake_mesh,
    # 面板
    HC_PT_main, HC_PT_create, HC_PT_adjust, HC_PT_tubes, HC_PT_guides, HC_PT_zones, HC_PT_guide_fx,
)


def _hc_kick_old():
    """同时启用了别的版本的本插件（每个版本文件名不同，Blender 会当成不同插件同时开着）：
    旧版本的后台更新、按钮会和新版打架（发片被删、改参数没反应）。先把旧版本关掉。
    单独的 Hair Guides 插件已经并进来了，也关掉"""
    import sys, addon_utils
    me_ = __name__
    old = []
    for name, m in list(sys.modules.items()):
        try:
            bi = getattr(m, "bl_info", None)
        except Exception:
            continue
        if name != me_ and isinstance(bi, dict) and bi.get("name") in (bl_info["name"], "HG Hair Guides 发流线") and hasattr(m, "unregister"):
            old.append(name)
    for name in old:
        try:
            addon_utils.disable(name, default_set=True)
            print("HG Hair Cards: 已关掉旧版本", name)
        except Exception as e:
            print("HG Hair Cards: 关旧版本失败", name, e)
    for lst in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_post, bpy.app.handlers.undo_pre,
                bpy.app.handlers.undo_post, bpy.app.handlers.redo_pre, bpy.app.handlers.redo_post):
        for f in list(lst):
            mod = getattr(f, "__module__", "") or ""
            if mod in old:
                lst.remove(f)
    _OLD_KICKED[:] = old


_OLD_KICKED = []


def OBJECT_PROPS():
    P = bpy.props
    return {
        "hc_zones": P.CollectionProperty(type=HC_Zone), "hc_zone_act": P.IntProperty(),
        "hgg": P.PointerProperty(type=HC_GuideSettings),   # 名字和原来的 Hair Guides 插件一样：旧文件的设置还在
        "hc_layer": P.IntProperty(name="叠放层次 Layer", default=0, min=-10, max=10, update=_layer_changed,
                                  description="几簇头发叠在一起时谁在上面：默认发根高的盖住发根低的；想让这一簇盖住别的就加 1，压到下面就减 1"),
        "hc_vary": P.FloatProperty(name="左右差异 Side Variation", default=0.0, min=0.0, max=1.0, update=_vary_changed,
                                   description="0 = 完全对称；0.5 以内位置还是左右对称，只是卷和发尾稍有不同；超过 0.5，一撮一撮会重新排，差别明显"),
        "hc_hug": P.FloatProperty(name="整体贴头 Hug", default=0.0, min=-1.0, max=1.0, update=_hug_changed,
                                  description="1 = 完全贴着头，0 = 放开时的样子，负 = 再离远一点"),
        "hc_len": P.FloatProperty(name="长度 Length", default=0.1, min=0.005, max=2.0, unit="LENGTH", update=_len_changed,
                                  description="变短 = 从发梢剪掉，变长 = 顺着发梢往下接；雕过的形状留着"),
        **{k: P.FloatProperty(**a) for k, a in BASE_PROPS.items()}}


def register():
    try:
        _hc_kick_old()
    except Exception as e:
        print("HG Hair Cards:", e)
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.hc_settings = bpy.props.PointerProperty(type=HC_Settings)
    for k, p in OBJECT_PROPS().items():
        setattr(bpy.types.Object, k, p)
    _handlers_on()
    bpy.app.timers.register(_hc_startup, first_interval=0.5)
    try:   # 物体模式下 Backspace：删掉选中的头发（选的不是头发就什么都不做）；Ctrl+Alt+A：拖点调整
        kc = bpy.context.window_manager.keyconfigs.addon
        if kc:
            km = kc.keymaps.new(name="Object Mode", space_type="EMPTY")
            _hc_keymaps.append((km, km.keymap_items.new("hc.delete_selected", "BACK_SPACE", "PRESS")))
            _hc_keymaps.append((km, km.keymap_items.new("hc.adjust", "A", "PRESS", ctrl=True, alt=True)))
    except (AttributeError, RuntimeError):
        pass


def unregister():
    _stop_tools()
    for km, kmi in _hc_keymaps:
        try:
            km.keymap_items.remove(kmi)
        except (ReferenceError, RuntimeError):
            pass
    _hc_keymaps.clear()
    _handlers_off()
    for k in OBJECT_PROPS():
        delattr(bpy.types.Object, k)
    del bpy.types.Scene.hc_settings
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()

