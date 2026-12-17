"""Snow-laden spruce generator and a forest scattered with geometry-node instancing."""
import math

import numpy as np
import bpy

import terrain
from build_utils import new_material, new_mesh_object, principled
from noise import Perlin, fbm, smoothstep

PF1, PF2, PF3 = Perlin(101), Perlin(202), Perlin(303)


def spruce_mesh(name, seed, whorls=22, r0=0.235, droop=0.42, slender=1.0):
    """Unit-height spruce: a stack of drooping star-shaped branch tiers."""
    rng = np.random.default_rng(seed)
    verts, faces, rho_attr = [], [], []
    # trunk
    seg = 6
    for k, (z, r) in enumerate(((-0.06, 0.016), (0.5, 0.010), (0.97, 0.002))):
        for j in range(seg):
            a = 2 * math.pi * j / seg
            verts.append((r * math.cos(a), r * math.sin(a), z))
            rho_attr.append(0.0)
    for k in range(2):
        for j in range(seg):
            a, b = k * seg + j, k * seg + (j + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    A = 44
    rings = np.array([0.0, 0.18, 0.42, 0.68, 0.86, 1.0])
    zs = np.sort(0.07 + 0.88 * (np.arange(whorls) + rng.uniform(-0.25, 0.25, whorls)) / whorls)
    for zk in zs:
        t = (zk - 0.05) / 0.92
        R = r0 * slender * max(0.02, (1.0 - t)) ** 0.9 * rng.uniform(0.85, 1.12)
        nb = rng.integers(6, 9)
        th_b = rng.uniform(0, 2 * math.pi) + np.arange(nb) * 2 * math.pi / nb + rng.normal(0, 0.18, nb)
        len_b = rng.uniform(0.75, 1.1, nb)
        th = np.linspace(0, 2 * math.pi, A, endpoint=False)
        d = np.angle(np.exp(1j * (th[:, None] - th_b[None, :])))
        lobe = np.max(np.exp(-(d / 0.30) ** 2) * len_b[None, :], axis=1)
        f = 0.50 + 0.50 * lobe
        dr = droop * rng.uniform(0.8, 1.2)
        base = len(verts)
        for j, rr in enumerate(rings):
            jit = 1.0 + (rng.normal(0, 0.07, A) if rr > 0.5 else 0.0)
            rad = R * rr * f * jit
            zz = zk + 0.03 * R - dr * R * (rr * f) ** 1.7 + rng.normal(0, 0.012 * R, A) * rr
            if rr == 0.0:
                rad = np.full(A, 0.012)
            for a_i in range(A):
                verts.append((rad[a_i] * math.cos(th[a_i]), rad[a_i] * math.sin(th[a_i]), zz[a_i]))
                rho_attr.append(rr * f[a_i])
        for j in range(len(rings) - 1):
            for a_i in range(A):
                p = base + j * A + a_i
                q = base + j * A + (a_i + 1) % A
                faces.append((p, q, q + A, p + A))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    me.shade_smooth()
    at = me.attributes.new("rho", "FLOAT", "POINT")
    at.data.foreach_set("value", np.array(rho_attr, np.float32))
    return me


def tree_material():
    m, nb = new_material("Spruce")
    geo = nb.node("ShaderNodeNewGeometry")
    sep = nb.node("ShaderNodeSeparateXYZ")
    nb.link(geo.outputs["Normal"], sep.inputs[0])
    tc = nb.node("ShaderNodeTexCoord")
    oi = nb.node("ShaderNodeObjectInfo")
    vec = nb.node("ShaderNodeVectorMath", operation="ADD")
    nb.link(tc.outputs["Object"], vec.inputs[0])
    nb.link(oi.outputs["Random"], vec.inputs[1])
    n1 = nb.node("ShaderNodeTexNoise", in_Scale=14.0, in_Detail=5.0, in_Roughness=0.6)
    nb.link(vec.outputs[0], n1.inputs["Vector"])
    rho = nb.node("ShaderNodeAttribute", attribute_name="rho")
    s = nb.math("ADD", sep.outputs["Z"], nb.math("MULTIPLY", nb.math("SUBTRACT", n1.outputs["Fac"], 0.5), 1.1))
    snow = nb.map_range(s, 0.35, 0.62)
    tipfade = nb.map_range(rho.outputs["Fac"], 1.02, 0.80)
    snow = nb.math("MULTIPLY", snow, tipfade)
    # amount of snow varies per tree
    amt = nb.map_range(oi.outputs["Random"], 0.0, 1.0, 0.75, 1.15, interp="LINEAR")
    snow = nb.math("MULTIPLY", snow, amt, clamp=True)
    needles = principled(nb, (0.012, 0.026, 0.016), 0.7)
    snowb = principled(nb, (0.84, 0.87, 0.91), 0.65)
    mix = nb.node("ShaderNodeMixShader")
    nb.link(snow, mix.inputs[0])
    nb.link(needles.outputs[0], mix.inputs[1])
    nb.link(snowb.outputs[0], mix.inputs[2])
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(mix.outputs[0], out.inputs["Surface"])
    return m


def make_variants(coll):
    mat = tree_material()
    specs = [(1, 22, 0.24, 0.42, 1.0), (2, 25, 0.22, 0.50, 0.92), (3, 19, 0.27, 0.36, 1.05),
             (4, 23, 0.20, 0.46, 0.85), (5, 21, 0.25, 0.40, 1.1)]
    obs = []
    for i, (seed, wh, r0, dr, sl) in enumerate(specs):
        me = spruce_mesh(f"Spruce_{i}", seed, wh, r0, dr, sl)
        me.materials.append(mat)
        ob = bpy.data.objects.new(f"Spruce_{i}", me)
        coll.objects.link(ob)
        obs.append(ob)
    return obs


# ------------------------------------------------------------------ forest ---
def forest_density(x, y, h=None):
    """0..1 probability that a tree grows here (mirrors the terrain shader tint)."""
    if h is None:
        h = terrain.height(x, y)
    e = 1.5
    hx = (terrain.height(x + e, y) - terrain.height(x - e, y)) / (2 * e)
    hy = (terrain.height(x, y + e) - terrain.height(x, y - e)) / (2 * e)
    slope = np.degrees(np.arctan(np.hypot(hx, hy)))
    treeline = 820.0 + 160.0 * fbm(PF1, x / 1800.0, y / 1800.0, 3)
    dens = smoothstep(treeline, treeline - 140.0, h)
    dens *= smoothstep(41.0, 30.0, slope)
    patches = fbm(PF2, x / 520.0, y / 520.0, 5)
    dens *= smoothstep(-0.32, 0.12, patches)
    # river corridor and its gravel bars stay open
    dr = np.abs(x - terrain.river_center(y))
    dens *= smoothstep(18.0, 70.0, dr + 25.0 * fbm(PF3, x / 90.0, y / 90.0, 3))
    return np.clip(dens, 0.0, 1.0)


def scatter_points(cam_xy, yaw_deg, r_min=12.0, r_max=12500.0, half_fov=25.0, density=1.0 / 34.0, seed=9):
    """Candidate positions uniform in area inside the visible sector, thinned by forest density.

    Beyond ~7 km the stand is thinned and the trees are drawn larger (returned as size boost)."""
    rng = np.random.default_rng(seed)
    span = math.radians(2 * half_fov)
    area = span * (r_max ** 2 - r_min ** 2) / 2.0
    n = int(area * density)
    u = rng.random(n)
    r = np.sqrt(u * (r_max ** 2 - r_min ** 2) + r_min ** 2)
    ph = math.radians(yaw_deg) + (rng.random(n) - 0.5) * span
    x = cam_xy[0] + r * np.sin(ph)
    y = cam_xy[1] + r * np.cos(ph)
    h = terrain.height(x, y)
    thin = 1.0 - 0.45 * smoothstep(6000.0, 9000.0, r)
    keep = rng.random(n) < forest_density(x, y, h) * thin
    # keep the near view open, trees only towards the sides near the cabin
    rel = np.degrees(ph) - yaw_deg
    keep &= ~((r < 70.0) & (np.abs(rel) < 26.0))
    boost = 1.0 + 0.30 * smoothstep(6000.0, 9000.0, r)
    return x[keep], y[keep], boost[keep]


def build_forest(coll_hidden, coll, cam_xy, yaw_deg, mesh_height_fn, quality):
    variants = make_variants(coll_hidden)
    dens = {"draft": 1 / 140.0, "preview": 1 / 60.0, "final": 1 / 34.0}[quality]
    x, y, boost = scatter_points(cam_xy, yaw_deg, density=dens)
    z = mesh_height_fn(x, y) - 0.35
    rng = np.random.default_rng(4)
    n = len(x)
    hgt = np.clip(rng.lognormal(math.log(15.0), 0.28, n), 6.0, 30.0) * boost
    # young trees near the river / clearing edges, smaller up high
    hgt *= np.clip(1.15 - z / 2200.0, 0.55, 1.15)
    verts = np.stack([x, y, z], -1)
    ob = new_mesh_object("Forest", verts, np.zeros((0, 3), np.int32), coll, smooth=False)
    me = ob.data
    a = me.attributes.new("scale", "FLOAT", "POINT")
    a.data.foreach_set("value", hgt.astype(np.float32))
    a = me.attributes.new("rot", "FLOAT", "POINT")
    a.data.foreach_set("value", rng.uniform(0, 2 * math.pi, n).astype(np.float32))
    a = me.attributes.new("variant", "INT", "POINT")
    a.data.foreach_set("value", rng.integers(0, len(variants), n).astype(np.int32))
    a = me.attributes.new("wscale", "FLOAT", "POINT")
    a.data.foreach_set("value", rng.uniform(0.85, 1.15, n).astype(np.float32))
    ob.modifiers.new("Scatter", "NODES").node_group = scatter_group(coll_hidden)
    print(f"forest: {n} trees")
    return ob


def scatter_group(variant_coll):
    ng = bpy.data.node_groups.get("TreeScatter")
    if ng:
        return ng
    ng = bpy.data.node_groups.new("TreeScatter", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi = N.new("NodeGroupInput")
    go = N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = variant_coll
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True

    def named(name, dtype):
        nd = N.new("GeometryNodeInputNamedAttribute")
        nd.data_type = dtype
        nd.inputs["Name"].default_value = name
        return nd

    var = named("variant", "INT")
    rot = named("rot", "FLOAT")
    sc = named("scale", "FLOAT")
    ws = named("wscale", "FLOAT")
    comb_r = N.new("ShaderNodeCombineXYZ")
    L.new(rot.outputs["Attribute"], comb_r.inputs["Z"])
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L.new(sc.outputs["Attribute"], mul.inputs[0])
    L.new(ws.outputs["Attribute"], mul.inputs[1])
    comb_s = N.new("ShaderNodeCombineXYZ")
    L.new(mul.outputs[0], comb_s.inputs["X"])
    L.new(mul.outputs[0], comb_s.inputs["Y"])
    L.new(sc.outputs["Attribute"], comb_s.inputs["Z"])
    L.new(gi.outputs[0], iop.inputs["Points"])
    L.new(ci.outputs[0], iop.inputs["Instance"])
    L.new(var.outputs["Attribute"], iop.inputs["Instance Index"])
    L.new(comb_r.outputs[0], iop.inputs["Rotation"])
    L.new(comb_s.outputs[0], iop.inputs["Scale"])
    L.new(iop.outputs[0], go.inputs[0])
    return ng
