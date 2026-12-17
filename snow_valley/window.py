"""Cabin room, wooden window with frosted panes, snow on the outer sill."""
import math

import numpy as np

from build_utils import new_material, new_mesh_object, principled

# room-local layout (metres): x right, y out of the window, z up, floor at z=0,
# inner face of the front wall at y=0
OPEN_X = (-0.80, 0.80)
OPEN_Z = (0.90, 2.20)
WALL_T = 0.34
FRAME_W = 0.07
FRAME_Y = (0.215, 0.315)
MULLION_W = 0.056
MULLION_X = -0.21
MUNTIN_W = 0.034
MUNTIN_FRAC = 0.70
BAR_Y = (0.228, 0.282)
GLASS_Y = 0.262
ROOM = dict(x=(-2.3, 2.3), y=(-3.8, WALL_T), z=(0.0, 2.75))


def box_mesh(size):
    sx, sy, sz = (s / 2.0 for s in size)
    v = np.array([[-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
                  [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz]])
    f = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    return v, f


def add_box(name, lo, hi, mat, parent, coll, bevel=0.0, long_axis=None):
    """Axis aligned box from lo to hi (room coords). The mesh is built with its
    long axis on local X so that wood grain shaders can follow it."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    size = hi - lo
    centre = (lo + hi) / 2.0
    ax = int(np.argmax(size)) if long_axis is None else long_axis
    order = {0: (0, 1, 2), 1: (1, 0, 2), 2: (2, 1, 0)}[ax]
    v, f = box_mesh([size[i] for i in order])
    ob = new_mesh_object(name, v, f, coll, smooth=False)
    ob.parent = parent
    ob.location = centre
    if ax == 1:
        ob.rotation_euler = (0.0, 0.0, math.pi / 2)
    elif ax == 2:
        ob.rotation_euler = (0.0, -math.pi / 2, 0.0)
    ob.data.materials.append(mat)
    if bevel > 0:
        bm = ob.modifiers.new("Bevel", "BEVEL")
        bm.width = bevel
        bm.segments = 3
        bm.limit_method = "ANGLE"
        bm.harden_normals = False
        ob.modifiers.new("WN", "WEIGHTED_NORMAL").keep_sharp = True
    return ob


# --------------------------------------------------------------- materials ---
def wood_material():
    m, nb = new_material("Wood")
    tc = nb.node("ShaderNodeTexCoord")
    mp = nb.node("ShaderNodeMapping")
    nb.link(tc.outputs["Object"], mp.inputs["Vector"])
    mp.inputs["Scale"].default_value = (0.35, 9.0, 9.0)
    dist = nb.node("ShaderNodeTexNoise", in_Scale=1.4, in_Detail=6.0, in_Roughness=0.55)
    nb.link(tc.outputs["Object"], dist.inputs["Vector"])
    wave = nb.node("ShaderNodeTexWave", wave_type="RINGS", rings_direction="X",
                   in_Scale=3.0, in_Distortion=5.0, in_Detail=3.0, in_Detail__Scale=1.5)
    nb.link(mp.outputs[0], wave.inputs["Vector"])
    fine = nb.node("ShaderNodeTexNoise", in_Scale=60.0, in_Detail=4.0)
    mp2 = nb.node("ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (0.08, 3.0, 3.0)
    nb.link(tc.outputs["Object"], mp2.inputs["Vector"])
    nb.link(mp2.outputs[0], fine.inputs["Vector"])
    g = nb.math("ADD", nb.math("MULTIPLY", wave.outputs["Fac"], 0.75), nb.math("MULTIPLY", fine.outputs["Fac"], 0.35))
    ramp = nb.node("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.30, 0.15, 0.065, 1)
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (0.13, 0.055, 0.022, 1)
    nb.link(g, ramp.inputs[0])
    p = principled(nb, ramp.outputs[0], 0.42)
    p.inputs["Coat Weight"].default_value = 0.25
    p.inputs["Coat Roughness"].default_value = 0.25
    bump = nb.node("ShaderNodeBump", in_Strength=0.15, in_Distance=0.002)
    nb.link(g, bump.inputs["Height"])
    nb.link(bump.outputs[0], p.inputs["Normal"])
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(p.outputs[0], out.inputs["Surface"])
    return m


def plaster_material():
    m, nb = new_material("Plaster")
    tc = nb.node("ShaderNodeTexCoord")
    n1 = nb.node("ShaderNodeTexNoise", in_Scale=9.0, in_Detail=8.0, in_Roughness=0.6)
    nb.link(tc.outputs["Object"], n1.inputs["Vector"])
    col = nb.mix_rgb(n1.outputs["Fac"], (0.62, 0.56, 0.48, 1), (0.72, 0.66, 0.57, 1))
    p = principled(nb, col, 0.85)
    bump = nb.node("ShaderNodeBump", in_Strength=0.25, in_Distance=0.003)
    nb.link(n1.outputs["Fac"], bump.inputs["Height"])
    nb.link(bump.outputs[0], p.inputs["Normal"])
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(p.outputs[0], out.inputs["Surface"])
    return m


def near_snow_material():
    m, nb = new_material("NearSnow")
    tc = nb.node("ShaderNodeTexCoord")
    n1 = nb.node("ShaderNodeTexNoise", in_Scale=40.0, in_Detail=6.0)
    nb.link(tc.outputs["Object"], n1.inputs["Vector"])
    p = principled(nb, (0.86, 0.89, 0.93), 0.55)
    p.inputs["Subsurface Weight"].default_value = 0.6
    p.inputs["Subsurface Radius"].default_value = (0.9, 1.0, 1.2)
    p.inputs["Subsurface Scale"].default_value = 0.02
    bump = nb.node("ShaderNodeBump", in_Strength=0.3, in_Distance=0.004)
    nb.link(n1.outputs["Fac"], bump.inputs["Height"])
    nb.link(bump.outputs[0], p.inputs["Normal"])
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(p.outputs[0], out.inputs["Surface"])
    return m


def glass_material():
    """Thin pane: transparent + fresnel reflection, frost grows in from the edges.

    The pane mesh carries an 'edge' attribute (distance to the pane border in metres,
    weighted so that frost creeps further from the bottom and the corners)."""
    m, nb = new_material("FrostedGlass")
    tc = nb.node("ShaderNodeTexCoord")
    attr = nb.node("ShaderNodeAttribute", attribute_name="edge")
    seed = nb.node("ShaderNodeAttribute", attribute_name="seed")
    pos = nb.node("ShaderNodeVectorMath", operation="ADD")
    nb.link(tc.outputs["Object"], pos.inputs[0])
    nb.link(seed.outputs["Vector"], pos.inputs[1])
    P = pos.outputs[0]

    def tex_noise(scale, detail=6.0, rough=0.6, vec=None):
        nd = nb.node("ShaderNodeTexNoise", in_Scale=scale, in_Detail=detail, in_Roughness=rough)
        nb.link(vec or P, nd.inputs["Vector"])
        return nd

    # irregular frontier of the frost
    nf = tex_noise(4.0, 8.0, 0.62)
    nf2 = tex_noise(19.0, 6.0, 0.6)
    nf3 = tex_noise(1.6, 3.0, 0.5)
    front = nb.math("ADD", nb.math("MULTIPLY", nf.outputs["Fac"], 0.17), nb.math("MULTIPLY", nf2.outputs["Fac"], 0.06))
    front = nb.math("ADD", front, nb.math("MULTIPLY", nb.map_range(nf3.outputs["Fac"], 0.45, 0.7), 0.05))
    front = nb.math("SUBTRACT", front, 0.040)
    # density falls from the border to the frontier
    rel = nb.math("DIVIDE", attr.outputs["Fac"], nb.math("MAXIMUM", front, 0.005))
    dens = nb.map_range(rel, 1.0, 0.15, 0.0, 1.0)
    # crystalline texture: fern-like feathers (a stem with slanted barbs) per voronoi cell
    sp = nb.node("ShaderNodeSeparateXYZ")
    nb.link(P, sp.inputs[0])
    warp = nb.node("ShaderNodeTexNoise", in_Scale=30.0, in_Detail=3.0)
    nb.link(P, warp.inputs["Vector"])
    wsep = nb.node("ShaderNodeSeparateColor")
    nb.link(warp.outputs["Color"], wsep.inputs[0])
    qx = nb.math("ADD", sp.outputs["X"], nb.math("MULTIPLY", nb.math("SUBTRACT", wsep.outputs[0], 0.5), 0.010))
    qy = nb.math("ADD", sp.outputs["Z"], nb.math("MULTIPLY", nb.math("SUBTRACT", wsep.outputs[1], 0.5), 0.010))
    Q = nb.node("ShaderNodeCombineXYZ")
    nb.link(qx, Q.inputs["X"])
    nb.link(qy, Q.inputs["Y"])

    def feather(scale, stem_w, barb_f, barb_len, slant):
        vor = nb.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="F1", in_Scale=scale,
                      in_Randomness=0.85)
        nb.link(Q.outputs[0], vor.inputs["Vector"])
        d = nb.node("ShaderNodeVectorMath", operation="SUBTRACT")
        nb.link(Q.outputs[0], d.inputs[0])
        nb.link(vor.outputs["Position"], d.inputs[1])
        csep = nb.node("ShaderNodeSeparateColor")
        nb.link(vor.outputs["Color"], csep.inputs[0])
        rot = nb.node("ShaderNodeVectorRotate", rotation_type="Z_AXIS")
        nb.link(d.outputs[0], rot.inputs["Vector"])
        nb.link(nb.math("MULTIPLY", csep.outputs[0], 6.283), rot.inputs["Angle"])
        rs = nb.node("ShaderNodeSeparateXYZ")
        nb.link(rot.outputs[0], rs.inputs[0])
        U = nb.math("MULTIPLY", rs.outputs["X"], scale)
        av = nb.math("ABSOLUTE", nb.math("MULTIPLY", rs.outputs["Y"], scale))
        stem = nb.map_range(av, stem_w, stem_w * 0.3)
        q = nb.math("SUBTRACT", U, nb.math("MULTIPLY", av, slant))
        saw = nb.math("FRACT", nb.math("MULTIPLY", q, barb_f))
        tri = nb.math("MINIMUM", saw, nb.math("SUBTRACT", 1.0, saw))
        barb = nb.map_range(tri, 0.16, 0.04)
        barb = nb.math("MULTIPLY", barb, nb.map_range(av, barb_len, barb_len * 0.25))
        # feathers fade towards the far end of the stem
        tip = nb.map_range(U, 0.65, -0.1)
        f = nb.math("MULTIPLY", nb.math("MAXIMUM", stem, nb.math("MULTIPLY", barb, 0.8)), tip)
        return f

    fa = feather(13.0, 0.030, 8.0, 0.42, 0.85)
    fb = feather(31.0, 0.035, 7.0, 0.40, 0.75)
    fc = feather(72.0, 0.045, 6.0, 0.38, 0.7)
    crystal = nb.math("MAXIMUM", fa, nb.math("MULTIPLY", fb, 0.8))
    crystal = nb.math("MAXIMUM", crystal, nb.math("MULTIPLY", fc, 0.55))
    grain = tex_noise(160.0, 2.0, 0.5)
    crystal = nb.math("MULTIPLY", crystal, nb.map_range(grain.outputs["Fac"], 0.3, 0.7, 0.6, 1.0))
    # solid frost near the border, crystalline lace further in
    solid = nb.map_range(rel, 0.45, 0.12, 0.0, 1.0)
    frost = nb.math("MULTIPLY", dens, nb.math("ADD", nb.math("MULTIPLY", crystal, 1.0), nb.math("MULTIPLY", solid, 0.35)), clamp=True)
    frost = nb.math("MULTIPLY", frost, 0.97, clamp=True)
    # shaders
    transp = nb.node("ShaderNodeBsdfTransparent")
    glossy = nb.node("ShaderNodeBsdfGlossy", in_Roughness=0.015)
    glossy.distribution = "GGX"
    fres = nb.node("ShaderNodeFresnel", in_IOR=1.52)
    glass = nb.node("ShaderNodeMixShader")
    nb.link(fres.outputs[0], glass.inputs[0])
    nb.link(transp.outputs[0], glass.inputs[1])
    nb.link(glossy.outputs[0], glass.inputs[2])
    tl = nb.node("ShaderNodeBsdfTranslucent", in_Color=(0.95, 0.97, 1.0, 1.0))
    df = nb.node("ShaderNodeBsdfDiffuse", in_Color=(0.95, 0.96, 0.98, 1.0))
    fbm_ = nb.node("ShaderNodeMixShader", in_0=0.45)
    nb.link(tl.outputs[0], fbm_.inputs[1])
    nb.link(df.outputs[0], fbm_.inputs[2])
    bump = nb.node("ShaderNodeBump", in_Strength=0.6, in_Distance=0.0005)
    nb.link(crystal, bump.inputs["Height"])
    nb.link(bump.outputs[0], tl.inputs["Normal"])
    nb.link(bump.outputs[0], df.inputs["Normal"])
    mix = nb.node("ShaderNodeMixShader")
    nb.link(frost, mix.inputs[0])
    nb.link(glass.outputs[0], mix.inputs[1])
    nb.link(fbm_.outputs[0], mix.inputs[2])
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(mix.outputs[0], out.inputs["Surface"])
    return m


# ---------------------------------------------------------------- geometry ---
def pane_mesh(name, x0, x1, z0, z1, y, coll, parent, mat, seed, cell=0.006, growth=(1.0, 2.4, 0.75)):
    nx = max(2, int((x1 - x0) / cell))
    nz = max(2, int((z1 - z0) / cell))
    xs = np.linspace(x0, x1, nx + 1)
    zs = np.linspace(z0, z1, nz + 1)
    X, Z = np.meshgrid(xs, zs, indexing="xy")
    verts = np.stack([X, np.full_like(X, y), Z], -1).reshape(-1, 3)
    idx = np.arange(X.size).reshape(X.shape)
    quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    ob = new_mesh_object(name, verts, quads, coll, smooth=True)
    ob.parent = parent
    # frost potential: grows from all sides, much more from the bottom, more in corners
    gs, gb, gt = growth  # how far frost creeps in from the sides, bottom and top
    u0 = (X - x0) / gs
    u1 = (x1 - X) / gs
    v0 = (Z - z0) / gb
    v1 = (z1 - Z) / gt
    eps = 1e-4
    p = 3.0
    inv = (u0 + eps) ** -p + (u1 + eps) ** -p + (v0 + eps) ** -p + (v1 + eps) ** -p
    edge = inv ** (-1.0 / p)
    me = ob.data
    a = me.attributes.new("edge", "FLOAT", "POINT")
    a.data.foreach_set("value", edge.ravel().astype(np.float32))
    s = me.attributes.new("seed", "FLOAT_VECTOR", "POINT")
    rng = np.random.default_rng(seed)
    off = rng.uniform(-50, 50, 3)
    s.data.foreach_set("vector", np.tile(off, X.size).astype(np.float32))
    me.materials.append(mat)
    ob.visible_shadow = True
    return ob


def snow_ridge(name, x0, x1, y0, y1, z, h, coll, parent, mat, seed, nx=120, ny=10):
    """Soft rounded mound of snow lying on a ledge."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(x0, x1, nx)
    ts = np.linspace(0.0, 1.0, ny)
    X, T = np.meshgrid(xs, ts, indexing="xy")
    Y = y0 + (y1 - y0) * T
    prof = np.sin(np.pi * T) ** 0.7
    wob = np.interp(xs, np.linspace(x0, x1, 12), rng.uniform(0.6, 1.15, 12))
    taper = np.clip(np.minimum(xs - x0, x1 - xs) / 0.05, 0, 1) ** 0.5
    Z = z + h * prof * (wob * taper)[None, :]
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(X.size).reshape(X.shape)
    quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    ob = new_mesh_object(name, verts, quads, coll, smooth=True)
    ob.parent = parent
    ob.data.materials.append(mat)
    return ob


def build_window(anchor, coll):
    wood = wood_material()
    plaster = plaster_material()
    snow = near_snow_material()
    glass = glass_material()
    (ox0, ox1), (oz0, oz1) = OPEN_X, OPEN_Z
    rx, ry, rz = ROOM["x"], ROOM["y"], ROOM["z"]
    # --- room shell (blocks all light except through the window)
    add_box("Wall_L", (rx[0], 0.0, rz[0]), (ox0, WALL_T, rz[1]), plaster, anchor, coll, 0.006)
    add_box("Wall_R", (ox1, 0.0, rz[0]), (rx[1], WALL_T, rz[1]), plaster, anchor, coll, 0.006)
    add_box("Wall_B", (ox0, 0.0, rz[0]), (ox1, WALL_T, oz0 - 0.035), plaster, anchor, coll, 0.006)
    add_box("Wall_T", (ox0, 0.0, oz1), (ox1, WALL_T, rz[1]), plaster, anchor, coll, 0.006)
    add_box("Floor", (rx[0], ry[0], -0.1), (rx[1], 0.0, 0.0), wood, anchor, coll)
    add_box("Ceiling", (rx[0], ry[0], rz[1]), (rx[1], WALL_T, rz[1] + 0.1), plaster, anchor, coll)
    add_box("Side_L", (rx[0] - 0.1, ry[0], 0.0), (rx[0], WALL_T, rz[1]), plaster, anchor, coll)
    add_box("Side_R", (rx[1], ry[0], 0.0), (rx[1] + 0.1, WALL_T, rz[1]), plaster, anchor, coll)
    add_box("Back", (rx[0], ry[0] - 0.1, 0.0), (rx[1], ry[0], rz[1]), plaster, anchor, coll)
    # roof overhang outside (shades the window from above)
    add_box("Eave", (-3.5, WALL_T, 2.95), (3.5, 1.25, 3.12), wood, anchor, coll)
    # --- interior window board
    add_box("Sill_In", (ox0 - 0.07, -0.05, oz0 - 0.035), (ox1 + 0.07, FRAME_Y[0], oz0), wood, anchor, coll, 0.005, long_axis=0)
    # --- window frame
    fy0, fy1 = FRAME_Y
    fw = FRAME_W
    add_box("Frame_L", (ox0, fy0, oz0), (ox0 + fw, fy1, oz1), wood, anchor, coll, 0.004)
    add_box("Frame_R", (ox1 - fw, fy0, oz0), (ox1, fy1, oz1), wood, anchor, coll, 0.004)
    add_box("Frame_T", (ox0 + fw, fy0, oz1 - fw), (ox1 - fw, fy1, oz1), wood, anchor, coll, 0.004)
    add_box("Frame_B", (ox0 + fw, fy0 - 0.01, oz0), (ox1 - fw, fy1 + 0.02, oz0 + fw * 1.15), wood, anchor, coll, 0.004)
    ix0, ix1 = ox0 + fw, ox1 - fw
    iz0, iz1 = oz0 + fw * 1.15, oz1 - fw
    by0, by1 = BAR_Y
    mz = iz0 + MUNTIN_FRAC * (iz1 - iz0)
    ml, mr = MULLION_X - MULLION_W / 2, MULLION_X + MULLION_W / 2
    add_box("Mullion", (ml, by0, iz0), (mr, by1, iz1), wood, anchor, coll, 0.004)
    add_box("Muntin_L", (ix0, by0 + 0.004, mz - MUNTIN_W / 2), (ml, by1 - 0.004, mz + MUNTIN_W / 2), wood, anchor, coll, 0.004)
    add_box("Muntin_R", (mr, by0 + 0.004, mz - MUNTIN_W / 2), (ix1, by1 - 0.004, mz + MUNTIN_W / 2), wood, anchor, coll, 0.004)
    # --- glass panes
    panes = []
    k = 0
    for (px0, px1) in ((ix0, ml), (mr, ix1)):
        for (pz0, pz1, grow) in ((iz0, mz - MUNTIN_W / 2, (1.0, 2.4, 0.7)),
                                 (mz + MUNTIN_W / 2, iz1, (0.6, 0.8, 0.45))):
            panes.append(pane_mesh(f"Pane_{k}", px0, px1, pz0, pz1, GLASS_Y, coll, anchor, glass, seed=k,
                                   growth=grow))
            k += 1
    # --- exterior sill and snow
    add_box("Sill_Out", (ox0 - 0.06, fy1, oz0 - 0.07), (ox1 + 0.06, WALL_T + 0.09, oz0 - 0.035), wood, anchor, coll, 0.004)
    snow_ridge("Snow_SillOut", ox0 - 0.05, ox1 + 0.05, fy1 - 0.005, WALL_T + 0.085, oz0 - 0.036, 0.075, coll, anchor, snow, 3)
    # snow lodged on the outer face of the frame bottom and the muntins
    snow_ridge("Snow_FrameB", ix0, ix1, by1 + 0.002, fy1 + 0.02, iz0 - 0.004, 0.035, coll, anchor, snow, 5, ny=8)
    snow_ridge("Snow_MuntinL", ix0 + 0.01, ml - 0.005, by1, by1 + 0.012, mz + MUNTIN_W / 2 - 0.002, 0.016, coll, anchor, snow, 7, ny=6)
    snow_ridge("Snow_MuntinR", mr + 0.005, ix1 - 0.01, by1, by1 + 0.012, mz + MUNTIN_W / 2 - 0.002, 0.016, coll, anchor, snow, 8, ny=6)
    return panes
