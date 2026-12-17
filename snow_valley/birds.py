"""Procedural corvid-like birds in several wing-beat poses, and a flock of them."""
import math

import numpy as np
import bpy
import mathutils

from build_utils import new_material, principled

WRIST_X = 0.215


def _rot(axis, ang):
    return np.array(mathutils.Matrix.Rotation(ang, 3, axis))


def _lathe(profile, seg=14, zscale=0.86):
    verts, faces = [], []
    n = len(profile)
    for i, (y, r, dz) in enumerate(profile):
        for j in range(seg):
            a = 2 * math.pi * j / seg
            verts.append((r * math.cos(a), y, dz + r * math.sin(a) * zscale))
    for i in range(n - 1):
        for j in range(seg):
            a = i * seg + j
            b = i * seg + (j + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    # caps
    verts.append((0.0, profile[0][0] - 0.004, profile[0][2]))
    verts.append((0.0, profile[-1][0] + 0.002, profile[-1][2]))
    c0, c1 = len(verts) - 2, len(verts) - 1
    tri0 = [(c0, (j + 1) % seg, j) for j in range(seg)]
    last = (n - 1) * seg
    tri1 = [(c1, last + j, last + (j + 1) % seg) for j in range(seg)]
    return np.array(verts), faces, tri0 + tri1


def _tess(points, z=0.0):
    """Triangulate a simple 2-D polygon (possibly concave)."""
    pts = [mathutils.Vector((x, y, z)) for x, y in points]
    tris = mathutils.geometry.tessellate_polygon([pts])
    return [(p.x, p.y, p.z) for p in pts], [tuple(t)[::-1] for t in tris]


def _arc(c, a, r, a0, a1, n):
    return [(c[0] + r * math.cos(a + t), c[1] + r * math.sin(a + t)) for t in np.linspace(a0, a1, n)]


def wing_geometry():
    """Right wing in wing space: x outward from the shoulder, y forward, z up."""
    verts, faces = [], []

    def add(vs, fs):
        off = len(verts)
        verts.extend([tuple(v) for v in vs])
        faces.extend([tuple(i + off for i in f) for f in fs])

    w_lead, w_mid, w_trail = (WRIST_X, 0.036), (WRIST_X + 0.012, -0.045), (WRIST_X + 0.02, -0.124)
    # arm: leading edge, wrist line, scalloped secondaries back to the body
    arm = [(0.0, 0.036), (0.06, 0.047), (0.13, 0.047), (0.18, 0.042), w_lead, w_mid, w_trail]
    xs = np.linspace(w_trail[0] - 0.02, 0.012, 9)
    for i, x in enumerate(xs):
        arm.append((x, -0.128 - (0.007 if i % 2 else 0.0) + 0.012 * (1 - x / 0.24) ** 3))
    arm.append((0.0, -0.10))
    add(*_tess(arm))
    # hand: five slotted primaries with rounded tips, then the inner primaries
    piv = np.array([WRIST_X - 0.005, -0.03])
    fingers = [(8.0, 0.205, 0.0145), (-0.5, 0.240, 0.0155), (-9.0, 0.250, 0.0155),
               (-17.5, 0.242, 0.0155), (-26.0, 0.222, 0.015)]
    hand = [w_trail, w_mid, w_lead, (WRIST_X + 0.06, 0.044)]
    for k, (ad, ln, hw) in enumerate(fingers):
        a = math.radians(ad)
        tip = piv + ln * np.array([math.cos(a), math.sin(a)])
        hand += _arc(tip, a, hw, math.pi / 2, -math.pi / 2, 6)
        if k + 1 < len(fingers):
            a2 = math.radians((ad + fingers[k + 1][0]) / 2)
            ln2 = 0.64 * (ln + fingers[k + 1][1]) / 2
            hand.append(tuple(piv + ln2 * np.array([math.cos(a2), math.sin(a2)])))
    # rounded trailing edge of the inner primaries back to the wrist
    a_last = math.radians(fingers[-1][0])
    p_last = piv + 0.19 * np.array([math.cos(a_last - 0.15), math.sin(a_last - 0.15)])
    hand += [tuple(p_last), (WRIST_X + 0.135, -0.128), (WRIST_X + 0.07, -0.131)]
    add(*_tess(hand[::-1]))
    return np.array(verts, float), faces


def posed_wing(v, dihedral, wrist, sweep, hand_sweep, twist=0.0, side=1):
    """Bend the flat wing: shoulder dihedral/sweep, wrist bend/sweep (degrees)."""
    v = v.copy()
    w = np.clip((v[:, 0] - (WRIST_X - 0.03)) / 0.06, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    pivot = np.array([WRIST_X, 0.0, 0.0])
    Rh = _rot("Z", math.radians(-hand_sweep)) @ _rot("Y", math.radians(-wrist)) @ _rot("X", math.radians(twist))
    vh = (v - pivot) @ Rh.T + pivot
    v = v * (1 - w[:, None]) + vh * w[:, None]
    Rs = _rot("Z", math.radians(-sweep)) @ _rot("Y", math.radians(-dihedral))
    v = v @ Rs.T
    v += np.array([0.03, 0.01, 0.022])
    if side < 0:
        v[:, 0] *= -1
    return v


POSES = {
    #             dihedral wrist sweep hand_sweep twist
    "glide":      (6.0, -6.0, 2.0, 4.0, 0.0),
    "up_high":    (62.0, -28.0, 14.0, 30.0, -8.0),
    "up_mid":     (34.0, -16.0, 8.0, 18.0, -4.0),
    "level":      (2.0, 4.0, -2.0, -4.0, 3.0),
    "down_mid":   (-22.0, 10.0, -4.0, -6.0, 6.0),
    "down_low":   (-48.0, 16.0, -2.0, 4.0, 8.0),
    "tuck":       (22.0, -38.0, 24.0, 62.0, -6.0),
}


def bird_material():
    m, nb = new_material("Feathers")
    lw = nb.node("ShaderNodeLayerWeight", in_Blend=0.45)
    col = nb.mix_rgb(lw.outputs["Facing"], (0.010, 0.010, 0.012, 1), (0.03, 0.03, 0.036, 1))
    p = principled(nb, col, 0.5)
    p.inputs["Specular IOR Level"].default_value = 0.45
    p.inputs["Sheen Weight"].default_value = 0.35
    p.inputs["Sheen Tint"].default_value = (0.25, 0.25, 0.32, 1)
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(p.outputs[0], out.inputs["Surface"])
    return m


def build_bird_meshes(coll):
    mat = bird_material()
    body_prof = [(-0.170, 0.016, 0.004), (-0.13, 0.030, 0.0), (-0.07, 0.044, 0.0), (0.0, 0.054, 0.0),
                 (0.06, 0.050, 0.004), (0.10, 0.038, 0.010), (0.125, 0.031, 0.016), (0.148, 0.032, 0.020),
                 (0.170, 0.026, 0.020), (0.184, 0.015, 0.018), (0.222, 0.002, 0.014)]
    bv, bq, bt = _lathe(body_prof)
    wv, wf = wing_geometry()
    meshes = {}
    for name, (dh, wr, sw, hs, tw) in POSES.items():
        verts = [bv]
        quads = list(bq)
        tris = list(bt)
        off = len(bv)
        polys = []
        for side in (1, -1):
            pv = posed_wing(wv, dh, wr, sw, hs, tw, side)
            verts.append(pv)
            for f in wf:
                ff = tuple(i + off for i in f)
                polys.append(ff if side > 0 else ff[::-1])
            off += len(pv)
        # tail fan
        spread = 0.085 if name in ("glide", "level", "tuck") else 0.068
        tail = [(0.022, -0.150)] + [(spread * 0.5 + spread * 0.25 * t, -0.15 - 0.13 * t) for t in (0.35, 0.7, 1.0)]
        tail += [(spread * 0.75 * math.cos(a), -0.28 - 0.035 * math.sin(a)) for a in np.linspace(0.15, math.pi - 0.15, 7)]
        tail += [(-spread * 0.5 - spread * 0.25 * t, -0.15 - 0.13 * t) for t in (1.0, 0.7, 0.35)] + [(-0.022, -0.150)]
        tvs, tfs = _tess(tail)
        tv = np.array([(x, y, (y + 0.15) * 0.10) for x, y, _ in tvs])
        verts.append(tv)
        polys += [tuple(i + off for i in f) for f in tfs]
        off += len(tv)
        V = np.concatenate(verts, 0)
        me = bpy.data.meshes.new(f"Bird_{name}")
        allf = [tuple(f) for f in quads] + [tuple(f) for f in tris] + polys
        me.from_pydata(V.tolist(), [], allf)
        me.update()
        me.shade_smooth()
        me.materials.append(mat)
        meshes[name] = me
    return meshes


def _bezier(p0, p1, p2, t):
    t = t[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def _bezier_d(p0, p1, p2, t):
    t = t[:, None]
    return 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)


def build_flock(cam, coll, ctrl_cam, n=64, seed=7, clusters=None, solo=()):
    """Place a loose flock along a quadratic bezier spine.

    ctrl_cam: three control points in camera space (x_ndc, y_ndc, distance), ndc in
    [-1, 1] across the frame (x right, y up). The flock is a mixture of sub-groups
    (t along the spine, share of birds, lateral/vertical spread in m) plus stragglers."""
    meshes = build_bird_meshes(coll)
    rng = np.random.default_rng(seed)
    sc = bpy.context.scene
    cd = cam.data
    aspect = sc.render.resolution_y / sc.render.resolution_x
    tan_x = (cd.sensor_width / 2.0) / cd.lens
    tan_y = tan_x * aspect
    M = cam.matrix_world

    def cam_to_world(xn, yn, d):
        dirc = mathutils.Vector((xn * tan_x, yn * tan_y, -1.0)).normalized()
        return np.array(M @ (dirc * d))

    P = [cam_to_world(*c) for c in ctrl_cam]
    if clusters is None:
        clusters = [(0.10, 0.12, 4.0, 2.0), (0.34, 0.30, 5.0, 2.4), (0.58, 0.26, 4.2, 2.2),
                    (0.82, 0.16, 3.2, 1.8), (None, 0.16, 7.0, 3.5)]
    shares = np.array([c[1] for c in clusters])
    shares /= shares.sum()
    names = list(POSES)
    weights = np.array([0.14, 0.16, 0.18, 0.14, 0.18, 0.14, 0.06])
    weights /= weights.sum()
    # every sub-group drifts a little off the spine and has its own heading tweak
    offsets = [rng.normal(0, 1.0, 3) * np.array([2.0, 2.0, 1.2]) for _ in clusters]
    yaw_c = rng.normal(0, 7.0, len(clusters))
    placed = []
    tries = 0
    while len(placed) < n and tries < 50000:
        tries += 1
        k = rng.choice(len(clusters), p=shares)
        tc, _, s_lat, s_up = clusters[k]
        t = rng.uniform(0.0, 1.0) if tc is None else np.clip(rng.normal(tc, 0.06), 0.0, 1.0)
        c = _bezier(P[0], P[1], P[2], np.array([t]))[0]
        tan = _bezier_d(P[0], P[1], P[2], np.array([t]))[0]
        tan /= np.linalg.norm(tan)
        side = np.cross(tan, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        up = np.cross(side, tan)
        o = offsets[k]
        pos = c + side * (o[0] + rng.normal(0, s_lat)) + up * (o[2] + rng.normal(0, s_up)) \
            + tan * (o[1] + rng.normal(0, 2.5))
        if any(np.linalg.norm(pos - q[0]) < 1.5 for q in placed):
            continue
        placed.append((pos, tan, k))
    obs = []
    # a few individuals passing close to the window, posed by hand
    for j, (xn, yn, d, head, bank, pose) in enumerate(solo):
        ob = bpy.data.objects.new(f"Bird_solo{j}", meshes[pose])
        coll.objects.link(ob)
        R = mathutils.Matrix.Rotation(math.radians(head - 90.0), 3, "Z") @ \
            mathutils.Matrix.Rotation(math.radians(4.0), 3, "X") @ mathutils.Matrix.Rotation(math.radians(bank), 3, "Y")
        ob.matrix_world = mathutils.Matrix.Translation(cam_to_world(xn, yn, d)) @ R.to_4x4()
        ob.scale = (1.25, 1.25, 1.25)
        obs.append(ob)
    for i, (pos, tan, k) in enumerate(placed):
        pose = names[rng.choice(len(names), p=weights)]
        ob = bpy.data.objects.new(f"Bird_{i:02d}", meshes[pose])
        coll.objects.link(ob)
        heading = math.atan2(tan[1], tan[0]) - math.pi / 2 + math.radians(yaw_c[k] + rng.normal(0, 8))
        climb = math.asin(np.clip(tan[2], -1, 1)) + math.radians(rng.normal(2, 6))
        bank = math.radians(rng.normal(0, 24))
        R = mathutils.Matrix.Rotation(heading, 3, "Z") @ mathutils.Matrix.Rotation(climb, 3, "X") @ \
            mathutils.Matrix.Rotation(bank, 3, "Y")
        ob.matrix_world = mathutils.Matrix.Translation(pos) @ R.to_4x4()
        s = rng.uniform(0.88, 1.12) * 1.22
        ob.scale = (s, s, s)
        obs.append(ob)
    return obs
