"""Snow valley seen through a cabin window: scene builder for Blender/Cycles.

Run with Blender's Python (bpy module or `blender -b -P build.py -- [options]`).
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import mathutils  # noqa: E402

import birds  # noqa: E402
import trees  # noqa: E402
import terrain  # noqa: E402
import window  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- settings ---
SUN_ELEVATION = 17.0     # degrees above horizon
SUN_ROTATION = -42.0     # degrees, 0 = +Y (down the valley), negative = to the left
CABIN_XY = (0.0, 0.0)
CAM_LOCAL = (0.0, -1.60, 1.50)     # camera relative to cabin floor / window centre
CAM_PITCH = -2.5         # degrees up
CAM_YAW = -1.0           # degrees, negative turns right
LENS = 35.0
FOCUS_DIST = 45.0
FSTOP = 11.0
# flock spine: three control points in camera space (x_ndc, y_ndc, distance)
FLOCK = [(-0.62, 0.30, 26.0), (0.10, 0.44, 42.0), (0.78, 0.30, 66.0)]
FLOCK_GROUPS = [  # t on spine, share, lateral(depth) sigma, vertical sigma  (None = stragglers)
    (0.12, 0.10, 3.0, 1.5), (0.42, 0.32, 3.6, 1.8), (0.62, 0.28, 3.4, 1.7),
    (0.86, 0.16, 2.6, 1.4), (None, 0.14, 5.0, 2.6)]
FLOCK_SOLO = [  # x_ndc, y_ndc, distance, heading (deg from +X towards +Y), bank, pose
    (-0.34, 0.47, 13.0, 12.0, 58.0, "glide"), (0.26, 0.16, 19.0, 20.0, 46.0, "level")]


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--quality", default="preview", choices=["draft", "preview", "final"])
    p.add_argument("--res", type=int, default=0, help="output width in px")
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--out", default=os.path.join(HERE, "renders", "preview.png"))
    p.add_argument("--save-blend", default="")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--only", default="", help="comma list: terrain,trees,window,birds")
    p.add_argument("--border", default="", help="x0,x1,y0,y1 normalised crop")
    return p.parse_args(argv)


from build_utils import NodeBuilder, new_material, new_mesh_object, principled  # noqa: E402


# ----------------------------------------------------------------- terrain ---
def terrain_material():
    m, nb = new_material("Terrain")
    geo = nb.node("ShaderNodeNewGeometry")
    sep = nb.node("ShaderNodeSeparateXYZ")
    nb.link(geo.outputs["Normal"], sep.inputs[0])
    pos = geo.outputs["Position"]
    camd = nb.node("ShaderNodeCameraData")
    a_forest = nb.node("ShaderNodeAttribute", attribute_name="forest").outputs["Fac"]

    def noise(scale, detail=4.0, rough=0.55):
        nd = nb.node("ShaderNodeTexNoise", in_Scale=scale, in_Detail=detail, in_Roughness=rough)
        nb.link(pos, nd.inputs["Vector"])
        return nd.outputs["Fac"]

    n_big = noise(1 / 90.0, 3)
    n_mid = noise(1 / 14.0, 4)
    n_small = noise(1 / 2.5, 3)
    n_fine = noise(1 / 0.35, 2)
    # Fall-line streaks: noise stretched along the local downslope direction (and z), short
    # across it -> couloirs and rock ribs running down the faces, the dominant pattern on
    # real snow mountains. A per-point rotated frame would scramble world-space noise, so
    # four fixed orientations are blended by how well each matches the local aspect.
    nx, ny = sep.outputs["X"], sep.outputs["Y"]
    hm = nb.math("ADD", nb.math("SQRT", nb.math("ADD", nb.math("MULTIPLY", nx, nx),
                                                 nb.math("MULTIPLY", ny, ny))), 1e-4)
    dx, dy = nb.math("DIVIDE", nx, hm), nb.math("DIVIDE", ny, hm)
    steep = nb.map_range(hm, 0.12, 0.35)  # no streaks on level ground
    wts = []
    for k in range(4):
        a = k * math.pi / 4
        c = nb.math("ADD", nb.math("MULTIPLY", dx, math.cos(a)), nb.math("MULTIPLY", dy, math.sin(a)))
        c2 = nb.math("MULTIPLY", c, c)
        wts.append(nb.math("POWER", c2, 4.0))
    wsum = nb.math("ADD", nb.math("ADD", wts[0], wts[1]), nb.math("ADD", wts[2], wts[3]))

    def fall_line_noise(l_long, l_short, detail, rough):
        acc = None
        for k in range(4):
            rot = nb.node("ShaderNodeMapping")
            nb.link(pos, rot.inputs["Vector"])
            rot.inputs["Rotation"].default_value = (0.0, 0.0, -k * math.pi / 4)
            sc = nb.node("ShaderNodeMapping")
            nb.link(rot.outputs[0], sc.inputs["Vector"])
            sc.inputs["Scale"].default_value = (1 / l_long, 1 / l_short, 1 / l_long)
            nd = nb.node("ShaderNodeTexNoise", in_Scale=1.0, in_Detail=detail, in_Roughness=rough)
            nb.link(sc.outputs[0], nd.inputs["Vector"])
            t = nb.math("MULTIPLY", nd.outputs["Fac"], wts[k])
            acc = t if acc is None else nb.math("ADD", acc, t)
        return nb.math("DIVIDE", acc, wsum)

    n_streak = fall_line_noise(230.0, 28.0, 4.0, 0.56)
    # Relief the far mesh cannot carry (its spacing reaches ~30 m at 12 km): the same ribs
    # as gentle bumps, plus broad swells. Band-limited on purpose: the bump finite difference
    # spans a whole pixel (5-15 m far away), so finer detail would alias into speckle.
    # Faded out near the camera, where the mesh itself is fine enough.
    n_relief = noise(1 / 70.0, 2, 0.5)
    rib = fall_line_noise(230.0, 28.0, 1.5, 0.5)
    relief = nb.math("ADD", nb.math("MULTIPLY", n_relief, 0.5), nb.math("MULTIPLY", rib, 0.8))
    relief = nb.math("MULTIPLY", relief, nb.map_range(camd.outputs["View Distance"], 150.0, 700.0))
    bump1 = nb.node("ShaderNodeBump", in_Strength=0.8, in_Distance=10.0)
    nb.link(relief, bump1.inputs["Height"])
    bsep = nb.node("ShaderNodeSeparateXYZ")
    nb.link(bump1.outputs[0], bsep.inputs[0])
    nz_b = bsep.outputs["Z"]
    # slope test perturbed by noise -> snow sticks to anything not too steep; on the faces
    # the raised ribs are wind-scoured rock and the couloirs between them hold snow
    s = nb.math("ADD", nz_b, nb.math("MULTIPLY", nb.math("SUBTRACT", n_big, 0.5), 0.20))
    s = nb.math("SUBTRACT", s, nb.math("MULTIPLY", nb.math("MULTIPLY", nb.math("SUBTRACT", n_streak, 0.5), steep), 0.46))
    s = nb.math("ADD", s, nb.math("MULTIPLY", nb.math("SUBTRACT", n_mid, 0.5), 0.07))
    s = nb.math("ADD", s, nb.math("MULTIPLY", nb.math("SUBTRACT", n_small, 0.5), 0.03))
    snow = nb.map_range(s, 0.53, 0.57)
    # layered rock with a light dusting of snow on ledges
    strata = nb.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z", in_Scale=0.012,
                     in_Distortion=9.0, in_Detail=4.0)
    nb.link(pos, strata.inputs["Vector"])
    rk = nb.math("ADD", nb.math("MULTIPLY", strata.outputs["Fac"], 0.6), nb.math("MULTIPLY", n_mid, 0.4))
    rock_col = nb.mix_rgb(rk, (0.028, 0.026, 0.025, 1), (0.10, 0.092, 0.085, 1))
    dust = nb.math("MULTIPLY", nb.map_range(nz_b, 0.25, 0.5), nb.map_range(n_small, 0.45, 0.75))
    rock_col = nb.mix_rgb(nb.math("MULTIPLY", dust, 0.55), rock_col, (0.7, 0.73, 0.78, 1))
    rock = principled(nb, rock_col, 0.85)
    snow_col = nb.mix_rgb(n_small, (0.80, 0.83, 0.88, 1), (0.88, 0.90, 0.94, 1))
    # far beyond the instanced trees: faint darker tint only
    far = nb.map_range(camd.outputs["View Distance"], 11500.0, 13000.0)
    ftint = nb.math("MULTIPLY", nb.math("MULTIPLY", a_forest, far), nb.map_range(n_fine, 0.25, 0.75, 0.3, 0.6))
    snow_col = nb.mix_rgb(ftint, snow_col, (0.22, 0.24, 0.25, 1))
    snow_b = principled(nb, snow_col, 0.6)
    snow_b.inputs["Specular IOR Level"].default_value = 0.35
    ground = nb.node("ShaderNodeMixShader")
    nb.link(snow, ground.inputs[0])
    nb.link(rock.outputs[0], ground.inputs[1])
    nb.link(snow_b.outputs[0], ground.inputs[2])
    # river: open dark water in the middle, snow-covered ice shelves at the margins.
    # Evaluated analytically per shading point (same curve as terrain.river_center).
    sxyz = nb.node("ShaderNodeSeparateXYZ")
    nb.link(pos, sxyz.inputs[0])
    X, Y = sxyz.outputs["X"], sxyz.outputs["Y"]

    def sin_term(amp, freq, phase):
        return nb.math("MULTIPLY", nb.math("SINE", nb.math("ADD", nb.math("MULTIPLY", Y, freq), phase)), amp)

    yb = nb.math("MAXIMUM", nb.math("SUBTRACT", Y, 1200.0), 0.0)
    vc = nb.math("ADD", sin_term(90.0, 1 / 2600.0, 0.2), nb.math("MULTIPLY", nb.math("MULTIPLY", yb, yb), 1.6e-5))
    rc = nb.math("ADD", vc, nb.math("ADD", sin_term(150.0, 1 / 460.0, 1.3), sin_term(55.0, 1 / 170.0, 0.4)))
    rc = nb.math("SUBTRACT", rc, 60.0)
    hw = nb.math("ADD", sin_term(2.0, 1 / 900.0, 0.0), 6.5)
    dr = nb.math("DIVIDE", nb.math("ABSOLUTE", nb.math("SUBTRACT", X, rc)), hw)
    wob = nb.math("MULTIPLY", nb.math("SUBTRACT", noise(1 / 30.0, 3), 0.5), 0.9)
    inside = nb.map_range(Y, 330.0, 420.0, interp="LINEAR")
    leads = nb.map_range(noise(1 / 380.0, 2), 0.47, 0.56)  # stretches of open water
    water_m = nb.math("MULTIPLY", nb.map_range(nb.math("ADD", dr, wob), 0.62, 0.50), inside)
    water_m = nb.math("MULTIPLY", water_m, leads)
    ice_m = nb.math("MULTIPLY", nb.map_range(nb.math("ADD", dr, nb.math("MULTIPLY", wob, 0.6)), 1.0, 0.85), inside)
    ice = principled(nb, (0.70, 0.76, 0.82), 0.35)
    water = principled(nb, (0.0, 0.0, 0.0), 0.07)
    water.inputs["IOR"].default_value = 1.33
    m1 = nb.node("ShaderNodeMixShader")
    nb.link(ice_m, m1.inputs[0])
    nb.link(ground.outputs[0], m1.inputs[1])
    nb.link(ice.outputs[0], m1.inputs[2])
    m2 = nb.node("ShaderNodeMixShader")
    nb.link(water_m, m2.inputs[0])
    nb.link(m1.outputs[0], m2.inputs[1])
    nb.link(water.outputs[0], m2.inputs[2])
    # bump: the far relief above, plus small wind-sculpted snow detail
    bump = nb.node("ShaderNodeBump", in_Strength=0.3, in_Distance=0.4)
    hb = nb.math("ADD", nb.math("MULTIPLY", n_mid, 1.0), nb.math("MULTIPLY", n_small, 0.3))
    nb.link(hb, bump.inputs["Height"])
    nb.link(bump1.outputs[0], bump.inputs["Normal"])
    nb.link(bump.outputs[0], rock.inputs["Normal"])
    nb.link(bump.outputs[0], snow_b.inputs["Normal"])
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(m2.outputs[0], out.inputs["Surface"])
    return m


def build_terrain(cam_xy, q):
    t = time.time()
    if q == "draft":
        kw = dict(dphi_dense=0.2, ratio=1.012, dphi_sparse=1.5)
    elif q == "preview":
        kw = dict(dphi_dense=0.1, ratio=1.005, dphi_sparse=1.0, phi_dense=(-27.0, 29.0))
    else:
        kw = dict(dphi_dense=0.06, ratio=1.0025, dphi_sparse=0.6, phi_dense=(-27.0, 29.0))
    verts, quads, info = terrain.polar_mesh_arrays(cam_xy[0], cam_xy[1], yaw_deg=-CAM_YAW, **kw)
    ob = new_mesh_object("Terrain", verts, quads)
    me = ob.data
    x, y = verts[:, 0], verts[:, 1]
    fo = trees.forest_density(x, y, verts[:, 2])
    at = me.attributes.new("forest", "FLOAT", "POINT")
    at.data.foreach_set("value", fo.astype(np.float32))
    ob.data.materials.append(terrain_material())
    print(f"terrain: {len(verts)} verts in {time.time() - t:.1f}s")
    return ob, info


# ------------------------------------------------------------------- world ---
def build_world():
    w = bpy.data.worlds.new("Sky")
    bpy.context.scene.world = w
    nt = w.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    nb = NodeBuilder(nt)
    sky = nb.node("ShaderNodeTexSky", sky_type="MULTIPLE_SCATTERING")
    sky.sun_elevation = math.radians(SUN_ELEVATION)
    sky.sun_rotation = math.radians(SUN_ROTATION)
    sky.sun_disc = True
    sky.altitude = 1200.0
    sky.air_density = 1.0
    sky.aerosol_density = 1.6
    bg = nb.node("ShaderNodeBackground")
    out = nb.node("ShaderNodeOutputWorld")
    nb.link(sky.outputs[0], bg.inputs[0])
    nb.link(bg.outputs[0], out.inputs["Surface"])
    return w


def build_atmosphere(density=5.2e-5):
    """Valley haze: a homogeneous scattering volume filling the lower atmosphere."""
    from window import box_mesh
    v, f = box_mesh((40000.0, 40000.0, 1.0))
    ob = new_mesh_object("Haze", v, f, smooth=False)
    ob.location = (0.0, 9000.0, 900.0)
    ob.scale = (1.0, 1.0, 2000.0)
    m, nb = new_material("Haze")
    pv = nb.node("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (0.62, 0.76, 1.0, 1.0)
    pv.inputs["Density"].default_value = density
    pv.inputs["Anisotropy"].default_value = 0.55
    out = nb.node("ShaderNodeOutputMaterial")
    nb.link(pv.outputs[0], out.inputs["Volume"])
    ob.data.materials.append(m)
    ob.visible_shadow = True
    return ob


def build_interior_light(anchor):
    ld = bpy.data.lights.new("RoomLamp", "AREA")
    ld.shape = "DISK"
    ld.size = 1.2
    ld.energy = 70.0
    ld.color = (1.0, 0.62, 0.34)
    lo = bpy.data.objects.new("RoomLamp", ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.parent = anchor
    lo.visible_glossy = False
    lo.visible_transmission = False
    lo.location = (-0.6, -3.0, 2.1)
    target = mathutils.Vector((0.0, 0.2, 1.3)) - mathutils.Vector(lo.location)
    lo.rotation_euler = target.to_track_quat("-Z", "Y").to_euler()
    fd = bpy.data.lights.new("RoomFill", "AREA")
    fd.shape = "DISK"
    fd.size = 1.0
    fd.energy = 28.0
    fd.color = (1.0, 0.66, 0.40)
    fo = bpy.data.objects.new("RoomFill", fd)
    bpy.context.scene.collection.objects.link(fo)
    fo.parent = anchor
    fo.visible_glossy = False
    fo.visible_transmission = False
    fo.location = (1.7, -2.4, 1.6)
    target = mathutils.Vector((-1.4, 0.0, 1.4)) - mathutils.Vector(fo.location)
    fo.rotation_euler = target.to_track_quat("-Z", "Y").to_euler()
    return lo


# ------------------------------------------------------------------ camera ---
def build_camera(cabin_z):
    cd = bpy.data.cameras.new("Camera")
    cd.lens = LENS
    cd.sensor_width = 36.0
    cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 0.05
    cd.clip_end = 60000.0
    co = bpy.data.objects.new("Camera", cd)
    bpy.context.scene.collection.objects.link(co)
    co.location = (CABIN_XY[0] + CAM_LOCAL[0], CABIN_XY[1] + CAM_LOCAL[1], cabin_z + CAM_LOCAL[2])
    co.rotation_euler = (math.radians(90.0 + CAM_PITCH), 0.0, math.radians(CAM_YAW))
    cd.dof.use_dof = True
    cd.dof.focus_distance = FOCUS_DIST
    cd.dof.aperture_fstop = FSTOP
    cd.dof.aperture_blades = 7
    cd.dof.aperture_rotation = math.radians(10)
    bpy.context.scene.camera = co
    return co


# ------------------------------------------------------------------ render ---
def setup_render(args):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    width = args.res or {"draft": 480, "preview": 900, "final": 2400}[args.quality]
    sc.render.resolution_x = width
    sc.render.resolution_y = int(round(width * 2 / 3))
    sc.render.resolution_percentage = 100
    cy.samples = args.samples or {"draft": 16, "preview": 64, "final": 160}[args.quality]
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02 if args.quality != "final" else 0.012
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.max_bounces = 12
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 3
    cy.transmission_bounces = 8
    cy.transparent_max_bounces = 24
    cy.volume_bounces = 1
    cy.sample_clamp_indirect = 8.0
    cy.use_light_tree = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast"
    sc.view_settings.exposure = -3.3
    sc.render.film_transparent = False
    if args.out.lower().endswith(".exr"):
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "16"
        sc.render.image_settings.exr_codec = "ZIP"
    else:
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_depth = "16"
    sc.render.filepath = args.out
    if args.border:
        x0, x1, y0, y1 = (float(v) for v in args.border.split(","))
        sc.render.use_border = True
        sc.render.use_crop_to_border = True
        sc.render.border_min_x, sc.render.border_max_x = x0, x1
        sc.render.border_min_y, sc.render.border_max_y = y0, y1


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    only = set(args.only.split(",")) if args.only else None
    cabin_z = float(terrain.height(np.array([CABIN_XY[0]]), np.array([CABIN_XY[1]]))[0]) + 0.7
    cam = build_camera(cabin_z)
    build_world()
    setup_render(args)
    if only is None or "terrain" in only:
        _, grid = build_terrain((cam.location.x, cam.location.y), args.quality)
        if only is None or "trees" in only:
            hidden = bpy.data.collections.new("TreeVariants")
            bpy.context.scene.collection.children.link(hidden)
            hidden.hide_render = True
            hidden.hide_viewport = True
            fcoll = bpy.data.collections.new("Forest")
            bpy.context.scene.collection.children.link(fcoll)
            trees.build_forest(hidden, fcoll, (cam.location.x, cam.location.y), -CAM_YAW,
                               lambda x, y: terrain.grid_height(grid, x, y), args.quality)
    if only is None or "window" in only:
        anchor = bpy.data.objects.new("Cabin", None)
        bpy.context.scene.collection.objects.link(anchor)
        anchor.location = (CABIN_XY[0], CABIN_XY[1], cabin_z)
        coll = bpy.data.collections.new("Cabin")
        bpy.context.scene.collection.children.link(coll)
        window.build_window(anchor, coll)
        build_interior_light(anchor)
    if only is None or "haze" in only:
        build_atmosphere()
    if only is None or "birds" in only:
        coll = bpy.data.collections.new("Flock")
        bpy.context.scene.collection.children.link(coll)
        bpy.context.view_layer.update()
        birds.build_flock(cam, coll, FLOCK, n=68, clusters=FLOCK_GROUPS, solo=FLOCK_SOLO)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend, compress=True)
    if not args.no_render:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"render: {time.time() - t:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
