"""Short clip: the flock streams past the cabin window and away into the valley.

The camera never moves, so nothing but the birds has to be rendered per frame:

1. plate   - the scene without birds, once, at high quality:
             build.py --quality final --res 1920 --samples 128 --only terrain,trees,window,haze
                      --out anim/plate.exr
2. mask    - how much of the outside each pixel of glass lets through (frost hides the
             birds behind it), once, with the same lens and depth of field.
3. birds   - per frame, only the birds over a transparent film, with real motion blur
             (180 degree shutter); the window, the walls and the terrain are holdouts, so
             the frame, the mullions and the near slope cover the birds that pass behind
             them, while the snow still lights them from below.
4. comp    - plate * (1 - alpha * T) + birds * T, graded like the still (AgX) and
             encoded with ffmpeg.

At T_STILL seconds the birds are exactly where the still (build.py) has them.

Usage (Blender's Python, e.g. the PyPI bpy module):
    python animate.py mask  --res 1920 --samples 256 --out anim/mask.exr
    python animate.py birds --res 1920 --out anim/birds [--frames 1-240] [--samples 64]
    python animate.py comp  --plate anim/plate.exr --mask anim/mask.exr --birds anim/birds
                            --out anim/frames --video renders/snow_valley_birds.mp4
    python animate.py tracks --out tracks       (debug: closest approaches, birds in frame)
"""
import argparse
import glob
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import mathutils  # noqa: E402

import birds  # noqa: E402
import build  # noqa: E402
import terrain  # noqa: E402
import window  # noqa: E402

FPS = 24
DURATION = 10.0         # s
T_STILL = 4.0           # s: the moment of the still
SPEED = 11.0            # m/s along the flock route (ravens cruise at 10-14)
SOLO_SPEED = 10.5
G = 9.81
GLASS_T = 0.955         # clear-glass transmission (Fresnel loss of the thin pane)

# One wing beat, phase -> (dihedral, wrist, sweep, hand_sweep, twist). Downstroke with the
# wing spread (~55 % of the beat), upstroke with the hand folded back.
CYCLE = [
    (0.00, birds.POSES["up_high"]),
    (0.14, birds.POSES["up_mid"]),
    (0.28, birds.POSES["level"]),
    (0.40, birds.POSES["down_mid"]),
    (0.52, birds.POSES["down_low"]),
    (0.66, (-20.0, -20.0, 12.0, 35.0, 2.0)),
    (0.80, birds.POSES["tuck"]),
    (0.92, (48.0, -34.0, 20.0, 45.0, -8.0)),
]
POSE_PHASE = {"up_high": 0.0, "up_mid": 0.14, "level": 0.28, "down_mid": 0.40,
              "down_low": 0.52, "tuck": 0.80}
GLIDE = np.array(birds.POSES["glide"], float)
_CPH = np.array([c[0] for c in CYCLE])
_CV = np.array([c[1] for c in CYCLE], float)


def cycle_params(phase):
    """Wing parameters along the beat: periodic Catmull-Rom through the CYCLE keys."""
    p = phase % 1.0
    n = len(_CPH)
    k = int(np.searchsorted(_CPH, p, side="right")) - 1
    a = _CPH[k]
    b = _CPH[k + 1] if k + 1 < n else 1.0
    u = (p - a) / (b - a)
    pm, p0, p1, p2 = _CV[(k - 1) % n], _CV[k], _CV[(k + 1) % n], _CV[(k + 2) % n]
    return 0.5 * (2 * p0 + (p1 - pm) * u + (2 * pm - 5 * p0 + 4 * p1 - p2) * u * u
                  + (3 * p0 - pm - 3 * p1 + p2) * u ** 3)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------- scene ---
def base_scene(res, samples, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cabin_z = float(terrain.height(np.array([build.CABIN_XY[0]]), np.array([build.CABIN_XY[1]]))[0]) + 0.7
    cam = build.build_camera(cabin_z)
    build.build_world()
    build.setup_render(argparse.Namespace(quality="preview", res=res, samples=samples, out=out, border=""))
    return cam, cabin_z


def camera_holdout(mat):
    """Camera rays see a holdout, every other ray (light bouncing onto the birds) the real
    material. Cycles skips the unused side of a mix, so the costly snow/rock shader is only
    evaluated for the few rays that come off a bird (an object holdout evaluates it first)."""
    nt = mat.node_tree
    out = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL" and nd.is_active_output)
    src = out.inputs["Surface"].links[0].from_socket
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(src, mix.inputs[1])
    nt.links.new(nt.nodes.new("ShaderNodeHoldout").outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def add_window(cabin_z):
    anchor = bpy.data.objects.new("Cabin", None)
    bpy.context.scene.collection.objects.link(anchor)
    anchor.location = (build.CABIN_XY[0], build.CABIN_XY[1], cabin_z)
    coll = bpy.data.collections.new("Cabin")
    bpy.context.scene.collection.children.link(coll)
    panes = window.build_window(anchor, coll)
    return coll, panes


# ---------------------------------------------------------------- flock ---
class Flight:
    """Positions, attitudes and wing poses of every bird as functions of time."""

    def __init__(self, cam, obs, seed=11):
        rng = np.random.default_rng(seed)
        self.obs = obs
        sc = bpy.context.scene
        cd = cam.data
        aspect = sc.render.resolution_y / sc.render.resolution_x
        tan_x = (cd.sensor_width / 2.0) / cd.lens
        tan_y = tan_x * aspect
        M = cam.matrix_world

        def c2w(xn, yn, d):
            v = mathutils.Vector((xn * tan_x, yn * tan_y, -1.0)).normalized()
            return np.array(M @ (v * d))

        # the flock route: the still's bezier spine, extended at both ends (see _build_route)
        self.P = tuple(c2w(*c) for c in build.FLOCK)
        self._build_route()

        self.solo_n = sum(1 for ob in obs if ob.name.startswith("Bird_solo"))
        self.birds = []
        for i, ob in enumerate(obs):
            mw = ob.matrix_world
            pos = np.array(mw.translation)
            R = np.array(mw.to_3x3().normalized())
            fwd = R @ np.array([0.0, 1.0, 0.0])
            up_b = R @ np.array([0.0, 0.0, 1.0])
            heading = math.atan2(fwd[1], fwd[0]) - math.pi / 2
            climb = math.asin(np.clip(fwd[2], -1, 1))
            # bank = rotation about the forward axis, measured from the level attitude
            lvl = np.array(mathutils.Matrix.Rotation(heading, 3, "Z") @ mathutils.Matrix.Rotation(climb, 3, "X"))
            bank = math.atan2(np.dot(up_b, lvl[:, 0]), np.dot(up_b, lvl[:, 2]))
            pose = ob.data.name.split("_", 1)[1].split(".")[0]
            b = dict(pos0=pos, scale=ob.scale[0], pose=pose, solo=i < self.solo_n,
                     still_heading=heading, still_climb=climb, still_bank=bank)
            # wing beat: 2.9-3.6 Hz, phase matching the still's pose at T_STILL
            b["freq"] = rng.uniform(2.9, 3.6)
            b["phase0"] = POSE_PHASE.get(pose, rng.uniform(0, 1))
            # flap / glide alternation from a slow random signal, gliding ~25 % of the time
            kk = 3
            b["gw"] = rng.uniform(2 * math.pi / 6.0, 2 * math.pi / 2.5, kk)
            b["gp"] = rng.uniform(0, 2 * math.pi, kk)
            b["ga"] = rng.uniform(0.5, 1.0, kk)
            n0 = float(np.sum(b["ga"] * np.sin(b["gp"])))
            b["goff"] = (-0.9 if pose == "glide" else 0.6) - n0
            # vertical undulation of the flight line
            b["vw"] = rng.uniform(2 * math.pi / 4.5, 2 * math.pi / 2.5)
            b["vp"] = rng.uniform(0, 2 * math.pi)
            b["va"] = rng.uniform(0.15, 0.45)
            self.birds.append(b)

        # route coordinates of the flock birds (solo birds fly their own straight lines)
        for b in self.birds:
            if b["solo"]:
                continue
            b["s0"] = self._closest_s(b["pos0"])
            c, tn, sd, up = self._at(b["s0"])
            d = b["pos0"] - c
            b["off"] = np.array([np.dot(d, sd), np.dot(d, up), np.dot(d, tn)])
        # weaving: bank oscillation with the matching sideways drift, kept small next to
        # close neighbours so that nobody flies through anybody
        P = np.array([b["pos0"] for b in self.birds])
        for i, b in enumerate(self.birds):
            dmin = np.sort(np.linalg.norm(P - P[i], axis=1))[1]
            b["ww"] = rng.uniform(2 * math.pi / 5.0, 2 * math.pi / 2.5)
            base = 0.0 if b["solo"] else self._path_bank(b["s0"])
            want = b["still_bank"] - base
            amp = max(abs(want), math.radians(rng.uniform(8.0, 20.0)))
            b["bamp"] = amp
            x = np.clip(want / amp, -1.0, 1.0)
            b["bph"] = math.asin(x) if rng.uniform() < 0.5 else math.pi - math.asin(x)
            lat = 0.35 * G * math.tan(min(amp, math.radians(40.0))) / b["ww"] ** 2
            b["lat"] = min(lat, 0.15 * dmin)
            b["va"] = min(b["va"], 0.15 * dmin)
        # constant attitude offsets from the still (crab / pitch), within reason
        for b in self.birds:
            b["dyaw"] = 0.0
            b["dclimb"] = 0.0
            p, R = self.pose_at(b, T_STILL, attitude_offsets=False)
            fwd = R @ np.array([0.0, 1.0, 0.0])
            h = math.atan2(fwd[1], fwd[0]) - math.pi / 2
            c = math.asin(np.clip(fwd[2], -1, 1))
            dy = (b["still_heading"] - h + math.pi) % (2 * math.pi) - math.pi
            b["dyaw"] = float(np.clip(dy, math.radians(-12), math.radians(12)))
            b["dclimb"] = float(np.clip(b["still_climb"] - c, math.radians(-10), math.radians(10)))
        # neighbours that drift within wing reach of each other bob up and down together
        ts = np.arange(0.0, DURATION + 1e-6, 0.25)
        P = np.array([[self.position(b, t) for b in self.birds] for t in ts])
        for i in range(len(self.birds)):
            for j in range(i + 1, len(self.birds)):
                if np.min(np.linalg.norm(P[:, i] - P[:, j], axis=1)) < 1.3:
                    for key in ("vw", "vp", "va", "ww", "bph", "lat"):
                        self.birds[j][key] = self.birds[i][key]
        # topology of the shared bird mesh: body, right wing, left wing, tail
        self.wv, _ = birds.wing_geometry()
        self.nw = len(self.wv)

    # route geometry -------------------------------------------------------
    def _spine(self, u):
        P0, P1, P2 = self.P
        u = np.asarray(u, float)[..., None]
        return (1 - u) ** 2 * P0 + 2 * (1 - u) * u * P1 + u ** 2 * P2

    def _build_route(self, pre=90.0, post=180.0, cut=30.0, ds=0.05):
        """Arc-length table of the route: the bezier of the still for its first `cut` metres
        (the birds keep their offsets from it, so at T_STILL they are exactly where the still
        has them, wherever the route goes after that); before it
        the birds come down from above the cabin's left side (the bezier climbs ~10 deg at
        its start, which continued backwards would run into the terrace); after it they
        bank left and head back across into the valley instead of following the parabola
        off the right edge of the frame (the window ends well before that edge)."""
        u = np.linspace(0.0, 1.0, 20001)
        pb = self._spine(u)
        sb = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pb, axis=0), axis=1))])
        S = min(cut, sb[-1])
        s_mid = np.arange(0.0, S, ds)
        p_mid = np.stack([np.interp(s_mid, sb, pb[:, k]) for k in range(3)], 1)
        d = np.gradient(p_mid, ds, axis=0)
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        ga = np.arcsin(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1))
        k_th0 = (th[40] - th[0]) / (40 * ds)
        k_th1 = (th[-1] - th[-41]) / (40 * ds)

        def march(p_start, th0, ga0, s_arr, kth, gam):
            """Integrate the route from p_start along s_arr (step +-ds)."""
            th_ = th0 + np.concatenate([[0.0], np.cumsum(kth[1:] * np.diff(s_arr))])
            dirs = np.stack([np.cos(gam) * np.cos(th_), np.cos(gam) * np.sin(th_), np.sin(gam)], 1)
            steps = dirs[1:] * np.diff(s_arr)[:, None]
            pos = p_start + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])
            return pos, th_, gam

        # before: the stream drops in from behind the cabin's left side, diving, and pulls
        # up into the still's curve (heading rate continuous at P0)
        s_pre = -np.arange(0.0, pre + ds, ds)
        fade0 = k_th0 * smoothstep(-8.0, 0.0, s_pre)
        hump = smoothstep(-28.0, -16.0, s_pre) * (1.0 - smoothstep(-6.0, 0.0, s_pre))
        entry = math.radians(72.0)                 # heading far back: mostly away from the cabin
        k_e = (th[0] - np.sum(fade0[1:]) * ds - entry) / (np.sum(hump[1:]) * ds)
        kth = fade0 + k_e * hump
        gam = ga[0] + (math.radians(-11.0) - ga[0]) * smoothstep(0.0, -18.0, s_pre)
        p_pre, th_pre, ga_pre = march(p_mid[0], th[0], ga[0], s_pre, kth, gam)
        # after: ease out of the right-hand curve, a gentle left turn onto the valley axis
        s_post = np.arange(0.0, post + ds, ds)
        bump = smoothstep(2.0, 16.0, s_post) * (1.0 - smoothstep(30.0, 50.0, s_post))
        fade = k_th1 * (1.0 - smoothstep(0.0, 12.0, s_post))
        target = math.radians(104.0)                # back across towards the valley axis
        base = th[-1] + np.sum(fade[1:]) * ds
        k_l = (target - base) / (np.sum(bump[1:]) * ds)
        kth = fade + k_l * bump
        gam = ga[-1] + (math.radians(1.5) - ga[-1]) * smoothstep(0.0, 30.0, s_post)
        p_end = np.array([np.interp(S, sb, pb[:, k]) for k in range(3)])
        p_post, th_post, ga_post = march(p_end, th[-1], ga[-1], s_post, kth, gam)

        s_all = np.concatenate([s_pre[::-1], s_mid[1:], S + s_post])
        p_all = np.concatenate([p_pre[::-1], p_mid[1:], p_post])
        th_all = np.concatenate([th_pre[::-1], th[1:], th_post])
        ga_all = np.concatenate([ga_pre[::-1], ga[1:], ga_post])
        tn = np.stack([np.cos(ga_all) * np.cos(th_all), np.cos(ga_all) * np.sin(th_all), np.sin(ga_all)], 1)
        sd = np.cross(tn, [0.0, 0.0, 1.0])
        sd /= np.linalg.norm(sd, axis=1)[:, None]
        up = np.cross(sd, tn)
        # bank of a coordinated turn: tan(bank) = v^2 * curvature / g (right turn = +)
        curv = np.gradient(th_all, s_all)
        self.route_bank = -np.arctan(SPEED ** 2 * curv / G)
        self.route_s, self.route_p, self.route_t, self.route_sd, self.route_up = s_all, p_all, tn, sd, up

    def _at(self, s):
        i = float(np.interp(s, self.route_s, np.arange(len(self.route_s))))
        i0 = min(int(i), len(self.route_s) - 2)
        f = i - i0

        def lerp(a):
            return a[i0] * (1 - f) + a[i0 + 1] * f
        tn, sd, up = lerp(self.route_t), lerp(self.route_sd), lerp(self.route_up)
        return lerp(self.route_p), tn / np.linalg.norm(tn), sd / np.linalg.norm(sd), up / np.linalg.norm(up)

    def _path_bank(self, s):
        return float(np.interp(s, self.route_s, self.route_bank))

    def _closest_s(self, p):
        d = np.linalg.norm(self.route_p - p, axis=1)
        return float(self.route_s[np.argmin(d)])

    # motion ---------------------------------------------------------------
    def position(self, b, t):
        dt = t - T_STILL
        lat = -b["lat"] * (math.sin(b["ww"] * dt + b["bph"]) - math.sin(b["bph"]))
        ver = b["va"] * (math.sin(b["vw"] * dt + b["vp"]) - math.sin(b["vp"]))
        if b["solo"]:
            h = b["still_heading"] + math.pi / 2
            fwd = np.array([math.cos(h), math.sin(h), 0.0])
            sd = np.cross(fwd, [0.0, 0.0, 1.0])
            return b["pos0"] + fwd * SOLO_SPEED * dt + sd * lat + np.array([0.0, 0.0, ver])
        s = b["s0"] + SPEED * dt
        c, tn, sd, up = self._at(s)
        o = b["off"]
        # the stream is shallower while it dives in past the cabin, then opens up
        squeeze = 0.45 + 0.55 * float(smoothstep(-24.0, 0.0, s))
        return c + sd * (o[0] + lat) + up * (o[1] * squeeze + ver) + tn * o[2]

    def pose_at(self, b, t, attitude_offsets=True):
        h = 1.0 / 240.0
        pa, p, pb = self.position(b, t - h), self.position(b, t), self.position(b, t + h)
        fwd = (pb - pa) / np.linalg.norm(pb - pa)
        heading = math.atan2(fwd[1], fwd[0]) - math.pi / 2
        climb = math.asin(np.clip(fwd[2], -1, 1))
        dt = t - T_STILL
        if b["solo"]:
            # a quick roll into a bank as it passes the window, then level again
            bank = b["still_bank"] * math.exp(-(dt / 1.0) ** 2) \
                + math.radians(8.0) * math.sin(b["ww"] * dt + b["bph"])
        else:
            bank = b["bamp"] * math.sin(b["ww"] * dt + b["bph"]) + self._path_bank(b["s0"] + SPEED * dt)
        if attitude_offsets:
            heading += b["dyaw"]
            climb += b["dclimb"]
        R = mathutils.Matrix.Rotation(heading, 3, "Z") @ mathutils.Matrix.Rotation(climb, 3, "X") \
            @ mathutils.Matrix.Rotation(bank, 3, "Y")
        return p, np.array(R)

    def glide_amount(self, b, t):
        n = float(np.sum(b["ga"] * np.sin(b["gw"] * (t - T_STILL) + b["gp"]))) + b["goff"]
        return float(smoothstep(-0.15, -0.55, n))

    def wing_params(self, b, t):
        g = self.glide_amount(b, t)
        flap = cycle_params(b["phase0"] + b["freq"] * (t - T_STILL))
        return (1 - g) * flap + g * GLIDE

    # Blender side -----------------------------------------------------------
    def prepare_meshes(self):
        """Give every bird its own copy of the mesh, flagged as deforming for motion blur."""
        for ob, b in zip(self.obs, self.birds):
            me = ob.data.copy()
            ob.data = me
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            b["co"] = co.reshape(-1, 3)
            # locate the wings in the vertex list: body, right wing, left wing, tail
            right = birds.posed_wing(self.wv, *birds.POSES[b["pose"]], side=1)
            hits = [k for k in range(len(b["co"]) - self.nw)
                    if np.allclose(b["co"][k:k + 3], right[:3], atol=1e-5)]
            assert hits, "wing vertices not found"
            b["w0"] = hits[0]
            # a do-nothing deform modifier: tells Cycles the mesh deforms over time
            md = ob.modifiers.new("deform", "DISPLACE")
            md.strength = 0.0
            ob.cycles.use_motion_blur = True
            ob.cycles.use_deform_motion = True

    def apply(self, t):
        for ob, b in zip(self.obs, self.birds):
            p, R = self.pose_at(b, t)
            M = mathutils.Matrix(R.tolist()).to_4x4()
            M.translation = mathutils.Vector(p.tolist())
            ob.matrix_world = M @ mathutils.Matrix.Diagonal((b["scale"],) * 3 + (1.0,))
            prm = self.wing_params(b, t)
            co = b["co"]
            k = b["w0"]
            co[k:k + self.nw] = birds.posed_wing(self.wv, *prm, side=1)
            co[k + self.nw:k + 2 * self.nw] = birds.posed_wing(self.wv, *prm, side=-1)
            ob.data.vertices.foreach_set("co", co.ravel())
            ob.data.update()


def make_flock(cam):
    coll = bpy.data.collections.new("Flock")
    bpy.context.scene.collection.children.link(coll)
    bpy.context.view_layer.update()
    obs = birds.build_flock(cam, coll, build.FLOCK, n=68, clusters=build.FLOCK_GROUPS, solo=build.FLOCK_SOLO)
    return Flight(cam, obs)


def frame_time(scene):
    return (scene.frame_current - 1 + scene.frame_subframe) / FPS


# ---------------------------------------------------------------- passes ---
def cmd_birds(a):
    cam, cabin_z = base_scene(a.res, a.samples, os.path.join(a.out, "b.exr"))
    sc = bpy.context.scene
    ter, _ = build.build_terrain((cam.location.x, cam.location.y), "preview")
    if a.object_holdout:
        ter.is_holdout = True
    else:
        camera_holdout(ter.data.materials[0])   # hides birds behind the near slope, still lights them
    coll, panes = add_window(cabin_z)
    for ob in coll.objects:
        if ob in panes:
            ob.hide_render = True  # glass and frost come from the mask in comp
        else:
            ob.is_holdout = True
    # a bird can only be seen through the glass: render just that rectangle (with a margin
    # for the lens blur of the frame); the rest of the image stays transparent
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    corners = [world_to_camera_view(sc, cam, ob.matrix_world @ mathutils.Vector(c))
               for ob in panes for c in ob.bound_box]
    xs, ys, m = [c.x for c in corners], [c.y for c in corners], 0.01
    sc.render.use_border = True
    sc.render.use_crop_to_border = False
    sc.render.border_min_x, sc.render.border_max_x = max(0.0, min(xs) - m), min(1.0, max(xs) + m)
    sc.render.border_min_y, sc.render.border_max_y = max(0.0, min(ys) - m), min(1.0, max(ys) + m)
    print("border x %.3f-%.3f y %.3f-%.3f" % (sc.render.border_min_x, sc.render.border_max_x,
                                              sc.render.border_min_y, sc.render.border_max_y))
    # the haze still dims the sunlight that reaches the birds, but is not drawn: the plate
    # already has it, and over 10-100 m it adds nothing in front of a bird
    build.build_atmosphere().visible_camera = False
    fl = make_flock(cam)
    fl.prepare_meshes()
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.use_motion_blur = not a.no_blur
    sc.render.motion_blur_shutter = 0.5          # 180 degree shutter
    sc.render.use_persistent_data = True
    sc.render.use_lock_interface = True
    sc.cycles.adaptive_threshold = 0.02
    # the automatic minimum for this threshold is ~52 samples, spent mostly on empty sky and
    # holdouts; Cycles keeps sampling the neighbours of any pixel that has not converged
    sc.cycles.adaptive_min_samples = a.min_samples
    sc.cycles.use_denoising = not a.no_denoise
    f0, f1 = (int(v) for v in a.frames.split("-"))
    step = a.step
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end, sc.frame_step = f0, f1, step
    sc.render.filepath = os.path.join(a.out, "b_####")

    def on_frame(scene, depsgraph=None):
        fl.apply(frame_time(scene))

    bpy.app.handlers.frame_change_pre.append(on_frame)
    stamp = [time.time()]

    def on_done(scene, depsgraph=None):
        now = time.time()
        print(f"frame {scene.frame_current}: {now - stamp[0]:.1f}s", flush=True)
        stamp[0] = now

    bpy.app.handlers.render_post.append(on_done)
    sc.frame_set(f0)
    os.makedirs(a.out, exist_ok=True)
    bpy.ops.render.render(animation=True)


def cmd_mask(a):
    cam, cabin_z = base_scene(a.res, a.samples, a.out)
    sc = bpy.context.scene
    w = sc.world
    for nd in list(w.node_tree.nodes):
        if nd.type == "TEX_SKY":
            w.node_tree.nodes.remove(nd)
    bg = next(nd for nd in w.node_tree.nodes if nd.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0, 0, 0, 1)
    coll, panes = add_window(cabin_z)
    for ob in coll.objects:
        if ob not in panes:
            ob.hide_render = True
    # glass shader -> emission of the clear (unfrosted) fraction
    mat = panes[0].data.materials[0]
    nt = mat.node_tree
    out = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL")
    mix = out.inputs["Surface"].links[0].from_node
    frost = mix.inputs[0].links[0].from_socket
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(frost, inv.inputs[1])
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(inv.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.render.film_transparent = False
    bpy.ops.render.render(write_still=True)
    print("mask ->", a.out)


def read_exr(path):
    import OpenEXR
    with OpenEXR.File(path) as f:      # the channel dict empties when the file closes
        ch = f.channels()
        for key in ("RGBA", "RGB"):
            if key in ch:
                return ch[key].pixels.astype(np.float32)
        raise ValueError(f"{path}: channels {list(ch)}")


def cmd_comp(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    vs = sc.view_settings
    vs.view_transform = "AgX"
    vs.look = a.look
    vs.exposure = a.exposure
    s = sc.render.image_settings
    s.file_format = "PNG"
    s.color_mode = "RGB"
    s.color_depth = "8"
    plate = read_exr(a.plate)[..., :3]
    T = read_exr(a.mask)[..., :1] * GLASS_T
    H, W = plate.shape[:2]
    img = bpy.data.images.new("comp", W, H, alpha=True, float_buffer=True)
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.birds, "b_*.exr")))
    buf = np.ones((H, W, 4), np.float32)
    for k, fn in enumerate(files):
        b = read_exr(fn)
        al = b[..., 3:4]
        buf[..., :3] = plate * (1.0 - al * T) + b[..., :3] * T
        img.pixels.foreach_set(buf[::-1].ravel())
        img.save_render(os.path.join(a.out, f"f_{k + 1:04d}.png"), scene=sc)
        if k % 24 == 0:
            print("comp", k + 1, "/", len(files), flush=True)
    if a.video:
        os.makedirs(os.path.dirname(os.path.abspath(a.video)), exist_ok=True)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps or FPS),
               "-i", os.path.join(a.out, "f_%04d.png"), "-c:v", "libx264", "-preset", "slow",
               "-crf", str(a.crf), "-tune", "film", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               a.video]
        subprocess.run(cmd, check=True)
        print("video ->", a.video)


def cmd_tracks(a):
    """Debug: the closest approaches over the clip, how many birds are in frame, and every
    bird's screen position each 1/8 s (saved to <out>.npy: t, solo, x, y, depth)."""
    from bpy_extras.object_utils import world_to_camera_view
    cam, cabin_z = base_scene(a.res, 16, "x.png")
    sc = bpy.context.scene
    fl = make_flock(cam)
    pts, dmin, camd, clear = [], 1e9, 1e9, (1e9, 0.0, -1)
    for t in np.arange(0.0, DURATION + 1e-6, 1.0 / 8.0):
        P = []
        for b in fl.birds:
            p, _ = fl.pose_at(b, t)
            P.append(p)
            v = world_to_camera_view(sc, cam, mathutils.Vector(p.tolist()))
            pts.append((t, b["solo"], v.x, v.y, v.z))
            camd = min(camd, v.z)
        P = np.array(P)
        D = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P)) * 1e9
        dmin = min(dmin, D.min())
        clr = P[:, 2] - terrain.height(P[:, 0], P[:, 1])
        if clr.min() < clear[0]:
            clear = (float(clr.min()), float(t), int(np.argmin(clr)))
    print(f"closest pair over the clip: {dmin:.2f} m, closest to camera: {camd:.1f} m")
    print(f"lowest above the terrain: {clear[0]:.1f} m (t={clear[1]:.2f}s, bird {clear[2]})")
    np.save(a.out + ".npy", np.array(pts))
    for t in (0.0, 2.0, T_STILL, 6.0, DURATION):
        sel = [p for p in pts if abs(p[0] - t) < 1e-6]
        vis = sum(1 for p in sel if 0 <= p[2] <= 1 and 0 <= p[3] <= 1)
        print(f"t={t:.1f}s: {vis} of {len(sel)} birds in frame")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["birds", "mask", "comp", "tracks"])
    p.add_argument("--res", type=int, default=1920)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", default=f"1-{int(round(DURATION * FPS))}")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--plate")
    p.add_argument("--mask")
    p.add_argument("--birds")
    p.add_argument("--video", default="")
    p.add_argument("--fps", type=float, default=0)
    p.add_argument("--crf", type=int, default=17)
    p.add_argument("--exposure", type=float, default=-3.15)
    p.add_argument("--look", default="AgX - Medium High Contrast")
    p.add_argument("--min-samples", type=int, default=16, help="birds: adaptive sampling minimum")
    p.add_argument("--no-denoise", action="store_true", help="birds: skip the denoiser")
    p.add_argument("--no-blur", action="store_true", help="birds: no motion blur")
    p.add_argument("--object-holdout", action="store_true", help="birds: plain object holdout for the terrain (slow)")
    a = p.parse_args(argv)
    {"birds": cmd_birds, "mask": cmd_mask, "comp": cmd_comp, "tracks": cmd_tracks}[a.cmd](a)


if __name__ == "__main__":
    main()
