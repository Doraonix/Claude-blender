"""Snowy valley heightfield and a camera-centred polar mesh for it."""
import numpy as np
from noise import Perlin, fbm, ridged, smoothstep, smax

P1, P2, P3, P4, P5, P6 = (Perlin(s) for s in (11, 23, 37, 41, 53, 67))


def valley_center(y):
    """x position of the valley axis as a function of distance y (valley bends right)."""
    y = np.asarray(y, dtype=np.float64)
    return 90.0 * np.sin(y / 2600.0 + 0.2) - 20.0 + 1.6e-5 * np.maximum(y - 1200.0, 0.0) ** 2


def river_center(y):
    """Meandering river on the valley floor."""
    y = np.asarray(y, dtype=np.float64)
    return valley_center(y) + 150.0 * np.sin(y / 460.0 + 1.3) + 55.0 * np.sin(y / 170.0 + 0.4) - 40.0


def river_width(y):
    return 13.0 + 4.0 * np.sin(np.asarray(y) / 900.0)


def _fp(fp, scale):
    return None if fp is None else fp / scale


def mountains(x, y, fp=None):
    wx = x + 900.0 * fbm(P1, x / 7000.0, y / 7000.0, 4)
    wy = y + 900.0 * fbm(P2, x / 7000.0 + 5.2, y / 7000.0 + 1.3, 4)
    R = ridged(P4, wx / 7500.0 + 0.37, wy / 7500.0 - 0.21, 9, h=1.15, gain=2.4, fp=_fp(fp, 7500.0))
    big = fbm(P6, x / 16000.0, y / 16000.0, 3)
    return 2300.0 * np.clip(R - 0.18, 0.0, None) * (0.85 + 0.35 * big), R


def height(x, y, fp=None):
    """Terrain height (m). fp: optional per-point sampling footprint in metres; detail
    finer than ~2 footprints is filtered out so a coarse far mesh does not alias."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x - valley_center(y)
    side = np.where(d < 0.0, -d * 1.1, d)
    floor_half = 360.0 + 110.0 * fbm(P3, y / 2100.0, 0.5, 3)
    m, R = mountains(x, y, fp)
    # valley walls: U shaped glacial trough blending into the ranges
    e = smoothstep(floor_half, floor_half + 3000.0, side)
    wall = 900.0 * e ** 1.6
    h = wall + m * smoothstep(floor_half - 100.0, floor_half + 4200.0, side) ** 0.95
    # smaller scale relief: spurs, gullies
    h += 90.0 * fbm(P5, x / 900.0, y / 900.0, 6, fp=_fp(fp, 900.0)) * (0.15 + e)
    # massif closing the valley far away
    mx, my = valley_center(12500.0) + 700.0, 12500.0
    r = np.sqrt(((x - mx) * 0.8) ** 2 + (y - my) ** 2)
    massif = 3200.0 * np.exp(-(r / 3600.0) ** 2) * (0.55 + 0.6 * R)
    h = smax(h, massif, 150.0)
    # valley floor (river plain), gently rising up-valley
    flo = 4.0 * fbm(P3, x / 300.0, y / 300.0, 4, fp=_fp(fp, 300.0)) + 0.008 * np.maximum(y, 0.0)
    h = smax(h, flo, 40.0)
    # river channel
    dr = np.abs(x - river_center(y))
    hw = river_width(y) / 2.0
    h -= 2.2 * smoothstep(hw + 9.0, hw, dr) * smoothstep(250.0, 400.0, y)
    # terrace the cabin sits on: flat top, then a steep drop towards the valley floor
    def softplus(v, k):
        return k * np.logaddexp(0.0, v / k)
    top = 215.0
    kn = top - 0.66 * softplus(y - 7.0, 4.0) - 0.35 * softplus(x - 35.0, 12.0) - 0.30 * softplus(-x - 45.0, 12.0)
    kn += 0.18 * softplus(-y - 60.0, 30.0)  # rises a little behind the cabin
    near = smoothstep(600.0, 40.0, np.hypot(x, y))
    kn += (7.0 * fbm(P2, x / 70.0, y / 70.0, 4) + 1.5 * fbm(P1, x / 14.0, y / 14.0, 3)) * near * smoothstep(5.0, 40.0, np.hypot(x, y))
    h = smax(h, kn, 25.0)
    return h


def polar_mesh_arrays(cx, cy, dphi_dense=0.06, ratio=1.0045, r_min=3.0, r_max=26000.0,
                      phi_dense=(-38.0, 44.0), phi_full=(-115.0, 115.0), dphi_sparse=0.6,
                      yaw_deg=0.0):
    """Vertices/quads of a grid in (azimuth, distance) around the camera.

    Screen-space density stays roughly uniform: fine near the camera, coarse far away.
    Azimuth phi is measured from +Y towards +X, in degrees.
    """
    a0, a1 = phi_dense
    phis = np.concatenate([
        np.arange(phi_full[0], a0, dphi_sparse),
        np.arange(a0, a1, dphi_dense),
        np.arange(a1, phi_full[1] + 1e-6, dphi_sparse),
    ]) + yaw_deg
    n = int(np.ceil(np.log(r_max / r_min) / np.log(ratio))) + 1
    rs = r_min * ratio ** np.arange(n)
    ph = np.radians(phis)
    R, PH = np.meshgrid(rs, ph, indexing="ij")  # (nr, nphi)
    X = cx + R * np.sin(PH)
    Y = cy + R * np.cos(PH)
    Z = height(X, Y, fp=R * (ratio - 1.0))
    nr, nph = X.shape
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(nr * nph).reshape(nr, nph)
    a = idx[:-1, :-1]
    b = idx[:-1, 1:]
    c = idx[1:, 1:]
    d = idx[1:, :-1]
    quads = np.stack([a, b, c, d], -1).reshape(-1, 4)
    info = dict(cx=cx, cy=cy, rs=rs, phis=ph, Z=Z, r_min=r_min, ratio=ratio)
    return verts, quads, info


def grid_height(info, x, y):
    """Height of the (bilinear) polar mesh surface at world x, y."""
    dx, dy = x - info["cx"], y - info["cy"]
    r = np.hypot(dx, dy)
    ph = np.arctan2(dx, dy)
    fi = np.log(np.maximum(r, info["r_min"]) / info["r_min"]) / np.log(info["ratio"])
    fj = np.interp(ph, info["phis"], np.arange(len(info["phis"])))
    Z = info["Z"]
    i0 = np.clip(np.floor(fi).astype(int), 0, Z.shape[0] - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, Z.shape[1] - 2)
    ti = np.clip(fi - i0, 0, 1)
    tj = np.clip(fj - j0, 0, 1)
    z00, z01 = Z[i0, j0], Z[i0, j0 + 1]
    z10, z11 = Z[i0 + 1, j0], Z[i0 + 1, j0 + 1]
    a = z00 + (z01 - z00) * tj
    b = z10 + (z11 - z10) * tj
    return a + (b - a) * ti
