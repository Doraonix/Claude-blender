"""Vectorised 2-D gradient noise helpers (numpy) used to sculpt the terrain."""
import numpy as np


def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


class Perlin:
    """Classic 2-D Perlin gradient noise, roughly in [-1, 1]."""

    def __init__(self, seed=0, size=1024):
        rng = np.random.default_rng(seed)
        self.mask = size - 1
        self.perm = rng.permutation(size).astype(np.int64)
        ang = rng.uniform(0.0, 2.0 * np.pi, size)
        self.gx = np.cos(ang)
        self.gy = np.sin(ang)

    def __call__(self, x, y):
        m, p = self.mask, self.perm
        x0 = np.floor(x)
        y0 = np.floor(y)
        fx = x - x0
        fy = y - y0
        xi = x0.astype(np.int64) & m
        yi = y0.astype(np.int64) & m
        xj = (xi + 1) & m
        yj = (yi + 1) & m
        pxi = p[xi]
        pxj = p[xj]
        h00 = p[(pxi + yi) & m]
        h10 = p[(pxj + yi) & m]
        h01 = p[(pxi + yj) & m]
        h11 = p[(pxj + yj) & m]
        gx, gy = self.gx, self.gy
        n00 = gx[h00] * fx + gy[h00] * fy
        n10 = gx[h10] * (fx - 1.0) + gy[h10] * fy
        n01 = gx[h01] * fx + gy[h01] * (fy - 1.0)
        n11 = gx[h11] * (fx - 1.0) + gy[h11] * (fy - 1.0)
        u = _fade(fx)
        v = _fade(fy)
        a = n00 + u * (n10 - n00)
        b = n01 + u * (n11 - n01)
        return (a + v * (b - a)) * 1.4142


_ROT_C, _ROT_S = np.cos(0.61), np.sin(0.61)


def _octave_weight(wavelength, fp):
    """Fade out octaves whose wavelength approaches the sampling footprint (anti-aliasing)."""
    if fp is None:
        return 1.0
    return smoothstep(1.5, 3.0, wavelength / np.maximum(fp, 1e-9))


def fbm(noise, x, y, octaves=6, lacunarity=2.03, gain=0.5, fp=None):
    """Fractal sum of noise, normalised to roughly [-1, 1].

    fp: optional sampling footprint (same units as x, y); finer octaves are faded out."""
    total = np.zeros_like(x, dtype=np.float64)
    amp, norm = 1.0, 0.0
    wl = 1.0
    for i in range(octaves):
        total += amp * _octave_weight(wl, fp) * noise(x + 13.7 * i, y - 7.3 * i)
        wl /= lacunarity
        norm += amp
        x, y = (_ROT_C * x - _ROT_S * y) * lacunarity, (_ROT_S * x + _ROT_C * y) * lacunarity
        amp *= gain
    return total / norm


def ridged(noise, x, y, octaves=7, lacunarity=2.05, gain=2.2, offset=1.0, h=0.95, fp=None):
    """Musgrave ridged multifractal; sharp crests, roughly in [0, 1.3]."""
    result = np.zeros_like(x, dtype=np.float64)
    weight = np.ones_like(x, dtype=np.float64)
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        sig = offset - np.abs(noise(x + 31.1 * i, y + 17.9 * i))
        sig = sig * sig * weight
        weight = np.clip(sig * gain, 0.0, 1.0)
        w = freq ** (-h)
        result += sig * w * _octave_weight(1.0 / freq, fp)
        norm += w
        x, y = (_ROT_C * x - _ROT_S * y) * lacunarity, (_ROT_S * x + _ROT_C * y) * lacunarity
        freq *= lacunarity
    return result / norm * 1.6


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smax(a, b, k):
    """Polynomial smooth maximum."""
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return b + (a - b) * h + k * h * (1.0 - h)
