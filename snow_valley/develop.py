"""Develop the linear EXR from Cycles into display images (AgX view transform).

Usage: python develop.py renders/final.exr renders/snow_valley_birds [--exposure -3.15] [--look "AgX - Medium High Contrast"]
Writes <stem>.png (16-bit) and <stem>.jpg.
"""
import argparse
import sys

import bpy


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("exr")
    p.add_argument("stem")
    p.add_argument("--exposure", type=float, default=-3.15)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--look", default="AgX - Medium High Contrast")
    p.add_argument("--temperature", type=float, default=0.0, help="white balance (K), 0 = off")
    p.add_argument("--tint", type=float, default=10.0)
    a = p.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    vs = sc.view_settings
    vs.view_transform = "AgX"
    vs.look = a.look
    vs.exposure = a.exposure
    vs.gamma = a.gamma
    if a.temperature:
        vs.use_white_balance = True
        vs.white_balance_temperature = a.temperature
        vs.white_balance_tint = a.tint
    img = bpy.data.images.load(a.exr)
    for ext, fmt, depth in ((".png", "PNG", "16"), (".jpg", "JPEG", "8")):
        s = sc.render.image_settings
        s.file_format = fmt
        s.color_depth = depth
        if fmt == "JPEG":
            s.quality = 93
        img.save_render(a.stem + ext, scene=sc)
        print("wrote", a.stem + ext)


if __name__ == "__main__":
    main()
