#!/usr/bin/env python3
"""Regenerate the JPEG/GIF test fixtures in this directory (Pillow; run from this directory).
Each file is tiny and carries no EXIF/ICC unless the name says so."""
from PIL import Image

def blocks(w, h):
    # Left half red, right half blue; bottom row band green: flat regions survive JPEG well.
    im = Image.new("RGB", (w, h), (255, 0, 0))
    for y in range(h):
        for x in range(w):
            if x >= w // 2:
                im.putpixel((x, y), (0, 0, 255))
            if y >= h - 8 and h > 8:
                im.putpixel((x, y), (0, 255, 0))
    return im

blocks(16, 16).save("rgb444_16x16.jpg", quality=95, subsampling=0)
blocks(16, 16).save("rgb420_16x16.jpg", quality=95, subsampling=2)
blocks(32, 16).save("progressive_32x16.jpg", quality=95, subsampling=0, progressive=True)
Image.new("L", (8, 8), 200).save("gray_8x8.jpg", quality=95)
Image.new("CMYK", (8, 8), (0, 255, 255, 0)).save("cmyk_8x8.jpg", quality=95)
# EXIF Orientation = 6 (rotate 90 CW): the decoder must ignore it (no rotation, no size swap).
ex = Image.Exif()
ex[0x0112] = 6
blocks(16, 8).save("exif_orient6_16x8.jpg", quality=95, subsampling=0, exif=ex.tobytes())
# Two-frame animated GIF (rejected by magic before any decode).
f1 = Image.new("RGB", (4, 4), (255, 0, 0)).convert("P")
f2 = Image.new("RGB", (4, 4), (0, 0, 255)).convert("P")
f1.save("animated_4x4.gif", save_all=True, append_images=[f2], duration=100, loop=0)
