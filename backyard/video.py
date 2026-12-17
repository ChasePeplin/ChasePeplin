"""Render camera-move videos of the finished scene.

Uses renders/backyard.blend (written by `build.py`), so build first.
  python video.py [--clips walk,aerial] [--res 960x540] [--fps 12] [--seconds 10] [--samples 12]
Frames go to renders/frames/<clip>/ and are skipped if they already exist, so a stopped run resumes.
Each clip is encoded to renders/<clip>.mp4, motion-interpolated to 24 fps.
"""
import argparse
import os
import subprocess
import sys
import time

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import yard as Y  # noqa: E402

W, D = Y.W, Y.D
EYE = 1.6


def catmull(pts, t):
    """Catmull-Rom point at t in [0, 1] through the 3D key points (ends clamped)."""
    n = len(pts) - 1
    s = min(t * n, n - 1e-9)
    i = int(s)
    u = s - i
    p0, p1, p2, p3 = (Vector(pts[max(0, min(n, k))]) for k in (i - 1, i, i + 1, i + 2))
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def ease(t):
    return t * t * (3 - 2 * t)


def at_eye(x, y):
    return (x, y, Y.terrain_z_at(x, y) + EYE)


def clip_keys(name):
    """(positions, targets, lens mm) for each clip."""
    if name == "walk":   # from the pergola patio out across the lawn, panning from fire terrace to creek and bench
        pos = [at_eye(Y.HX0 + 2.4, 4.6), at_eye(9.5, 7.6), at_eye(12.8, 9.8), at_eye(15.6, 11.2)]
        tgt = [(W * 0.78, D * 0.82, 1.2), (W * 0.62, D - 1.0, 1.0), (W * 0.40, D - 0.8, 0.9), (W * 0.20, D - 2.5, 0.8)]
        return pos, tgt, 18
    if name == "aerial":  # drone rising from above the patio (clear of the porch roof) out over the lawn
        pos = [(W * 0.24, 2.0, 6.5), (W * 0.36, 3.5, 10.5), (W * 0.48, 5.0, 14.5)]
        tgt = [(W * 0.42, D - 1.0, 0.5), (W * 0.48, D * 0.80, 0.0), (W * 0.52, D * 0.72, 0.0)]   # stop before the view turns straight down
        return pos, tgt, 18
    raise ValueError(f"unknown clip {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="walk,aerial")
    ap.add_argument("--res", default="960x540")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--blend", default=os.path.join(HERE, "renders", "backyard.blend"))
    a = ap.parse_args()

    bpy.ops.wm.open_mainfile(filepath=a.blend)
    sc = bpy.context.scene
    srd = bpy.data.objects.get("surround")
    for m in (srd.modifiers if srd else []):   # grass and litter beyond the fence: barely visible, very costly
        m.show_render = False
    for ob in bpy.data.objects:                 # the plan overlay must never show in a video
        if ob.name.startswith("plan_") or any(c.name == "plan_overlay" for c in ob.users_collection):
            ob.hide_render = True
    sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in a.res.split("x"))
    cy = sc.cycles
    cy.samples = a.samples
    cy.adaptive_threshold = 0.03
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transparent_max_bounces = 4, 2, 1, 12
    cy.seed = 0
    cy.use_animated_seed = False   # a fixed noise pattern flickers less after denoising
    sc.render.use_persistent_data = True       # only the camera moves: keep the BVH between frames

    cd = bpy.data.cameras.new("cam_video")
    cd.sensor_width, cd.clip_start, cd.clip_end = 36, 0.05, 400
    cam = bpy.data.objects.new("cam_video", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam

    n = int(a.fps * a.seconds)
    for name in a.clips.split(","):
        pos, tgt, lens = clip_keys(name)
        cd.lens = lens
        out = os.path.join(HERE, "renders", "frames", name)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        for f in range(n):
            path = os.path.join(out, f"{f:04d}.png")
            if os.path.exists(path):
                continue
            t = ease(f / (n - 1))
            p, q = catmull(pos, t), catmull(tgt, t)
            cam.location = p
            cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = path
            bpy.ops.render.render(write_still=True)
            print(f"[video] {name} frame {f + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
        mp4 = os.path.join(HERE, "renders", f"{name}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(out, "%04d.png"),
                        "-vf", "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:vsbmc=1", "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4], check=True)
        print("[video] wrote", mp4, flush=True)


if __name__ == "__main__":
    main()
