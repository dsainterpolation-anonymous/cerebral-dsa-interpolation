"""The interpolated sequence as a video beside the ground truth."""

import itertools
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont



# Pillow's built-in font at `size` px.
def label_font(size):
    return ImageFont.load_default(size=size)


# A white strip `width` px wide with `text` centred in black; bold thickens the letters.
def text_strip(width, text, font, pad, bold=False):
    strip = Image.new("L", (width, font.size + 2 * pad), 255)
    ImageDraw.Draw(strip).text((width // 2, strip.height // 2), text, fill=0, font=font, anchor="mm",
                               stroke_width=1 if bold else 0, stroke_fill=0)
    return np.asarray(strip)


# uint8 gray panel, contrast dark on white, under its centred label.
def panel(img, label, font, pad, bold=False):
    img = np.swapaxes(np.asarray(img), -1, -2)          # axes swapped: the inflow enters from the bottom
    g = ((1 - np.clip(img, 0, 1)) * 255).astype(np.uint8)
    return np.concatenate([text_strip(g.shape[1], label, font, pad, bold), g], axis=0)


# Write PIL images, each shown `ms` milliseconds, as an H.264 MP4; returns the path.
def save_video(images, path, ms):
    out = Path(path).with_suffix(".mp4")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    images = iter(images)
    first = next(images)
    w, h = first.size
    W, H = w + w % 2, h + h % 2
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-framerate", f"{1000 / ms:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "18", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for im in itertools.chain([first], images):
            a = np.full((H, W, 3), 255, np.uint8)
            a[:h, :w] = np.asarray(im.convert("RGB"))
            proc.stdin.write(a.tobytes())
    except BaseException:
        proc.kill()
        proc.communicate()
        raise
    _, err = proc.communicate()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed writing {out}: {err.decode(errors='replace').strip()}")
    return out


# Real-time MP4 of the model's frames (N, H, W) at `times` (s) beside the ground truth (latest frame so far).
def interpolation_video(seq, dense, times, at, path, step, label="Ours"):
    held = set(int(t) for t in seq.held_idx)
    frame = np.searchsorted(np.asarray(at), np.arange(len(times)), side="right") - 1
    at = set(int(j) for j in at)
    side = int(seq.frames.shape[-1])
    font, title_font = label_font(max(12, side // 16)), label_font(max(13, side // 14))
    pad, gap = max(3, side // 64), max(4, side // 96)

    # One video frame after another.
    def images():
        for j in range(len(dense)):
            f = int(frame[j])
            what = ("held-out frame" if f in held else "input frame") if j in at else "interpolated"
            truth = panel(seq.displayed(seq.frames[f, 0].numpy()), "Ground truth", font, pad)
            pred = panel(seq.displayed(np.asarray(dense[j])), label, font, pad, bold=label == "Ours")
            body = np.concatenate([truth, np.full((truth.shape[0], gap), 255, np.uint8), pred], axis=1)
            title = text_strip(body.shape[1], f"t = {times[j]:.2f} s   ({what})", title_font, pad)
            yield Image.fromarray(np.concatenate([title, body], axis=0))
    return save_video(images(), path, 1000 * step)
