"""Render actual MuJoCo poses using an orthographic workshop camera."""

import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import imageio_ffmpeg as ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path
from catbot import robot, launch, damaged, FAULTS, HZ, LEGS, gait, NOMINAL
from search import candidates

ICE = "#d9f3f5"
TEAL = "#5cf2c3"
RED = "#ff7067"
GOLD = "#ffcb69"
MUTE = "#95b4c6"
INK = "#071527"
S = 2
W, H = 1280, 720
FPS = 25


@lru_cache(None)
def font(size, bold):
    file = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(
        str(Path(get_data_path()) / "fonts" / "ttf" / file), size * S
    )


def label(x, y, msg, size=20, color=ICE, bold=False, anchor="lm"):
    draw.text((x * S, y * S), msg, font=font(size, bold), fill=color, anchor=anchor)


def rect(x, y, w, h, color, r=0):
    draw.rounded_rectangle((x * S, y * S, (x + w) * S, (y + h) * S), r * S, fill=color)


def project(v):
    x, y, z = v
    return (
        (ox + scale * (0.93 * x + 0.37 * y)) * S,
        (oy + scale * (0.19 * x - 0.48 * y - 0.855 * z)) * S,
    )


def line(a, b, color, width):
    draw.line([project(a), project(b)], color, max(1, int(width * scale * S)))


def disk(a, r, color):
    x, y = project(a)
    k = r * scale * S
    draw.ellipse((x - k, y - k, x + k, y + k), color)


def poly(points, color):
    draw.polygon([project(p) for p in points], fill=color)


CORNERS = np.array(list(product([-1, 1], repeat=3)))
FACES = [
    [0, 1, 3, 2],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 3, 7, 5],
]
VIEW = np.array([0.32, -0.795, 0.52])


def cat(state, model, data, origin, broken):
    data.qpos[:] = state[1 : 1 + model.nq]
    mj.mj_kinematics(model, data)

    def pos(name):
        return data.body(name).xpos - origin

    center = pos("cat")
    rot = data.body("cat").xmat.reshape(3, 3)

    def local(x, y, z):
        return center + rot @ np.array([x, y, z])

    def box(offset, radius, colors):
        corners = (CORNERS * radius + offset) @ rot.T + center
        for axis, dot in enumerate(VIEW @ rot):
            poly(corners[FACES[2 * axis + int(dot > 0)]], colors[axis])

    sx, sy = project([*center[:2], 0])
    r = scale * S * 0.18
    draw.ellipse((sx - r, sy - 0.4 * r, sx + r, sy + 0.4 * r), "#102133")

    def leg(name):
        hip, knee = pos(name), pos(name + "k")
        paw = knee - 0.19 * data.body(name + "k").xmat.reshape(3, 3)[:, 2]
        color = RED if broken and name == "FR" else TEAL
        for a, b in [(hip, knee), (knee, paw)]:
            line(a, b, INK, 0.049)
            line(a, b, "#9bb2c6", 0.028)
        for point in (hip, knee, paw):
            disk(point, 0.033, INK)
            disk(point, 0.021, color)

    order = sorted(LEGS, key=lambda n: pos(n) @ VIEW)
    for n in order[:2]:
        leg(n)
    line(local(-0.2, 0, 0), local(-0.30, 0, 0.12), GOLD, 0.028)
    line(local(-0.30, 0, 0.12), local(-0.29, 0, 0.19), ICE, 0.026)
    box([0, 0, 0], [0.215, 0.105, 0.055], ["#7698ac", "#abc8d8", "#e8fbff"])
    box([-0.04, 0, 0.105], [0.075, 0.075, 0.05], ["#b3364a", "#e45457", "#ff8876"])
    box([-0.04, 0, 0.105], [0.014, 0.077, 0.052], [GOLD, GOLD, GOLD])
    for dx in [-0.025, 0.025]:
        disk(local(-0.04 + dx, 0, 0.17), 0.018, GOLD)
    box([0.21, 0, 0.055], [0.065, 0.085, 0.065], ["#f5a733", "#e58d23", "#ffcf69"])
    for side in (-1, 1):
        poly(
            [
                local(0.19, side * y, z)
                for y, z in [(0.022, 0.11), (0.08, 0.11), (0.08, 0.19)]
            ],
            GOLD,
        )
    box([0.277, 0, 0.055], [0.004, 0.074, 0.047], [INK, INK, INK])
    for side in (-1, 1):
        disk(local(0.284, side * 0.038, 0.061), 0.012, TEAL)
    for n in order[2:]:
        leg(n)


def runway():
    for x in np.arange(-2, 3, 0.125):
        line((x, -3, 0), (x, 3, 0), "#1c364b", 0.002)
    for y in np.arange(-2, 2, 0.125):
        line((-3, y, 0), (3, y, 0), "#1c364b", 0.002)
    poly([(-1, -0.25, 0), (2, -0.25, 0), (2, 0.25, 0), (-1, 0.25, 0)], "#203e52")
    for y in (-0.25, 0.25):
        line((-1, y, 0), (2, y, 0), "#517188", 0.005)
    for x in np.arange(-1, 2, 0.12):
        line((x, 0, 0), (x + 0.055, 0, 0), "#7292a4", 0.006)
    line((0.75, -0.25, 0), (0.75, 0.25, 0), TEAL, 0.014)
    for j in range(10):
        y = -0.25 + j * 0.05
        x = 0.75 + 0.05 * (j % 2)
        poly(
            [(x, y, 0), (x + 0.05, y, 0), (x + 0.05, y + 0.05, 0), (x, y + 0.05, 0)],
            TEAL,
        )


def replay():
    with open("results/trials.csv") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["seed"] == "17" and r["fault"] == "FR knee" and r["method"] == "tabpfn"
        ]
    pool = candidates(17)
    traces = []
    for row in rows:
        model = robot(0.75 if row["life"] == "extra100g" else 0.65)
        initial = launch(model)
        params = pool[int(row["candidate"])]
        probe = damaged(model, initial[-1], NOMINAL, FAULTS["FR knee"])[0]
        suspect = np.argmax(
            np.mean((probe[:, 8:16] - gait(NOMINAL, HZ * 3)[0]) ** 2, axis=0)
        )
        trace = damaged(model, initial[-1], params, FAULTS["FR knee"], suspect=suspect)[
            0
        ]
        assert abs(trace[-1, 1] - trace[0, 1] - float(row["meters"])) < 1e-6
        traces.append((model, mj.MjData(model), initial, trace, params, row))
    return traces


def frame(t, traces):
    global draw, ox, oy, scale
    im = Image.new("RGB", (W * S, H * S), INK)
    draw = ImageDraw.Draw(im)
    rect(0, 125, W, 480, "#10273c")

    # Slow-motion failure, rewind, then one replay per life and the final transfer.
    if t < 6:
        life = 0
        moment = (t - 1.5) / 1.4
        title = "The front-right knee stops responding."
        subtitle = "The old gait tips Tabby over. The parcel must travel 75 cm without leaving the lane."
    elif t < 8:
        life = 0
        moment = 3 * (8 - t) / 2
        title = "Rewind to the instant the servo jammed."
        subtitle = "Each life starts from the same moving pose. The servo stays stuck."
    elif t < 20:
        life = 1 + int((t - 8) / 1.5)
        moment = ((t - 8) % 1.5) * 2
        title = "Three practice gaits" if life < 4 else "TabPFN chooses the next gait"
        subtitle = (
            "Change stride, steering and the angle of the working hip."
            if life < 4
            else "TabPFN ranks untried gaits using the scores so far. MuJoCo tests its top pick."
        )
    elif t < 26:
        life = 5
        moment = (t - 20) / 1.7
        title = "Life 6 wins the replay."
        subtitle = "The hip compensates for the stuck knee. Tabby stays upright and inside the lane."
    else:
        life = 9
        moment = (t - 26) / 1.5
        title = "One more delivery with 100 g added"
        subtitle = "Same gait, heavier parcel, no more practice. This is one successful case from the benchmark."
    m, d, initial, trace, params, row = traces[life]
    k = min(749, max(0, int(moment * HZ)))
    origin = initial[-1, 1:4].copy()
    origin[2] = 0
    state = trace[k] if moment >= 0 else initial[max(0, int((moment + 1) * HZ))]
    dx, dy = state[1:3] - origin[:2]
    scale = 405
    ox = 285 + max(0, -dx) * 300
    oy = 405 - min(150, max(0, scale * (0.19 * dx - 0.48 * dy) - 90))
    runway()
    for a, b in zip(trace[:k:5], trace[5:k:5]):
        line(
            (*((a[1:4] - origin)[:2]), 0.002),
            (*((b[1:4] - origin)[:2]), 0.002),
            TEAL if life else RED,
            0.009,
        )
    cat(state, m, d, origin, moment >= 0)
    rect(0, 0, W, 126, INK)
    rect(0, 595, W, 125, INK)
    label(
        45,
        34,
        "TABBY HAS NINE LIVES     /     MUJOCO     +     TabPFN 3.5 FAST",
        16,
        TEAL,
        True,
    )
    label(1230, 34, "DOOR 17     /     SEED 17", 16, MUTE, True, "rm")
    label(43, 85, title, 37, ICE, True)
    label(44, 628, subtitle, 21, ICE)
    label(45, 679, "FORWARD", 15, MUTE, True)
    label(156, 679, f"{state[1] - trace[0, 1]:+.2f} m", 22, ICE, True)
    label(337, 679, "MAX DRIFT", 15, MUTE, True)
    label(464, 679, f"{max(abs(trace[: k + 1, 2] - trace[0, 2])):.2f} m", 22, ICE, True)
    label(665, 679, "HIP OFFSET", 15, MUTE, True)
    label(797, 679, f"{np.degrees(params[-1]):+.1f}°", 22, GOLD, True)
    label(
        1232, 679, "650 g PARCEL" if life < 9 else "750 g PARCEL", 17, TEAL, True, "rm"
    )
    rect(985, 146, 265, 430, INK, 16)
    label(1009, 178, "NINE LIVES" if life != 9 else "TRANSFER TEST", 17, ICE, True)
    for i, (_, _, _, _, _, r) in enumerate(traces[:9]):
        y = 220 + 38 * i
        active = i == life or (life == 9 and i == 5)
        if active:
            rect(998, y - 17, 239, 34, "#254560", 7)
        label(1010, y, f"{i + 1:02}", 16, ICE if active else MUTE, True)
        label(
            1050,
            y,
            "Original" if not i else "Probe" if i < 4 else "TabPFN",
            16,
            ICE if active else MUTE,
        )
        if t >= 20 or i < life or (i == life and k >= 748):
            label(
                1222,
                y,
                "FALL" if int(r["fall"]) else f"{float(r['meters']):.2f} m",
                16,
                TEAL if int(r["delivered"]) else RED,
                True,
                "rm",
            )
        elif active:
            label(1222, y, "RUN", 16, GOLD, True, "rm")
    tag = (
        "REWIND" if 6 <= t < 8 else "+100 g" if life == 9 else f"LIFE   {life + 1} / 9"
    )
    rect(38, 150, 155, 40, INK, 10)
    label(115, 170, tag, 16, GOLD, True, "mm")
    if moment >= 3 and t >= 20 and int(row["delivered"]):
        rect(325, 152, 330, 48, TEAL, 12)
        label(
            490,
            176,
            f"DELIVERED    /    {float(row['meters']):.2f} m",
            21,
            INK,
            True,
            "mm",
        )
    rect(0, 716, W * t / 33, 4, TEAL)
    return im.resize((W, H), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    traces = replay()
    writer = ffmpeg.write_frames(
        "nine-lives.mp4",
        (W, H),
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    for i in range(33 * FPS):
        image = frame(i / FPS, traces)
        if i == 24 * FPS:
            image.save("poster.png")
        writer.send(image.tobytes())
    writer.close()
