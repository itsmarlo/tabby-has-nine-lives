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
from catbot import robot, launch, damaged, FAULTS, HZ, LEGS, NOMINAL
from search import candidates
from dreams import observe, finish
from trial import scenario, assess, FIELDS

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
        color = RED if broken and name in ("FL", "HR") else TEAL
        for a, b in [(hip, knee), (knee, paw)]:
            line(a, b, INK, 0.049)
            line(a, b, RED if color == RED else "#9bb2c6", 0.028)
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

    if broken:
        # Draw through the body so the far knee is visible in both lanes.
        for joint in ("FLk", "HR"):
            point = pos(joint)
            disk(point, 0.033, INK)
            disk(point, 0.026, RED)
            disk(point, 0.011, ICE)
    return [project(pos(j)) for j in ("FLk", "HR")]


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


DURATION = 33
LILAC = "#b4abff"
PANELS = [("v35", "TabPFN 3.5 Fast", LILAC), ("v4", "TabPFN-4", TEAL)]
SEED = 201


def replay():
    model = robot()
    initial = launch(model)
    fault = scenario(SEED, FAULTS["diagonal"], True)
    probe = damaged(model, initial[-1], NOMINAL, fault, HZ // 2)[0]
    estimate = observe(probe)
    suspects = [i for i, _ in estimate]
    pool = candidates(SEED, True)
    runs = []
    for version, name, color in PANELS:
        with open(f"comparison/{version}.csv") as f:
            rows = [r for r in csv.DictReader(f) if int(r["seed"]) in (201, 202, 203)]
        live = [r for r in rows if r["life"] == "live"]
        assert len({(r["seed"], r["fault"]) for r in live}) == 27
        case = [r for r in rows if int(r["seed"]) == SEED and r["fault"] == "diagonal"]
        assert [r["life"] for r in case] == [str(i) for i in range(1, 10)] + ["live"]
        scores = []
        for r in case:
            candidate = int(r["candidate"])
            trace = finish(
                model,
                probe,
                pool[candidate],
                fault if r["life"] == "live" else estimate,
                suspects,
            )
            np.testing.assert_allclose(
                assess(trace), [float(r[k]) for k in FIELDS[5:]], atol=1e-6
            )
            if r["life"] != "live":
                scores.append(float(r["score"]) + int(r["delivered"]))
        best = int(np.argmax(scores))
        assert case[best]["candidate"] == case[-1]["candidate"]
        runs.append(
            dict(
                name=name,
                color=color,
                model=model,
                data=mj.MjData(model),
                initial=initial,
                trace=trace,
                choice=best,
                scores=scores,
                delivered=int(case[-1]["delivered"]),
                total=sum(int(r["delivered"]) for r in live),
                falls=sum(int(r["fall"]) for r in live),
                latency=np.median([float(r["elapsed_s"]) for r in live]),
            )
        )
    np.testing.assert_array_equal(
        runs[0]["trace"][: HZ // 2], runs[1]["trace"][: HZ // 2]
    )
    # The film captions describe this specific recorded comparison.
    assert [r["delivered"] for r in runs] == [0, 1]
    assert [r["total"] for r in runs] == [15, 18]
    assert (
        round((runs[1]["trace"][-1, 1] - runs[1]["trace"][0, 1] - 0.75) * 100, 1) == 1.2
    )
    return runs


def scene(t):
    if t < 2.5:
        return (
            t / 2.5 - 1,
            "Two legs jam mid-trot.",
            "Move the parcel 75 cm in three seconds. Stay upright and within 25 cm of center.",
        )
    if t < 6:
        return (
            0,
            "Two legs jam mid-trot.",
            "The front-left knee and rear-right hip stop responding. Both cats face the same fault.",
        )
    if t < 8:
        return (
            (t - 6) / 4,
            "Half a second to spot the fault.",
            "Joint angles reveal which motors barely move. Both planners see the same readings.",
        )
    if t < 13.5:
        return (
            0.5,
            "Nine tries in a digital twin.",
            "Four shared trials. Then each model picks five more gaits and keeps the best measured score.",
        )
    if t < 23.5:
        return (
            0.5 + (t - 13.5) / 4,
            "One chance to deliver.",
            "Watch the forward distance. Both cats start from the same pose, with both faults still active.",
        )
    if t < 28:
        return (
            3,
            "TabPFN-4 clears the line by 1.2 cm.",
            "Both stay upright. The 3.5 Fast gait brings Tabby almost back to the start.",
        )
    return (
        3,
        "Three extra deliveries in 27 missions.",
        "All three gains came from seed 201. The other two seeds tied at six deliveries each.",
    )


def panel(t, run, moment):
    global draw, ox, oy, scale
    w, h = 608, 416
    tile = Image.new("RGB", (w * S, h * S), "#10273c")
    draw = ImageDraw.Draw(tile)
    color = run["color"]
    trace = run["trace"]
    origin = trace[0, 1:4].copy()
    origin[2] = 0
    k = max(0, min(len(trace) - 1, round(moment * HZ) - 1))
    state = (
        trace[k]
        if moment >= 0
        else run["initial"][max(0, round((moment + 1) * HZ) - 1)]
    )
    scale = 335
    ox = 174 + max(-moment, 0) * 165
    oy = 258
    runway()
    line((0, -0.25, 0), (0, 0.25, 0), MUTE, 0.005)
    for a, b in zip(trace[:k:3], trace[3 : k + 1 : 3]):
        line(
            (*(a[1:3] - origin[:2]), 0.002),
            (*(b[1:3] - origin[:2]), 0.002),
            color,
            0.012,
        )
    joints = cat(state, run["model"], run["data"], origin, moment >= 0)
    if 2.5 <= t < 6:
        for i, (px, py) in enumerate(joints):
            tx = 375 if i == 0 else 21
            ty = 121 if i == 0 else 81
            end = tx if i == 0 else tx + 26
            draw.line([(px, py), (end * S, ty * S)], RED, 2 * S)
            rect(tx, ty - 16, 164 if i == 0 else 151, 32, INK, 7)
            label(
                tx + 9,
                ty,
                "Front-left knee" if i == 0 else "Rear-right hip",
                16,
                RED,
                True,
            )
    rect(0, 0, w, 55, "#162f46")
    rect(0, 0, 6, 55, color)
    label(20, 28, run["name"], 25, color, True)
    if t >= 23.5:
        status = "DELIVERED" if run["delivered"] else "SHORT"
    elif t >= 13.5:
        status = f"GAIT  {run['choice'] + 1} / 9"
    else:
        status = "PLANNING" if t >= 8 else "JAMMED" if t >= 2.5 else "TROTTING"
    label(
        w - 18,
        29,
        status,
        16,
        TEAL if status == "DELIVERED" else GOLD if status == "SHORT" else ICE,
        True,
        "rm",
    )
    rect(0, 345, w, 71, "#112237")
    distance = 100 * float(state[1] - origin[0])
    drift = 100 * max(abs(trace[: k + 1, 2] - origin[1]))
    label(18, 368, "FORWARD", 14, MUTE, True)
    label(167, 368, "MAX DRIFT", 14, MUTE, True)
    label(18, 396, f"{distance:.1f} cm" if moment >= 0 else "—", 21, ICE, True)
    label(167, 396, f"{drift:.1f} cm" if moment >= 0 else "—", 21, ICE, True)
    label(586, 367, "75 cm goal", 14, MUTE, True, "rm")
    rect(330, 390, 258, 6, "#38536c", 3)
    rect(330, 390, max(1, min(258, distance * 3)), 6, color, 3)
    rect(554, 383, 3, 20, ICE)
    if 8 <= t < 13.5:
        rect(0, 55, w, 361, "#10263b")
        label(22, 87, "SHARED GAITS", 15, MUTE, True)
        label(274, 87, "MODEL PICKS", 15, color, True)
        count = min(9, int((t - 8) * 2.3) + 1)
        for i, score in enumerate(run["scores"]):
            x = 44 + i * 64
            shade = MUTE if i < 4 else color
            if count == 9 and i == run["choice"]:
                rect(x - 30, 111, 60, 221, "#254861", 8)
            label(x, 315, str(i + 1), 17, shade, True, "mm")
            rect(x - 27, 183, 54, 2, "#57738b")
            if i < count:
                v = score * 124
                rect(x - 15, 184 - max(0, v), 30, max(2, abs(v)), shade, 3)
                label(
                    x,
                    184 - v + (-15 if v > 0 else 14),
                    f"{score:.2f}",
                    13,
                    ICE,
                    True,
                    "mm",
                )
        label(22, 350, "Twin score", 18, MUTE, True)
        label(22, 383, "Higher scores favor straight, stable progress.", 16, ICE)
        if count == 9:
            label(582, 350, f"GAIT {run['choice'] + 1} SELECTED", 17, color, True, "rm")
    if t >= 28:
        rect(0, 0, w, h, "#10263b")
        rect(0, 0, w, 5, color)
        label(26, 46, run["name"], 26, color, True)
        label(27, 128, str(run["total"]), 86, ICE, True)
        label(163, 148, "of 27 delivered", 25, ICE, True)
        for i in range(27):
            rect(
                29 + 20.5 * i, 199, 15, 34, color if i < run["total"] else "#375269", 3
            )
        label(28, 281, "Falls", 21, MUTE)
        label(578, 281, str(run["falls"]), 24, ICE, True, "rm")
        label(28, 330, "Median planning time", 21, MUTE)
        label(578, 330, f"{run['latency']:.2f} s", 24, ICE, True, "rm")
        label(
            28,
            382,
            "Local CPU"
            if run["name"].endswith("Fast")
            else "Hosted API including network time",
            17,
            color,
            True,
        )
    return tile


def frame(t, runs):
    global draw
    moment, title, caption = scene(t)
    im = Image.new("RGB", (W * S, H * S), INK)
    for i, run in enumerate(runs):
        im.paste(panel(t, run, moment), ((24 + i * 624) * S, 145 * S))
    draw = ImageDraw.Draw(im)
    label(29, 35, "TABBY HAS NINE LIVES    /    DOOR 17", 17, TEAL, True)
    label(
        1250,
        35,
        "MUJOCO     /     SEED 201" if t < 28 else "MUJOCO     /     SEEDS 201–203",
        16,
        MUTE,
        True,
        "rm",
    )
    label(26, 96, title, 39, ICE, True)
    tag = (
        "BENCHMARK"
        if t >= 28
        else "FINISH"
        if t >= 23.5
        else "CLOCK PAUSED"
        if 8 <= t < 13.5
        else "FAULT"
        if 2.5 <= t < 6
        else "REPLAY"
    )
    label(1250, 98, tag, 16, GOLD, True, "rm")
    label(30, 604, caption, 21, ICE)
    label(30, 666, "SIMULATION TIME" if t < 28 else "TIMING", 15, MUTE, True)
    if t < 28:
        label(211, 666, f"{max(0, moment):.2f} / 3.00 s", 18, ICE, True)
        rect(389, 663, 592, 6, "#25435e", 3)
        rect(389, 663, max(1, 592 * moment / 3), 6, TEAL, 3)
        label(1250, 666, "650 g PARCEL", 16, MUTE, True, "rm")
    else:
        label(
            140, 666, "The simulator pauses while each planner chooses a gait.", 19, ICE
        )
    rect(0, 716, W * t / DURATION, 4, TEAL)
    return im.resize((W, H), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    runs = replay()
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
    try:
        for i in range(DURATION * FPS):
            image = frame(i / FPS, runs)
            if i == 25 * FPS:
                image.save("poster.png")
            writer.send(image.tobytes())
    finally:
        writer.close()
