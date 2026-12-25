"""A free-floating, eight-servo parcel cat. SI units throughout."""

import numpy as np
import mujoco as mj
from mujoco.rollout import rollout

HZ = 250
LEGS = ("FL", "FR", "HL", "HR")
SIDE = np.array([1, -1, 1, -1])
FRONT = np.array([1, 1, -1, -1])
NOMINAL = np.array([2.0, 0.085, 0.0, 0.0, 0.055, 0.0])
LOW = np.array([1.5, 0.055, -0.45, -0.03, 0.035, -0.85])
HIGH = np.array([2.5, 0.105, 0.45, 0.03, 0.075, 0.85])


def robot(parcel=0.65):
    legs, motors = "", ""
    for name, x, y in zip(LEGS, FRONT, SIDE):
        legs += f"""
        <body name="{name}" pos="{0.17 * x} {0.18 * y} 0">
          <joint name="{name}h" range="-1.6 1.4"/>
          <geom type="capsule" size=".018" fromto="0 0 0 0 0 -.19" mass=".16"/>
          <body name="{name}k" pos="0 0 -.19">
            <joint name="{name}k" range=".05 2.65"/>
            <geom type="capsule" size=".014" fromto="0 0 0 0 0 -.19" mass=".1"/>
            <geom name="{name}paw" type="sphere" pos="0 0 -.19" size=".025" mass=".04"/>
          </body>
        </body>"""
        for joint in "hk":
            motors += (
                f'<position joint="{name}{joint}" kp="95" kv="3" forcerange="-14 14"/>'
            )
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
    <compiler angle="radian"/>
    <option timestep="{1 / HZ}" integrator="implicitfast" cone="elliptic"/>
    <default><joint axis="0 1 0" damping=".15" armature=".008"/>
      <geom friction=".95 .003 .001" solref=".009 1" contype="2" conaffinity="1"/></default>
    <worldbody>
      <geom type="plane" size="0 0 .1" contype="1" conaffinity="2"/>
      <body name="cat" pos="0 0 .305"><freejoint/>
        <geom type="box" size=".215 .105 .055" mass="3.3"/>
        <geom type="box" pos="-.04 0 .105" size=".075 .075 .05" mass="{parcel}"/>
        <geom type="box" pos=".21 0 .055" size=".065 .085 .065" mass=".3"/>
        {legs}
      </body>
    </worldbody><actuator>{motors}</actuator>
    </mujoco>""")


def gait(params, ticks, start=0):
    """Inverse kinematics of four foot ellipses, diagonal pairs in phase."""
    freq, step, steer, bias, lift, trim = np.moveaxis(np.atleast_2d(params), 1, 0)[
        :, :, None, None
    ]
    phase = (
        np.arange(start, start + ticks)[None, :, None] / HZ * freq * 2 * np.pi
        + (SIDE * FRONT < 0) * np.pi
    )
    cycle = (phase / (2 * np.pi)) % 1
    swing = np.maximum(0, (cycle - 0.65) / 0.35)
    stride = np.where(cycle < 0.65, 1 - 2 * cycle / 0.65, -np.cos(np.pi * swing))
    x = bias + step * (1 + steer * SIDE) * stride
    h = 0.28 - lift * np.sin(np.pi * swing) ** 2
    knee = 2 * np.arccos(np.clip(np.hypot(x, h) / 0.38, 0.25, 0.995))
    hip = -np.arctan2(x, h) - knee / 2
    return np.stack((hip, knee), -1).reshape(len(x), ticks, 8)


def simulate(model, state, actions):
    trace, _ = rollout(model, mj.MjData(model), state, actions)
    return trace


def launch(model):
    data = mj.MjData(model)
    ctrl = gait(NOMINAL, HZ)
    data.qpos[7:] = ctrl[0, 0]
    state = np.empty(mj.mj_stateSize(model, mj.mjtState.mjSTATE_FULLPHYSICS))
    mj.mj_getState(model, data, state, mj.mjtState.mjSTATE_FULLPHYSICS)
    return simulate(model, state, ctrl)[0]


def metrics(trace):
    # time, xyz, quaternion, joints, velocities
    x, y, z = trace[:, :, 1:4].transpose(2, 0, 1)
    w, i, j, k = trace[:, :, 4:8].transpose(2, 0, 1)
    tilt = 2 * (i * i + j * j)
    yaw = np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
    fall = ((tilt > 0.55) | (z < 0.16)).any(1)
    distance = x[:, -1] - x[:, 0]
    drift = np.max(abs(y - y[:, :1]), 1)
    score = (
        distance - 1.5 * drift - 0.25 * abs(yaw[:, -1]) - 2 * tilt.mean(1) - 2 * fall
    )
    return np.column_stack((score, distance, drift, fall, yaw[:, -1]))


def damaged(model, state, params, fault, ticks=3 * HZ, suspect=None):
    actions = gait(params, ticks)
    if suspect is not None:
        for index in np.atleast_1d(suspect):
            actions[:, :, index ^ 1] += np.atleast_2d(params)[:, -1, None]
    for motor, target in fault:
        actions[:, :, motor] = target
    return simulate(model, state, actions)


FAULTS = {f"{name} knee": [(2 * n + 1, 1.65)] for n, name in enumerate(LEGS)}
FAULTS.update({f"{name} hip": [(2 * n, -0.35)] for n, name in enumerate(LEGS)})
FAULTS["diagonal"] = [(1, 1.8), (6, -0.25)]
