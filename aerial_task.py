"""Search joint-space motion parameters for a simulated jump or backflip."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from evaluate import duck

# Edit the success criteria here (metres, seconds, radians).
MIN_RISE = 0.02
MIN_AIRTIME = 0.04
FLIP_ANGLE = 2 * math.pi - math.radians(25)
POPULATION = 64
GENERATIONS = 12
# Crouch, thrust and tuck each choose hip angle, knee angle and duration.
LOW = np.array([-1.4, -1.45, .15, -1.4, -1.45, .04, -1.4, -1.45, .05])
HIGH = np.array([1.4, 1.45, .40, 1.4, 1.45, .22, 1.4, 1.45, .38])


def leg_pose(hip, knee):
    pose = duck.DEFAULT_POSE.copy()
    ankle = np.clip(-hip-knee, -1.5, 1.5)
    pose[[2, 3, 4, 11, 12, 13]] = [hip, knee, ankle, -hip, -knee, -ankle]
    return pose


def rollout(r, task, params, viewer=None):
    r.reset()
    r.park_ball()
    dt = r.model.opt.timestep
    floor = r.model.geom("floor").id
    feet = {r.model.body(n).id for n in ("ankle_left", "ankle_right")}
    phases = [(duck.DEFAULT_POSE, .3)]
    phases.extend((leg_pose(h, k), duration) for h, k, duration in params.reshape(3, 3))
    phases.append((duck.DEFAULT_POSE, .8))
    rise = air = rotation = peak_air = peak_rotation = stable = 0.
    bad_contact = False
    for index, (pose, duration) in enumerate(phases):
        for _ in range(round(duration / dt)):
            if viewer and not viewer.is_running():
                return None
            r.data.ctrl[:14] = pose
            r.mj.mj_step(r.model, r.data)
            if index == 0:
                start_z = r.data.qpos[2]
            contacts = set()
            for c in r.data.contact:
                if floor in c.geom:
                    other = c.geom2 if c.geom1 == floor else c.geom1
                    body = r.model.geom_bodyid[other]
                    if body != r.model.body("ball").id:
                        contacts.add(body)
            upright = r.data.body(r.trunk).xmat[8] > .94
            if index >= 1 and contacts - feet:
                bad_contact = True
            if index >= 2 and not contacts:
                air += dt
                rotation -= r.data.sensordata[r.gyro + 1] * dt
                peak_rotation = max(peak_rotation, rotation)
                peak_air = max(peak_air, air)
                rise = max(rise, r.data.qpos[2] - start_z)
            else:
                air = rotation = 0.
            settled = feet <= contacts and upright and np.linalg.norm(r.data.qvel[:6]) < .5
            stable = stable + dt if settled else 0.
            if viewer:
                viewer.sync()
                time.sleep(dt)
    landed = stable >= .2 and not bad_contact
    success = landed and rise >= MIN_RISE and peak_air >= MIN_AIRTIME
    if task == "backflip":
        success &= peak_rotation >= FLIP_ANGLE
    score = 20*rise + 2*peak_air + float(landed) - float(bad_contact) + 3*float(success)
    if task == "backflip":
        score += min(peak_rotation, 2*math.pi)
    return dict(score=float(score), success=bool(success), rise_m=float(rise),
                airtime_s=peak_air, backward_rotation_rad=float(peak_rotation), landed=bool(landed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["jump", "backflip"])
    parser.add_argument("mode", choices=["train", "watch"])
    args = parser.parse_args()
    path = Path(__file__).with_name(args.task + "-candidate.json")
    robot = duck.Microduck(render=False)
    if args.mode == "watch":
        import mujoco.viewer
        params = np.array(json.loads(path.read_text())["params"])
        with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
            viewer.cam.distance = .75
            viewer.cam.lookat[:] = [0, 0, .13]
            viewer.cam.azimuth = 90
            while viewer.is_running():
                rollout(robot, args.task, params, viewer)
        return
    rng = np.random.default_rng(42)
    mean, spread = (LOW+HIGH)/2, (HIGH-LOW)/2
    best = None
    for generation in range(GENERATIONS):
        samples = np.clip(rng.normal(mean, spread, (POPULATION,len(mean))), LOW, HIGH)
        results = [rollout(robot, args.task, params) for params in samples]
        order = sorted(range(len(samples)), key=lambda i: results[i]["score"], reverse=True)
        top = order[0]
        if best is None or results[top]["score"] > best["score"]:
            best = dict(**results[top], params=samples[top].tolist())
        elite = samples[order[:6]]
        mean, spread = elite.mean(axis=0), np.maximum(elite.std(axis=0), .04*(HIGH-LOW))
        print(generation+1, best["score"], flush=True)
    path.write_text(json.dumps(best, indent=2))
    print(best)


if __name__ == "__main__":
    main()

