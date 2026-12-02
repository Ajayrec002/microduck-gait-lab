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


def rollout(r, task, params, viewer=None, initial_speed=0.0):
    r.reset()
    r.park_ball()
    r.data.qvel[0] = initial_speed
    dt = r.model.opt.timestep
    floor = r.model.geom("floor").id
    feet = {r.model.body(n).id for n in ("ankle_left", "ankle_right")}
    phases = [(duck.DEFAULT_POSE, .3)]
    phases.extend((leg_pose(h, k), duration) for h, k, duration in params[:9].reshape(3, 3))
    landing = leg_pose(*params[9:11]) if len(params) >= 11 else duck.DEFAULT_POSE
    phases.append((landing, .8))
    rise = air = rotation = peak_air = peak_rotation = stable = 0.
    bad_contact = False
    for index, (pose, duration) in enumerate(phases):
        for step in range(round(duration / dt)):
            if viewer and not viewer.is_running():
                return None
            if len(params) == 12 and index in (0, 4):
                if step % duck.DECIMATION == 0:
                    obs = np.concatenate((r.data.sensordata[r.gyro:r.gyro+3], r.proj_gravity(),
                                          r.data.qpos[r.qadr] - duck.DEFAULT_POSE,
                                          r.data.qvel[r.dadr], r.last_action, np.zeros(duck.CMD_SIZE)))
                    action = r.sessions["walk"].run(None, {"obs": obs.astype(np.float32)[None, :]})[0][0]
                    r.last_action = action
                    balance = duck.DEFAULT_POSE + duck.ACTION_SCALE * action
                    weight = 1.0 if index == 0 else params[11]
                    r.data.ctrl[:14] = (1-weight)*pose + weight*balance
            else:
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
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
    from parallel_aerial import train
    train(args.task, path, robot, args.workers, args.seed)


if __name__ == "__main__":
    main()

