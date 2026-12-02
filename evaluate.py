"""Evaluate a pretrained MicroDuck on paired floor-friction trials."""
import csv
import random
import sys
from pathlib import Path

import duck

duck.SPACE = ("https://huggingface.co/spaces/pollen-robotics/microduck-simulator/"
              "resolve/efedf47f4d4ae52d17ad2e108a5b8795d41537a3/app/public")


def trial(robot, friction, seed, speed):
    robot.reset()
    robot.park_ball()
    floor = robot.model.geom("floor")
    floor.friction[0] = friction
    # Higher priority makes ground friction control foot-floor contacts.
    robot.model.geom_priority[floor.id] = 10
    robot.data.qvel[1] = random.Random(seed).uniform(-0.03, 0.03)
    robot.mj.mj_forward(robot.model, robot.data)
    initial_x = float(robot.data.qpos[0])
    errors = []
    for _ in range(500):
        x = float(robot.data.qpos[0])
        robot.control_step("walk", [speed, 0, 0])
        errors.append(abs((robot.data.qpos[0] - x) * 50 - speed))
        if robot.recovery is not None:
            break
    distance = robot.data.qpos[0] - initial_x
    return ["pretrained", "", seed, friction, speed, len(errors)/50,
            int(robot.recovery is not None), round(distance, 4),
            round(float(sum(errors)/len(errors)), 4)]


if __name__ == "__main__":
    robot = duck.Microduck(render=False)
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "baseline.csv")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("policy,train_seed,test_seed,friction,target_speed_mps,duration_s,fell,distance_m,mean_abs_speed_error_mps".split(","))
        for friction in (0.15, 0.5, 1.0):
            for seed in range(20):
                for speed in (0.15, 0.30):
                    writer.writerow(trial(robot, friction, seed, speed))
            print(f"Completed friction {friction}", flush=True)

