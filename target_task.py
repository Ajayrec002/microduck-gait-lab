"""Learn when to walk or stop at a commanded forward distance."""
import argparse
from bisect import bisect_right
import csv
import json
from pathlib import Path
import random
import time

from evaluate import duck

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "target-policy.json"
BINS = [-0.06, -0.03, -0.01, 0.01, 0.03, 0.05, 0.08, 0.15, 0.25]
SPEEDS = [0.0, 0.30]


def episode(robot, target, rng, values, exploration=0, learn=False, viewer=None, always_walk=False):
    robot.reset()
    robot.park_ball()
    robot.set_targets([(target, 0)])
    robot.data.qvel[1] = rng.uniform(-0.025, 0.025)
    held = 0
    for decision in range(32):
        error = target - robot.data.qpos[0]
        state = bisect_right(BINS, error)
        action = int(values[state][1] > values[state][0])
        if learn and rng.random() < exploration:
            action = rng.randrange(2)
        if always_walk:
            action = 1
        stable = True
        for _ in range(12):
            robot.control_step("walk", [SPEEDS[action], 0, 0])
            stable &= abs(target - robot.data.qpos[0]) <= 0.04 and abs(robot.data.qvel[0]) <= 0.05
            if viewer:
                if not viewer.is_running():
                    return False, abs(target - robot.data.qpos[0])
                viewer.sync()
                time.sleep(0.02)
            if robot.recovery is not None:
                break
        held = held + 1 if stable else 0
        remaining = target - robot.data.qpos[0]
        success = held >= 3
        failed = robot.recovery is not None or remaining < -0.08
        reward = 30 * (abs(error) - abs(remaining)) - 0.1 + float(stable)
        reward += 8 * success - 5 * failed
        terminal = success or failed or decision == 31
        if learn:
            future = 0 if terminal else max(values[bisect_right(BINS, remaining)])
            values[state][action] += 0.18 * (reward + 0.95 * future - values[state][action])
        if terminal:
            return bool(success), float(abs(remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "watch"])
    parser.add_argument("--target", type=float, default=0.42)
    args = parser.parse_args()
    robot = duck.Microduck(render=False)
    if args.mode == "watch":
        import mujoco.viewer
        values = json.loads(MODEL.read_text())["q_values"]
        with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
            viewer.cam.distance = 1.15
            viewer.cam.lookat[:] = [args.target / 2, 0, 0.1]
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -24
            while viewer.is_running():
                success, error = episode(robot, args.target, random.Random(123), values, viewer=viewer)
                print(f"Reached and stopped: {success}. Forward error: {error:.3f} m", flush=True)
                time.sleep(1)
        return
    rng = random.Random(405)
    values = [[0.0, 0.0] for _ in range(len(BINS) + 1)]
    for i in range(200):
        target = rng.choice([0.18, 0.28, 0.38, 0.48, 0.58])
        episode(robot, target, rng, values, max(0.10, 0.7 - i / 240), learn=True)
    MODEL.write_text(json.dumps(dict(q_values=values, distance_bins_m=BINS, speed_commands=SPEEDS,
                                     episodes=200, seed=405), indent=2) + "\n")
    with (ROOT / "target-evaluation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["controller", "target_m", "seed", "success", "final_forward_error_m"])
        for target in (0.22, 0.32, 0.42, 0.52):
            for seed in range(10):
                for baseline in (False, True):
                    success, error = episode(robot, target, random.Random(1000 + seed), values,
                                             always_walk=baseline)
                    writer.writerow(["always_walk" if baseline else "trained", target, 1000 + seed,
                                     int(success), round(error, 4)])


if __name__ == "__main__":
    main()
