"""Parallel cross-entropy search with incumbent comparison and held-out trials."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
import secrets

import numpy as np
from aerial_task import duck, rollout, LOW, HIGH, GENERATIONS, POPULATION, MIN_RISE, MIN_AIRTIME


def initialize():
    global robot
    robot = duck.Microduck(render=False)


def assess(params, task, velocity):
    result = rollout(robot, task, params, initial_speed=velocity)
    height = min(1., result["rise_m"] / MIN_RISE)
    flight = min(1., result["airtime_s"] / MIN_AIRTIME)
    return result["score"] + (2.0 if result["landed"] else .3) * (height + flight)


def compare(robot, task, params, velocities):
    results = [rollout(robot, task, params, initial_speed=v) for v in velocities]
    return dict(successes=sum(r["success"] for r in results), trials=len(results),
                landings=sum(r["landed"] for r in results),
                mean_score=float(np.mean([r["score"] for r in results])))


def rank(metrics):
    return metrics["successes"], metrics["mean_score"]


def train(task, path, local_robot, workers, seed):
    seed = secrets.randbits(32) if seed is None else seed
    rng = np.random.default_rng(seed)
    incumbent = np.array(json.loads(path.read_text())["params"]) if path.exists() else None
    low, high = np.r_[LOW, -1.4, -1.45, .35], np.r_[HIGH, 1.4, 1.45, 1.]
    home = duck.DEFAULT_POSE[[2, 3]]
    means = [np.r_[incumbent[:9], incumbent[9:11] if len(incumbent)>=11 else home, incumbent[11] if len(incumbent)==12 else .9]
             if incumbent is not None else (low+high)/2, (low+high)/2]
    spreads = [(high-low)*.16, (high-low)*.38]
    finalists = [incumbent] if incumbent is not None else []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for generation in range(GENERATIONS):
            velocity = rng.uniform(-.04, .04)
            for i in range(2):
                samples = np.clip(rng.normal(means[i], spreads[i], (POPULATION//2,len(low))), low, high)
                scores = list(pool.map(partial(assess, task=task, velocity=velocity), samples, chunksize=2))
                elite = samples[np.argsort(scores)[-5:]]
                means[i] = elite.mean(axis=0)
                spreads[i] = np.maximum(elite.std(axis=0), .035*(high-low))
                finalists.append(elite[-1].copy())
            print(f"{task}: generation {generation+1}/{GENERATIONS}, {workers} CPU workers", flush=True)
    validation = [-.056, -.025, 0., .025, .056]
    tested = [compare(local_robot, task, p, validation) for p in finalists]
    winner = max(range(len(finalists)), key=lambda i: rank(tested[i]))
    selected = finalists[winner]
    velocities = np.linspace(-.075,.075,12)
    report = dict(seed=seed, workers=workers, candidates=GENERATIONS*POPULATION,
                  test_start_speeds=velocities.tolist(), validation=tested[winner],
                  test=compare(local_robot, task, selected, velocities))
    if incumbent is not None:
        report["previous_test"] = compare(local_robot, task, incumbent, velocities)
    result = rollout(local_robot, task, selected)
    stored = dict(**result, params=selected.tolist(), parallel_run=report)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(stored, indent=2))
    os.replace(temporary, path)
    print(json.dumps(report), flush=True)

