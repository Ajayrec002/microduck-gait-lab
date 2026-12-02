# MicroDuck Gait Lab

A simulation study of how floor friction affects walking speed and falls.

## Research question

Does training across several floor friction values help a walking policy handle an unfamiliar surface?

## Planned protocol

Record the upstream commit, GPU, training seed, environment count and training steps. Compare a fixed-friction baseline with friction-randomized training using the same compute budget. Evaluate both on the same 20 starting seeds per surface at a commanded 0.15 m/s for up to 10 seconds. Record falls, time upright, distance and mean absolute forward-speed error while upright. Report fall counts beside speed errors to expose early failures. Reserve at least one friction value for evaluation only.

## Credits and status

Robot, simulator integration, PPO training task and any pretrained controller come from [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl). This repository holds the experiment plan and trial records. The pretrained baseline evaluation is complete. Training a new policy remains a proposed follow-up.

## Run the CPU baseline (Windows PowerShell, Python 3.11)

From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy==2.4.6 mujoco==4.1.0 onnxruntime==1.32.0
curl.exe -fLsS https://huggingface.co/spaces/ysharma/gr-workflow-microduck-school/raw/b18978c3246a20b4476f6d6ce1f4940c7e4675a1/duck.py -o duck.py
.\.venv\Scripts\python evaluate.py
```

The first run downloads Pollen Robotics models and policies. The experiment uses the [MicroDuck School Python simulator adapter](https://huggingface.co/spaces/ysharma/gr-workflow-microduck-school). Each of the three floor settings gets the same 20 initial lateral velocity perturbations. A trial ends after ten seconds or on detected fall. Speed error is mean absolute world-forward speed error up to termination.

## Measured CPU baseline

![Walking at the higher command](walking.gif)

120 paired ten-second trials using the published walking controller. Seeds vary initial sideways speed. Distance is net displacement along the initial forward axis.

| Floor friction | Command (m/s) | Falls / 20 | Mean distance (m) | Mean speed error (m/s) |
|---|---:|---:|---:|---:|
| 0.15 | 0.15 | 0 | 0.008 | 0.149 |
| 0.15 | 0.3 | 1 | 0.553 | 0.244 |
| 0.5 | 0.15 | 0 | 0.008 | 0.149 |
| 0.5 | 0.3 | 0 | 1.213 | 0.179 |
| 1.0 | 0.15 | 0 | 0.008 | 0.149 |
| 1.0 | 0.3 | 0 | 1.220 | 0.178 |

## Train a forward-distance controller

Using the Windows Python environment above, run:

```powershell
.\.venv\Scripts\python target_task.py train
.\.venv\Scripts\python target_task.py watch --target 0.42
```

The CPU trainer runs tabular Q-learning for 200 episodes on five forward distances, updating a table that selects walk or stop from the remaining distance. The published gait supplies joint commands. The reward favors progress and holding still near the goal, with penalties for excessive overshoot and falls. Training writes target-policy.json and runs paired evaluation trials in target-evaluation.csv.

The saved policy succeeded on 40/40 tests across four held-out distances (0.22, 0.32, 0.42, 0.52 m), versus 0/40 for a continuously walking controller. Success requires forward position within 4 cm and absolute forward speed at most 0.05 m/s for 0.72 s. This measures forward distance on flat ground; sideways drift is outside the scoring rule. The comparison uses one training seed and small starting velocity perturbations.

## Experimental jump and backflip motion search

Run `python aerial_task.py jump train` or `python aerial_task.py backflip train` in the same simulation environment as the walking benchmark. Replace `train` with `watch` to replay the saved candidate. The trainer searches joint targets and phase durations with the cross-entropy method. The current best attempts do not pass the stable landing test. Backward rotation is estimated from integrated body pitch rate during flight.

### Parallel motion training on a laptop

The default trainer launches four headless CPU simulations. Each run evaluates 768 motions, searching both near the saved motion and from a broad starting distribution. Starting forward speed varies during search. A new candidate can blend the pretrained balance policy into its landing. Final selection compares the previous saved motion and finalists on five common starting speeds, ranking by task passes and then mean score. Twelve additional start speeds are used for evaluation. The seed and outcome are included in the saved JSON.

Use the existing Windows environment and run:

```powershell
.\.venv\Scripts\python aerial_task.py jump train --workers 4
.\.venv\Scripts\python aerial_task.py backflip train --workers 4
.\.venv\Scripts\python aerial_task.py jump watch
```

Choose two workers on a busy laptop. Each training command starts a new random search unless you supply `--seed`. The method learns motion parameters by simulation and reuses a fixed walking network for balance.
