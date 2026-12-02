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
