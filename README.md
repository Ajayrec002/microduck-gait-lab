# MicroDuck Gait Lab

A simulation study of how floor friction affects walking speed and falls.

## Research question

Does training across several floor friction values help a walking policy handle an unfamiliar surface?

## Planned protocol

Record the upstream commit, GPU, training seed, environment count and training steps. Compare a fixed-friction baseline with friction-randomized training using the same compute budget. Evaluate both on the same 20 starting seeds per surface at a commanded 0.15 m/s for up to 10 seconds. Record falls, time upright, distance and mean absolute forward-speed error while upright. Report fall counts beside speed errors to expose early failures. Reserve at least one friction value for evaluation only.

## Credits and status

Robot, simulator integration, PPO training task and any pretrained controller come from [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl). This repository holds the experiment plan and trial records. Training and evaluation are pending.
