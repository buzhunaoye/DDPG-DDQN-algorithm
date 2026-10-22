# Dependency aware offloading in seismic edge networks

This repository packages the locally archived B implementation of DDPG-DDQN,
four component controls, adapted P-DQN and Hybrid PPO, and GA, PSO and ACO.
The numerical environment is a synthetic DAG simulator with 100 tasks,
250 dependency edges, six sensor nodes and one shared edge server.

**Release status:** this is a reproducible implementation candidate. Some
aggregates in the current manuscript differ from the archived measurements
included here. Read `MANUSCRIPT_ALIGNMENT.md` before claiming that this
release reproduces every published table cell. The archive is preserved
without altering seeds, observations or standard deviations.

## Install

Use Python 3.13 for the archived environment, or another compatible Python
environment with the dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

The original recorded runtime was Python 3.13.9, NumPy 2.3.5 and
PyTorch 2.13.0+cpu on Windows. Runtime metadata are in `PROTOCOL.json`.
CPU threading is restricted to one intra-operation thread during evaluation.
Host timings may differ between machines and background workloads.

## Evaluate the supplied final policies

```bash
python evaluate.py --out runs/full_common_test
```

This evaluates ten methods, five seeds and instances 130000000 through
130000099. There are 5,000 workflows in total. These instances have already
been evaluated and inspected. Running them again is a replay of the common
test, not a new independent test. No optimizer update, exploration or
checkpoint selection is performed during evaluation.

For a short implementation check:

```bash
python evaluate.py --methods main pdqn hybrid_ppo --seeds 0 --instances 1 --out runs/quick_check
python -m unittest discover -s tests
python verify_files.py
```

The output directory must not already exist. Outputs include workflow
records, per-seed means, cross-seed means and sample standard deviations.
The fixed 5,000-episode policies are in `models/`. There is one final
checkpoint per method and seed. These files contain network weights and
configuration, not full optimizer, replay-buffer or RNG continuation states.

## Train from scratch

```bash
python train.py --method main --seed 0 --episodes 5000 --out runs/main_seed0
python train.py --method ddpg_dqn --seed 0 --episodes 5000 --out runs/ddpg_dqn_seed0
python train.py --method ddpg --seed 0 --episodes 5000 --out runs/ddpg_seed0
python train.py --method dqn --seed 0 --episodes 5000 --out runs/dqn_seed0
python train.py --method ddqn --seed 0 --episodes 5000 --out runs/ddqn_seed0
python train.py --method pdqn --seed 0 --episodes 5000 --out runs/pdqn_seed0
python train.py --method hybrid_ppo --seed 0 --episodes 5000 --out runs/ppo_seed0
```

Repeat for seeds 1 to 4 when running the complete protocol. The training
instance seed is `training_seed * 100000 + zero_based_episode`. The entry
point calls the preserved original update implementations. It is a fresh
trainer and does not implement full-checkpoint resume. The archived 5,000
episode histories and final models are supplied for direct replay.
No claim is made that a different numerical library build or runtime will
produce bitwise identical retraining trajectories.

## Recreate training diagnostics

```bash
python -m pip install -r requirements-figures.txt
python plot_training.py --out runs/training_figures
```

This produces PNG versions of the B reward milestones and training curves,
and the underlying convergence statistics. The rolling window is 100 episodes.
The first sustained 90% episode requires 100 consecutive rolling means above
the retrospective threshold defined by the first 100 and last 500 episodes.
The five milestones are 590, 454, 449, 471 and 556. Shading in the training
curve is the sample standard deviation across the five smoothed seed curves.
These are training diagnostics, not test-performance estimates.

## Implementation

- `runtime.py` supplies portable loaders around the preserved sources.
- `source/` retains the relative import layout of the original numerical
  implementation. File hashes are listed in `FROZEN_FILES.json`.
- The main actor has two 64-unit ReLU layers and a sigmoid output.
  The critic encodes the state and one-hot modes separately from the
  continuous features `[x, x**2]`, with SiLU branches and a scalar value head.
- The main TD target uses one target-actor continuous vector for both
  online-critic discrete selection and target-critic evaluation.
  Episode termination masks the bootstrap term.
- Discrete selection is one feasible coordinate sweep. It is not exhaustive
  maximization over all joint modes.
- The mode mask uses readiness and optimistic local deadline feasibility.
  Mode 2 partitions indivisible ready tasks according to a deterministic
  environment rule. The policy does not learn a separate fractional split.
- `DDPG` means the learned continuous actor with a fixed feasible all-edge
  mode rule. `DQN` and `DDQN` use normalized continuous controls fixed at 0.5.
- P-DQN uses node-wise Q heads and an actor for continuous controls.
  Hybrid PPO uses categorical modes and independent Beta control components,
  with GAE and a clipped joint-policy-ratio objective.
  Both are common-environment adaptations, not complete reproductions of
  the original papers' tasks, architectures or action parameterizations.
- GA, PSO and ACO evaluate 24 one-step candidates per online decision.
  Their seeds are search seeds, not training seeds.

## Data and metrics

`data/training/` contains all 35 complete 5,000-episode training histories.
`data/archived_common_test/` contains the original 5,000 workflow records,
50 seed-level aggregates and ten method-level summaries.

DVR counts every unfinished task as a deadline violation. Average completion
time uses completed tasks. Native makespan is reported only for a completed
workflow. The censored completion-time column retains unfinished tasks at
the 100-slot horizon. In the archived evaluation, one task in one DDPG-DQN
workflow was unfinished. It was retained, not removed.

Energy is accumulated in joules. Power is energy divided by the simulated
execution period. Reward is the undiscounted sum of slot rewards in the
test tables. Training optimizes a finite-episode discounted return. Costs,
normalization, weights and physical parameters are in `configs/experiment.json`.
Summary statistics average 100 workflows within each seed, then compute
the mean and sample standard deviation over the five seed means.

The simulator does not validate measured microtremor imaging workloads,
GPU execution, hardware energy or scalability. Queue waiting times emerge
from remaining-work service and resource sharing. They are not calculated
as queue length times the incoming task's workload. Local computation,
uplink transmission and edge service have separate slot budgets.

## Sources

P-DQN methodology: J. Xiong et al., *Parametrized Deep Q-Networks Learning:
Reinforcement Learning with Discrete-Continuous Hybrid Action Space*, 2018.
https://arxiv.org/abs/1810.06394

Hybrid actor-critic methodology: Z. Fan, R. Su, W. Zhang and Y. Yu,
*Hybrid Actor-Critic Reinforcement Learning in Parameterized Action Space*,
IJCAI 2019, pp. 2279-2285.
https://www.ijcai.org/Proceedings/2019/0316.pdf

## Contents excluded from this candidate

Private correspondence, author contact details, photographs, Office lock
files, environment-specific launchers, full replay checkpoints, abandoned
experiments and EMDTORA experiments are not included. This packaging step
does not publish a GitHub repository or assign a new software license.
