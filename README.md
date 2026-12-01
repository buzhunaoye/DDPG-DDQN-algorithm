# DDPG–DDQN for DAG Task Offloading

This repository contains the core DDPG–DDQN implementation for scheduling dependent tasks in a sensor–edge network. The actor generates normalized controls for local computing and uplink transmission at each sensor node, plus one shared control for edge computing. A critic uses these controls to score feasible offloading modes during a coordinate sweep. The simulation generates synthetic directed acyclic graph (DAG) workflows.

## Repository contents

| File | Description |
| --- | --- |
| [`agent.py`](agent.py) | Actor and critic networks, feasible mode selection, and the Double-DQN-style training update. |
| [`environment.py`](environment.py) | Synthetic DAG generation, task readiness and queueing, resource allocation, and energy accounting. |
| [`config.json`](config.json) | Parameters for the simulator and the primary DDPG–DDQN agent. |
| [`demo.py`](demo.py) | Short CPU training example with randomly initialized networks. |

## Quick start

From the repository root, run these commands in a Python environment:

```bash
python -m pip install -r requirements.txt
python demo.py --episodes 3 --seed 0
```

The example generates a synthetic workflow in each episode and prints the cumulative reward.
