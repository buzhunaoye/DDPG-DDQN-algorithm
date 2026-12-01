"""Run a short training example on generated DAG workflows."""

import argparse

import torch

from agent import Agent
from environment import Environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    torch.set_num_threads(1)
    env = Environment()
    agent = Agent(env, seed=args.seed)
    for episode in range(args.episodes):
        state = env.reset(args.seed + episode)
        episode_reward = 0.0
        while not env.done:
            modes, controls = agent.act(state)
            next_state, reward, done, _ = env.step(modes, controls)
            agent.learn((state, modes, controls, reward, next_state, done))
            state = next_state
            episode_reward += reward
        print(f"Episode {episode + 1}: reward = {episode_reward:.3f}", flush=True)


if __name__ == "__main__":
    main()
