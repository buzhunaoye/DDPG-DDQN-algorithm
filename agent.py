"""DDPG-DDQN for hybrid offloading and continuous resource control."""

from collections import deque
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Actor(nn.Module):
    def __init__(self, state_dim, nodes, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * nodes + 1), nn.Sigmoid(),
        )

    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    def __init__(self, state_dim, nodes, hidden):
        super().__init__()
        self.state_net = nn.Sequential(nn.Linear(state_dim + 3 * nodes, hidden), nn.SiLU())
        self.action_net = nn.Sequential(nn.Linear(2 * (2 * nodes + 1), hidden), nn.SiLU())
        self.value_net = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, state, modes, controls):
        encoded_modes = F.one_hot(modes, 3).float().flatten(1)
        context = self.state_net(torch.cat((state, encoded_modes), dim=1))
        action = self.action_net(torch.cat((controls, controls.square()), dim=1))
        return self.value_net(torch.cat((context, action), dim=1))


class Agent:
    def __init__(self, env, seed=0):
        self.config = env.c
        self.nodes = env.c["nodes"]
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        hidden = self.config["hidden"]
        state_dim = len(env.state())
        self.actor = Actor(state_dim, self.nodes, hidden)
        self.critic = Critic(state_dim, self.nodes, hidden)
        self.target_actor = copy.deepcopy(self.actor)
        self.target_critic = copy.deepcopy(self.critic)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config["critic_lr"])
        self.buffer = deque(maxlen=self.config["buffer_size"])
        self.steps = 0

    def select_modes(self, state, controls):
        """Select a feasible mode vector in one coordinate sweep."""
        mask = state[:, -3 * self.nodes:].reshape(len(state), self.nodes, 3) > 0.5
        if not bool(mask.any(dim=2).all()):
            raise ValueError("No feasible mode for a node")

        modes = mask.long().argmax(dim=2)
        for node in range(self.nodes):
            scores = []
            for mode in range(3):
                allowed = mask[:, node, mode]
                candidate = modes.clone()
                candidate[:, node] = torch.where(allowed, mode, modes[:, node])
                value = self.critic(state, candidate, controls).squeeze(1)
                scores.append(value.masked_fill(~allowed, -torch.inf))
            modes[:, node] = torch.stack(scores, dim=1).argmax(dim=1)
        return modes

    @torch.no_grad()
    def act(self, state, evaluate=False):
        state_tensor = torch.from_numpy(state).unsqueeze(0)
        controls = self.actor(state_tensor)
        if not evaluate:
            noise = self.rng.normal(0, self.config["noise"], controls.shape).astype(np.float32)
            controls = (controls + torch.from_numpy(noise)).clamp(0, 1)

            # Explore the full range of the shared edge control during training.
            progress = min(1.0, self.steps / self.config["edge_explore_decay_steps"])
            start = self.config["edge_explore_start"]
            finish = self.config["edge_explore_finish"]
            probability = start * (1 - progress) + finish * progress
            if self.rng.random() < probability:
                controls[0, -1] = float(self.rng.uniform(0, 1))

        modes = self.select_modes(state_tensor, controls).numpy()[0]
        if not evaluate:
            epsilon = max(
                self.config.get("epsilon_finish", 0.05),
                self.config.get("epsilon_start", 1.0)
                - self.steps / self.config.get("epsilon_decay_steps", 20000),
            )
            explore = self.rng.random(self.nodes) < epsilon
            feasible = state[-3 * self.nodes:].reshape(self.nodes, 3) > 0.5
            for node in np.flatnonzero(explore):
                modes[node] = self.rng.choice(np.flatnonzero(feasible[node]))
            self.steps += 1
        return modes, controls.numpy()[0]

    @torch.no_grad()
    def td_target(self, next_state, reward, done):
        controls = self.target_actor(next_state)
        modes = self.select_modes(next_state, controls)
        next_value = self.target_critic(next_state, modes, controls)
        return reward + self.config["gamma"] * (1 - done) * next_value

    def learn(self, transition):
        self.buffer.append(transition)
        batch_size = self.config["batch_size"]
        if len(self.buffer) < batch_size:
            return None

        indices = self.rng.choice(len(self.buffer), batch_size, replace=False)
        samples = [self.buffer[index] for index in indices]
        state, modes, controls, reward, next_state, done = zip(*samples)
        state = torch.tensor(np.array(state))
        modes = torch.tensor(np.array(modes), dtype=torch.long)
        controls = torch.tensor(np.array(controls), dtype=torch.float32)
        reward = torch.tensor(reward, dtype=torch.float32).unsqueeze(1)
        next_state = torch.tensor(np.array(next_state))
        done = torch.tensor(done, dtype=torch.float32).unsqueeze(1)

        target = self.td_target(next_state, reward, done)
        critic_loss = F.mse_loss(self.critic(state, modes, controls), target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10)
        self.critic_optimizer.step()

        for param in self.critic.parameters():
            param.requires_grad_(False)
        actor_controls = self.actor(state)
        with torch.no_grad():
            actor_modes = self.select_modes(state, actor_controls.detach())
        actor_loss = -self.critic(state, actor_modes, actor_controls).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10)
        self.actor_optimizer.step()
        for param in self.critic.parameters():
            param.requires_grad_(True)

        with torch.no_grad():
            for online, target_network in (
                (self.actor, self.target_actor), (self.critic, self.target_critic),
            ):
                for online_param, target_param in zip(online.parameters(), target_network.parameters()):
                    target_param.lerp_(online_param, self.config["tau"])

        if not torch.isfinite(critic_loss):
            raise FloatingPointError("Nonfinite loss")
        return float(critic_loss.detach())
