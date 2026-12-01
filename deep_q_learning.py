"""Independent CPU deep Q-networks for Gridworld."""
from collections import deque
from copy import deepcopy
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from simulation import EpsilonGreedy, action_set

BATCH_SIZE = 64
REPLAY_CAPACITY = 10000
TRAIN_INTERVAL = 8
TARGET_SYNC_INTERVAL = 100
HIDDEN_SIZE = 64


class DeepQLearning(EpsilonGreedy):
    def __init__(self, config, rng):
        self.rng = rng
        self.actions = action_set(config)
        self.replay_rng = random.Random(config['seed'])
        self.scale = config['grid_size'] - 1
        self.discount = config['discount']
        generator = torch.Generator().manual_seed(config['seed'])
        self.networks = [self.make_network(generator) for _ in range(2)]
        self.targets = [deepcopy(net).requires_grad_(False).eval() for net in self.networks]
        self.optimizers = [torch.optim.Adam(net.parameters(), lr=config['dqn_learning_rate'])
                           for net in self.networks]
        self.replay = [deque(maxlen=REPLAY_CAPACITY) for _ in self.networks]
        self.transitions = [0, 0]
        self.gradient_steps = [0, 0]

    def make_network(self, generator):
        network = nn.Sequential(nn.Linear(4, HIDDEN_SIZE), nn.ReLU(),
                                nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(),
                                nn.Linear(HIDDEN_SIZE, len(self.actions)))
        with torch.no_grad():
            for layer in network:
                if isinstance(layer, nn.Linear):
                    bound = 1 / math.sqrt(layer.in_features)
                    layer.weight.uniform_(-bound, bound, generator=generator)
                    layer.bias.uniform_(-bound, bound, generator=generator)
        return network

    def encode(self, state):
        # Position coordinates are normalized; -1 still marks an absent message.
        return tuple(value / self.scale if value >= 0 else -1
                     for value in map(int, state.split(',')))

    @torch.no_grad()
    def values(self, i, state):
        return self.networks[i](torch.tensor(self.encode(state), dtype=torch.float32)).tolist()

    def update(self, i, state, action, reward, next_state, terminal):
        replay = self.replay[i]
        replay.append((self.encode(state), action, reward, self.encode(next_state), terminal))
        self.transitions[i] += 1
        if len(replay) < BATCH_SIZE or self.transitions[i] % TRAIN_INTERVAL:
            return

        states, actions, rewards, next_states, terminals = zip(*self.replay_rng.sample(replay, BATCH_SIZE))
        predicted = self.networks[i](torch.tensor(states, dtype=torch.float32))
        predicted = predicted.gather(1, torch.tensor(actions).unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            future_values = self.targets[i](torch.tensor(next_states, dtype=torch.float32)).amax(dim=1)
            future_values.masked_fill_(torch.tensor(terminals, dtype=torch.bool), 0)
            expected = torch.tensor(rewards, dtype=torch.float32) + self.discount * future_values

        optimizer = self.optimizers[i]
        optimizer.zero_grad()
        F.smooth_l1_loss(predicted, expected).backward()
        nn.utils.clip_grad_norm_(self.networks[i].parameters(), 10)
        optimizer.step()
        self.gradient_steps[i] += 1
        if self.gradient_steps[i] % TARGET_SYNC_INTERVAL == 0:
            self.targets[i].load_state_dict(self.networks[i].state_dict())

    def model_data(self):
        return dict(algorithm='deep_q_learning', layers=[4, HIDDEN_SIZE, HIDDEN_SIZE, len(self.actions)],
                    networks=[{name: tensor.tolist() for name, tensor in net.state_dict().items()}
                              for net in self.networks])
