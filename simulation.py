"""Turn-based environment and shared training loop for independent agents."""
import random

ACTIONS = ('up', 'down', 'left', 'right', 'wait', 'communicate')
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
MOVEMENT_ACTIONS = tuple((name, move, False) for name, move in zip(ACTIONS, MOVES))
ACTION_MODES = {
    'separate': MOVEMENT_ACTIONS + (('communicate', None, True),),
    'move_and_communicate': MOVEMENT_ACTIONS + tuple(
        (name + ' + communicate', move, True) for name, move, _ in MOVEMENT_ACTIONS[:4]
    ),
}
WAIT_ACTION = ACTIONS.index('wait')
ALGORITHMS = ('q_learning', 'deep_q_learning', 'sarsa')


def action_set(config):
    return ACTION_MODES[config.get('communication_mode', 'separate')]


def validate(config):
    c = dict(config)
    c.setdefault('retain_messages', False)
    c.setdefault('communication_mode', 'separate')
    if c['communication_mode'] not in ('separate', 'move_and_communicate'):
        raise ValueError('communication_mode must be separate or move_and_communicate')
    if not isinstance(c['retain_messages'], bool):
        raise ValueError('retain_messages must be true or false')
    for name, low, high in [('grid_size', 2, 30), ('episodes', 1, 200000),
                            ('max_turns', 1, 1000), ('seed', 0, 2147483647)]:
        value = c[name]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError('%s must be an integer from %s to %s' % (name, low, high))
    import math
    c.setdefault('dqn_learning_rate', 0.001)
    for name in ('learning_rate', 'dqn_learning_rate', 'discount', 'epsilon_start', 'epsilon_end',
                 'turn_cost', 'communication_cost', 'invalid_move_penalty',
                 'arrival_reward', 'synchronization_bonus'):
        if isinstance(c[name], bool) or not isinstance(c[name], (int, float)) or not math.isfinite(c[name]):
            raise ValueError('%s must be a finite number' % name)
    for name in ('learning_rate', 'dqn_learning_rate', 'discount', 'epsilon_start', 'epsilon_end'):
        if not 0 <= c[name] <= 1:
            raise ValueError('%s must be between 0 and 1' % name)
    if c['epsilon_end'] > c['epsilon_start']:
        raise ValueError('epsilon_end must not exceed epsilon_start')
    if c['algorithm'] not in ALGORITHMS:
        raise ValueError('algorithm must be q_learning, deep_q_learning, or sarsa')
    g = c['goal']
    if not isinstance(g, list) or len(g) != 2 or any(type(v) is not int or not 0 <= v < c['grid_size'] for v in g):
        raise ValueError('goal must contain two grid coordinates [x, y]')
    return c


class GridWorld:
    def __init__(self, config, rng=None):
        self.c = config
        self.actions = action_set(config)
        self.rng = rng or random.Random(config['seed'])
        self.reset()

    def reset(self):
        n = self.c['grid_size']
        cells = [(x, y) for x in range(n) for y in range(n) if [x, y] != self.c['goal']]
        self.positions = self.rng.sample(cells, 2)
        self.messages = [None, None]
        self.arrivals = [None, None]
        self.turn = 0
        self.actor = 0
        self.messages_sent = 0
        self.synchronized = False
        self.round_moves = []
        return self.snapshot()

    @property
    def done(self):
        return all(t is not None for t in self.arrivals) or self.turn >= self.c['max_turns']

    def state(self, agent):
        # Goal and board are fixed within each independent training run.
        message = self.messages[agent]
        other = message if message is not None else (-1, -1)
        return ','.join(map(str, (*self.positions[agent], *other)))

    def snapshot(self):
        return dict(positions=self.positions[:], messages=self.messages[:], arrivals=self.arrivals[:],
                    turn=self.turn, actor=self.actor, synchronized=self.synchronized,
                    messages_sent=self.messages_sent, done=self.done)

    def step(self, action):
        if self.done:
            raise ValueError('Episode has ended')
        if not 0 <= action < len(self.actions):
            raise ValueError('Action is unavailable in this communication mode')
        _, move, sends_message = self.actions[action]
        i = self.actor
        rewards = [0.0, 0.0]
        if not self.c.get('retain_messages', False):
            self.messages[i] = None
        if self.arrivals[i] is None:
            rewards[i] += self.c['turn_cost']
            if move is not None:
                dx, dy = move
                old = self.positions[i]
                new = (old[0] + dx, old[1] + dy)
                reverse = any(a == new and b == old and a != b for a, b in self.round_moves)
                if not all(0 <= v < self.c['grid_size'] for v in new) or reverse:
                    rewards[i] += self.c['invalid_move_penalty']
                else:
                    self.positions[i] = new
                    self.round_moves.append((old, new))
                if list(self.positions[i]) == self.c['goal']:
                    self.arrivals[i] = self.turn
                    rewards[i] += self.c['arrival_reward']
                    if self.arrivals[1-i] is not None and abs(self.arrivals[0] - self.arrivals[1]) <= 1:
                        self.synchronized = True
                        rewards = [r + self.c['synchronization_bonus'] for r in rewards]
            if sends_message:
                self.messages[1-i] = self.positions[i]
                self.messages_sent += 1
                rewards[i] += self.c['communication_cost']
        self.actor = 1-i
        if self.actor == 0:
            self.turn += 1
            self.round_moves = []
        return rewards


class EpsilonGreedy:
    def choose(self, i, state, epsilon):
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(self.actions))
        values = self.values(i, state)
        best = max(values)
        return self.rng.choice([a for a, v in enumerate(values) if v == best])

    def advance(self, i, transition, next_state, epsilon):
        self.update(i, *transition, next_state, False)
        return self.choose(i, next_state, epsilon)


class QLearning(EpsilonGreedy):
    def __init__(self, config, rng):
        self.c, self.rng = config, rng
        self.actions = action_set(config)
        self.tables = [{}, {}]

    def values(self, i, state):
        return self.tables[i].setdefault(state, [0.0] * len(self.actions))

    def update(self, i, state, action, reward, next_state, terminal):
        values = self.values(i, state)
        target = reward if terminal else reward + self.c['discount'] * max(self.values(i, next_state))
        self.apply_target(values, action, target)

    def apply_target(self, values, action, target):
        values[action] += self.c['learning_rate'] * (target - values[action])

    def model_data(self):
        return self.tables


class SARSA(QLearning):
    def advance(self, i, transition, next_state, epsilon):
        action = self.choose(i, next_state, epsilon)
        self.update(i, *transition, next_state, False, next_action=action)
        return action

    def update(self, i, state, action, reward, next_state, terminal, next_action=None):
        target = reward
        if not terminal:
            target += self.c['discount'] * self.values(i, next_state)[next_action]
        self.apply_target(self.values(i, state), action, target)


def episode(env, learner, epsilon, learn=True, record=False):
    env.reset()
    history = [env.snapshot()] if record else []
    pending = [None, None]
    totals = [0.0, 0.0]
    steps = 0
    while not env.done:
        i = env.actor
        state = env.state(i)
        if env.arrivals[i] is not None:
            action = WAIT_ACTION
        elif learn and pending[i] is not None:
            action = learner.advance(i, pending[i], state, epsilon)
        else:
            action = learner.choose(i, state, epsilon)
        if env.arrivals[i] is None:
            pending[i] = (state, action, 0.0)
            steps += 1
        rewards = env.step(action)
        for j in range(2):
            totals[j] += rewards[j]
            if pending[j] is not None:
                s, a, r = pending[j]
                pending[j] = (s, a, r + rewards[j])
        if record:
            frame = env.snapshot()
            frame.update(action=env.actions[action][0], acting_agent=i, rewards=rewards)
            history.append(frame)
    if learn:
        for i, transition in enumerate(pending):
            if transition is not None:
                learner.update(i, *transition, env.state(i), True)
    return dict(reward=sum(totals), synchronized=env.synchronized,
                success=all(t is not None for t in env.arrivals), turns=env.turn,
                messages=env.messages_sent, steps=steps, frames=history)
