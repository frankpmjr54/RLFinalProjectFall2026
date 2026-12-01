"""Greedy value and rollout summaries for the trained agents."""
from simulation import QLearning


def greedy_policy(config, learner):
    """Show the no-message observation for each cell and agent."""
    actions = [name for name, _, _ in learner.actions]
    agents = []
    n = config['grid_size']
    goal = tuple(config['goal'])
    for agent in range(2):
        cells = []
        for y in range(n):
            for x in range(n):
                state = f'{x},{y},-1,-1'
                if (x, y) == goal:
                    cells.append(dict(value=0, best=[], q=None, terminal=True))
                    continue
                if isinstance(learner, QLearning) and state not in learner.tables[agent]:
                    cells.append(dict(value=None, best=[], q=None, terminal=False))
                    continue
                q = learner.values(agent, state)
                best = max(q)
                cells.append(dict(value=best, best=[i for i, value in enumerate(q) if value == best],
                                  q=q, terminal=False))
        agents.append(cells)
    return dict(actions=actions, agents=agents)


def steps_to_go(frames):
    """Count each agent's remaining actions to its actual arrival at each frame."""
    final = frames[-1]
    remaining = [0 if arrival is not None else None for arrival in final['arrivals']]
    curve = [remaining[:]]
    for index in range(len(frames) - 1, 0, -1):
        agent = frames[index]['acting_agent']
        if remaining[agent] is not None and frames[index - 1]['arrivals'][agent] is None:
            remaining[agent] += 1
        curve.append(remaining[:])
    return list(reversed(curve))
