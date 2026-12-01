"""Post-training evaluation on shared, reproducible starting positions."""
import random

from simulation import GridWorld, episode

EVALUATION_EPISODES = 1000
EVALUATION_SEED = 100042
ENVIRONMENT_SETTINGS = (
    'grid_size', 'goal', 'max_turns', 'turn_cost', 'communication_cost',
    'invalid_move_penalty', 'arrival_reward', 'synchronization_bonus',
)


def evaluate(config, learner, report_progress):
    env = GridWorld(config, random.Random(EVALUATION_SEED))
    coordinated = messages = completed = completion_steps = 0
    episode_rewards = []
    for index in range(1, EVALUATION_EPISODES + 1):
        result = episode(env, learner, epsilon=0, learn=False)
        coordinated += result['synchronized']
        messages += result['messages']
        episode_rewards.append(result['reward'])
        if result['success']:
            completed += 1
            completion_steps += result['steps']
        if index % 25 == 0 or index == EVALUATION_EPISODES:
            report_progress(index)

    environment = {key: config[key] for key in ENVIRONMENT_SETTINGS}
    environment['retain_messages'] = config.get('retain_messages', False)
    environment['communication_mode'] = config.get('communication_mode', 'separate')
    return dict(
        algorithm=config['algorithm'], training_episodes=config['episodes'],
        environment=environment,
        episodes=EVALUATION_EPISODES, seed=EVALUATION_SEED,
        coordinated_success=coordinated / EVALUATION_EPISODES,
        avg_communications=messages / EVALUATION_EPISODES,
        avg_reward=sum(episode_rewards) / EVALUATION_EPISODES,
        episode_rewards=episode_rewards,
        avg_steps_to_completion=completion_steps / completed if completed else None,
        completed_episodes=completed,
    )
