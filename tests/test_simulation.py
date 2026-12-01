import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import app as server
from simulation import GridWorld, QLearning, SARSA, episode, validate
from app import app
from evaluation import evaluate
from policy_analysis import greedy_policy, steps_to_go


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads((Path(__file__).resolve().parents[1] / 'settings.json').read_text())
        self.c.update(grid_size=10, goal=[9, 9], synchronization_bonus=20,
                      turn_cost=-0.1, invalid_move_penalty=-1, arrival_reward=10,
                      communication_mode='separate')
        self.env = GridWorld(self.c)

    def test_message_expires_after_recipient_action(self):
        e = GridWorld(dict(self.c, retain_messages=False))
        e.step(5)
        self.assertEqual(e.messages[1], e.positions[0])
        e.step(4)
        self.assertIsNone(e.messages[1])

    def test_message_memory_retains_last_report_until_replaced_or_reset(self):
        e = GridWorld(dict(self.c, retain_messages=True))
        e.positions = [(0, 0), (0, 2)]
        e.step(5)
        e.step(4)
        e.step(3)
        self.assertEqual(e.messages[1], (0, 0))
        self.assertTrue(e.state(1).endswith(',0,0'))
        e.step(4)
        e.step(5)
        self.assertEqual(e.messages[1], (1, 0))
        e.reset()
        self.assertEqual(e.messages, [None, None])

    def test_move_and_communicate_sends_resulting_position_and_charges_once(self):
        config = dict(self.c, communication_mode='move_and_communicate', communication_cost=-0.5)
        e = GridWorld(config)
        e.positions = [(8, 9), (0, 0)]
        self.assertEqual(len(e.actions), 9)
        rewards = e.step(8)
        self.assertEqual(e.positions[0], (9, 9))
        self.assertEqual(e.messages[1], (9, 9))
        self.assertEqual(e.messages_sent, 1)
        self.assertAlmostEqual(rewards[0], 9.4)
        rewards = e.step(5)
        self.assertEqual(e.positions[1], (0, 0))
        self.assertEqual(e.messages[0], (0, 0))
        self.assertEqual(e.messages_sent, 2)
        self.assertAlmostEqual(rewards[1], -1.6)
        self.assertEqual(len(QLearning(config, random.Random(42)).values(0, e.state(0))), 9)

    def test_sharing_allowed_swap_blocked(self):
        e = self.env
        e.positions = [(0, 0), (1, 0)]
        e.step(3)
        self.assertEqual(e.positions, [(1, 0), (1, 0)])
        rewards = e.step(2)
        self.assertEqual(e.positions[1], (1, 0))
        self.assertAlmostEqual(rewards[1], -1.1)

    def test_adjacent_round_arrivals(self):
        e = self.env
        e.positions = [(8, 9), (7, 9)]
        e.step(3)
        e.step(3)
        e.step(4)
        rewards = e.step(3)
        self.assertTrue(e.synchronized)
        self.assertEqual(e.arrivals, [0, 1])
        self.assertEqual(rewards[0], 20)
        self.assertAlmostEqual(rewards[1], 29.9)

    def test_late_arrival_not_synchronized(self):
        e = self.env
        e.positions = [(8, 9), (6, 9)]
        for action in (3, 3, 4, 3, 4, 3):
            e.step(action)
        self.assertFalse(e.synchronized)

    def test_training_and_playback(self):
        rng = random.Random(7)
        learner = QLearning(self.c, rng)
        for _ in range(20):
            result = episode(GridWorld(self.c, rng), learner, 0.5)
            self.assertLessEqual(result['turns'], self.c['max_turns'])
        result = episode(GridWorld(self.c, rng), learner, 0, learn=False, record=True)
        self.assertTrue(result['frames'][-1]['done'])
        self.assertTrue(learner.tables[0])

    def test_sarsa_bootstraps_from_the_action_it_actually_selects(self):
        config = dict(self.c, learning_rate=1, discount=0.5)
        learner = SARSA(config, random.Random(42))
        state, next_state = '0,0,-1,-1', '1,0,-1,-1'
        learner.values(0, next_state)[:2] = [9, 2]
        with patch.object(learner, 'choose', return_value=1) as choose:
            self.assertEqual(learner.advance(0, (state, 0, 3), next_state, 0.25), 1)
            choose.assert_called_once_with(0, next_state, 0.25)
        self.assertEqual(learner.values(0, state)[0], 4)
        learner.update(0, state, 0, 7, next_state, True)
        self.assertEqual(learner.values(0, state)[0], 7)

    def test_policy_values_and_steps_to_go_for_an_unfinished_episode(self):
        learner = SARSA(self.c, random.Random(42))
        learner.tables[0]['0,0,-1,-1'] = [1, 5, 2, 5, 0, -1]
        policy = greedy_policy(self.c, learner)
        self.assertEqual(policy['agents'][0][0]['value'], 5)
        self.assertEqual(policy['agents'][0][0]['best'], [1, 3])
        self.assertIsNone(policy['agents'][1][0]['value'])
        self.assertTrue(policy['agents'][0][-1]['terminal'])
        frames = [
            dict(arrivals=[None, None]),
            dict(arrivals=[None, None], acting_agent=0),
            dict(arrivals=[None, None], acting_agent=1),
            dict(arrivals=[1, None], acting_agent=0),
            dict(arrivals=[1, None], acting_agent=1),
        ]
        self.assertEqual(steps_to_go(frames), [[2, None], [1, None], [1, None], [0, None], [0, None]])

    def test_validation_and_endpoints(self):
        with self.assertRaises(ValueError):
            validate(dict(self.c, goal=[10, 10]))
        client = app.test_client()
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.get('/api/settings').status_code, 200)
        self.assertEqual(client.put('/api/settings', json=dict(self.c, episodes=-1)).status_code, 400)
        self.assertEqual(client.get('/api/status').json['status'], 'idle')

    def test_evaluation_averages_completion_steps_over_successful_episodes(self):
        results = [
            dict(synchronized=True, success=True, messages=2, reward=18, steps=10),
            dict(synchronized=False, success=True, messages=1, reward=9, steps=14),
            dict(synchronized=False, success=False, messages=0, reward=-3, steps=100),
        ]
        with patch('evaluation.EVALUATION_EPISODES', 3), patch('evaluation.episode', side_effect=results):
            summary = evaluate(self.c, None, lambda completed: None)
        self.assertEqual(summary['coordinated_success'], 1 / 3)
        self.assertEqual(summary['avg_communications'], 1)
        self.assertEqual(summary['avg_reward'], 8)
        self.assertEqual(summary['episode_rewards'], [18, 9, -3])
        self.assertEqual(summary['avg_steps_to_completion'], 12)
        self.assertEqual(summary['completed_episodes'], 2)

    def test_dqn_training_saves_updated_networks_and_enables_playback(self):
        from deep_q_learning import DeepQLearning

        config = dict(self.c, algorithm='deep_q_learning', grid_size=4, goal=[3, 3], seed=42,
                      episodes=20, max_turns=20, epsilon_start=1, epsilon_end=1,
                      communication_mode='move_and_communicate')
        config.pop('dqn_learning_rate', None)
        initial = DeepQLearning(validate(config), random.Random(config['seed'])).model_data()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.multiple(server, ROOT=root, job=server.job.copy(),
                                model=None, trained_config=None):
                client = app.test_client()
                saved = client.put('/api/settings', json=config)
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(saved.json['dqn_learning_rate'], 0.001)
                run = client.post('/api/train')
                self.assertEqual(run.status_code, 200)
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    status = client.get('/api/status').json
                    if status['status'] in ('complete', 'error'):
                        break
                    time.sleep(0.01)
                self.assertEqual(status['status'], 'complete', status.get('error'))
                model_path = root / 'runs' / run.json['run_id'] / 'model.json'
                trained = json.loads(model_path.read_text(encoding='utf-8'))
                self.assertEqual(trained['layers'][-1], 9)
                for before, after in zip(initial['networks'], trained['networks']):
                    self.assertNotEqual(before, after)
                playback = client.post('/api/playback', json={'seed': 7})
                self.assertEqual(playback.status_code, 200)
                self.assertTrue(playback.json['frames'][-1]['done'])
                self.assertEqual(playback.json['communication_mode'], 'move_and_communicate')
                self.assertEqual(server.model.model_data(), trained)
                summary_path = model_path.with_name('evaluation.json')
                dqn = json.loads(summary_path.read_text(encoding='utf-8'))
                rewards = json.loads(summary_path.with_name('evaluation_rewards.json').read_text(encoding='utf-8'))
                self.assertEqual(len(rewards), 1000)
                self.assertAlmostEqual(sum(rewards) / len(rewards), dqn['avg_reward'])
                self.assertEqual(dqn['episodes'], 1000)
                self.assertEqual(dqn['training_episodes'], 20)
                self.assertEqual(status['evaluation_completed'], 1000)
                self.assertLessEqual(dqn['coordinated_success'], dqn['completed_episodes'] / 1000)

                for algorithm in ('q_learning', 'sarsa'):
                    tabular_config = dict(config, algorithm=algorithm, episodes=2)
                    self.assertEqual(client.put('/api/settings', json=tabular_config).status_code, 200)
                    self.assertEqual(client.post('/api/train').status_code, 200)
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        status = client.get('/api/status').json
                        if status['status'] in ('complete', 'error'):
                            break
                        time.sleep(0.01)
                    self.assertEqual(status['status'], 'complete', status.get('error'))
                comparison = client.get('/api/evaluations').json
                self.assertEqual(comparison['deep_q_learning'], dqn)
                for algorithm in ('q_learning', 'sarsa'):
                    tabular = comparison[algorithm]
                    self.assertEqual(tabular['episodes'], 1000)
                    self.assertEqual(tabular['seed'], dqn['seed'])
                    self.assertEqual(tabular['environment'], dqn['environment'])
                    self.assertEqual(tabular['training_episodes'], 2)
                self.assertIsInstance(server.model, SARSA)
                playback = client.post('/api/playback', json={'seed': 7}).json
                self.assertEqual(len(playback['frames']), len(playback['steps_to_go']))
                self.assertEqual(len(playback['policy']['actions']), 9)


if __name__ == '__main__':
    unittest.main()
