import json
import random
import threading
import time
import uuid
from copy import copy
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from evaluation import EVALUATION_EPISODES, EVALUATION_SEED, evaluate
from policy_analysis import greedy_policy, steps_to_go
from simulation import ALGORITHMS, GridWorld, QLearning, SARSA, episode, validate

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
lock = threading.RLock()
job = dict(status='idle', completed=0, metrics=[], run_id=None, error=None)
pause = threading.Event()
pause.set()
cancel = threading.Event()
model = None
trained_config = None


def evaluation_policy(trained_model, rng):
    learner = copy(trained_model)
    learner.rng = rng
    if isinstance(learner, QLearning):
        learner.tables = [table.copy() for table in trained_model.tables]
    return learner


def report_evaluation_progress(completed):
    with lock:
        job['evaluation_completed'] = completed


def read_config():
    return validate(json.loads((ROOT / 'settings.json').read_text()))


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def train(config, run_id):
    global model, trained_config
    try:
        rng = random.Random(config['seed'])
        if config['algorithm'] == 'deep_q_learning':
            from deep_q_learning import DeepQLearning
            learner = DeepQLearning(config, rng)
        elif config['algorithm'] == 'sarsa':
            learner = SARSA(config, rng)
        else:
            learner = QLearning(config, rng)
        env = GridWorld(config, rng)
        metrics, window = [], []
        for index in range(config['episodes']):
            pause.wait()
            if cancel.is_set():
                break
            fraction = index / max(1, config['episodes'] - 1)
            epsilon = config['epsilon_start'] + fraction * (config['epsilon_end'] - config['epsilon_start'])
            result = episode(env, learner, epsilon)
            result.pop('frames')
            window.append(result)
            if (index + 1) % 100 == 0 or index == config['episodes'] - 1:
                metrics.append(dict(episode=index+1, epsilon=epsilon,
                    **{key: sum(r[key] for r in window) / len(window)
                       for key in ('reward', 'synchronized', 'success', 'turns', 'messages')}))
                window = []
            with lock:
                job.update(completed=index+1, metrics=metrics[:])
            if index % 20 == 0:
                time.sleep(0.001)
        folder = ROOT / 'runs' / run_id
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'settings.json', config)
        atomic_json(folder / 'metrics.json', metrics)
        atomic_json(folder / 'model.json', learner.model_data())
        with lock:
            model, trained_config = learner, config
            if cancel.is_set():
                job['status'] = 'stopped'
                return
            job['status'] = 'evaluating'
        policy = evaluation_policy(learner, random.Random(EVALUATION_SEED))
        policy.values = lru_cache(maxsize=32768)(policy.values)
        summary = evaluate(config, policy, report_evaluation_progress)
        atomic_json(folder / 'evaluation_rewards.json', summary.pop('episode_rewards'))
        atomic_json(folder / 'evaluation.json', dict(summary, run_id=run_id))
        with lock:
            job['status'] = 'complete'
    except Exception as exc:
        with lock:
            job.update(status='error', error=str(exc))


@app.get('/')
def index():
    return render_template('index.html')


@app.route('/api/settings', methods=['GET', 'PUT'])
def settings():
    try:
        if request.method == 'GET':
            return jsonify(read_config())
        config = validate(request.get_json())
        with lock:
            atomic_json(ROOT / 'settings.json', config)
        return jsonify(config)
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify(error=str(exc)), 400


@app.post('/api/train')
def start():
    with lock:
        if job['status'] in ('training', 'paused', 'stopping', 'evaluating'):
            return jsonify(error='A training run is already active'), 409
        config = read_config()
        run_id = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
        cancel.clear()
        pause.set()
        job.update(status='training', completed=0, total=config['episodes'], metrics=[], run_id=run_id, error=None,
                   evaluation_completed=0, evaluation_total=EVALUATION_EPISODES)
        threading.Thread(target=train, args=(config, run_id), daemon=True).start()
        return jsonify(job)


@app.get('/api/status')
def status():
    with lock:
        return jsonify(job)


@app.get('/api/evaluations')
def evaluations():
    latest = {}
    summaries = (ROOT / 'runs').glob('*/evaluation.json')
    for path in sorted(summaries, key=lambda file: file.stat().st_mtime_ns, reverse=True):
        summary = json.loads(path.read_text(encoding='utf-8'))
        summary['environment'].setdefault('retain_messages', False)
        summary['environment'].setdefault('communication_mode', 'separate')
        latest.setdefault(summary['algorithm'], summary)
        if all(algorithm in latest for algorithm in ALGORITHMS):
            break
    return jsonify(latest)


@app.post('/api/control/<command>')
def control(command):
    with lock:
        if command not in ('pause', 'resume', 'stop'):
            return jsonify(error='Unknown command'), 400
        if job['status'] not in ('training', 'paused'):
            return jsonify(error='No active training run'), 409
        if command == 'pause':
            pause.clear()
            job['status'] = 'paused'
        elif command == 'resume':
            pause.set()
            job['status'] = 'training'
        else:
            cancel.set()
            pause.set()
            job['status'] = 'stopping'
        return jsonify(job)


@app.post('/api/playback')
def playback():
    with lock:
        if model is None:
            return jsonify(error='Complete or stop a training run first'), 409
        config = dict(trained_config)
        rng = random.Random((request.get_json(silent=True) or {}).get('seed', config['seed'] + 100000))
        learner = evaluation_policy(model, rng)
    policy = greedy_policy(config, learner)
    result = episode(GridWorld(config, rng), learner, 0, learn=False, record=True)
    result.update(policy=policy, steps_to_go=steps_to_go(result['frames']))
    result.update(grid_size=config['grid_size'], goal=config['goal'],
                  retain_messages=config.get('retain_messages', False),
                  communication_mode=config.get('communication_mode', 'separate'))
    return jsonify(result)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
