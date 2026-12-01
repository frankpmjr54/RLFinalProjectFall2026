# Gridworld Lab

Local Flask application for two independent agents with costly communication. Train them with tabular Q-learning, tabular SARSA, or deep Q-learning (DQN).

## Run on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. Choose an algorithm, save settings, and click **Train**. Click **Watch trained agents** after completion. Training can be paused, resumed, or stopped and saved. Playback has separate pause, reset, and speed controls. The server runs on localhost only.

## Environment rules

- The default grid is 10 × 10 without obstacles; goal coordinates are `[x, y]`, zero-based from the top left.
- Both agents start in distinct random cells, excluding the goal, each episode.
- One round contains Agent A's turn followed by Agent B's turn. Each selects up, down, left, right, wait, or communicate.
- Agents may occupy the same cell. Reversing the other agent's movement within a round (swapping cells) is blocked. Out-of-bounds actions are blocked too.
- Communication consumes the action and sends the sender's current position to the other agent before its next decision. By default, that information expires after that decision. Set **Message memory** to **Remember last position** (`"retain_messages": true` in JSON) to keep that report until the next message or the end of the episode. The reported position stays fixed even if the sender moves. Sending costs the sender only.
- **Communication actions** defaults to **Separate actions**, with an independent Communicate action. Select **Move + communicate** to let each directional move optionally send a message as part of the same action. It sends the resulting position, including the unchanged position if the move is blocked, and applies the configured communication cost once. Wait is available in both modes. Save and retrain after switching modes.
- Each agent observes its own position and the other position only through a message. The goal is fixed for each run, so its coordinates are implicit in the learned policy.
- An agent arriving at the goal stays there and takes no more learning actions or turn costs. Its arrival round is recorded. Both agents receive the synchronization bonus once if their arrival rounds differ by at most one.
- An episode ends when both arrive or the maximum number of rounds elapses. No additional timeout penalty is applied.
- Turn cost applies to each active action, including wait and communicate. An invalid move adds the invalid-move penalty. Arrival reward is paid once per agent. Synchronization bonus is paid to each agent, including the agent already at the goal.

These round, message-lifetime, and swap semantics are explicit implementation choices and can be adjusted.

## Experiment settings

Use **Save settings** to apply changes to the next training run. The JSON keys below match the raw editor.

### Training and exploration

| Setting | JSON key | What it controls |
| --- | --- | --- |
| Algorithm | `algorithm` | `q_learning` learns a table using the best estimated next action. `sarsa` learns a table using the next action actually selected during training. `deep_q_learning` (DQN) learns action values with a neural network. Each agent learns its own policy. |
| Training episodes | `episodes` | Number of training episodes, from 1 to 200,000. Each episode starts both agents in new random cells. A completed run is followed by a separate 1,000-episode evaluation. |
| Tabular learning rate (Q / SARSA) | `learning_rate` | Fraction of the difference between the current Q-value and its target applied at each update. Applies to Q-learning and SARSA. Range 0–1, where 0 leaves the values fixed. |
| DQN learning rate | `dqn_learning_rate` | Step-size parameter for Adam when it updates the neural network. Applies to DQN. Range 0–1, with a default of 0.001. |
| Discount | `discount` | Weight given to the estimated future return in the update. Range 0–1. At 0 the target uses only the reward accumulated for the current transition. Higher values give future outcomes more weight. |
| Epsilon start | `epsilon_start` | Probability of choosing a uniformly random action on each decision in the first training episode. Range 0–1. |
| Epsilon end | `epsilon_end` | Random-action probability in the last training episode of a multi-episode run. It must be between 0 and Epsilon start. Epsilon changes linearly between episodes, stays fixed within each episode, and uses Epsilon start for a one-episode run. Evaluation uses epsilon 0 with random tie-breaking among highest-valued actions. |
| Seed | `seed` | Initializes training randomness, including starting positions, exploration, and DQN initialization. Enter an integer from 0 to 2,147,483,647. The 1,000-episode evaluation uses its own fixed seed so runs on the same grid and goal get the same sequence of starts. |

### Grid and communication

| Setting | JSON key | What it controls |
| --- | --- | --- |
| Grid size | `grid_size` | Side length of the square grid, from 2 to 30 cells. |
| Goal | `goal` | Shared goal as `[x, y]`, with `[0, 0]` at the top left. Both coordinates must be integers between 0 and Grid size minus 1. |
| Max turns | `max_turns` | Episode time limit from 1 to 1,000 **rounds**. A round gives Agent A and then Agent B a turn. The episode can end earlier when both agents reach the goal. |
| Communication actions | `communication_mode` | **Separate actions** (`separate`) lets an agent spend its turn sending a message. **Move + communicate** (`move_and_communicate`) lets it choose between a plain directional move and the same move with a message reporting the resulting position. Both modes allow Wait. |
| Message memory | `retain_messages` | **One decision** (`false`) clears a received report after the recipient's next decision. **Remember last position** (`true`) keeps the last reported coordinates until a newer message arrives or the episode ends. A sender's later movement does not update an old report. |

### Rewards and costs

These settings are signed numbers. A negative value subtracts from the agent's reward, and a positive value adds to it. When multiple events apply to an action, their rewards and costs add together.

| Setting | JSON key | What it controls |
| --- | --- | --- |
| Turn cost | `turn_cost` | Applied once per active turn, including Wait, communication, and blocked moves. Agents that have already arrived incur no further turn costs. |
| Communication cost | `communication_cost` | Applied once to the sender for each message, in addition to the normal turn cost. Setting it to 0 removes the direct charge. Communicating still takes the whole turn in Separate actions mode. |
| Invalid move penalty | `invalid_move_penalty` | Applied when an attempted move goes off the grid or would swap the agents' positions within the same round. The moving agent stays in place. |
| Arrival reward | `arrival_reward` | Paid once to each agent when it reaches the goal, regardless of the other agent's arrival time. |
| Synchronization bonus | `synchronization_bonus` | Paid once to **each** agent when both reach the goal in the same round or one round apart. It is added to their individual arrival rewards. |

## Configuration and results

Use the settings form or raw JSON editor to write `settings.json`. Save before training. Each run uses a settings snapshot. The app saves the settings, batch metrics, and a `model.json` containing the two Q-tables or both networks' weights under `runs/<run-id>/`. Playback uses the completed model in memory until the server restarts.

Metrics are means over batches of up to 100 training episodes, with exploration enabled. Playback uses greedy actions with random tie-breaking, new random starts, and no learning. Playback is an illustration, not a statistically reliable evaluation. Independent Q-learning may learn goal seeking before coordination; communication is not guaranteed to emerge, and performance depends on rewards, exploration, and training length. No algorithm comparison or convergence claim is made.

Set **Training episodes** before saving and training each algorithm. After training completes, the app evaluates that policy over 1,000 episodes with learning and exploration disabled. All three algorithms use the same evaluation seed and receive the same starting positions when the grid and goal match. The comparison table shows the latest evaluated run for each algorithm, and each run's result is saved as `evaluation.json` in its run folder.

Coordinated success is the fraction of all evaluation episodes in which both agents reach the goal within one round of each other. Average communications and average team reward include all evaluation episodes. Average steps to completion counts both agents' actions in episodes where both reached the goal, including wait and communication actions. A dash appears when there were zero completions.

New runs also save `evaluation_rewards.json`, an ordered list of the 1,000 individual episode rewards. The first entry is episode 1. Each value is the combined reward earned by both agents during that episode. The comparison table shows the mean of those values.

`simulation.py` shares the environment and episode loop across all three algorithms. Tabular Q-learning and SARSA share the `learning_rate` setting. SARSA uses the value of the actual next action chosen by the exploratory training policy. Each DQN agent uses its own CPU neural network, replay buffer, and target network. The **DQN learning rate** defaults to 0.001. All three algorithms use the same exploration schedule and rewards. Updates span a full agent decision interval, including rewards received during the other agent's turn. The first arrival's pending transition is retained through episode end to capture a later synchronization bonus.

**Watch trained agents** also shows a steps-to-go curve and a greedy policy grid. The curve counts remaining actions along the displayed episode for each agent that reaches the goal. The grid shows the best actions for each location under the no-message observation. Select a cell to see all action values and their maximum, the estimated greedy value.

## Training pseudocode

Each agent has its own learner. Its state `s` contains its own coordinates and either its partner's last available reported coordinates or the no-message marker `(-1, -1)`. The configured communication mode determines the action set. In the pseudocode, `α` is the learning rate, `γ` is the discount, and `r` is the sum of rewards for one agent's transition.

### Shared episode loop

```text
initialize an independent learner for each agent

for episode k = 1 through N:
    ε ← ε_start + ((k - 1) / max(1, N - 1)) × (ε_end - ε_start)
    reset the grid, messages, and arrival records
    pending[A], pending[B] ← none, none

    while the episode is active:
        i ← agent whose turn it is
        s ← observation of agent i

        if i has already reached the goal:
            a ← wait
        else:
            if pending[i] exists:
                a ← algorithm's update-and-choose procedure below
            else:
                a ← ε-greedy action for i in s
            pending[i] ← (s, a, 0)

        apply a and collect rewards for both agents
        for each agent j with a pending transition:
            add j's reward to pending[j]

    for each agent i with a pending transition:
        process it as terminal, using only its accumulated reward as the target
```

An ε-greedy choice picks a uniformly random action with probability `ε`. Otherwise it picks a highest-valued action, breaking ties uniformly at random. Epsilon stays fixed within an episode. An agent that has arrived keeps its pending transition until the episode ends so it can receive a later synchronization bonus. The post-training evaluation runs 1,000 episodes with `ε = 0` and learning disabled.

### Tabular Q-learning

Each agent starts with zero values for newly encountered state-action pairs. The nonterminal target uses the best available next action value.

```text
update and choose for agent i at observation s_next:
    (s, a, r) ← pending[i]
    target ← r + γ × max over b of Q_i[s_next, b]
    Q_i[s, a] ← Q_i[s, a] + α × (target - Q_i[s, a])
    return an ε-greedy action in s_next using the updated Q_i

terminal update for (s, a, r):
    Q_i[s, a] ← Q_i[s, a] + α × (r - Q_i[s, a])
```

### Tabular SARSA

SARSA also starts with zero values for newly encountered state-action pairs. It uses the value of the next action the agent actually selects, including when that action is exploratory.

```text
update and choose for agent i at observation s_next:
    (s, a, r) ← pending[i]
    a_next ← ε-greedy action in s_next using Q_i
    target ← r + γ × Q_i[s_next, a_next]
    Q_i[s, a] ← Q_i[s, a] + α × (target - Q_i[s, a])
    return a_next

terminal update for (s, a, r):
    Q_i[s, a] ← Q_i[s, a] + α × (r - Q_i[s, a])
```

### Deep Q-learning (DQN)

Each agent has an online network, a target network initialized from it, and a replay buffer holding its latest 10,000 transitions. The network receives normalized coordinates, with `-1` marking a missing reported coordinate. Two 64-unit ReLU layers feed one output per action. The update-and-choose procedure records and possibly trains on the previous transition before choosing the next ε-greedy action from the online network.

```text
process a transition (s, a, r, s_next, terminal) for agent i:
    append the transition to replay_i
    increment i's transition count

    if replay_i contains at least 64 transitions
       and i's transition count is a multiple of 8:
        sample 64 transitions uniformly without replacement from replay_i

        for each sampled transition:
            prediction ← online_i(s)[a]
            if terminal:
                target ← r
            else:
                target ← r + γ × max over b of target_i(s_next)[b]

        compute the mean smooth L1 loss between predictions and targets
        backpropagate through the online network only
        clip the gradient norm to 10 and take one Adam step
        increment i's optimizer step count

        if i's optimizer step count is a multiple of 100:
            copy online_i weights to target_i
```

## Verify

```powershell
python -m unittest discover -s tests -v
```

This is a local single-process prototype. Training runs in a background thread; stopping the server interrupts active training. Deployment and production job management can be added when hosting is chosen.
