# Poker AI Agents (DS340 Final Project)

Audrey Lee, Yeju Seol

Several Limit Texas Hold'em agents (rule-based, expectiminimax, imitation learning) play each other to compare approaches.

## Setup

```
pip install -r requirements.txt
python experiments/run_baseline.py 10000
```

## Structure

| Folder | What's inside | Owner |
|---|---|---|
| `common/` | `tournament.py` (match function), `encoding.py` (state encoding) | both |
| `agents/` | all agents, each has `step(state)` and `eval_step(state)` | both |
| `search/` | Monte Carlo hand strength | A |
| `data/` | PHH parsing and dataset building | B |
| `models/` | imitation network | B |
| `experiments/` | scripts that run matches and experiments | both |
| `results/` | outputs (csv files are git-ignored) | both |

## Agent interface

Every agent follows the RLCard format:
- `use_raw = True` if it reads `state["raw_obs"]` / `state["raw_legal_actions"]` and returns an action string (`"call"`, `"raise"`, `"fold"`, `"check"`)
- `use_raw = False` if it reads `state["obs"]` / `state["legal_actions"]` and returns an action id
- `step(state)` returns the action, `eval_step(state)` returns `(action, info)`

## Match function

`play_match(agent_a, agent_b, num_hands)` swaps seats every hand and returns agent_a's average winnings per hand in big blinds with a 95% confidence interval.

## Baseline results (10,000 hands)

| Match | BB/hand |
|---|---|
| Random vs Random | ~0 (sanity check) |
| Call vs Random | +1.14 |
| Rule vs Random | -0.07 |

Note: RLCard's rule agent is weak. It folds even when checking is free and folds most starting hands.

## Expectiminimax agent (`agents/expectiminimax.py`)

- Searches the rest of the current betting round: max at my turns, min (or average) at the opponent's turns.
- Leaf value = hand strength x pot - my chips in the pot. Hand strength comes from Monte Carlo rollouts (`search/hand_strength.py`, uses `treys` for fast hand scoring).
- `lookahead=1` also searches the next betting round, with a chance node that averages over sampled next cards.
- Only uses what the player can see, never the opponent's cards.

```
python experiments/test_expectiminimax.py 2000          # vs Random, Call, Rule
python experiments/expectiminimax_experiments.py 2000   # rollouts / lookahead / opponent variations
```

## Imitation agent (`agents/imitation_agent.py`)

- Needs `models/imitation.pt` (not on GitHub, get it from the shared Drive).
- Data pipeline: `data/parse_phh.py` -> `data/build_dataset.py` -> `models/train_imitation.py` -> `models/evaluate_imitation.py`

## Git workflow

- Don't push to `main` directly. Work on a branch (`feature/expectiminimax`, `feature/data-pipeline`, ...) and open a PR.
- Tell your teammate before changing anything in `common/`.
- Don't commit the dataset or model files (see `.gitignore`).
