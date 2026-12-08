# Poker AI Agents (DS340 Final Project)

Audrey Lee, Yeju (Chloe) Seol

Several Limit Texas Hold'em agents (rule-based, expectiminimax, imitation learning) play each other to compare approaches.

## Quick start

**View the results without running any code:**
- `results/replay.html`: download it and open it in Chrome or Safari (GitHub's preview won't run it). Use "Example hands" to step through recorded hands with each agent's reasoning, and "Tournament" to watch the bracket play out.
- `results/bracket.png`, `results/chip_race.png`, `results/imitation_confusion_matrix.png`: figures used in the paper.
- `results/bracket.csv`, `results/expectiminimax_experiments.csv`, `results/imitation_comparisons.md`: raw numbers behind the paper.

**Reproduce the main results** (Python 3.11+, run everything from this top folder):

```
pip install -r requirements.txt
python experiments/run_baseline.py 10000     # about 1 min, baseline checks
python experiments/run_bracket.py 5000       # about 5 min, tournament (semifinals and final)
python experiments/record_hands.py 3000      # about 1 min, hands for the replay page
python experiments/make_replay.py            # builds results/replay.html
python experiments/make_charts.py            # builds the figures
```

The trained imitation model (`models/imitation.pt`) is included, so retraining is not needed. Matches involving the Random agent are not seeded, so those numbers change a little between runs. Results can also differ slightly between machines, but they stay within the reported 95% confidence intervals.

## Structure

| Folder | What's inside | Owner |
|---|---|---|
| `common/` | `tournament.py` (match function), `encoding.py` (state encoding) | both |
| `agents/` | all agents, each has `step(state)` and `eval_step(state)` | both |
| `search/` | Monte Carlo hand strength | Chloe |
| `data/` | PHH parsing and dataset building | Audrey |
| `models/` | imitation network and trained weights | Audrey |
| `experiments/` | scripts that run matches and experiments | both |
| `results/` | experiment outputs and figures | both |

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
| Random vs Random | -0.01 (sanity check) |
| Call vs Random | +1.16 |
| Rule vs Random | -0.03 |
| Rule vs Call | -0.51 |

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

- Uses the trained weights in `models/imitation.pt`.
- Gameplay tests (use `python -m` for these scripts):

```
python -m experiments.test_imitation       # vs Random
python -m experiments.compare_imitation    # vs Call and self-play
```

- Retraining needs the raw ACPC hands from [A Dataset of Poker Hand Histories](https://zenodo.org/records/17136841) saved as `data/raw/acpc-fixedlimit.phhs.gz`. Back up `models/imitation.pt` first, since training overwrites it.

```
python -m data.parse_phh
python -m data.build_dataset
python -m models.train_imitation
python -m models.evaluate_imitation
```

## Tournament and demo

Run from the repo's top folder, in this order:

```
python experiments/run_bracket.py 5000     # semifinals vs Call, then final -> results/bracket.csv, results/bracket_hands.json
python experiments/record_hands.py 3000    # Expectiminimax vs Imitation, every hand saved -> results/hands_emm_vs_imitation.json
python experiments/make_replay.py          # poker table replay page -> results/replay.html (needs the 3,000-hand recording)
python experiments/make_charts.py          # results/chip_race.png and results/bracket.png
```

Open `results/replay.html` in Chrome or Safari to step through the recorded hands and see each agent's reasoning.

## AI Disclosure

We came up with the concepts and logic for out imitation learning agent and used AI to help turn our ideas into code. We built and managed the branch in VS Code ourselves, made edits to the AI-generated code, ran and evaluated all the tests, and manually pushed everything to GitHub.
