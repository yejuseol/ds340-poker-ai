"""Variations of the expectiminimax agent, each played against the Call agent.

Saves results/expectiminimax_experiments.csv
"""
import csv
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from agents.call_agent import CallAgent
from agents.expectiminimax import ExpectiminimaxAgent
from common.tournament import play_match


class Timed:
    """Wraps an agent and records how long each move takes."""

    def __init__(self, agent):
        self.agent, self.use_raw = agent, agent.use_raw
        self.times = []

    def step(self, state):
        return self.eval_step(state)[0]

    def eval_step(self, state):
        t = time.time()
        out = self.agent.eval_step(state)
        self.times.append(time.time() - t)
        return out


CONFIGS = [
    # (experiment, n_rollouts, lookahead, opponent)
    ("rollouts", 100, 0, "min"),
    ("rollouts", 300, 0, "min"),
    ("rollouts", 1000, 0, "min"),
    ("lookahead", 300, 1, "min"),
    ("opponent", 300, 0, "avg"),
    ("opponent", 300, 1, "avg"),
]

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out = Path(__file__).resolve().parents[1] / "results" / "expectiminimax_experiments.csv"
    rows = []
    for exp, rollouts, look, opp in CONFIGS:
        agent = Timed(ExpectiminimaxAgent(n_rollouts=rollouts, lookahead=look, opponent=opp, seed=0))
        mean, ci = play_match(agent, CallAgent(), num_hands=n)
        ms = 1000 * sum(agent.times) / len(agent.times)
        rows.append(dict(experiment=exp, n_rollouts=rollouts, lookahead=look, opponent=opp,
                         hands=n, bb_per_hand=round(mean, 3), ci95=round(ci, 3), ms_per_move=round(ms, 1)))
        print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", out)
