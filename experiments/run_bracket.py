"""Tournament bracket: Expectiminimax and Imitation each play the third agent
(semifinals), then the two winners play each other (final).

Usage:
    python experiments/run_bracket.py 5000          # third agent = Call (default)
    python experiments/run_bracket.py 5000 Rule     # pick a different third agent

Saves results/bracket.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from agents.call_agent import CallAgent
from agents.expectiminimax import ExpectiminimaxAgent
from agents.imitation_agent import ImitationAgent
from agents.random_agent import RandomAgent
from agents.rule_agent import RuleAgent
from common.tournament import play_match

THIRD = {"Call": CallAgent, "Rule": RuleAgent, "Random": RandomAgent}


def match(stage, name_a, a, name_b, b, n):
    mean, ci = play_match(a, b, num_hands=n)
    winner = name_a if mean > 0 else name_b
    print(f"{stage:<11} {name_a} vs {name_b}: {mean:+.3f} BB/hand (+/- {ci:.3f}) -> {winner} wins", flush=True)
    return dict(stage=stage, agent_a=name_a, agent_b=name_b, hands=n,
                a_bb_per_hand=round(mean, 3), ci95=round(ci, 3), winner=winner)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    third_name = sys.argv[2] if len(sys.argv) > 2 else "Call"
    agents = {
        "Expectiminimax": ExpectiminimaxAgent(n_rollouts=300, lookahead=0, opponent="min", seed=0),
        "Imitation": ImitationAgent(model_path=str(ROOT / "models" / "imitation.pt")),
        third_name: THIRD[third_name](),
    }

    rows = [
        match("Semifinal 1", "Expectiminimax", agents["Expectiminimax"], third_name, agents[third_name], n),
        match("Semifinal 2", "Imitation", agents["Imitation"], third_name, agents[third_name], n),
    ]
    a, b = rows[0]["winner"], rows[1]["winner"]
    if a == b:  # the third agent won both semifinals
        print(f"{a} won both semifinals, so it is the champion")
    else:
        rows.append(match("Final", a, agents[a], b, agents[b], n))
        print(f"\nChampion: {rows[-1]['winner']}")

    out = ROOT / "results" / "bracket.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("saved", out)
