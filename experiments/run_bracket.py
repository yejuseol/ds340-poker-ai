"""Tournament bracket: Expectiminimax and Imitation each play the third agent
(semifinals), then the two winners play each other (final).

Usage:
    python experiments/run_bracket.py 5000          # third agent = Call (default)
    python experiments/run_bracket.py 5000 Rule     # pick a different third agent

Saves results/bracket.csv (one row per match) and results/bracket_hands.json
(every hand's result, used by the tournament view in the replay page).
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from agents.call_agent import CallAgent
from agents.expectiminimax import ExpectiminimaxAgent
from agents.imitation_agent import ImitationAgent
from agents.random_agent import RandomAgent
from agents.rule_agent import RuleAgent
import numpy as np
import rlcard

THIRD = {"Call": CallAgent, "Rule": RuleAgent, "Random": RandomAgent}


HANDS = {}  # stage -> agent_a's winnings in every hand


def play_match_detailed(agent_a, agent_b, num_hands, seed=0):
    """Same as common.tournament.play_match, but also keeps every hand's result."""
    env = rlcard.make("limit-holdem", config={"seed": seed})
    results = []
    for i in range(num_hands):
        if i % 2 == 0:
            env.set_agents([agent_a, agent_b])
            a_seat = 0
        else:
            env.set_agents([agent_b, agent_a])
            a_seat = 1
        _, payoffs = env.run(is_training=False)
        results.append(float(payoffs[a_seat]))
    r = np.array(results)
    return r.mean(), 1.96 * r.std() / np.sqrt(len(r)), results


def match(stage, name_a, a, name_b, b, n):
    mean, ci, hands = play_match_detailed(a, b, n)
    HANDS[stage] = hands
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
    (ROOT / "results" / "bracket_hands.json").write_text(json.dumps(HANDS))
    print("saved", out, "and bracket_hands.json")
