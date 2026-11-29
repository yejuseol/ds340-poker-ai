import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from agents.call_agent import CallAgent
from agents.random_agent import RandomAgent
from agents.rule_agent import RuleAgent
from common.tournament import play_match

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    matchups = [
        ("Random", RandomAgent(), "Random", RandomAgent()),  # should be ~0
        ("Call", CallAgent(), "Random", RandomAgent()),
        ("Rule", RuleAgent(), "Random", RandomAgent()),
        ("Rule", RuleAgent(), "Call", CallAgent()),
    ]
    for name_a, a, name_b, b in matchups:
        mean, ci = play_match(a, b, num_hands=n)
        print(f"{name_a:>6} vs {name_b:<6}: {mean:+.3f} BB/hand (95% CI +/- {ci:.3f})")
