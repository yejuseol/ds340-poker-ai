import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from agents.call_agent import CallAgent
from agents.expectiminimax import ExpectiminimaxAgent
from agents.random_agent import RandomAgent
from agents.rule_agent import RuleAgent
from common.tournament import play_match

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    configs = {
        "EMM min, look 0": dict(opponent="min", lookahead=0),
        "EMM avg, look 0": dict(opponent="avg", lookahead=0),
    }
    for name, cfg in configs.items():
        for opp_name, opp in [("Random", RandomAgent()), ("Call", CallAgent()), ("Rule", RuleAgent())]:
            t = time.time()
            mean, ci = play_match(ExpectiminimaxAgent(seed=0, **cfg), opp, num_hands=n)
            print(f"{name} vs {opp_name:<6}: {mean:+.3f} BB/hand (+/- {ci:.3f})  [{time.time() - t:.0f}s]", flush=True)
