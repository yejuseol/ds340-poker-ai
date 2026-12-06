"""Build the poker table replay page from recorded hands.

Usage:
    python experiments/make_replay.py

Reads results/hands_emm_vs_imitation.json and writes results/replay.html
with the hands listed in PICKS.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from treys import Evaluator

from search.hand_strength import to_treys

# (hand index, short title)
PICKS = [
    (2591, "Value bet vs a missed draw"),
    (86, "Forcing a fold"),
    (49, "Imitation's river bluff"),
    (244, "Flush over flush"),
]
BB = 2  # chips per big blind in RLCard


def final_hand_name(hand, board, ev):
    if len(board) < 5:
        return None
    r = ev.evaluate([to_treys(c) for c in board], [to_treys(c) for c in hand])
    return ev.class_to_string(ev.get_rank_class(r))


def build(h, title, ev):
    actions = h["actions"]
    steps = []
    for k, a in enumerate(actions):
        pot_after = actions[k + 1]["pot_before"] if k + 1 < len(actions) else h["final_pot"]
        s = {"player": a["player"], "action": a["action"], "board": a["board"],
             "pot_before": a["pot_before"] / BB, "pot_after": pot_after / BB}
        if "values" in a:
            s["strength"] = a["strength"]
            s["values"] = {k2: v / BB for k2, v in a["values"].items()}
        else:
            s["probs"] = a["probs"]
        steps.append(s)
    winner = max(h["payoff"], key=h["payoff"].get)
    return {
        "title": title,
        "hands": h["hands"],
        "board": h["board"],
        "showdown": h["showdown"],
        "steps": steps,
        "final_pot": h["final_pot"] / BB,
        "payoff": h["payoff"],
        "winner": winner,
        "hand_names": {p: final_hand_name(h["hands"][p], h["board"], ev) for p in h["hands"]}
        if h["showdown"] else None,
    }


if __name__ == "__main__":
    hands = json.loads((ROOT / "results" / "hands_emm_vs_imitation.json").read_text())
    need = max(i for i, _ in PICKS) + 1
    if len(hands) < need:
        sys.exit(f"The recording has {len(hands)} hands, but PICKS uses hand #{need - 1}. "
                 "Run `python experiments/record_hands.py 3000` first.")
    ev = Evaluator()
    data = [build(hands[i], t, ev) for i, t in PICKS]
    template = (ROOT / "experiments" / "replay_template.html").read_text()
    out = ROOT / "results" / "replay.html"
    out.write_text(template.replace("/*HANDS_DATA*/[]", json.dumps(data)))
    print("saved", out)
