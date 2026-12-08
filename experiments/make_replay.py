"""Build the poker table replay page from recorded hands.

Usage:
    python experiments/make_replay.py

Reads results/hands_emm_vs_imitation.json (record_hands.py) and writes
results/replay.html with the hands listed in PICKS. If results/bracket.csv and
results/bracket_hands.json exist (run_bracket.py), the page also gets a Tournament view.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from treys import Evaluator

from search.hand_strength import to_treys

# (hand index, short title)
PICKS = [
    (2591, "Two pair beats a missed flush draw"),
    (86, "Keeps raising until Imitation folds"),
    (49, "Imitation bluffs and Expectiminimax folds"),
    (244, "Higher flush wins a big pot"),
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


def build_bracket(csv_path, hands_path, step=10):
    """Running total of agent_a's winnings, sampled every `step` hands, for each match."""
    per_hand = json.loads(hands_path.read_text())
    matches = []
    for r in csv.DictReader(open(csv_path)):
        running, curve = 0.0, [0.0]
        for i, v in enumerate(per_hand[r["stage"]], 1):
            running += v
            if i % step == 0:
                curve.append(round(running, 1))
        matches.append({"stage": r["stage"], "a": r["agent_a"], "b": r["agent_b"], "hands": int(r["hands"]),
                        "winner": r["winner"], "step": step, "curve": curve})
    return {"matches": matches}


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
    html = template.replace("/*HANDS_DATA*/[]", json.dumps(data))
    bracket_csv, bracket_hands = ROOT / "results" / "bracket.csv", ROOT / "results" / "bracket_hands.json"
    if bracket_csv.exists() and bracket_hands.exists():
        html = html.replace("/*BRACKET_DATA*/null", json.dumps(build_bracket(bracket_csv, bracket_hands)))
    out.write_text(html)
    print("saved", out)
