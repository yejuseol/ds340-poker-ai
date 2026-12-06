"""Play Expectiminimax vs Imitation and save every hand for the replay demo.

Usage:
    python experiments/record_hands.py 3000

Saves results/hands_emm_vs_imitation.json with, for each hand:
cards, every action with the AI's reasoning, and the payoff.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rlcard
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from agents.expectiminimax import ExpectiminimaxAgent
from agents.imitation_agent import ImitationAgent
from common.encoding import encode_rlcard_state

ACTION_NAMES = {0: "call", 1: "raise", 2: "fold", 3: "check"}


def imitation_probs(agent, state):
    """Imitation network's probability for each legal action."""
    x = torch.tensor(encode_rlcard_state(state), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        scores = agent.model(x)[0].numpy()
    legal = list(state["legal_actions"].keys())
    s = scores[legal]
    p = np.exp(s - s.max())
    p /= p.sum()
    return {ACTION_NAMES[a]: round(float(q), 3) for a, q in zip(legal, p)}


def play_hand(env, agents, names):
    state, pid = env.reset()
    actions = []
    while not env.is_over():
        agent = agents[pid]
        obs = state["raw_obs"]
        action, info = agent.eval_step(state)
        if agent.use_raw:
            name = action
            reason = {"strength": round(info["strength"], 3),
                      "values": {k: round(v, 2) for k, v in info["values"].items() if v != float("-inf")}}
        else:
            name = ACTION_NAMES[action]
            reason = {"probs": imitation_probs(agent, state)}
        actions.append({
            "player": names[pid],
            "action": name,
            "board": obs["public_cards"],
            "pot_before": sum(obs["all_chips"]),
            **reason,
        })
        state, pid = env.step(action, agent.use_raw)

    payoffs = env.get_payoffs()
    return {
        "seats": names,
        "hands": {names[i]: [c.get_index() for c in env.game.players[i].hand] for i in range(2)},
        "board": [c.get_index() for c in env.game.public_cards],
        "actions": actions,
        "final_pot": int(sum(p.in_chips for p in env.game.players)),
        "showdown": all(a["action"] != "fold" for a in actions),
        "payoff": {names[i]: float(payoffs[i]) for i in range(2)},
    }


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    env = rlcard.make("limit-holdem", config={"seed": 1})
    emm = ExpectiminimaxAgent(n_rollouts=300, lookahead=0, opponent="min", seed=1)
    imi = ImitationAgent(model_path=str(ROOT / "models" / "imitation.pt"))

    hands = []
    for i in range(n):
        if i % 2 == 0:
            agents, names = [emm, imi], ["Expectiminimax", "Imitation"]
        else:
            agents, names = [imi, emm], ["Imitation", "Expectiminimax"]
        hands.append(play_hand(env, agents, names))

    out = ROOT / "results" / "hands_emm_vs_imitation.json"
    out.write_text(json.dumps(hands))
    emm_total = sum(h["payoff"]["Expectiminimax"] for h in hands)
    print(f"{n} hands, Expectiminimax {emm_total / n:+.3f} BB/hand, saved {out}")
