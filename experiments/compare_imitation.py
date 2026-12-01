
from collections import Counter
from math import sqrt

import numpy as np
import rlcard

from agents.imitation_agent import ImitationAgent


# RLCard Limit Hold'em action IDs
ACTIONS = {
    0: "call",
    1: "raise",
    2: "fold",
    3: "check"
}


class CallAgent:
    """Always check if possible; otherwise call."""

    use_raw = False

    def step(self, state):
        legal = state["legal_actions"]

        if 3 in legal:
            return 3
        if 0 in legal:
            return 0

        # Defensive fallback for unexpected states
        return next(iter(legal))

    def eval_step(self, state):
        return self.step(state), {}


class TrackedImitationAgent(ImitationAgent):
    """Imitation agent that records its decisions."""

    def __init__(self, player_id):
        super().__init__(player_id)
        self.actions_taken = Counter()

    def step(self, state):
        action = super().step(state)
        self.actions_taken[ACTIONS[action]] += 1
        return action


def run_comparison(opponent_type, num_games=2000):
    env = rlcard.make("limit-holdem")

    # Load model once for each possible seat
    imitation_agents = [
        TrackedImitationAgent(player_id=0),
        TrackedImitationAgent(player_id=1)
    ]

    call_agent = CallAgent()

    payoffs = []
    wins = 0
    ties = 0
    total_decisions = 0

    for game in range(num_games):
        # Swap seats between games
        imitation_seat = game % 2

        if opponent_type == "call":
            agents = [None, None]
            agents[imitation_seat] = imitation_agents[imitation_seat]
            agents[1 - imitation_seat] = call_agent

        elif opponent_type == "self":
            agents = imitation_agents

        else:
            raise ValueError("Opponent must be 'call' or 'self'")

        env.set_agents(agents)

        # Count decisions before the game
        before = sum(
            sum(a.actions_taken.values())
            for a in imitation_agents
        )

        _, rewards = env.run(is_training=False)

        # For self-play, track the perspective
        # of alternating seats
        reward = rewards[imitation_seat]
        payoffs.append(float(reward))

        if reward > 0:
            wins += 1
        elif reward == 0:
            ties += 1

        after = sum(
            sum(a.actions_taken.values())
            for a in imitation_agents
        )

        total_decisions += after - before

    payoffs = np.array(payoffs)

    mean_payoff = payoffs.mean()
    standard_error = (
        payoffs.std(ddof=1) / sqrt(num_games)
    )
    ci = 1.96 * standard_error

    print(f"\n=== IMITATION VS {opponent_type.upper()} ===")
    print("Games:", num_games)
    print("Win rate:", round(wins / num_games, 3))
    print("Tie rate:", round(ties / num_games, 3))
    print("Average payoff:", round(mean_payoff, 4))
    print(
        "Approx. 95% CI:",
        (round(mean_payoff - ci, 4),
         round(mean_payoff + ci, 4))
    )

    print(
        "Average imitation decisions/game:",
        round(total_decisions / num_games, 2)
    )

    total_actions = Counter()

    for agent in imitation_agents:
        total_actions.update(agent.actions_taken)

    print("\nImitation action distribution:")

    for action in ["call", "raise", "fold", "check"]:
        count = total_actions[action]
        pct = count / max(sum(total_actions.values()), 1)
        print(f"{action}: {count} ({pct:.1%})")

    return payoffs


if __name__ == "__main__":
    run_comparison("call", num_games=2000)
    run_comparison("self", num_games=2000)
