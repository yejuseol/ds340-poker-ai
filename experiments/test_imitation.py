
import rlcard
from rlcard.agents import RandomAgent

from agents.imitation_agent import ImitationAgent


def run_test(num_games=1000):
    env = rlcard.make("limit-holdem")

    total_payoff = 0.0
    wins = 0
    ties = 0

    for game in range(num_games):
        # Switch positions to reduce seat bias
        imitation_seat = game % 2
        random_seat = 1 - imitation_seat

        agents = [None, None]

        agents[imitation_seat] = ImitationAgent(
            player_id=imitation_seat
        )

        agents[random_seat] = RandomAgent(
            env.num_actions
        )

        env.set_agents(agents)

        _, payoffs = env.run(is_training=False)

        reward = payoffs[imitation_seat]
        total_payoff += reward

        if reward > 0:
            wins += 1
        elif reward == 0:
            ties += 1

    print("=== IMITATION VS RANDOM ===")
    print("Games:", num_games)
    print("Win rate:", round(wins / num_games, 3))
    print("Tie rate:", round(ties / num_games, 3))
    print(
        "Average payoff:",
        round(total_payoff / num_games, 4)
    )


if __name__ == "__main__":
    run_test()
