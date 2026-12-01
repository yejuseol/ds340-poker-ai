import numpy as np
import rlcard


def play_match(agent_a, agent_b, num_hands=10000, seed=0):
    """Play agent_a vs agent_b in Limit Hold'em.

    Half the hands agent_a is player 0, half it is player 1 (seat swap).
    Returns agent_a's average winnings per hand in big blinds and a 95% CI.
    """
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
        results.append(payoffs[a_seat])  # RLCard payoffs are already in big blinds

    results = np.array(results)
    mean = results.mean()
    ci = 1.96 * results.std() / np.sqrt(len(results))
    return mean, ci
