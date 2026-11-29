import numpy as np


class RandomAgent:
    """Picks a legal action uniformly at random."""

    use_raw = False

    def step(self, state):
        return int(np.random.choice(list(state["legal_actions"].keys())))

    def eval_step(self, state):
        return self.step(state), {}
