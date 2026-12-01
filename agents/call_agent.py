class CallAgent:
    """Never folds or raises: checks when it can, otherwise calls."""

    use_raw = True

    def step(self, state):
        legal = state["raw_legal_actions"]
        return "check" if "check" in legal else "call"

    def eval_step(self, state):
        return self.step(state), {}
