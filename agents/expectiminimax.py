import random

from search.hand_strength import FULL_DECK, hand_strength

ME, OPP = 0, 1
BOARD_SIZE = [0, 3, 4, 5]


def raise_amount(round_idx):
    return 2 if round_idx < 2 else 4


class ExpectiminimaxAgent:
    """Depth-limited expectiminimax for heads-up Limit Hold'em.

    - My turn: max over my actions
    - Opponent's turn: min over their actions ("min"), or the average ("avg")
    - Chance: average over sampled next cards
    - Leaf (end of the search horizon): hand_strength * pot - my chips in the pot

    It only uses what the player can see (my cards, the board, chips, betting),
    so it never peeks at the opponent's cards.
    """

    use_raw = True

    def __init__(self, n_rollouts=300, lookahead=0, chance_samples=5,
                 opponent="min", seed=None):
        self.n_rollouts = n_rollouts
        self.lookahead = lookahead
        self.chance_samples = chance_samples
        self.opponent = opponent
        self.rng = random.Random(seed)

    def step(self, state):
        action, _ = self.eval_step(state)
        return action

    def eval_step(self, state):
        obs = state["raw_obs"]
        legal = state["raw_legal_actions"]
        self.hand = obs["hand"]
        self._cache = {}

        root = self._root_state(obs, state["action_record"])
        values = {}
        for a in legal:
            if a == "fold" and root["opp_in"] == root["me_in"]:
                values[a] = float("-inf")  # never fold when checking is free
                continue
            values[a] = self._value_after(root, a, obs["public_cards"], self.lookahead)

        best = max(values, key=values.get)
        return best, {"values": values, "strength": self._strength(obs["public_cards"])}

    def _root_state(self, obs, action_record):
        round_idx = BOARD_SIZE.index(len(obs["public_cards"]))
        not_raise, raises = 0, 0
        for _, a in action_record:
            if a == "raise":
                not_raise, raises = 1, raises + 1
            elif a in ("call", "check"):
                not_raise += 1
            if not_raise >= 2:
                not_raise, raises = 0, 0
        me_in = obs["my_chips"]
        return {
            "me_in": me_in,
            "opp_in": sum(obs["all_chips"]) - me_in,
            "raises": raises,
            "not_raise": not_raise,
            "round": round_idx,
            "to_act": ME,
        }

    def _legal(self, s):
        actor_in = s["me_in"] if s["to_act"] == ME else s["opp_in"]
        other_in = s["opp_in"] if s["to_act"] == ME else s["me_in"]
        acts = ["call", "fold"] if other_in > actor_in else ["check"]
        if s["raises"] < 4:
            acts.append("raise")
        return acts

    def _value_after(self, s, action, board, depth):
        """My expected chips after the current player takes `action`."""
        actor = s["to_act"]
        s = dict(s)
        if action == "fold":
            return s["opp_in"] if actor == OPP else -s["me_in"]

        key = "me_in" if actor == ME else "opp_in"
        other = s["opp_in"] if actor == ME else s["me_in"]
        if action == "call":
            s[key] = other
            s["not_raise"] += 1
        elif action == "check":
            s["not_raise"] += 1
        elif action == "raise":
            s[key] = other + raise_amount(s["round"])
            s["raises"] += 1
            s["not_raise"] = 1

        s["to_act"] = OPP if actor == ME else ME
        if s["not_raise"] >= 2:
            return self._end_of_round(s, board, depth)
        return self._node(s, board, depth)

    def _node(self, s, board, depth):
        vals = [self._value_after(s, a, board, depth) for a in self._legal(s)]
        if s["to_act"] == ME:
            return max(vals)
        if self.opponent == "min":
            return min(vals)
        return sum(vals) / len(vals)

    def _end_of_round(self, s, board, depth):
        pot = s["me_in"] + s["opp_in"]
        if s["round"] == 3 or depth == 0:
            return self._strength(board) * pot - s["me_in"]

        nxt = s["round"] + 1
        new_s = dict(s, round=nxt, raises=0, not_raise=0)  # to_act already = player after the closer
        total = 0.0
        for new_board in self._next_boards(board, BOARD_SIZE[nxt]):
            total += self._node(new_s, new_board, depth - 1)
        return total / self.chance_samples


    def _strength(self, board):
        key = tuple(board)
        if key not in self._cache:
            self._cache[key] = hand_strength(self.hand, board, self.n_rollouts, self.rng)
        return self._cache[key]

    def _next_boards(self, board, size):
        key = ("next", tuple(board))
        if key not in self._cache:
            used = set(self.hand) | set(board)
            deck = [c for c in FULL_DECK if c not in used]
            self._cache[key] = [board + self.rng.sample(deck, size - len(board))
                                for _ in range(self.chance_samples)]
        return self._cache[key]
