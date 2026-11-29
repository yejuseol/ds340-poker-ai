import random

from treys import Card, Evaluator

_evaluator = Evaluator()

RANKS = "23456789TJQKA"
SUITS = "SHDC"
FULL_DECK = [s + r for s in SUITS for r in RANKS]  # RLCard style, ex. 'CT', 'S7'


def to_treys(card):
    """RLCard card ('CT') -> treys int ('Tc')."""
    return Card.new(card[1] + card[0].lower())


def hand_strength(hand, board, n_rollouts=300, rng=random):
    """Monte Carlo estimate of my chance to win at showdown.

    hand: my 2 cards, board: 0 to 5 public cards (RLCard style).
    Deals the opponent 2 random cards and fills the board to 5 cards,
    n_rollouts times. Win = 1, tie = 0.5, loss = 0.
    """
    used = set(hand) | set(board)
    deck = [to_treys(c) for c in FULL_DECK if c not in used]
    my = [to_treys(c) for c in hand]
    known_board = [to_treys(c) for c in board]
    need = 5 - len(board)

    score = 0.0
    for _ in range(n_rollouts):
        draw = rng.sample(deck, 2 + need)
        opp = draw[:2]
        full_board = known_board + draw[2:]
        mine = _evaluator.evaluate(full_board, my)    # lower = better in treys
        theirs = _evaluator.evaluate(full_board, opp)
        if mine < theirs:
            score += 1
        elif mine == theirs:
            score += 0.5
    return score / n_rollouts
