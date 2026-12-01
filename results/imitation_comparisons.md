
# Imitation Learning — Gameplay Comparisons

## Setup
- Environment: RLCard Limit Texas Hold'em
- Model: Trained imitation learning neural network
- Games per matchup: 2,000
- Evaluation: Alternating player positions
- Action selection: Highest-scoring legal action

## Experiment 1: Imitation vs. Call

- Games: 2,000
- Win rate: 43.4%
- Tie rate: 3.7%
- Average payoff: +0.2375 RLCard units/hand
- Approximate 95% CI: [0.0545, 0.4205]
- Average imitation decisions per game: 3.70

### Action distribution
| Action | Count | Percentage |
|---|---:|---:|
| Call | 7 | 0.1% |
| Raise | 3,719 | 50.3% |
| Fold | 200 | 2.7% |
| Check | 3,474 | 46.9% |

### Interpretation
The imitation agent earned a positive average payoff
against Call despite winning fewer than half its games.
Its decisions were heavily concentrated in raises and
checks, with very few calls.

## Experiment 2: Imitation vs. Imitation

- Games: 2,000
- Tracked-seat win rate: 50.7%
- Tie rate: 2.6%
- Average tracked-seat payoff: +0.1038 RLCard units/hand
- Approximate 95% CI: [-0.0909, 0.2984]
- Average combined imitation decisions per game: 6.19

### Action distribution
| Action | Count | Percentage |
|---|---:|---:|
| Call | 3,772 | 30.5% |
| Raise | 4,395 | 35.5% |
| Fold | 811 | 6.5% |
| Check | 3,405 | 27.5% |

### Interpretation
Both copies of the imitation agent completed 2,000
games successfully. The tracked-seat average payoff
was not clearly different from zero.

The model exhibited a more balanced action distribution
than it did against Call.

## Limitations
- Action frequencies depend on available legal actions.
- Self-play completion does not rule out compounding error.
- Average payoffs are reported in RLCard reward units;
  conversion to big blinds needs verification.
- Additional opponents and random seeds are needed
  for stronger conclusions.
- Historical ACPC and RLCard feature equivalence
  requires final validation.

  ## Updated Evaluation — After Seat-Swapping Fix

Updated `common/encoding.py` and `agents/imitation_agent.py` to identify the acting player's chip contributions correctly when player positions change.

| Metric | vs. Random | vs. Call | vs. Self |
|---|---:|---:|---:|
| Games | 1,000 | 2,000 | 2,000 |
| Win rate | 77.9% | 44.4% | 48.9% |
| Tie rate | 0.4% | 4.6% | 2.9% |
| Average payoff | +1.2970 | +0.3040 | +0.0665 |
| Approximate 95% CI | Not calculated | [0.1282, 0.4798] | [-0.1277, 0.2607] |

### Action Distributions

| Action | vs. Call | vs. Self |
|---|---:|---:|
| Call | 0.1% | 30.4% |
| Raise | 48.0% | 35.4% |
| Fold | 2.5% | 6.7% |
| Check | 49.4% | 27.5% |

### Interpretation

Following the seat-swapping correction, the imitation agent maintained positive average payoffs against Random and Call. The agent earned +0.3040 payoff units per game against Call despite winning only 44.4% of games. In self-play, the tracked average payoff was close to zero, consistent with two identical agents competing against each other.

These results demonstrate that the updated agent remains functional and performs consistently across different opponents. However, additional tests are needed to investigate potential compounding errors and verify performance within the shared tournament framework.