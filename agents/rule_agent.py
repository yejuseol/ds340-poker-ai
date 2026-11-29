from rlcard import models


def RuleAgent():
    """RLCard's built-in rule agent for Limit Hold'em."""
    return models.load("limit-holdem-rule-v1").agents[0]
