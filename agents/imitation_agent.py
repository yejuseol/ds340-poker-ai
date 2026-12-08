
import numpy as np
import torch

from common.encoding import encode_rlcard_state
from models.imitation_net import ImitationNet


class ImitationAgent:
    use_raw = False

    def __init__(self, player_id=None, model_path="models/imitation.pt"):
        self.player_id = player_id

        self.model = ImitationNet(
            input_size=108,
            num_actions=4
        )

        self.model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    def step(self, state):
        features = encode_rlcard_state(state)

        x = torch.tensor(
            features,
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            scores = self.model(x)[0].numpy()

        legal_actions = list(
            state["legal_actions"].keys()
        )

        masked_scores = np.full(
            len(scores), -np.inf
        )

        masked_scores[legal_actions] = scores[legal_actions]

        # Select highest-scoring legal action
        return int(np.argmax(masked_scores))

    def eval_step(self, state):
        action = self.step(state)
        return action, {}
