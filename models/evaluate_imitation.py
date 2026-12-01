from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix
)

from models.imitation_net import ImitationNet

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/imitation.pt")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(exist_ok=True)

# Action IDs used in our dataset
ACTION_NAMES = ["Call", "Raise", "Fold", "Check"]

# Load the test dataset
X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

# Load your trained neural network
model = ImitationNet(input_size=108, num_actions=4)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Make predictions
with torch.no_grad():
    inputs = torch.tensor(X_test, dtype=torch.float32)
    outputs = model(inputs)
    predictions = outputs.argmax(dim=1).numpy()

# Print results by action
print("=== CLASSIFICATION REPORT ===")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        target_names=ACTION_NAMES,
        zero_division=0
    )
)

# Create confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2, 3]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=ACTION_NAMES
)

display.plot(cmap="Blues", values_format="d")

plt.title("Imitation Learning: Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "imitation_confusion_matrix.png",
    dpi=200
)

plt.show()