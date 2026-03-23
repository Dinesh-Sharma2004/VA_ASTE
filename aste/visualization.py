from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def plot_training_curves(history: Dict[str, List[float]], output_path: str) -> None:
    epochs = np.arange(1, len(history.get("train_loss", [])) + 1)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.get("train_loss", []), label="train_loss")
    plt.plot(epochs, history.get("val_loss", []), label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training/Validation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.get("val_f1", []), label="val_f1")
    plt.xlabel("Epoch")
    plt.ylabel("F1")
    plt.title("Validation F1")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_tau_curve(records: List[Dict[str, float]], output_path: str) -> None:
    taus = [r["tau"] for r in records]
    ps = [r["precision"] for r in records]
    rs = [r["recall"] for r in records]
    fs = [r["f1"] for r in records]

    plt.figure(figsize=(8, 5))
    plt.plot(taus, ps, label="Precision")
    plt.plot(taus, rs, label="Recall")
    plt.plot(taus, fs, label="F1")
    plt.xlabel("Threshold tau")
    plt.ylabel("Score")
    plt.title("Threshold Tuning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_similarity_pca(embeddings: np.ndarray, labels: np.ndarray, output_path: str) -> None:
    if embeddings.shape[0] < 3:
        return

    pca = PCA(n_components=2)
    xy = pca.fit_transform(embeddings)

    plt.figure(figsize=(7, 5))
    for cls in np.unique(labels):
        mask = labels == cls
        plt.scatter(xy[mask, 0], xy[mask, 1], s=16, label=str(cls), alpha=0.8)

    plt.title("Pair Representation PCA")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
