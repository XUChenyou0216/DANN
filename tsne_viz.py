from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from dann_eeg.data import load_split_arrays
from dann_eeg.model import EEGDANN
from dann_eeg.utils import ensure_dir, set_seed


DEFAULT_DATA_ROOT = r"D:/EGG_dataset/SEED"


@torch.no_grad()
def extract_features(model: EEGDANN, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(features).float().to(device)
    _, _, hidden = model(tensor, lambda_=0.0)
    return hidden.cpu().numpy()


def save_tsne_figure(model: EEGDANN, split, device: torch.device, output_path: str | Path) -> None:
    source_features = extract_features(model, split.source_x, device)
    target_features = extract_features(model, split.target_x, device)

    feature_matrix = np.concatenate([source_features, target_features], axis=0)
    domain_labels = np.concatenate(
        [
            np.zeros(source_features.shape[0], dtype=np.int64),
            np.ones(target_features.shape[0], dtype=np.int64),
        ]
    )
    emotion_labels = np.concatenate([split.source_y, split.target_y], axis=0)

    sample_count = feature_matrix.shape[0]
    perplexity = min(30, max(5, sample_count // 10))
    embedding = TSNE(n_components=3, perplexity=perplexity, init="pca", learning_rate="auto").fit_transform(feature_matrix)

    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    fig = plt.figure(figsize=(14, 6), dpi=160)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    color_map = {0: "#d1495b", 1: "#edae49", 2: "#00798c"}
    domain_map = {0: "#264653", 1: "#f4a261"}

    for label in (0, 1, 2):
        mask = emotion_labels == label
        if np.any(mask):
            ax1.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                embedding[mask, 2],
                s=8,
                alpha=0.75,
                c=color_map[label],
                label=f"emotion {label}",
            )

    for label in (0, 1):
        mask = domain_labels == label
        if np.any(mask):
            ax2.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                embedding[mask, 2],
                s=8,
                alpha=0.75,
                c=domain_map[label],
                label=f"domain {label}",
            )

    ax1.set_title("t-SNE by emotion")
    ax2.set_title("t-SNE by domain")
    for ax in (ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize DANN features with t-SNE")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-subject", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="tsne.png")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2022)
    return parser


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    split = load_split_arrays(args.data_root, args.target_subject)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = EEGDANN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    save_tsne_figure(model, split, device, args.output)
    print(f"saved t-SNE figure to {args.output}")


if __name__ == "__main__":
    main()
