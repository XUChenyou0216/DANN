from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dann_eeg.data import SplitArrays, discover_subject_groups, load_split_arrays
from dann_eeg.model import EEGDANN
from dann_eeg.utils import ensure_dir, save_json, set_seed, summarize_scores


DEFAULT_DATA_ROOT = r"D:/EGG_dataset/SEED"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce EEG DANN on SEED")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="Directory containing SEED .mat files")
    parser.add_argument("--output-dir", default="outputs", help="Directory for checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grl-lambda", type=float, default=1.0)
    parser.add_argument("--domain-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--max-subjects", type=int, default=0, help="Limit folds for debugging; 0 means all")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Fraction of source samples used for validation")
    parser.add_argument("--tsne", action="store_true", help="Run t-SNE after each fold and save figures")
    return parser


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def make_loader(
    features: np.ndarray,
    labels: np.ndarray | None,
    batch_size: int,
    shuffle: bool,
    pin_memory: bool,
) -> DataLoader:
    x_tensor = torch.as_tensor(features, dtype=torch.float32)
    if labels is None:
        dataset = TensorDataset(x_tensor)
    else:
        y_tensor = torch.as_tensor(labels, dtype=torch.long)
        dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True, pin_memory=pin_memory)


def split_source_data(
    source_x: np.ndarray,
    source_y: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val-ratio must be between 0 and 1")

    num_samples = source_x.shape[0]
    indices = np.arange(num_samples)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_size = max(1, int(round(num_samples * val_ratio)))
    train_size = num_samples - val_size
    if train_size <= 0:
        raise ValueError("validation split leaves no source training samples")

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    return source_x[train_indices], source_y[train_indices], source_x[val_indices], source_y[val_indices]


def train_one_fold(
    target_subject: str,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> dict:
    split: SplitArrays = load_split_arrays(args.data_root, target_subject)

    source_train_x, source_train_y, source_val_x, source_val_y = split_source_data(
        split.source_x,
        split.source_y,
        args.val_ratio,
        seed=args.seed + int(target_subject),
    )

    pin_memory = device.type == "cuda"
    source_loader = make_loader(source_train_x, source_train_y, args.batch_size, shuffle=True, pin_memory=pin_memory)
    source_val_loader = make_loader(source_val_x, source_val_y, batch_size=512, shuffle=False, pin_memory=pin_memory)
    target_loader = make_loader(split.target_x, split.target_y, args.batch_size, shuffle=True, pin_memory=pin_memory)
    target_eval_loader = make_loader(split.target_x, split.target_y, batch_size=512, shuffle=False, pin_memory=pin_memory)

    model = EEGDANN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()
    best_val_acc = float("-inf")
    best_epoch = 0
    best_checkpoint_path = output_dir / f"subject_{target_subject}_best.pt"
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        source_iter = iter(source_loader)
        target_iter = iter(target_loader)
        steps = max(len(source_loader), len(target_loader))
        epoch_class_loss = 0.0
        epoch_domain_loss = 0.0

        for _ in range(steps):
            try:
                source_batch = next(source_iter)
            except StopIteration:
                source_iter = iter(source_loader)
                source_batch = next(source_iter)

            try:
                target_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                target_batch = next(target_iter)

            source_x, source_y = source_batch
            target_x, _ = target_batch

            source_x = source_x.to(device, non_blocking=True)
            source_y = source_y.to(device, non_blocking=True)
            target_x = target_x.to(device, non_blocking=True)

            batch_inputs = torch.cat([source_x, target_x], dim=0)
            domain_labels = torch.cat(
                [
                    torch.zeros(source_x.size(0), dtype=torch.long, device=device),
                    torch.ones(target_x.size(0), dtype=torch.long, device=device),
                ],
                dim=0,
            )

            optimizer.zero_grad(set_to_none=True)
            class_logits, domain_logits, _ = model(batch_inputs, lambda_=args.grl_lambda)
            class_loss = class_criterion(class_logits[: source_x.size(0)], source_y)
            domain_loss = domain_criterion(domain_logits, domain_labels)
            loss = class_loss + args.domain_weight * domain_loss

            loss.backward()
            optimizer.step()

            epoch_class_loss += class_loss.item()
            epoch_domain_loss += domain_loss.item()

        val_acc = evaluate(model, source_val_loader, device)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "subject": target_subject,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_val_acc": best_val_acc,
                },
                best_checkpoint_path,
            )
        print(
            f"subject={target_subject} epoch={epoch:03d} "
            f"class_loss={epoch_class_loss / steps:.4f} domain_loss={epoch_domain_loss / steps:.4f} "
            f"val_acc={val_acc:.4f}"
        )

    final_acc = evaluate(model, target_eval_loader, device)
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    best_target_acc = evaluate(model, target_eval_loader, device)
    checkpoint_path = output_dir / f"subject_{target_subject}.pt"
    torch.save(
        {
            "subject": target_subject,
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "final_acc": final_acc,
            "best_val_acc": best_val_acc,
            "best_target_acc": best_target_acc,
            "best_epoch": best_epoch,
            "best_checkpoint": str(best_checkpoint_path),
        },
        checkpoint_path,
    )

    if args.tsne:
        try:
            from tsne_viz import save_tsne_figure

            save_tsne_figure(model, split, device, output_dir / f"tsne_subject_{target_subject}.png")
        except Exception as exc:
            print(f"t-SNE skipped for subject {target_subject}: {exc}")

    return {
        "subject": target_subject,
        "accuracy": best_target_acc,
        "best_accuracy": best_target_acc,
        "best_val_accuracy": best_val_acc,
        "final_accuracy": final_acc,
        "best_epoch": best_epoch,
        "checkpoint": str(best_checkpoint_path),
        "final_checkpoint": str(checkpoint_path),
    }


@torch.no_grad()
def evaluate(model: EEGDANN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch_inputs, batch_labels in loader:
        batch_inputs = batch_inputs.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        logits, _, _ = model(batch_inputs, lambda_=0.0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == batch_labels).sum().item()
        total += batch_labels.numel()
    return correct / max(total, 1)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = ensure_dir(args.output_dir)

    subjects = list(discover_subject_groups(args.data_root).keys())
    if args.max_subjects and args.max_subjects > 0:
        subjects = subjects[: args.max_subjects]

    fold_results = []
    for subject in subjects:
        print(f"\n=== Fold: target subject {subject} ===")
        fold_results.append(train_one_fold(subject, args, device, output_dir))

    best_accuracies = [result["best_accuracy"] for result in fold_results]
    final_accuracies = [result["final_accuracy"] for result in fold_results]
    best_summary = summarize_scores(best_accuracies)
    final_summary = summarize_scores(final_accuracies)
    payload = {
        "folds": fold_results,
        "mean_accuracy": best_summary["mean"],
        "std_accuracy": best_summary["std"],
        "mean_best_accuracy": best_summary["mean"],
        "std_best_accuracy": best_summary["std"],
        "mean_final_accuracy": final_summary["mean"],
        "std_final_accuracy": final_summary["std"],
    }
    save_json(output_dir / "results.json", payload)

    print("\n=== Summary ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
