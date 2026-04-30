from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from dann_eeg.data import discover_subject_groups, load_seed_mat, standardize_features
from dann_eeg.model import EEGDANN, LabelPredictor
from dann_eeg.utils import ensure_dir, save_json, set_seed

from train import make_loader, save_training_curve, configure_determinism


DEFAULT_EPOCHS = 200
DEFAULT_DATA_ROOT = r"D:/EGG_dataset/SEED-IV/feature_seediv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SEED-IV DANN training (session-based)")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="Directory containing SEED-IV feature files")
    parser.add_argument("--output-dir", default="outputs_seediv", help="Output directory for checkpoints/logs")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--session", default="all", choices=("all", "1", "2", "3"))
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--norm", default="none", choices=("none", "subject"), help="Feature normalization mode")
    parser.add_argument("--tsne", action="store_true")
    return parser


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _extract_session_struct_safe(mat: dict):
    # find the first non-private key and extract feature/label
    session_obj = next((v for k, v in mat.items() if not k.startswith("__")), None)
    if session_obj is None:
        raise KeyError("no session struct found in mat")
    # mimic dann_eeg.data._extract_session_struct behavior
    if hasattr(session_obj, "_fieldnames"):
        fields = set(session_obj._fieldnames)
        if {"feature", "label"}.issubset(fields):
            return getattr(session_obj, "feature"), getattr(session_obj, "label")
    if isinstance(session_obj, dict) and {"feature", "label"}.issubset(session_obj):
        return session_obj["feature"], session_obj["label"]
    raise KeyError("session struct does not contain feature/label fields")


def gather_session_data(
    data_root: str | Path,
    session_id: int,
    normalize_subject: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return dict mapping subject_id -> (features, labels) for the given session.
    This reads raw .mat session structs and maps labels to consecutive integers.
    """
    groups = discover_subject_groups(data_root, session_id=session_id)
    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for subject_id, mat_paths in groups.items():
        # discover_subject_groups already filtered by session when precomputed features are used
        if not mat_paths:
            continue
        # there should be one file per subject for this session
        mat_path = mat_paths[0]
        mat = load_seed_mat(mat_path)
        features_raw, labels_raw = _extract_session_struct_safe(mat)
        features = np.asarray(features_raw, dtype=np.float32)
        if normalize_subject:
            features = standardize_features(features)
        labels = np.asarray(labels_raw).squeeze()
        # normalize labels to 0..(C-1) by mapping unique sorted values
        unique = np.unique(labels)
        mapping = {int(v): i for i, v in enumerate(sorted(int(x) for x in unique))}
        mapped = np.vectorize(lambda x: mapping[int(x)])(labels).astype(np.int64)
        if mapped.shape[0] != features.shape[0]:
            raise ValueError(f"feature/label length mismatch for {mat_path}: {features.shape[0]} vs {mapped.shape[0]}")
        results[subject_id] = (np.ascontiguousarray(features, dtype=np.float32), np.ascontiguousarray(mapped, dtype=np.int64))
    return results


def train_one_fold_seediv(target_subject: str, session_id: int, args: argparse.Namespace, device: torch.device, output_dir: Path) -> dict:
    start = perf_counter()
    data_by_subject = gather_session_data(
        args.data_root,
        session_id,
        normalize_subject=(args.norm == "subject"),
    )
    if target_subject not in data_by_subject:
        raise ValueError(f"target {target_subject} not found for session {session_id}")

    # build source/target arrays
    source_x_list, source_y_list = [], []
    for sid, (x, y) in data_by_subject.items():
        if sid == target_subject:
            continue
        source_x_list.append(x)
        source_y_list.append(y)
    target_x, target_y = data_by_subject[target_subject]
    source_x = np.concatenate(source_x_list, axis=0)
    source_y = np.concatenate(source_y_list, axis=0)

    # determine num_classes dynamically
    n_classes = int(max(source_y.max(), target_y.max())) + 1

    pin_memory = device.type == "cuda"

    source_loader = make_loader(source_x, source_y, args.batch_size, shuffle=True, pin_memory=pin_memory)
    target_loader = make_loader(target_x, target_y, args.batch_size, shuffle=True, pin_memory=pin_memory)
    target_eval_loader = make_loader(target_x, target_y, batch_size=512, shuffle=False, pin_memory=pin_memory, num_workers=0)

    model = EEGDANN().to(device)
    # replace label predictor with appropriate number of classes
    model.label_predictor = LabelPredictor(num_classes=n_classes)
    model.label_predictor.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    class_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    bs = args.batch_size
    domain_labels_fixed = torch.cat([torch.zeros(bs, dtype=torch.long), torch.ones(bs, dtype=torch.long)], dim=0).to(device)

    history = {"epoch": [], "class_loss": [], "domain_loss": [], "target_acc": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        source_iter = iter(source_loader)
        target_iter = iter(target_loader)
        steps = max(len(source_loader), len(target_loader))
        epoch_class_loss = 0.0
        epoch_domain_loss = 0.0

        for _ in range(steps):
            try:
                s_batch = next(source_iter)
            except StopIteration:
                source_iter = iter(source_loader)
                s_batch = next(source_iter)
            try:
                t_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                t_batch = next(target_iter)

            s_x, s_y = s_batch
            t_x = t_batch[0]
            s_x = s_x.to(device, non_blocking=True)
            s_y = s_y.to(device, non_blocking=True)
            t_x = t_x.to(device, non_blocking=True)

            batch_inputs = torch.cat([s_x, t_x], dim=0)
            actual_src = s_x.size(0)
            actual_tgt = t_x.size(0)
            if actual_src == bs and actual_tgt == bs:
                domain_labels = domain_labels_fixed
            else:
                domain_labels = torch.cat([torch.zeros(actual_src, dtype=torch.long, device=device), torch.ones(actual_tgt, dtype=torch.long, device=device)], dim=0)

            optimizer.zero_grad(set_to_none=True)
            class_logits, domain_logits, _ = model(batch_inputs, lambda_=1.0)
            class_loss = class_criterion(class_logits[:actual_src], s_y)
            domain_loss = domain_criterion(domain_logits, domain_labels)
            loss = class_loss + domain_loss
            loss.backward()
            optimizer.step()

            epoch_class_loss += class_loss.item()
            epoch_domain_loss += domain_loss.item()

        target_acc = evaluate(model, target_eval_loader, device)
        history["epoch"].append(epoch)
        history["class_loss"].append(epoch_class_loss / steps)
        history["domain_loss"].append(epoch_domain_loss / steps)
        history["target_acc"].append(target_acc)
        print(f"[SEED-IV] subject={target_subject} epoch={epoch:03d} target_acc={target_acc:.4f}")

    save_training_curve(history, target_subject, output_dir)

    best_idx = int(np.argmax(history["target_acc"]))
    best_target_epoch = history["epoch"][best_idx]
    best_target_accuracy = history["target_acc"][best_idx]

    final_acc = evaluate(model, target_eval_loader, device)
    checkpoint_path = output_dir / f"subject_{target_subject}_seediv.pt"
    torch.save(
        {
            "subject": target_subject,
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "final_acc": final_acc,
            "normalization": {
                "method": args.norm,
                "stats_domain": "subject" if args.norm == "subject" else "none",
            },
        },
        checkpoint_path,
    )

    elapsed = perf_counter() - start
    return {
        "session": session_id,
        "subject": target_subject,
        "final_accuracy": final_acc,
        "best_target_accuracy": best_target_accuracy,
        "best_target_epoch": best_target_epoch,
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": elapsed,
    }


@torch.no_grad()
def evaluate(model: EEGDANN, loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        batch_inputs, batch_labels = batch[0], batch[1]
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
    configure_determinism(args.deterministic)
    device = resolve_device(args.device)
    output_dir = ensure_dir(args.output_dir)

    session_ids = [1, 2, 3] if args.session == "all" else [int(args.session)]
    all_payload = {}
    for session_id in session_ids:
        session_out = ensure_dir(output_dir / f"session_{session_id}")
        subjects = list(discover_subject_groups(args.data_root, session_id=session_id).keys())
        if args.max_subjects and args.max_subjects > 0:
            subjects = subjects[: args.max_subjects]
        fold_results = []
        for subject in subjects:
            print(f"[SEED-IV] training fold target={subject} session={session_id}")
            fold_results.append(train_one_fold_seediv(subject, session_id, args, device, session_out))

        final_accs = [r["final_accuracy"] for r in fold_results]
        best_accs = [r["best_target_accuracy"] for r in fold_results]
        payload = {
            "session": session_id,
            "folds": fold_results,
            "mean_final_accuracy": float(np.mean(final_accs)),
            "std_final_accuracy": float(np.std(final_accs)),
            "mean_prpl_style_accuracy": float(np.mean(best_accs)),
            "std_prpl_style_accuracy": float(np.std(best_accs)),
        }
        save_json(output_dir / f"results_seediv_session_{session_id}.json", payload)
        all_payload[str(session_id)] = payload
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    if len(session_ids) == 1:
        save_json(output_dir / "results_seediv.json", all_payload[str(session_ids[0])])
    else:
        save_json(output_dir / "results_seediv_by_session.json", all_payload)


if __name__ == "__main__":
    main()
