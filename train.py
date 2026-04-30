from __future__ import annotations

import argparse
import json
import os
from time import perf_counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dann_eeg.data import SplitArrays, discover_subject_groups, load_split_arrays
from dann_eeg.model import EEGDANN
from dann_eeg.utils import ensure_dir, save_json, set_seed, summarize_scores


DEFAULT_DATA_ROOT = r"D:/EGG_dataset/SEED/feature_seed"

# 论文未说明，根据系统核心数调整；Windows建议设0
NUM_WORKERS = 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce EEG DANN on SEED")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="Directory containing SEED .mat files")
    parser.add_argument("--output-dir", default="outputs", help="Directory for checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=200,       help="[论文未说明] 训练轮数")
    parser.add_argument("--batch-size", type=int, default=64,    help="[论文未说明] batch大小")
    parser.add_argument("--lr", type=float, default=0.1,         help="[论文明确] 学习率")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="[论文未说明]")
    parser.add_argument("--grl-lambda", type=float, default=1.0, help="[论文明确] GRL的lambda，固定为1.0")
    parser.add_argument("--domain-weight", type=float, default=1.0, help="[论文明确] 域损失权重")
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用强可复现模式（会略微降低速度）",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--max-subjects", type=int, default=0,   help="调试用，限制折数；0表示全部15折")
    parser.add_argument("--session", default="all", choices=("all", "1", "2", "3"), help="按session训练：1/2/3；all表示三个session分别训练并分别保存结果")
    parser.add_argument("--tsne", action="store_true",           help="每折结束后生成t-SNE图")
    parser.add_argument("--norm", default="none", choices=("none", "subject"), help="Feature normalization mode")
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
    num_workers: int = NUM_WORKERS,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """构建DataLoader。num_workers>0可让CPU预取数据，减少GPU等待。"""
    x_tensor = torch.as_tensor(features, dtype=torch.float32)
    if labels is None:
        dataset = TensorDataset(x_tensor)
    else:
        y_tensor = torch.as_tensor(labels, dtype=torch.long)
        dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),  # 避免每个epoch重新启动worker进程
        generator=generator,
    )


def _subject_seed(subject_id: str) -> int:
    if subject_id.isdigit():
        return int(subject_id)
    return sum(ord(ch) for ch in subject_id)


def configure_determinism(enabled: bool) -> None:
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)


def train_one_fold(
    target_subject: str,
    session_id: int,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> dict:
    """
    单折训练：以target_subject为目标域，其余14个被试为源域。
    严格按论文设定：不从源域切验证集，用最后一个epoch的模型评估目标域。
    """
    fold_start = perf_counter()
    split: SplitArrays = load_split_arrays(
        args.data_root,
        target_subject,
        session_id=session_id,
        normalize_subject=(args.norm == "subject"),
    )

    pin_memory = device.type == "cuda"
    fold_seed_base = args.seed * 1000 + session_id * 100 + _subject_seed(target_subject)
    source_gen = torch.Generator().manual_seed(fold_seed_base + 1)
    target_gen = torch.Generator().manual_seed(fold_seed_base + 2)
    eval_gen = torch.Generator().manual_seed(fold_seed_base + 3)

    # 注意：评估loader用num_workers=0，避免多进程在eval时争抢资源
    source_loader = make_loader(
        split.source_x,
        split.source_y,
        args.batch_size,
        shuffle=True,
        pin_memory=pin_memory,
        generator=source_gen,
    )
    target_loader = make_loader(
        split.target_x,
        split.target_y,
        args.batch_size,
        shuffle=True,
        pin_memory=pin_memory,
        generator=target_gen,
    )
    target_eval_loader = make_loader(split.target_x, split.target_y, batch_size=512, shuffle=False,
                                     pin_memory=pin_memory, num_workers=0, generator=eval_gen)

    model = EEGDANN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    # 预先创建固定大小的domain_labels，避免每个step重新分配内存
    # 源域标签=0，目标域标签=1
    bs = args.batch_size
    domain_labels_fixed = torch.cat([
        torch.zeros(bs, dtype=torch.long),
        torch.ones(bs, dtype=torch.long),
    ], dim=0).to(device)

    # 记录训练曲线数据
    history = {
        "epoch": [],
        "class_loss": [],
        "domain_loss": [],
        "target_acc": [],
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        source_iter = iter(source_loader)
        target_iter = iter(target_loader)
        steps = max(len(source_loader), len(target_loader))
        epoch_class_loss = 0.0
        epoch_domain_loss = 0.0

        for _ in range(steps):
            # 循环迭代：短的loader耗尽后从头开始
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
            target_x = target_batch[0]

            source_x = source_x.to(device, non_blocking=True)
            source_y = source_y.to(device, non_blocking=True)
            target_x = target_x.to(device, non_blocking=True)

            # 拼接源域和目标域，一起过特征提取器和域分类器
            batch_inputs = torch.cat([source_x, target_x], dim=0)

            # 如果最后一个batch大小不等于bs（drop_last=True所以通常不会），降级为动态创建
            actual_src = source_x.size(0)
            actual_tgt = target_x.size(0)
            if actual_src == bs and actual_tgt == bs:
                domain_labels = domain_labels_fixed
            else:
                domain_labels = torch.cat([
                    torch.zeros(actual_src, dtype=torch.long, device=device),
                    torch.ones(actual_tgt, dtype=torch.long, device=device),
                ], dim=0)

            optimizer.zero_grad(set_to_none=True)
            class_logits, domain_logits, _ = model(batch_inputs, lambda_=args.grl_lambda)

            # 分类损失：仅对源域部分计算（论文明确）
            class_loss = class_criterion(class_logits[:actual_src], source_y)
            # 域判别损失：源域+目标域全部样本（论文明确）
            domain_loss = domain_criterion(domain_logits, domain_labels)
            # 总损失：相加，因为GRL已在backward中对域分类器梯度取反，实现对抗效果
            loss = class_loss + args.domain_weight * domain_loss

            loss.backward()
            optimizer.step()

            epoch_class_loss += class_loss.item()
            epoch_domain_loss += domain_loss.item()

        # 每个epoch结束后在目标域上评估（不用于选模型，仅供观察训练曲线）
        target_acc = evaluate(model, target_eval_loader, device)
        history["epoch"].append(epoch)
        history["class_loss"].append(epoch_class_loss / steps)
        history["domain_loss"].append(epoch_domain_loss / steps)
        history["target_acc"].append(target_acc)
        print(
            f"subject={target_subject} epoch={epoch:03d} "
            f"class_loss={epoch_class_loss / steps:.4f} "
            f"domain_loss={epoch_domain_loss / steps:.4f} "
            f"target_acc={target_acc:.4f}"
        )

    # 画并保存训练曲线
    save_training_curve(history, target_subject, output_dir)

    best_idx = int(np.argmax(history["target_acc"]))
    best_target_epoch = history["epoch"][best_idx]
    best_target_accuracy = history["target_acc"][best_idx]

    # 论文设定：用最后一个epoch的模型作为最终结果
    final_acc = evaluate(model, target_eval_loader, device)
    checkpoint_path = output_dir / f"subject_{target_subject}.pt"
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

    if args.tsne:
        try:
            from tsne_viz import save_tsne_figure
            save_tsne_figure(model, split, device, output_dir / f"tsne_subject_{target_subject}.png")
        except Exception as exc:
            print(f"t-SNE skipped for subject {target_subject}: {exc}")

    elapsed_seconds = perf_counter() - fold_start
    print(f"subject={target_subject} finished in {elapsed_seconds / 60:.2f} min ({elapsed_seconds:.1f} sec)")

    return {
        "session": session_id,
        "subject": target_subject,
        "accuracy": final_acc,
        "final_accuracy": final_acc,
        "best_target_accuracy": best_target_accuracy,
        "best_target_epoch": best_target_epoch,
        "prpl_style_accuracy": best_target_accuracy,
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": elapsed_seconds,
    }


def save_training_curve(history: dict, target_subject: str, output_dir: Path) -> None:
    """保存每折的训练曲线图：上方是损失曲线，下方是目标域准确率曲线。"""
    epochs = history["epoch"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"Training Curve — Target Subject {target_subject}", fontsize=13)

    # 上图：损失曲线
    ax1.plot(epochs, history["class_loss"], label="Class Loss", color="#2E86AB")
    ax1.plot(epochs, history["domain_loss"], label="Domain Loss", color="#E84855", linestyle="--")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 下图：目标域准确率
    ax2.plot(epochs, history["target_acc"], label="Target Acc", color="#3BB273")
    # 标记最高准确率的位置
    best_epoch = int(np.argmax(history["target_acc"])) + 1
    best_acc = max(history["target_acc"])
    ax2.axvline(x=best_epoch, color="gray", linestyle=":", alpha=0.7)
    ax2.annotate(
        f"best={best_acc:.4f}\n@epoch{best_epoch}",
        xy=(best_epoch, best_acc),
        xytext=(best_epoch + max(len(epochs) // 20, 1), best_acc - 0.05),
        fontsize=8,
        color="gray",
    )
    ax2.set_ylabel("Target Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / f"curve_subject_{target_subject}.png"
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Curve saved to {save_path}")


@torch.no_grad()
def evaluate(model: EEGDANN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        batch_inputs, batch_labels = batch[0], batch[1]
        batch_inputs = batch_inputs.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        # 评估时lambda_=0.0，GRL不起作用，域分类器梯度不影响特征提取器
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

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    session_ids = [1, 2, 3] if args.session == "all" else [int(args.session)]

    all_session_payload: dict[str, dict] = {}
    for session_id in session_ids:
        session_output_dir = ensure_dir(output_dir / f"session_{session_id}")
        subjects = list(discover_subject_groups(args.data_root, session_id=session_id).keys())
        if args.max_subjects and args.max_subjects > 0:
            subjects = subjects[: args.max_subjects]

        print(f"\n=== Session {session_id}: total folds {len(subjects)} ===")

        fold_results = []
        for subject in subjects:
            print(f"\n=== Session {session_id} Fold: target subject {subject} ===")
            fold_results.append(train_one_fold(subject, session_id, args, device, session_output_dir))

        final_accuracies = [r["final_accuracy"] for r in fold_results]
        best_target_accuracies = [r["best_target_accuracy"] for r in fold_results]
        final_summary = summarize_scores(final_accuracies)
        best_summary = summarize_scores(best_target_accuracies)
        payload = {
            "session": session_id,
            "folds": fold_results,
            "mean_final_accuracy": final_summary["mean"],
            "std_final_accuracy": final_summary["std"],
            "mean_prpl_style_accuracy": best_summary["mean"],
            "std_prpl_style_accuracy": best_summary["std"],
        }
        save_json(output_dir / f"results_session_{session_id}.json", payload)
        all_session_payload[str(session_id)] = payload

        print(f"\n=== Session {session_id} Summary ===")
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    if len(session_ids) == 1:
        save_json(output_dir / "results.json", all_session_payload[str(session_ids[0])])
    else:
        save_json(output_dir / "results_by_session.json", all_session_payload)


if __name__ == "__main__":
    main()
