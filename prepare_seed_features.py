from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from dann_eeg.data import DEFAULT_DATA_ROOT, load_label_sequence, normalize_label, resolve_data_root, trial_to_samples


FEATURE_FILE_NAME = "sub_{subject}_session_{session}.mat"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare SEED PR-PL style session features")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="SEED root directory")
    parser.add_argument("--output-root", default=None, help="Feature output directory; defaults to <data-root>/feature")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing feature files")
    return parser


def group_raw_feature_files(raw_root: Path) -> dict[str, list[Path]]:
    feature_root = raw_root / "ExtractedFeatures"
    if not feature_root.exists():
        raise FileNotFoundError(f"ExtractedFeatures not found under {raw_root}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for mat_path in sorted(feature_root.glob("*.mat")):
        stem = mat_path.stem
        subject_id = stem.split("_")[0]
        groups[subject_id].append(mat_path)

    if not groups:
        raise FileNotFoundError(f"no raw feature .mat files found under {feature_root}")
    return dict(sorted(groups.items(), key=lambda item: int(item[0])))


def load_raw_trials(mat_path: Path) -> list[tuple[str, np.ndarray]]:
    mat = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    trial_keys = sorted(
        [key for key in mat.keys() if key.startswith("de_LDS")],
        key=lambda key: int(key.replace("de_LDS", "")),
    )
    if not trial_keys:
        raise KeyError(f"no de_LDS* fields found in {mat_path}")
    return [(key, np.asarray(mat[key])) for key in trial_keys]


def build_session_payload(trials: list[np.ndarray], labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    for trial_index, trial_data in enumerate(trials):
        trial_features = trial_to_samples(trial_data)
        trial_label = normalize_label(labels[trial_index])
        features.append(trial_features)
        label_blocks.append(np.full(trial_features.shape[0], trial_label + 1, dtype=np.int64))

    return np.concatenate(features, axis=0), np.concatenate(label_blocks, axis=0)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    raw_root = resolve_data_root(args.data_root)
    output_root = Path(args.output_root) if args.output_root else raw_root / "feature"
    output_root.mkdir(parents=True, exist_ok=True)

    labels = load_label_sequence(raw_root)
    groups = group_raw_feature_files(raw_root)

    for subject_id, mat_paths in groups.items():
        if len(mat_paths) != 3:
            print(f"skip subject {subject_id}: expected 3 session files, found {len(mat_paths)}")
            continue

        for session_index, mat_path in enumerate(mat_paths, start=1):
            output_path = output_root / FEATURE_FILE_NAME.format(subject=subject_id, session=session_index)
            if output_path.exists() and not args.overwrite:
                print(f"skip existing {output_path.name}")
                continue

            raw_trials = load_raw_trials(mat_path)
            trial_arrays = [trial_data for _, trial_data in raw_trials]
            feature_matrix, label_vector = build_session_payload(trial_arrays, labels)
            savemat(output_path, {f"dataset_session{session_index}": {"feature": feature_matrix, "label": label_vector}}, do_compression=False)
            print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
