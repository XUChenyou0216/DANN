from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from scipy.io import loadmat
except ImportError as exc:  # pragma: no cover - import guard
    raise RuntimeError("scipy is required to load SEED .mat files") from exc


TRIAL_KEY_RE = re.compile(r"^de_LDS(\d+)$", re.IGNORECASE)
DEFAULT_DATA_ROOT = Path(r"D:/EGG_dataset/SEED")
FEATURE_SESSION_RE = re.compile(r"^sub_(\d+)_session_(\d+)\.mat$", re.IGNORECASE)


@dataclass(frozen=True)
class SplitArrays:
    source_x: np.ndarray
    source_y: np.ndarray
    target_x: np.ndarray
    target_y: np.ndarray


def standardize_features(
    features: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Z-score one subject/session feature matrix independently."""
    mean = features.mean(axis=0, keepdims=True, dtype=np.float64)
    std = features.std(axis=0, keepdims=True, dtype=np.float64)
    std = np.where(std < eps, 1.0, std)

    normalized = (features - mean) / std
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def discover_subject_groups(data_root: str | Path, session_id: int | None = None) -> dict[str, list[Path]]:
    root = resolve_data_root(data_root)
    feature_root = resolve_feature_source_root(root)
    using_precomputed_features = feature_root.name.lower() == "feature"

    groups: dict[str, list[Path]] = defaultdict(list)
    for mat_path in sorted(feature_root.glob("*.mat")):
        if mat_path.name.lower() == "label.mat":
            continue

        if session_id is not None and using_precomputed_features:
            path_session_id = parse_session_id_from_feature_file(mat_path)
            if path_session_id != session_id:
                continue

        subject_id = infer_subject_id(mat_path)
        groups[subject_id].append(mat_path)

    if not groups:
        if session_id is None:
            raise FileNotFoundError(f"no .mat files found under: {root}")
        raise FileNotFoundError(f"no .mat files found for session {session_id} under: {root}")

    return dict(sorted(groups.items(), key=lambda item: _subject_sort_key(item[0])))


def infer_subject_id(mat_path: Path) -> str:
    for part in (*mat_path.parts[::-1], mat_path.stem):
        match = re.search(r"(\d+)", part)
        if match:
            return str(int(match.group(1)))
    return mat_path.stem


def resolve_feature_source_root(root: Path) -> Path:
    precomputed_root = root / "feature"
    if precomputed_root.exists() and any(precomputed_root.glob("sub_*_session_*.mat")):
        return precomputed_root

    extracted_root = root / "ExtractedFeatures"
    if extracted_root.exists():
        return extracted_root

    return root


def resolve_data_root(data_root: str | Path) -> Path:
    root = Path(str(data_root).strip().strip('"')).expanduser()
    if root.exists():
        return root

    if DEFAULT_DATA_ROOT.exists() and str(data_root).strip() in {"", "D:/EGG_dataset/SEED", r"D:\EGG_dataset\SEED"}:
        return DEFAULT_DATA_ROOT

    raise FileNotFoundError(f"data root does not exist: {root}")


def load_seed_mat(mat_path: Path) -> dict:
    try:
        return loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    except NotImplementedError:
        return _load_hdf5_mat(mat_path)


def _load_hdf5_mat(mat_path: Path) -> dict:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            f"{mat_path} looks like a MATLAB v7.3 file, but h5py is not installed"
        ) from exc

    result: dict[str, np.ndarray] = {}
    with h5py.File(mat_path, "r") as handle:
        for key in handle.keys():
            obj = handle[key]
            result[key] = np.array(obj)
    return result


def load_split_arrays(
    data_root: str | Path,
    target_subject: str,
    session_id: int | None = None,
    normalize_subject: bool = False,
) -> SplitArrays:
    root = resolve_data_root(data_root)
    groups = discover_subject_groups(root, session_id=session_id)
    if target_subject not in groups:
        available = ", ".join(groups.keys())
        raise ValueError(f"target subject {target_subject!r} not found; available: {available}")

    feature_root = resolve_feature_source_root(root)
    using_precomputed_features = feature_root.name.lower() == "feature"

    if session_id is not None and not using_precomputed_features:
        raise ValueError(
            "session-based split requires precomputed files under feature/ named like sub_<id>_session_<n>.mat"
        )

    label_sequence = None if using_precomputed_features else load_label_sequence(root)

    source_features: list[np.ndarray] = []
    source_labels: list[np.ndarray] = []
    target_features: list[np.ndarray] = []
    target_labels: list[np.ndarray] = []

    for subject_id, mat_paths in groups.items():
        for mat_path in mat_paths:
            if using_precomputed_features:
                samples, labels = load_precomputed_session(mat_path)
                if normalize_subject:
                    samples = standardize_features(samples)
                if subject_id == target_subject:
                    target_features.append(samples)
                    target_labels.append(labels)
                else:
                    source_features.append(samples)
                    source_labels.append(labels)
            else:
                trials = load_trials_from_mat(mat_path, label_sequence)
                for _, trial_data, trial_label in trials:
                    samples = trial_to_samples(trial_data)
                    labels = np.full(samples.shape[0], trial_label, dtype=np.int64)
                    if subject_id == target_subject:
                        target_features.append(samples)
                        target_labels.append(labels)
                    else:
                        source_features.append(samples)
                        source_labels.append(labels)

    if not source_features:
        raise ValueError("no source samples were loaded")
    if not target_features:
        raise ValueError("no target samples were loaded")

    return SplitArrays(
        source_x=np.ascontiguousarray(np.concatenate(source_features, axis=0), dtype=np.float32),
        source_y=np.ascontiguousarray(np.concatenate(source_labels, axis=0), dtype=np.int64),
        target_x=np.ascontiguousarray(np.concatenate(target_features, axis=0), dtype=np.float32),
        target_y=np.ascontiguousarray(np.concatenate(target_labels, axis=0), dtype=np.int64),
    )


def load_label_sequence(root: Path) -> np.ndarray:
    label_candidates = [root / "label.mat", root / "ExtractedFeatures" / "label.mat"]
    label_path = next((path for path in label_candidates if path.exists()), None)
    if label_path is None:
        matches = list(root.rglob("label.mat"))
        if matches:
            label_path = matches[0]

    if label_path is None:
        raise FileNotFoundError(f"could not find label.mat under {root}")

    mat = load_seed_mat(label_path)
    raw_label = mat.get("label")
    if raw_label is None:
        raise KeyError(f"label.mat does not contain a 'label' field: {label_path}")

    label_array = np.asarray(raw_label).squeeze()
    if label_array.ndim != 1:
        label_array = label_array.ravel()
    if label_array.size != 15:
        raise ValueError(f"expected 15 trial labels in {label_path}, got shape {label_array.shape}")
    return label_array


def load_precomputed_session(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    mat = load_seed_mat(mat_path)
    session_obj = next((value for key, value in mat.items() if not key.startswith("__")), None)
    if session_obj is None:
        raise KeyError(f"no session struct found in {mat_path}")

    feature_array, label_array = _extract_session_struct(session_obj)
    feature_array = np.asarray(feature_array, dtype=np.float32)
    if feature_array.ndim != 2 or feature_array.shape[1] != 310:
        raise ValueError(f"expected precomputed features with shape (N, 310), got {feature_array.shape} in {mat_path}")

    labels = _normalize_session_labels(label_array)
    if labels.shape[0] != feature_array.shape[0]:
        raise ValueError(
            f"feature/label length mismatch in {mat_path}: {feature_array.shape[0]} vs {labels.shape[0]}"
        )

    return np.ascontiguousarray(feature_array, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.int64)


def parse_session_id_from_feature_file(mat_path: Path) -> int:
    match = FEATURE_SESSION_RE.match(mat_path.name)
    if match is None:
        raise ValueError(
            f"precomputed session file name does not match 'sub_<id>_session_<n>.mat': {mat_path.name}"
        )
    return int(match.group(2))


def load_trials_from_mat(mat_path: Path, label_sequence: np.ndarray) -> list[tuple[str, np.ndarray, int]]:
    mat = load_seed_mat(mat_path)
    trial_items = [
        (int(match.group(1)), key, value)
        for key, value in mat.items()
        if (match := TRIAL_KEY_RE.match(key)) is not None
    ]
    trial_items.sort(key=lambda item: item[0])

    if not trial_items:
        raise KeyError(f"no de_LDS* fields found in {mat_path}")

    labels = [normalize_label(value) for value in np.asarray(label_sequence).ravel()]
    if len(labels) < len(trial_items):
        labels = labels + [labels[-1]] * (len(trial_items) - len(labels))

    return [(key, np.asarray(value), labels[index]) for index, (_, key, value) in enumerate(trial_items)]


def _extract_session_struct(session_obj: object) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(session_obj, "_fieldnames"):
        fields = set(session_obj._fieldnames)
        if {"feature", "label"}.issubset(fields):
            return getattr(session_obj, "feature"), getattr(session_obj, "label")

    if isinstance(session_obj, dict) and {"feature", "label"}.issubset(session_obj):
        return session_obj["feature"], session_obj["label"]

    raise KeyError("session struct does not contain feature/label fields")


def _normalize_session_labels(label_array: object) -> np.ndarray:
    labels = np.asarray(label_array).squeeze()
    if labels.ndim == 0:
        labels = labels.reshape(1)
    labels = labels.astype(np.int64, copy=False)

    unique_values = np.unique(labels)
    if np.all(np.isin(unique_values, [0, 1, 2])):
        return labels
    if np.all(np.isin(unique_values, [-1, 0, 1])):
        return labels + 1
    if np.all(np.isin(unique_values, [1, 2, 3])):
        return labels - 1

    raise ValueError(f"unsupported session labels: {unique_values.tolist()}")


def trial_to_samples(trial_data: np.ndarray) -> np.ndarray:
    array = np.asarray(trial_data, dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim != 3:
        raise ValueError(f"expected a 3D trial array, got shape {array.shape}")

    axes_by_size_62 = [axis for axis, size in enumerate(array.shape) if size == 62]
    axes_by_size_5 = [axis for axis, size in enumerate(array.shape) if size == 5]

    if len(axes_by_size_62) == 1 and len(axes_by_size_5) == 1:
        time_axis = next(axis for axis in range(3) if axis not in {axes_by_size_62[0], axes_by_size_5[0]})
        ordered_axes = [time_axis, axes_by_size_62[0], axes_by_size_5[0]]
        array = np.transpose(array, ordered_axes)

    samples = array.reshape(array.shape[0], -1)
    return np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def normalize_label(raw_label: int | float | np.ndarray) -> int:
    value = int(np.asarray(raw_label).squeeze().item())
    if value == -1:
        return 0
    if value == 0:
        return 1
    if value == 1:
        return 2
    raise ValueError(f"unsupported label value: {value}")


def _subject_sort_key(subject_id: str) -> tuple[int, str]:
    if subject_id.isdigit():
        return (0, f"{int(subject_id):03d}")
    return (1, subject_id)
