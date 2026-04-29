# EEG DANN Reproduction

This workspace contains a runnable reproduction of the EEG-based emotion recognition DANN setup for the SEED dataset.

## What is implemented

- Leave-one-subject-out training for 15 subjects.
- Feature extractor: 310 -> 100 -> 100 with BatchNorm and ReLU.
- Label predictor: 100 -> 100 -> 3.
- Domain classifier with gradient reversal.
- SEED `.mat` loader that looks for `de_LDS1` to `de_LDS15` and `label`.
- Optional 3D t-SNE visualization.

## Expected data layout

The loader uses the raw SEED layout with `ExtractedFeatures/` and `label.mat`.

It scans `ExtractedFeatures/` for `.mat` files and infers subject IDs from the first number in the file name.

Example:

```text
data/
  1/
    1_*.mat
  2/
    2_*.mat
  ...
```

If your file names already contain the subject number, folder nesting is not required.

## Train

```bash
D:/Python/python.exe train.py --output-dir outputs
```

The scripts default to `D:/EGG_dataset/SEED` as the SEED root. Override it with `--data-root` if your dataset is elsewhere.

Useful flags:

- `--epochs 200`
- `--batch-size 64`
- `--lr 0.1`
- `--grl-lambda 1.0`
- `--tsne` to save a t-SNE figure after each fold

## Output

The training script writes `results.json` and one checkpoint per fold into `outputs/`.

- `accuracy` in each fold is the target-subject accuracy of the checkpoint selected by source-side validation.
- `best_epoch` records which epoch produced that best accuracy.
- `best_val_accuracy` records the best source-side validation accuracy.
- `final_accuracy` records the accuracy of the last epoch.
- `mean_accuracy` and `std_accuracy` summarize the per-fold selected-checkpoint target accuracies.

## t-SNE

After training a fold, run:

```bash
D:/Python/python.exe tsne_viz.py --data-root PATH_TO_SEED_MAT_FILES --target-subject 1 --checkpoint outputs/subject_1.pt --output outputs/tsne_subject_1.png
```

If you keep the default dataset location, you only need to pass `--target-subject`, `--checkpoint`, and `--output`.

## Notes

- Labels are mapped from `-1 / 0 / 1` to `0 / 1 / 2`.
- The code uses the standard GRL-based DANN objective by default, because that keeps the domain classifier trained in the correct direction.
- If your `.mat` files are MATLAB v7.3 files, the loader will try `h5py`.
