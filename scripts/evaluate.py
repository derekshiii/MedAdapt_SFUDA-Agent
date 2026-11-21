"""Evaluate multi-label segmentation predictions with Dice and ASD."""
import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

SUFFIXES = (".nii.gz", ".nii", ".png", ".tif", ".tiff", ".jpg", ".jpeg")


def _strip_suffix(name: str) -> str:
    lower = name.lower()
    for suffix in SUFFIXES:
        if lower.endswith(suffix):
            stem = name[: -len(suffix)]
            break
    else:
        raise ValueError(f"Unsupported image suffix: {name}")
    return re.sub(r"_0000$", "", stem)


def _collect_cases(directory: Path) -> dict:
    cases = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        try:
            key = _strip_suffix(path.name)
        except ValueError:
            continue
        if key in cases:
            raise ValueError(f"Duplicate case {key!r} in {directory}")
        cases[key] = path
    if not cases:
        raise ValueError(f"No supported images found in {directory}")
    return cases


def _load_mask(path: Path):
    if path.name.lower().endswith((".nii.gz", ".nii")):
        image = nib.load(str(path))
        data = np.asarray(image.dataobj)
        spacing = image.header.get_zooms()[: data.ndim]
    else:
        data = np.asarray(Image.open(path))
        spacing = (1.0,) * data.ndim
    if data.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D/3D mask, got {data.shape} from {path}")
    if not np.all(np.isfinite(data)) or not np.equal(data, np.rint(data)).all():
        raise ValueError(f"Mask contains non-integer or non-finite values: {path}")
    return np.rint(data).astype(np.int64), tuple(float(v) for v in spacing)


def _labels_from_dataset(path: Path) -> dict:
    info = json.loads(path.read_text())
    raw = info.get("labels", {})
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: labels must be a mapping")
    labels = {}
    for key, value in raw.items():
        if str(key).strip().isdigit():
            label_id, name = int(key), str(value)
        elif str(value).strip().isdigit():
            label_id, name = int(value), str(key)
        else:
            continue
        if label_id:
            labels[label_id] = name
    if not labels:
        raise ValueError(f"{path}: no foreground labels")
    return labels


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_sum, gt_sum = int(pred.sum()), int(gt.sum())
    if pred_sum + gt_sum == 0:
        return None
    intersection = int(np.logical_and(pred, gt).sum())
    return (2.0 * intersection) / (pred_sum + gt_sum)


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = generate_binary_structure(mask.ndim, 1)
    eroded = binary_erosion(mask, structure=structure, border_value=0)
    return np.logical_and(mask, ~eroded)


def _asd(pred: np.ndarray, gt: np.ndarray, spacing: tuple) -> float:
    if not pred.any() or not gt.any():
        return None
    # Surface distances only matter inside the union of both masks. Cropping with
    # a one-voxel margin keeps every surface voxel interior and avoids full-volume
    # distance transforms, which dominate evaluation time for large CT/MR volumes.
    union = pred | gt
    coordinates = np.where(union)
    slices = tuple(
        slice(max(0, int(axis.min()) - 1), min(size, int(axis.max()) + 2))
        for axis, size in zip(coordinates, pred.shape)
    )
    pred = pred[slices]
    gt = gt[slices]
    pred_surface, gt_surface = _surface(pred), _surface(gt)
    distance_to_pred = distance_transform_edt(~pred_surface, sampling=spacing)
    distance_to_gt = distance_transform_edt(~gt_surface, sampling=spacing)
    return float(
        (distance_to_pred[gt_surface].mean() + distance_to_gt[pred_surface].mean()) / 2.0
    )


def evaluate_case(pred: np.ndarray, gt: np.ndarray, labels: dict, spacing: tuple) -> dict:
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prediction {pred.shape} vs GT {gt.shape}")
    per_label = {}
    for label_id, name in labels.items():
        pred_mask, gt_mask = pred == label_id, gt == label_id
        if not pred_mask.any() and not gt_mask.any():
            continue
        per_label[str(label_id)] = {
            "name": name,
            "dice": _dice(pred_mask, gt_mask),
            "asd": _asd(pred_mask, gt_mask, spacing),
        }
    dice_values = [v["dice"] for v in per_label.values() if v["dice"] is not None]
    asd_values = [v["asd"] for v in per_label.values() if v["asd"] is not None]
    return {
        "per_label": per_label,
        "dice": float(np.mean(dice_values)) if dice_values else None,
        "asd": float(np.mean(asd_values)) if asd_values else None,
    }


def _summary(values) -> dict:
    array = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(array):
        return {"mean": None, "std": None, "n": 0}
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {"mean": float(array.mean()), "std": std, "n": int(len(array))}


def evaluate(pred_dir: Path, gt_dir: Path, labels: dict) -> dict:
    predictions, ground_truth = _collect_cases(pred_dir), _collect_cases(gt_dir)
    missing_pred = sorted(set(ground_truth) - set(predictions))
    missing_gt = sorted(set(predictions) - set(ground_truth))
    if missing_pred or missing_gt:
        raise ValueError(
            f"Case mismatch: missing predictions={missing_pred[:5]}, "
            f"missing ground truth={missing_gt[:5]}"
        )

    cases = {}
    for case in sorted(ground_truth):
        pred, pred_spacing = _load_mask(predictions[case])
        gt, gt_spacing = _load_mask(ground_truth[case])
        if not np.allclose(pred_spacing, gt_spacing):
            raise ValueError(f"{case}: prediction/GT spacing differs")
        cases[case] = evaluate_case(pred, gt, labels, gt_spacing)

    result = {"cases": cases, "case_summary": {}, "class_summary": {}}
    result["case_summary"] = {
        "dice": _summary(case["dice"] for case in cases.values()),
        "asd": _summary(case["asd"] for case in cases.values()),
    }
    for label_id, name in labels.items():
        values = [
            case["per_label"][str(label_id)]
            for case in cases.values()
            if str(label_id) in case["per_label"]
        ]
        if values:
            result["class_summary"][str(label_id)] = {
                "name": name,
                "dice": _summary(value["dice"] for value in values),
                "asd": _summary(value["asd"] for value in values),
            }
    return result


def _format(summary: dict, percent: bool = False) -> str:
    if summary["mean"] is None:
        return "N/A"
    scale = 100 if percent else 1
    return f"{scale * summary['mean']:.2f} +/- {scale * summary['std']:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Dice/ASD evaluation for PARDA outputs")
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--gt-dir", required=True, type=Path)
    parser.add_argument("--dataset-json", type=Path,
                        help="nnUNet dataset.json used to resolve label IDs")
    parser.add_argument("--labels", help="Comma-separated foreground label IDs")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()

    if args.dataset_json:
        labels = _labels_from_dataset(args.dataset_json)
    elif args.labels:
        labels = {int(value): f"label_{value}" for value in args.labels.split(",")}
    else:
        gt_cases = _collect_cases(args.gt_dir)
        first, _ = _load_mask(next(iter(gt_cases.values())))
        labels = {int(value): f"label_{value}" for value in np.unique(first) if value}
    if args.labels:
        labels = {
            int(value): labels.get(int(value), f"label_{value}")
            for value in args.labels.split(",")
        }

    result = evaluate(args.pred_dir, args.gt_dir, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    summary = result["case_summary"]
    print(f"cases: {summary['dice']['n']}")
    print(f"case Dice: {_format(summary['dice'], percent=True)}")
    print(f"case ASD:  {_format(summary['asd'])}")
    for label_id, entry in result["class_summary"].items():
        print(f"  {entry['name']} ({label_id}): Dice {_format(entry['dice'], percent=True)}, "
              f"ASD {_format(entry['asd'])}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
