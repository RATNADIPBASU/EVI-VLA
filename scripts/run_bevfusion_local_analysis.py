"""
Local BEVFusion prediction export and diagnostic analysis.
Run from the activated project venv:
    python scripts/run_bevfusion_local_analysis.py

This script does NOT run BEVFusion. It reads existing prediction PKLs and the
reconstructed nuScenes ground-truth PKL, exports portable NPZ/CSV files, and
creates diagnostic plots.

IMPORTANT:
- Only load PKLs produced by you / a trusted source. Pickle deserialization
  can execute code.
- Predictions do not contain sample tokens. The script checks counts and
  records ordering assumptions, but matching by list index is not proof that
  prediction and GT samples are aligned. Do not treat metrics as final until
  that ordering is independently verified against the original validation
  info file / evaluation log.
- The 2 m centre-distance matching below is a diagnostic proxy, NOT official
  nuScenes mAP/NDS evaluation.
"""

from __future__ import annotations

import csv
import io
import pickle
import sys
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "BEVFusion" / "portable_export"
OUT = ROOT / "results" / "BEVFusion" / "local_analysis"
OUT.mkdir(parents=True, exist_ok=True)

PREDICTIONS = {
    "clean": "nuscenes_mini_predictions.pkl",
    "camera_blur_moderate": "predictions_camera_blur_moderate.pkl",
    "camera_blur_severe": "predictions_camera_blur_severe.pkl",
    "lidar_50pct": "predictions_lidar_moderate.pkl",
    "lidar_25pct": "predictions_lidar_severe.pkl",
}

CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"
]

class BoxObjectProxy:
    """Placeholder for the unavailable MMDetection3D box wrapper."""
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._pickle_state = state

class CompatibleUnpickler(pickle.Unpickler):
    """Map only the old MMDetection3D box wrapper to a harmless proxy."""
    def find_class(self, module, name):
        if module == "mmdet3d.core.bbox.structures.lidar_box3d" and name == "LiDARInstance3DBoxes":
            return BoxObjectProxy
        return super().find_class(module, name)

def load_pickle(path: Path):
    # Prediction files contain torch tensors. The pickle's torch storage
    # rebuild helpers require PyTorch to be installed in this venv.
    with path.open("rb") as f:
        return CompatibleUnpickler(f).load()

def to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)

def get_box_array(box_obj):
    if hasattr(box_obj, "tensor"):
        return to_numpy(box_obj.tensor)
    if isinstance(box_obj, dict) and "tensor" in box_obj:
        return to_numpy(box_obj["tensor"])
    raise TypeError(
        "Cannot find tensor inside boxes_3d. "
        f"Object type={type(box_obj)!r}, attributes={getattr(box_obj, '__dict__', {})!r}"
    )

def extract_predictions(path: Path):
    obj = load_pickle(path)
    if not isinstance(obj, (list, tuple)):
        raise TypeError(f"{path.name}: expected a list/tuple, got {type(obj)}")
    boxes_all, scores_all, labels_all = [], [], []
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            raise TypeError(f"{path.name}: sample {i} is not a dict")
        required = {"boxes_3d", "scores_3d", "labels_3d"}
        missing = required - set(item)
        if missing:
            raise KeyError(f"{path.name}: sample {i} missing {sorted(missing)}")
        boxes = get_box_array(item["boxes_3d"])
        scores = to_numpy(item["scores_3d"]).reshape(-1)
        labels = to_numpy(item["labels_3d"]).reshape(-1)
        if len(boxes) != len(scores) or len(scores) != len(labels):
            raise ValueError(f"{path.name}: inconsistent array lengths at sample {i}")
        boxes_all.append(np.asarray(boxes, dtype=np.float32))
        scores_all.append(np.asarray(scores, dtype=np.float32))
        labels_all.append(np.asarray(labels, dtype=np.int64))
    return boxes_all, scores_all, labels_all

def load_ground_truth(path: Path):
    with path.open("rb") as f:
        data = pickle.load(f)
    infos = data["infos"]
    gt_boxes, gt_names, valid = [], [], []
    for i, info in enumerate(infos):
        b = np.asarray(info["gt_boxes"], dtype=np.float32).reshape(-1, 7)
        n = np.asarray(info["gt_names"])
        v = np.asarray(info.get("valid_flag", np.ones(len(n), dtype=bool)), dtype=bool)
        if len(b) != len(n) or len(n) != len(v):
            raise ValueError(f"GT sample {i}: boxes/names/valid lengths differ")
        gt_boxes.append(b[v])
        gt_names.append(n[v])
        valid.append(v)
    return data, gt_boxes, gt_names

def class_name(label):
    label = int(label)
    return CLASSES[label] if 0 <= label < len(CLASSES) else f"unknown_{label}"

def greedy_matches(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_names, max_dist=2.0):
    """Same-class, confidence-ordered XY centre-distance diagnostic matching."""
    order = np.argsort(-pred_scores)
    used = set()
    outcomes = np.zeros(len(order), dtype=np.int8)
    for rank, pi in enumerate(order):
        pname = class_name(pred_labels[pi])
        candidates = [
            j for j, gname in enumerate(gt_names)
            if j not in used and str(gname) == pname
        ]
        if not candidates:
            continue
        delta = gt_boxes[candidates, :2] - pred_boxes[pi, :2]
        distances = np.sqrt((delta ** 2).sum(axis=1))
        best_local = int(np.argmin(distances))
        if distances[best_local] <= max_dist:
            used.add(candidates[best_local])
            outcomes[rank] = 1
    return order, outcomes, len(gt_boxes) - len(used)

def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def main():
    print("Python:", sys.version.split()[0])
    print("Project:", ROOT)
    print("Input folder:", DATA)

    missing = [name for name in PREDICTIONS.values() if not (DATA / name).is_file()]
    gt_path = DATA / "nuscenes_infos_val_radar.pkl"
    if not gt_path.is_file():
        missing.append(gt_path.name)
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))

    print("\nLoading reconstructed ground truth...")
    gt_data, gt_boxes, gt_names = load_ground_truth(gt_path)
    print("Ground-truth samples:", len(gt_boxes))
    print("Valid GT objects:", sum(len(x) for x in gt_boxes))

    summary_rows = []
    confidence_rows = []
    npz_dir = OUT / "npz"
    npz_dir.mkdir(exist_ok=True)

    for condition, filename in PREDICTIONS.items():
        print(f"\nProcessing {condition}: {filename}")
        boxes, scores, labels = extract_predictions(DATA / filename)
        if len(boxes) != len(gt_boxes):
            raise ValueError(
                f"{condition}: {len(boxes)} prediction samples vs "
                f"{len(gt_boxes)} GT samples"
            )

        # Portable, per-condition NPZ. Ragged arrays are stored as object arrays
        # only for per-sample grouping; allow_pickle=True is needed to reopen.
        np.savez_compressed(
            npz_dir / f"{condition}.npz",
            boxes=np.array(boxes, dtype=object),
            scores=np.array(scores, dtype=object),
            labels=np.array(labels, dtype=object),
        )

        total_pred = sum(len(x) for x in scores)
        all_scores = np.concatenate(scores) if scores else np.array([])
        summary_rows.append({
            "condition": condition,
            "samples": len(boxes),
            "predictions": total_pred,
            "mean_confidence": float(np.mean(all_scores)) if len(all_scores) else 0.0,
            "median_confidence": float(np.median(all_scores)) if len(all_scores) else 0.0,
            "confidence_below_0_25_pct": float(np.mean(all_scores < 0.25) * 100) if len(all_scores) else 0.0,
            "confidence_at_least_0_50_pct": float(np.mean(all_scores >= 0.50) * 100) if len(all_scores) else 0.0,
            "confidence_at_least_0_75_pct": float(np.mean(all_scores >= 0.75) * 100) if len(all_scores) else 0.0,
        })

        for sample_i, sample_scores in enumerate(scores):
            for score in sample_scores:
                confidence_rows.append({
                    "condition": condition,
                    "sample_index": sample_i,
                    "confidence": float(score)
                })

    write_csv(OUT / "confidence_summary.csv", summary_rows, list(summary_rows[0].keys()))
    write_csv(OUT / "confidence_values.csv", confidence_rows, ["condition", "sample_index", "confidence"])

    # Diagnostic matching metrics. Explicitly label these as non-official.
    metric_rows = []
    reliability_rows = []
    risk_rows = []
    for condition, filename in PREDICTIONS.items():
        boxes, scores, labels = extract_predictions(DATA / filename)
        tp = fp = fn = 0
        all_conf, all_correct = [], []
        for i in range(len(boxes)):
            order, outcomes, missed = greedy_matches(
                boxes[i], scores[i], labels[i], gt_boxes[i], gt_names[i]
            )
            tp += int(outcomes.sum())
            fp += int(len(outcomes) - outcomes.sum())
            fn += int(missed)
            all_conf.extend(scores[i][order].tolist())
            all_correct.extend(outcomes.tolist())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metric_rows.append({
            "condition": condition,
            "TP": tp, "FP": fp, "FN": fn,
            "diagnostic_precision": precision,
            "diagnostic_recall": recall,
            "matching_rule": "same class + greedy XY centre distance <= 2m",
            "status": "diagnostic only; not official nuScenes metric"
        })

        conf = np.asarray(all_conf, dtype=float)
        corr = np.asarray(all_correct, dtype=float)
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        brier = float(np.mean((conf - corr) ** 2)) if len(conf) else 0.0
        for bi in range(10):
            mask = (conf >= bins[bi]) & (conf < bins[bi + 1] if bi < 9 else conf <= bins[bi + 1])
            if not np.any(mask):
                continue
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(corr[mask]))
            frac = float(np.mean(mask))
            ece += frac * abs(avg_conf - avg_acc)
            reliability_rows.append({
                "condition": condition,
                "bin_lower": bins[bi], "bin_upper": bins[bi + 1],
                "count": int(mask.sum()),
                "mean_confidence": avg_conf,
                "empirical_accuracy": avg_acc
            })
        metric_rows[-1]["diagnostic_ECE"] = ece
        metric_rows[-1]["diagnostic_Brier"] = brier

        order = np.argsort(-conf)
        for coverage in (0.2, 0.5, 0.75, 1.0):
            n = max(1, int(np.ceil(len(order) * coverage))) if len(order) else 0
            if n:
                p = float(np.mean(corr[order[:n]]))
                risk_rows.append({
                    "condition": condition,
                    "coverage": coverage,
                    "precision_at_coverage": p,
                    "risk_1_minus_precision": 1.0 - p,
                    "note": "diagnostic risk among highest-confidence predictions"
                })

    write_csv(OUT / "diagnostic_metrics_NOT_OFFICIAL.csv", metric_rows, list(metric_rows[0].keys()))
    write_csv(OUT / "reliability_bins.csv", reliability_rows,
              ["condition", "bin_lower", "bin_upper", "count", "mean_confidence", "empirical_accuracy"])
    write_csv(OUT / "risk_coverage.csv", risk_rows,
              ["condition", "coverage", "precision_at_coverage", "risk_1_minus_precision", "note"])

    # Graphs
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        for row in summary_rows:
            condition = row["condition"]
            vals = []
            for r in confidence_rows:
                if r["condition"] == condition:
                    vals.append(r["confidence"])
            plt.hist(vals, bins=30, alpha=0.35, density=True, label=condition)
        plt.xlabel("Detection confidence")
        plt.ylabel("Density")
        plt.title("BEVFusion confidence distributions")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "confidence_distribution.png", dpi=180)
        plt.close()

        plt.figure(figsize=(7, 7))
        plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
        for condition in PREDICTIONS:
            rows = [r for r in reliability_rows if r["condition"] == condition]
            if rows:
                plt.plot(
                    [r["mean_confidence"] for r in rows],
                    [r["empirical_accuracy"] for r in rows],
                    marker="o", label=condition
                )
        plt.xlabel("Mean confidence")
        plt.ylabel("Empirical accuracy")
        plt.title("Diagnostic reliability diagram")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "reliability_diagram.png", dpi=180)
        plt.close()

        plt.figure(figsize=(8, 6))
        for condition in PREDICTIONS:
            rows = [r for r in risk_rows if r["condition"] == condition]
            plt.plot(
                [r["coverage"] for r in rows],
                [r["risk_1_minus_precision"] for r in rows],
                marker="o", label=condition
            )
        plt.xlabel("Coverage")
        plt.ylabel("Risk (1 - precision)")
        plt.title("Diagnostic risk-coverage curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "risk_coverage_curve.png", dpi=180)
        plt.close()

        print("\nPlots created.")
    except ImportError:
        print("\nMatplotlib not installed; CSVs created, plots skipped.")

    print("\n========== LOCAL ANALYSIS COMPLETE ==========")
    print("Output folder:", OUT)
    print("Files:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(" -", p.relative_to(OUT))
    print("\nWARNING: Matching by sample index is an assumption. Verify ordering")
    print("against the original validation infos before using metrics as final.")
    print("The 2m XY matching metrics are diagnostic, not official nuScenes mAP/NDS.")

if __name__ == "__main__":
    main()
