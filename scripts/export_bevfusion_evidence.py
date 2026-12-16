
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

PRED_DIR = ROOT / "results" / "BEVFusion" / "portable_predictions"

OUTPUT_DIR = ROOT / "data" / "output" / "bevfusion_experiments"

CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone"
]

EXPERIMENTS = {
    "clean": {
        "file": "clean.npz",
        "camera": "clear",
        "lidar_retained": 1.0
    },
    "camera_blur_moderate": {
        "file": "camera_blur_moderate.npz",
        "camera": "moderate_blur",
        "lidar_retained": 1.0
    },
    "camera_blur_severe": {
        "file": "camera_blur_severe.npz",
        "camera": "severe_blur",
        "lidar_retained": 1.0
    },
    "lidar_50pct": {
        "file": "lidar_50pct.npz",
        "camera": "clear",
        "lidar_retained": 0.50
    },
    "lidar_25pct": {
        "file": "lidar_25pct.npz",
        "camera": "clear",
        "lidar_retained": 0.25
    }
}


def export_experiment(name, config):

    path = PRED_DIR / config["file"]

    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with np.load(path, allow_pickle=False) as data:

        boxes = data["boxes"]
        scores = data["scores"]
        labels = data["labels"]
        offsets = data["offsets"]

        if len(offsets) != 82:
            raise ValueError("Expected exactly 81 samples.")

        for i in range(81):

            start = int(offsets[i])
            end = int(offsets[i + 1])

            objects = []

            for box, score, label in zip(
                boxes[start:end],
                scores[start:end],
                labels[start:end]
            ):

                class_id = int(label)

                if not 0 <= class_id < len(CLASSES):
                    raise ValueError(
                        f"Invalid class ID: {class_id}"
                    )

                objects.append({
                    "class": CLASSES[class_id],
                    "class_id": class_id,
                    "bbox": box.astype(float).tolist(),
                    "bbox_type": "raw_3d_lidar_box",
                    "confidence": float(score),
                    "track_id": None
                })

            records.append({
                "dataset": "nuScenes-mini",
                "sample_index": i,
                "sample_id": None,
                "timestamp": None,
                "incident_type": "object_detection",
                "observation": (
                    f"BEVFusion generated {len(objects)} "
                    f"detections under {name} conditions."
                ),
                "objects": objects,
                "sensor_status": {
                    "camera": config["camera"],
                    "lidar_retained_fraction":
                        config["lidar_retained"]
                },
                "model": "pretrained_BEVFusion",
                "fine_tuned": False,
                "alignment_status": "UNVERIFIED"
            })

    result = {
        "schema_version": "1.0",
        "project": "EVI-VLA",
        "producer": "Student 3 - BEVFusion",
        "dataset": "nuScenes-mini",
        "experiment": name,
        "model": "Pretrained BEVFusion",
        "sample_alignment": "UNVERIFIED",
        "sample_count": len(records),
        "detection_count": sum(
            len(r["objects"]) for r in records
        ),
        "limitations": [
            "Sample-to-prediction alignment has not been verified.",
            "Sample IDs and timestamps are intentionally unset.",
            "Detections are not incident verification.",
            "Tracking IDs are unavailable.",
            "Bounding boxes retain their original 3D representation."
        ],
        "evidence_records": records
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / f"{name}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)

    print(
        f"{name}: {len(records)} samples, "
        f"{result['detection_count']} detections"
    )

    print(f"Saved: {output_file}")


def main():

    print("Starting BEVFusion experimental export...\n")

    for name, config in EXPERIMENTS.items():
        export_experiment(name, config)

    print("\n========== EXPORT COMPLETE ==========")
    print("Experiments:", len(EXPERIMENTS))
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
