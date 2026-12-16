
import json
import math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data/output/bevfusion_experiments"
OUTPUT_DIR = ROOT / "data/output/bevfusion_experiments/analysis"

def confidence_level(score):
    if score < 0.30:
        return "low"
    elif score < 0.60:
        return "medium"
    return "high"


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for input_file in sorted(INPUT_DIR.glob("*.json")):

        if input_file.parent == OUTPUT_DIR:
            continue

        with open(input_file, encoding="utf-8") as f:
            experiment = json.load(f)

        results = []
        confidence_counts = Counter()
        class_counts = Counter()
        invalid_geometry = 0
        total_detections = 0

        for sample in experiment["evidence_records"]:

            analyzed = []

            for obj in sample["objects"]:

                box = obj["bbox"]

                if len(box) != 9:
                    raise ValueError(
                        f"Invalid box in {input_file.name}"
                    )

                x, y, z, dx, dy, dz, yaw, vx, vy = box
                score = obj["confidence"]

                distance = math.sqrt(x*x + y*y + z*z)
                speed = math.sqrt(vx*vx + vy*vy)

                geometry_valid = dx > 0 and dy > 0 and dz > 0

                flags = []
                if not geometry_valid:
                    flags.append("invalid_dimensions")

                item = {
                    "class": obj["class"],
                    "class_id": obj["class_id"],
                    "raw_confidence": score,
                    "confidence_level": confidence_level(score),
                    "distance_from_lidar_m": round(distance, 3),
                    "estimated_speed_mps": round(speed, 3),
                    "geometry_valid": geometry_valid,
                    "quality_flags": flags
                }

                analyzed.append(item)

                confidence_counts[item["confidence_level"]] += 1
                class_counts[item["class"]] += 1
                total_detections += 1

                if not geometry_valid:
                    invalid_geometry += 1

            results.append({
                "sample_index": sample["sample_index"],
                "sample_id": None,
                "alignment_status": "UNVERIFIED",
                "detection_count": len(analyzed),
                "reliability_analysis": analyzed
            })

        output = {
            "project": "EVI-VLA",
            "module": "BEVFusion experimental reliability",
            "experiment": experiment["experiment"],
            "sample_alignment": "UNVERIFIED",
            "summary": {
                "total_samples": len(results),
                "total_detections": total_detections,
                "confidence_distribution": dict(confidence_counts),
                "class_distribution": dict(class_counts),
                "invalid_geometry_count": invalid_geometry
            },
            "samples": results,
            "note": (
                "Experimental reliability analysis. "
                "Not a calibrated probability or official "
                "nuScenes evaluation."
            )
        }

        output_file = OUTPUT_DIR / (
            input_file.stem + "_reliability.json"
        )

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, allow_nan=False)

        print(
            f"{experiment['experiment']}: "
            f"{len(results)} samples, "
            f"{total_detections} detections, "
            f"{invalid_geometry} invalid boxes"
        )
        print("Saved:", output_file)

    print("\n========== EXPERIMENT ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
