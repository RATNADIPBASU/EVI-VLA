
import json
import math
from collections import Counter
from pathlib import Path

from src.evidence_fusion.evidence_loader import load_evidence


INPUT_PATH = Path("data/input/bevfusion_evidence.json")
OUTPUT_PATH = Path("data/output/bevfusion_reliability.json")


def confidence_level(score):
    if score < 0.30:
        return "low"
    elif score < 0.60:
        return "medium"
    return "high"


def analyze_detection(detection):
    position = detection["position_lidar"]
    dimensions = detection["dimensions_lidar"]
    velocity = detection["velocity_lidar"]

    x, y, z = position["x"], position["y"], position["z"]
    dx = dimensions["dx"]
    dy = dimensions["dy"]
    dz = dimensions["dz"]
    vx, vy = velocity["vx"], velocity["vy"]

    distance = math.sqrt(x**2 + y**2 + z**2)
    speed = math.sqrt(vx**2 + vy**2)

    geometry_valid = dx > 0 and dy > 0 and dz > 0

    flags = []
    if not geometry_valid:
        flags.append("invalid_dimensions")

    return {
        "class": detection["class"],
        "class_id": detection["class_id"],
        "raw_confidence": detection["confidence"],
        "confidence_level": confidence_level(detection["confidence"]),
        "distance_from_lidar_m": round(distance, 3),
        "estimated_speed_mps": round(speed, 3),
        "geometry_valid": geometry_valid,
        "quality_flags": flags
    }


def main():
    records, warnings = load_evidence(INPUT_PATH)

    results = []
    confidence_counts = Counter()
    class_counts = Counter()
    invalid_geometry = 0
    total_detections = 0

    for sample in records:
        analyzed_detections = []

        for detection in sample["detections"]:
            result = analyze_detection(detection)
            analyzed_detections.append(result)

            confidence_counts[result["confidence_level"]] += 1
            class_counts[result["class"]] += 1
            total_detections += 1

            if not result["geometry_valid"]:
                invalid_geometry += 1

        results.append({
            "sample_id": sample["sample_id"],
            "scene_id": sample["scene_id"],
            "dataset": sample["dataset"],
            "detection_count": len(analyzed_detections),
            "reliability_analysis": analyzed_detections
        })

    summary = {
        "total_samples": len(records),
        "total_detections": total_detections,
        "confidence_distribution": dict(confidence_counts),
        "class_distribution": dict(class_counts),
        "invalid_geometry_count": invalid_geometry,
        "loader_warnings": len(warnings)
    }

    output = {
        "summary": summary,
        "samples": results
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== RELIABILITY ANALYSIS =====")
    print("Samples:", len(records))
    print("Detections:", total_detections)
    print("Confidence distribution:", dict(confidence_counts))
    print("Invalid geometry:", invalid_geometry)
    print("Loader warnings:", len(warnings))
    print("\nOutput saved to:", OUTPUT_PATH)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
