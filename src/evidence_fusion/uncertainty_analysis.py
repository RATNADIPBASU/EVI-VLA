
import json
from pathlib import Path

from src.evidence_fusion.evidence_loader import load_evidence


INPUT_PATH = Path("data/input/bevfusion_evidence.json")
RELIABILITY_PATH = Path("data/output/bevfusion_reliability.json")
TEMPORAL_PATH = Path("data/output/temporal_consistency.json")
OUTPUT_PATH = Path("data/output/uncertainty_report.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_sensor_status(sensors):
    """Read sensor availability without assuming unknown means missing."""

    lidar_available = None
    cameras = []

    if not isinstance(sensors, dict):
        return lidar_available, cameras

    for key, value in sensors.items():
        key_lower = key.lower()

        if "lidar" in key_lower and isinstance(value, dict):
            if "data_available" in value:
                lidar_available = bool(value["data_available"])
            elif "available" in value:
                lidar_available = bool(value["available"])

        if "camera" in key_lower and isinstance(value, list):
            cameras = value

    return lidar_available, cameras


def main():
    records, warnings = load_evidence(INPUT_PATH)

    reliability_data = load_json(RELIABILITY_PATH)
    temporal_data = load_json(TEMPORAL_PATH)

    reliability_by_sample = {
        sample["sample_id"]: sample
        for sample in reliability_data["samples"]
    }

    temporal_flags_by_sample = {}

    for scene in temporal_data["scenes"]:
        for comparison in scene["comparisons"]:
            flags = comparison["review_flags"]

            current_id = comparison["current_sample_id"]

            temporal_flags_by_sample[current_id] = {
                "large_time_gap": flags["large_time_gap"],
                "major_detection_count_change":
                    flags["major_detection_count_change"],
                "major_confidence_change":
                    flags["major_confidence_change"]
            }

    reports = []

    for sample in records:
        sample_id = sample["sample_id"]

        reliability = reliability_by_sample[sample_id]
        analyzed = reliability["reliability_analysis"]

        total = len(analyzed)

        low_confidence = sum(
            item["confidence_level"] == "low"
            for item in analyzed
        )

        invalid_geometry = sum(
            not item["geometry_valid"]
            for item in analyzed
        )

        low_confidence_ratio = (
            low_confidence / total if total else 0.0
        )

        invalid_geometry_ratio = (
            invalid_geometry / total if total else 0.0
        )

        lidar_available, cameras = get_sensor_status(
            sample.get("sensors", {})
        )

        camera_availability_known = [
            camera["data_available"]
            for camera in cameras
            if isinstance(camera, dict)
            and "data_available" in camera
        ]

        missing_camera_ratio = None

        if camera_availability_known:
            missing_camera_ratio = (
                sum(not available for available
                    in camera_availability_known)
                / len(camera_availability_known)
            )

        temporal_flags = temporal_flags_by_sample.get(
            sample_id,
            {
                "large_time_gap": False,
                "major_detection_count_change": False,
                "major_confidence_change": False
            }
        )

        # Weighted indicators. Unknown sensor data is excluded.
        components = [
            (low_confidence_ratio, 0.40),
            (invalid_geometry_ratio, 0.20)
        ]

        if missing_camera_ratio is not None:
            components.append((missing_camera_ratio, 0.20))

        if lidar_available is not None:
            components.append((0.0 if lidar_available else 1.0, 0.20))

        weighted_sum = sum(value * weight for value, weight in components)
        total_weight = sum(weight for _, weight in components)

        uncertainty_indicator = weighted_sum / total_weight

        temporal_review_needed = any(temporal_flags.values())

        reports.append({
            "sample_id": sample_id,
            "scene_id": sample["scene_id"],
            "detection_count": total,
            "low_confidence_detections": low_confidence,
            "low_confidence_ratio": round(low_confidence_ratio, 4),
            "invalid_geometry_detections": invalid_geometry,
            "invalid_geometry_ratio": round(
                invalid_geometry_ratio, 4
            ),
            "lidar_available": lidar_available,
            "camera_count_with_known_status": len(
                camera_availability_known
            ),
            "missing_camera_ratio": (
                round(missing_camera_ratio, 4)
                if missing_camera_ratio is not None else None
            ),
            "temporal_review_needed": temporal_review_needed,
            "temporal_flags": temporal_flags,
            "uncertainty_indicator": round(
                uncertainty_indicator, 4
            ),
            "indicator_note": (
                "Experimental weighted evidence-quality indicator; "
                "not a calibrated probability."
            )
        })

    output = {
        "dataset": "nuScenes-mini",
        "analysis_type": "experimental_evidence_uncertainty",
        "summary": {
            "total_samples": len(reports),
            "samples_requiring_temporal_review": sum(
                item["temporal_review_needed"] for item in reports
            ),
            "average_uncertainty_indicator": round(
                sum(item["uncertainty_indicator"] for item in reports)
                / len(reports), 4
            ) if reports else 0.0,
            "loader_warnings": len(warnings)
        },
        "samples": reports
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== UNCERTAINTY ANALYSIS =====")
    print("Samples:", len(reports))
    print(
        "Average uncertainty indicator:",
        output["summary"]["average_uncertainty_indicator"]
    )
    print(
        "Samples requiring temporal review:",
        output["summary"]["samples_requiring_temporal_review"]
    )
    print("Loader warnings:", len(warnings))
    print("Output saved to:", OUTPUT_PATH)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
