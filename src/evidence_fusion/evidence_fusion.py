
import json
from pathlib import Path

from src.evidence_fusion.evidence_loader import load_evidence


INPUT_PATH = Path("data/input/bevfusion_evidence.json")
RELIABILITY_PATH = Path("data/output/bevfusion_reliability.json")
TEMPORAL_PATH = Path("data/output/temporal_consistency.json")
UNCERTAINTY_PATH = Path("data/output/uncertainty_report.json")
OUTPUT_PATH = Path("data/output/final_fused_evidence.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def quality_label(score):
    # These are heuristic reporting bands, not calibrated probabilities.
    if score >= 0.80:
        return "higher_evidence_quality"
    elif score >= 0.50:
        return "moderate_evidence_quality"
    return "lower_evidence_quality"


def main():
    original_records, warnings = load_evidence(INPUT_PATH)

    reliability_data = load_json(RELIABILITY_PATH)
    temporal_data = load_json(TEMPORAL_PATH)
    uncertainty_data = load_json(UNCERTAINTY_PATH)

    reliability_by_id = {
        sample["sample_id"]: sample
        for sample in reliability_data["samples"]
    }

    uncertainty_by_id = {
        sample["sample_id"]: sample
        for sample in uncertainty_data["samples"]
    }

    temporal_by_id = {}

    for scene in temporal_data["scenes"]:
        for comparison in scene["comparisons"]:
            temporal_by_id[comparison["current_sample_id"]] = (
                comparison["review_flags"]
            )

    fused_samples = []

    for original in original_records:
        sample_id = original["sample_id"]

        if sample_id not in reliability_by_id:
            raise ValueError(
                f"Missing reliability result for sample {sample_id}"
            )

        if sample_id not in uncertainty_by_id:
            raise ValueError(
                f"Missing uncertainty result for sample {sample_id}"
            )

        reliability = reliability_by_id[sample_id]
        uncertainty = uncertainty_by_id[sample_id]

        original_detections = original["detections"]
        analyzed_detections = reliability["reliability_analysis"]

        if len(original_detections) != len(analyzed_detections):
            raise ValueError(
                f"Detection count mismatch for sample {sample_id}"
            )

        # Preserve the original detection and attach its reliability details.
        fused_detections = []

        for detection, analysis in zip(
            original_detections, analyzed_detections
        ):
            fused_detections.append({
                "original_detection": detection,
                "reliability": analysis
            })

        temporal_flags = temporal_by_id.get(
            sample_id,
            {
                "large_time_gap": False,
                "major_detection_count_change": False,
                "major_confidence_change": False
            }
        )

        uncertainty_score = uncertainty["uncertainty_indicator"]
        evidence_quality_score = round(1.0 - uncertainty_score, 4)

        temporal_review_needed = any(temporal_flags.values())

        fused_samples.append({
            "sample_id": sample_id,
            "scene_id": original["scene_id"],
            "timestamp": original["timestamp"],
            "dataset": original["dataset"],
            "model": original["model"],
            "fusion_input_modalities": original.get(
                "fusion_input_modalities", []
            ),
            "sensors": original.get("sensors", {}),
            "observation_type": original.get(
                "observation_type", "object_detections"
            ),
            "detection_count": len(fused_detections),
            "detections": fused_detections,
            "sample_assessment": {
                "uncertainty_indicator": uncertainty_score,
                "evidence_quality_score": evidence_quality_score,
                "evidence_quality_label": quality_label(
                    evidence_quality_score
                ),
                "temporal_review_needed": temporal_review_needed,
                "temporal_flags": temporal_flags,
                "low_confidence_detections":
                    uncertainty["low_confidence_detections"],
                "invalid_geometry_detections":
                    uncertainty["invalid_geometry_detections"],
                "missing_camera_ratio":
                    uncertainty["missing_camera_ratio"],
                "lidar_available":
                    uncertainty["lidar_available"]
            }
        })

    average_quality = (
        sum(
            sample["sample_assessment"]["evidence_quality_score"]
            for sample in fused_samples
        ) / len(fused_samples)
        if fused_samples else 0.0
    )

    output = {
        "project": "EVI-VLA",
        "dataset": "nuScenes-mini",
        "module": "Student 3 - Evidence Fusion",
        "analysis_type": "sample_level_evidence_fusion",
        "important_note": (
            "Evidence-quality indicators are heuristic and are not "
            "calibrated probabilities. This output does not confirm "
            "or reject an accident or real-world incident."
        ),
        "summary": {
            "total_samples": len(fused_samples),
            "total_detections": sum(
                sample["detection_count"]
                for sample in fused_samples
            ),
            "total_scenes": len({
                sample["scene_id"] for sample in fused_samples
            }),
            "average_evidence_quality_score": round(
                average_quality, 4
            ),
            "samples_requiring_temporal_review": sum(
                sample["sample_assessment"]["temporal_review_needed"]
                for sample in fused_samples
            ),
            "loader_warnings": len(warnings)
        },
        "samples": fused_samples
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== FINAL EVIDENCE FUSION =====")
    print("Samples:", output["summary"]["total_samples"])
    print("Detections:", output["summary"]["total_detections"])
    print("Scenes:", output["summary"]["total_scenes"])
    print(
        "Average evidence quality:",
        output["summary"]["average_evidence_quality_score"]
    )
    print(
        "Samples needing temporal review:",
        output["summary"]["samples_requiring_temporal_review"]
    )
    print("Loader warnings:", len(warnings))
    print("Output saved to:", OUTPUT_PATH)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
