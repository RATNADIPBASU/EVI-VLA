
import json
import math
import sys
from pathlib import Path


INPUT_PATH = Path("data/input/bevfusion_evidence.json")
OUTPUT_PATH = Path("data/output/final_fused_evidence.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate():
    print("\n===== EVI-VLA PIPELINE VALIDATION =====\n")

    original = load_json(INPUT_PATH)
    fused = load_json(OUTPUT_PATH)

    errors = []

    original_ids = [sample["sample_id"] for sample in original]
    fused_samples = fused.get("samples", [])
    fused_ids = [sample.get("sample_id") for sample in fused_samples]

    # 1. Sample count
    print("Original samples:", len(original))
    print("Fused samples:", len(fused_samples))

    if len(original) != len(fused_samples):
        errors.append("Sample count mismatch")

    # 2. Unique sample IDs
    print("Unique fused sample IDs:", len(set(fused_ids)))

    if len(fused_ids) != len(set(fused_ids)):
        errors.append("Duplicate sample IDs")

    if set(original_ids) != set(fused_ids):
        errors.append("Original and fused sample IDs do not match")

    # 3. Detection count
    original_total = sum(
        len(sample["detections"]) for sample in original
    )

    fused_total = sum(
        sample.get("detection_count", -1)
        for sample in fused_samples
    )

    print("Original detections:", original_total)
    print("Fused detections:", fused_total)

    if original_total != fused_total:
        errors.append("Total detection count mismatch")

    # 4. Validate each sample
    required_sample_fields = {
        "sample_id",
        "scene_id",
        "timestamp",
        "detections",
        "sample_assessment"
    }

    required_detection_fields = {
        "class",
        "class_id",
        "confidence",
        "position_lidar",
        "dimensions_lidar",
        "yaw_radians",
        "velocity_lidar"
    }

    detection_errors = 0
    score_errors = 0
    confidence_errors = 0

    original_by_id = {
        sample["sample_id"]: sample for sample in original
    }

    for sample in fused_samples:

        if not required_sample_fields.issubset(sample):
            errors.append(
                f"Missing sample fields: {sample.get('sample_id')}"
            )
            continue

        sample_id = sample["sample_id"]

        if sample_id not in original_by_id:
            continue

        original_detections = original_by_id[sample_id]["detections"]
        fused_detections = sample["detections"]

        if len(original_detections) != len(fused_detections):
            errors.append(
                f"Detection mismatch in sample {sample_id}"
            )
            continue

        for original_detection, fused_detection in zip(
            original_detections, fused_detections
        ):
            if not isinstance(fused_detection, dict):
                detection_errors += 1
                continue

            if "original_detection" not in fused_detection:
                detection_errors += 1
                continue

            if "reliability" not in fused_detection:
                detection_errors += 1
                continue

            actual = fused_detection["original_detection"]

            if not required_detection_fields.issubset(actual):
                detection_errors += 1
                continue

            if actual != original_detection:
                detection_errors += 1

            confidence = actual["confidence"]

            if (
                not isinstance(confidence, (int, float))
                or isinstance(confidence, bool)
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                confidence_errors += 1

        # 5. Evidence quality score
        assessment = sample["sample_assessment"]
        score = assessment.get("evidence_quality_score")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            score_errors += 1

    print("Detection structure/data errors:", detection_errors)
    print("Invalid confidence values:", confidence_errors)
    print("Invalid evidence-quality scores:", score_errors)

    if detection_errors:
        errors.append("Detection structure or source data mismatch")

    if confidence_errors:
        errors.append("Invalid confidence values")

    if score_errors:
        errors.append("Invalid evidence-quality scores")

    print("\n===================================")

    if errors:
        print("VALIDATION STATUS: FAIL")
        for error in errors:
            print("-", error)
        sys.exit(1)

    print("VALIDATION STATUS: PASS")
    print("All checks completed successfully.")
    print("===================================\n")


if __name__ == "__main__":
    validate()
