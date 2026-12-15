
"""Load and validate structured BEVFusion evidence."""

import json
import math
from collections import Counter
from pathlib import Path


REQUIRED_SAMPLE_FIELDS = {
    "dataset",
    "scene_id",
    "sample_id",
    "timestamp",
    "model",
    "detection_count",
    "detections",
}

REQUIRED_DETECTION_FIELDS = {
    "class",
    "class_id",
    "confidence",
    "position_lidar",
    "dimensions_lidar",
    "yaw_radians",
    "velocity_lidar",
}


class EvidenceValidationError(ValueError):
    """Raised when the evidence file has an invalid structure."""


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_sample(sample, sample_index):
    """Validate one sample and return any non-fatal warnings."""
    warnings = []

    if not isinstance(sample, dict):
        raise EvidenceValidationError(
            f"Sample {sample_index} is not a JSON object."
        )

    missing = REQUIRED_SAMPLE_FIELDS - sample.keys()
    if missing:
        raise EvidenceValidationError(
            f"Sample {sample_index} is missing fields: {sorted(missing)}"
        )

    detections = sample["detections"]

    if not isinstance(detections, list):
        raise EvidenceValidationError(
            f"Sample {sample_index}: detections must be a list."
        )

    if not isinstance(sample["detection_count"], int):
        raise EvidenceValidationError(
            f"Sample {sample_index}: detection_count must be an integer."
        )

    if sample["detection_count"] != len(detections):
        warnings.append(
            f"Sample {sample_index}: declared detection count "
            f"({sample['detection_count']}) differs from actual "
            f"count ({len(detections)})."
        )

    for detection_index, detection in enumerate(detections):
        location = f"Sample {sample_index}, detection {detection_index}"

        if not isinstance(detection, dict):
            raise EvidenceValidationError(
                f"{location}: detection must be an object."
            )

        missing_detection = REQUIRED_DETECTION_FIELDS - detection.keys()
        if missing_detection:
            raise EvidenceValidationError(
                f"{location}: missing fields "
                f"{sorted(missing_detection)}."
            )

        confidence = detection["confidence"]
        if not _is_finite_number(confidence) or not 0 <= confidence <= 1:
            raise EvidenceValidationError(
                f"{location}: invalid confidence score {confidence!r}."
            )

        for group, expected_keys in [
            ("position_lidar", {"x", "y", "z"}),
            ("dimensions_lidar", {"dx", "dy", "dz"}),
            ("velocity_lidar", {"vx", "vy"}),
        ]:
            values = detection[group]

            if not isinstance(values, dict) or not expected_keys.issubset(values):
                raise EvidenceValidationError(
                    f"{location}: invalid {group} structure."
                )

            for key in expected_keys:
                if not _is_finite_number(values[key]):
                    raise EvidenceValidationError(
                        f"{location}: invalid {group}.{key} value."
                    )

        if not _is_finite_number(detection["yaw_radians"]):
            raise EvidenceValidationError(
                f"{location}: invalid yaw_radians."
            )

    return warnings


def load_evidence(file_path):
    """Load evidence JSON, validate samples and return records."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Evidence file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            records = json.load(file)
    except json.JSONDecodeError as error:
        raise EvidenceValidationError(
            f"Invalid JSON file: {error}"
        ) from error

    if not isinstance(records, list) or not records:
        raise EvidenceValidationError(
            "Evidence JSON must contain a non-empty list of samples."
        )

    all_warnings = []

    for index, sample in enumerate(records):
        all_warnings.extend(validate_sample(sample, index))

    return records, all_warnings


def print_evidence_summary(records, warnings):
    """Print a summary of the loaded evidence."""
    total_detections = sum(
        len(record["detections"]) for record in records
    )

    class_counts = Counter(
        detection["class"]
        for record in records
        for detection in record["detections"]
    )

    print("\n========== EVIDENCE LOADER REPORT ==========")
    print(f"Total samples: {len(records)}")
    print(f"Total detections: {total_detections}")
    print(f"Unique scenes: {len(set(r['scene_id'] for r in records))}")
    print(f"Unique sample IDs: {len(set(r['sample_id'] for r in records))}")

    print("\nDetection counts by class:")
    for class_name, count in class_counts.most_common():
        print(f"  {class_name}: {count}")

    print(f"\nValidation warnings: {len(warnings)}")
    for warning in warnings[:20]:
        print("WARNING:", warning)

    if len(warnings) > 20:
        print(f"... and {len(warnings) - 20} more warnings.")

    print("\nSTATUS:", "PASS" if not warnings else "PASS WITH WARNINGS")
    print("============================================")


if __name__ == "__main__":
    evidence_path = Path("data/input/bevfusion_evidence.json")

    records, warnings = load_evidence(evidence_path)
    print_evidence_summary(records, warnings)
