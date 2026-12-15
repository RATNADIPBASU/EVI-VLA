
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.evidence_fusion.evidence_loader import load_evidence


INPUT_PATH = Path("data/input/bevfusion_evidence.json")
OUTPUT_PATH = Path("data/output/temporal_consistency.json")


def parse_timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def average_confidence(detections):
    if not detections:
        return 0.0

    return sum(d["confidence"] for d in detections) / len(detections)


def main():
    records, warnings = load_evidence(INPUT_PATH)

    scenes = defaultdict(list)

    for sample in records:
        scenes[sample["scene_id"]].append(sample)

    scene_results = []
    total_comparisons = 0
    large_gaps = 0
    count_changes = 0
    confidence_changes = 0

    for scene_id, samples in scenes.items():

        samples.sort(key=lambda s: parse_timestamp(s["timestamp"]))

        comparisons = []

        for previous, current in zip(samples, samples[1:]):

            previous_time = parse_timestamp(previous["timestamp"])
            current_time = parse_timestamp(current["timestamp"])

            time_gap = (current_time - previous_time).total_seconds()

            previous_count = previous["detection_count"]
            current_count = current["detection_count"]

            previous_avg_conf = average_confidence(previous["detections"])
            current_avg_conf = average_confidence(current["detections"])

            count_difference = current_count - previous_count

            if previous_count > 0:
                count_change_ratio = abs(count_difference) / previous_count
            else:
                count_change_ratio = None

            large_gap = time_gap > 1.5

            major_count_change = (
                count_change_ratio is not None
                and count_change_ratio > 0.50
            )

            major_confidence_change = (
                abs(current_avg_conf - previous_avg_conf) > 0.20
            )

            if large_gap:
                large_gaps += 1

            if major_count_change:
                count_changes += 1

            if major_confidence_change:
                confidence_changes += 1

            comparisons.append({
                "previous_sample_id": previous["sample_id"],
                "current_sample_id": current["sample_id"],
                "time_gap_seconds": round(time_gap, 3),
                "previous_detection_count": previous_count,
                "current_detection_count": current_count,
                "detection_count_difference": count_difference,
                "detection_count_change_ratio": (
                    round(count_change_ratio, 3)
                    if count_change_ratio is not None else None
                ),
                "previous_average_confidence": round(previous_avg_conf, 4),
                "current_average_confidence": round(current_avg_conf, 4),
                "average_confidence_difference": round(
                    current_avg_conf - previous_avg_conf, 4
                ),
                "review_flags": {
                    "large_time_gap": large_gap,
                    "major_detection_count_change": major_count_change,
                    "major_confidence_change": major_confidence_change
                }
            })

            total_comparisons += 1

        scene_results.append({
            "scene_id": scene_id,
            "sample_count": len(samples),
            "comparison_count": len(comparisons),
            "comparisons": comparisons
        })

    output = {
        "dataset": "nuScenes-mini",
        "analysis_type": "sample_level_temporal_consistency",
        "note": (
            "These are sample-level change indicators, not object tracking. "
            "Object-level consistency requires ego-pose transformation "
            "and object association across samples."
        ),
        "summary": {
            "total_samples": len(records),
            "total_scenes": len(scenes),
            "total_comparisons": total_comparisons,
            "large_time_gaps": large_gaps,
            "major_detection_count_changes": count_changes,
            "major_confidence_changes": confidence_changes,
            "loader_warnings": len(warnings)
        },
        "scenes": scene_results
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== TEMPORAL CONSISTENCY ANALYSIS =====")
    print("Samples:", len(records))
    print("Scenes:", len(scenes))
    print("Consecutive comparisons:", total_comparisons)
    print("Large time gaps:", large_gaps)
    print("Major detection-count changes:", count_changes)
    print("Major confidence changes:", confidence_changes)
    print("Loader warnings:", len(warnings))
    print("\nOutput saved to:", OUTPUT_PATH)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
