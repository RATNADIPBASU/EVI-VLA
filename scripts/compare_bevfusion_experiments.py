
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data/output/bevfusion_experiments/analysis"
OUTPUT_DIR = INPUT_DIR / "comparison"

CONDITIONS = [
    "clean",
    "camera_blur_moderate",
    "camera_blur_severe",
    "lidar_50pct",
    "lidar_25pct",
]

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for condition in CONDITIONS:
        path = INPUT_DIR / f"{condition}_reliability.json"

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        summary = data["summary"]
        counts = summary["confidence_distribution"]
        total = summary["total_detections"]

        rows.append({
            "condition": condition,
            "samples": summary["total_samples"],
            "detections": total,
            "low_confidence": counts.get("low", 0),
            "medium_confidence": counts.get("medium", 0),
            "high_confidence": counts.get("high", 0),
            "invalid_geometry": summary["invalid_geometry_count"],
            "alignment_status": data["sample_alignment"],
        })

    csv_path = OUTPUT_DIR / "bevfusion_comparison.csv"
    json_path = OUTPUT_DIR / "bevfusion_comparison.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n========== BEVFUSION COMPARISON ==========")
    for row in rows:
        print(
            f"{row['condition']:24} "
            f"samples={row['samples']:3} "
            f"detections={row['detections']:6} "
            f"low={row['low_confidence']:6} "
            f"medium={row['medium_confidence']:6} "
            f"high={row['high_confidence']:6} "
            f"invalid={row['invalid_geometry']:4}"
        )

    print("\nSaved CSV:", csv_path)
    print("Saved JSON:", json_path)
    print("\nCOMPARISON COMPLETE")

if __name__ == "__main__":
    main()
