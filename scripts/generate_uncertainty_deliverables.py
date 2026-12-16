
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "BEVFusion" / "final_deliverables"
OUT.mkdir(parents=True, exist_ok=True)

conditions = [
    "Clean",
    "Camera blur\nmoderate",
    "Camera blur\nsevere",
    "LiDAR 50%",
    "LiDAR 25%",
]

# Official nuScenes evaluation results
map_scores = [57.07, 56.81, 54.94, 55.04, 51.65]
nds_scores = [57.88, 57.55, 56.89, 56.56, 54.57]

# Diagnostic matching results
precision = [21.60, 21.62, 21.45, 21.42, 20.92]
recall = [92.01, 92.12, 91.59, 91.33, 89.27]

# Diagnostic calibration results
ece = [0.0750, 0.0761, 0.0986, 0.0889, 0.1042]
brier = [0.0608, 0.0624, 0.0767, 0.0710, 0.0854]

# Confidence distributions from the completed experiment analysis
confidence = {
    "Clean": [13085, 1328, 1747],
    "Camera blur moderate": [13118, 1340, 1706],
    "Camera blur severe": [13669, 1232, 1298],
    "LiDAR 50%": [13448, 1335, 1387],
    "LiDAR 25%": [13960, 1174, 1054],
}

def save_chart(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200, bbox_inches="tight")
    plt.close()

# 1. mAP and NDS
plt.figure(figsize=(10, 5))
x = range(len(conditions))
plt.plot(x, map_scores, marker="o", label="mAP")
plt.plot(x, nds_scores, marker="s", label="NDS")
plt.xticks(list(x), conditions)
plt.ylabel("Score (%)")
plt.title("BEVFusion Performance Under Sensor Degradation")
plt.legend()
plt.grid(True, alpha=0.3)
save_chart("01_performance_degradation.png")

# 2. ECE and Brier
plt.figure(figsize=(10, 5))
plt.plot(x, ece, marker="o", label="ECE")
plt.plot(x, brier, marker="s", label="Brier Score")
plt.xticks(list(x), conditions)
plt.ylabel("Diagnostic score (lower is better)")
plt.title("Calibration Diagnostics Under Sensor Degradation")
plt.legend()
plt.grid(True, alpha=0.3)
save_chart("02_calibration_diagnostics.png")

# 3. Precision and recall
plt.figure(figsize=(10, 5))
plt.plot(x, precision, marker="o", label="Precision")
plt.plot(x, recall, marker="s", label="Recall")
plt.xticks(list(x), conditions)
plt.ylabel("Percentage (%)")
plt.title("Diagnostic Precision and Recall")
plt.legend()
plt.grid(True, alpha=0.3)
save_chart("03_precision_recall.png")

# 4. Confidence distribution
plt.figure(figsize=(10, 5))
labels = ["Low", "Medium", "High"]
colors = ["#d95f5f", "#e6b84c", "#4b9b76"]
bottom = [0] * 5

for i, label in enumerate(labels):
    values = [confidence[name][i] for name in confidence]
    plt.bar(conditions, values, bottom=bottom, label=label,
            color=colors[i])
    bottom = [bottom[j] + values[j] for j in range(5)]

plt.ylabel("Number of detections")
plt.title("Detection Confidence Distribution")
plt.legend()
save_chart("04_confidence_distribution.png")

# Comparison CSV
import csv

with open(OUT / "uncertainty_comparison.csv", "w",
          newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Condition", "mAP_percent", "NDS_percent",
        "Diagnostic_precision_percent", "Diagnostic_recall_percent",
        "Diagnostic_ECE", "Diagnostic_Brier"
    ])
    for i, condition in enumerate(conditions):
        writer.writerow([
            condition.replace("\n", " "),
            map_scores[i], nds_scores[i],
            precision[i], recall[i], ece[i], brier[i]
        ])

# Technical report
report = """
# EVI-VLA — Student 3: BEVFusion Uncertainty and Reliability Report

## 1. Objective

Evaluate how camera image degradation and LiDAR point reduction
affect pretrained BEVFusion detection performance and confidence
reliability on nuScenes-mini.

## 2. Experimental setup

- Model: pretrained BEVFusion detection checkpoint.
- Dataset: nuScenes-mini validation split.
- Validation samples: 81 per condition.
- Fine-tuning: Not performed.
- Camera conditions: clean, moderate blur, severe blur.
- LiDAR conditions: 100%, 50%, and 25% point retention.

LiDAR degradation was simulated through random point thinning.
It does not represent physical sensor beam failure.

## 3. Official nuScenes performance

| Condition | mAP | NDS |
|---|---:|---:|
| Clean | 57.07% | 57.88% |
| Camera blur moderate | 56.81% | 57.55% |
| Camera blur severe | 54.94% | 56.89% |
| LiDAR 50% | 55.04% | 56.56% |
| LiDAR 25% | 51.65% | 54.57% |

## 4. Diagnostic reliability results

| Condition | Precision | Recall | ECE | Brier |
|---|---:|---:|---:|---:|
| Clean | 21.60% | 92.01% | 0.0750 | 0.0608 |
| Camera blur moderate | 21.62% | 92.12% | 0.0761 | 0.0624 |
| Camera blur severe | 21.45% | 91.59% | 0.0986 | 0.0767 |
| LiDAR 50% | 21.42% | 91.33% | 0.0889 | 0.0710 |
| LiDAR 25% | 20.92% | 89.27% | 0.1042 | 0.0854 |

These are diagnostic metrics, not official nuScenes metrics.
Matching used same-class centre-distance matching with a 2-metre
threshold and included all 200 predictions per sample without
a confidence threshold. ECE and Brier were calculated using
prediction-level outcomes; missed ground-truth objects are not
represented as confidence observations. Interpret them cautiously.

## 5. Confidence distribution

As sensor quality deteriorates, the number of high-confidence
detections decreases:

- Clean: 1,747 high-confidence detections.
- Severe camera blur: 1,298.
- LiDAR 50%: 1,387.
- LiDAR 25%: 1,054.

This suggests that sensor degradation affects the model's
confidence distribution.

## 6. Key findings

1. Severe camera blur reduces mAP from 57.07% to 54.94%.
2. LiDAR retention at 25% reduces mAP to 51.65%.
3. Diagnostic recall decreases from 92.01% to 89.27% under
   the strongest LiDAR degradation.
4. Diagnostic ECE and Brier scores worsen under severe
   degradation.
5. Moderate camera blur has only a small measured impact.

## 7. Limitations

- Experiments use a pretrained model, without fine-tuning.
- The validation set contains only 81 samples.
- Random LiDAR thinning is a simulation, not physical sensor failure.
- Diagnostic matching is not the official nuScenes evaluation.
- Calibration results are provisional and need a validated
  detection-level calibration protocol.
- Experimental prediction-to-sample alignment remains UNVERIFIED.
- Experimental JSON files must not be merged into canonical
  team evidence until alignment is resolved.

## 8. Conclusion

The experiments indicate that BEVFusion performance and
confidence reliability are sensitive to sensor degradation,
particularly substantial LiDAR point reduction.

The results provide an experimental basis for the EVI-VLA
reliability and uncertainty module. Further validated
calibration and evidence alignment are required before
production-level claims or final integration.
"""

(OUT / "BEVFusion_Uncertainty_Report.md").write_text(
    report.strip() + "\n", encoding="utf-8"
)

print("\n========== DELIVERABLES GENERATED ==========")
for file in sorted(OUT.iterdir()):
    print(file.name)
print("\nSaved in:", OUT)
