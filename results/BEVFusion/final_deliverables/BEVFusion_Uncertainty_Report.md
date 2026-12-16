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
