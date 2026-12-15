# BEVFusion – Multi-Sensor Object Detection
### EVI-VLA | Student 3: Evidence Fusion, Consistency & Uncertainty

## 1. Overview

This module is part of the EVI-VLA project and focuses on extracting structured evidence from multi-sensor data using **BEVFusion**, a 3D object detection framework.

The experiment uses the **nuScenes-mini dataset** and a pretrained BEVFusion model to perform 3D object detection using camera and LiDAR inputs.

The main goal is to generate reliable, structured object-level evidence that can later be used by the EVI-VLA Evidence Fusion Engine for consistency checking and uncertainty analysis.

## 2. Objectives

- Set up and execute the pretrained BEVFusion model.
- Process the nuScenes-mini validation dataset.
- Perform camera and LiDAR-based 3D object detection.
- Evaluate detection performance using nuScenes metrics.
- Extract predictions into structured JSON evidence records.
- Preserve detection confidence, object coordinates, dimensions, and sensor metadata.
- Prepare the output for future evidence fusion and uncertainty estimation.

## 3. Dataset: nuScenes-mini

The experiment uses the `v1.0-mini` version of the nuScenes dataset.

nuScenes is a multi-sensor autonomous-driving dataset containing synchronized camera images, LiDAR point clouds, radar measurements, and 3D object annotations.

**Sensors available in the dataset:**
- Six cameras: CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_FRONT_LEFT.
- One LiDAR sensor: LIDAR_TOP.
- Five radar sensors.

The current BEVFusion experiment uses camera and LiDAR inputs. Radar and map inputs are disabled.

| Dataset split | Samples |
|---|---:|
| Training | 323 |
| Validation | 81 |
| Total | 404 |

The dataset was prepared using the BEVFusion nuScenes data converter.

## 4. Model and Configuration

**Model:** BEVFusion  
**Detection architecture:** TransFusion  
**Camera backbone:** Swin Transformer  
**Fusion module:** ConvFuser  
**Input modalities:** Camera + LiDAR  
**Weights:** Pretrained BEVFusion checkpoint

Configuration used:

```text
configs/nuscenes/det/transfusion/secfpn/camera+lidar/
swint_v0p075/convfuser.yaml
```

The experiment uses pretrained weights rather than training the model from scratch.

## 5. Development Environment

The model was executed using Google Colab with an NVIDIA L4 GPU.

| Component | Version |
|---|---|
| Python | 3.8.19 |
| PyTorch | 1.10.1 |
| Torchvision | 0.11.2 |
| CUDA runtime | 11.3.1 |
| MMCV | 1.4.0 |
| MMDetection | 2.20.0 |
| MMDetection3D | Successfully imported |
| NumPy | 1.24.4 |
| GPU | NVIDIA L4 |

A separate Python 3.8 environment was created because the original BEVFusion implementation depends on older library versions.

A local compatibility adjustment was also made to the depth transformation module to resolve an input-channel mismatch. Additional depth features were disabled for this experiment.

## 6. Model Evaluation Results

The pretrained model was evaluated on all 81 nuScenes-mini validation samples.

| Evaluation Metric | Result |
|---|---:|
| mAP | **57.38%** |
| NDS | **58.02%** |
| mATE | 0.4034 |
| mASE | 0.4466 |
| mAOE | 0.4641 |
| mAVE | 0.4261 |
| mAAE | 0.3267 |

**Metric interpretation:**
- **mAP:** Measures object detection performance across classes.
- **NDS:** Overall nuScenes detection score combining detection accuracy and other quality metrics.
- **mATE:** Translation error.
- **mASE:** Scale error.
- **mAOE:** Orientation error.
- **mAVE:** Velocity error.
- **mAAE:** Attribute error.

Lower values are better for the error metrics.

These results represent the nuScenes-mini validation experiment and should not be treated as full nuScenes benchmark results.

## 7. Evidence Extraction

After inference, the model predictions were converted into structured JSON evidence records.

**Output file:**

```text
bevfusion_evidence.json
```

The evidence file contains information from all 81 validation samples.

Each sample record includes:

- Dataset and scene identifiers.
- Sample token and timestamp.
- Model information.
- Camera and LiDAR sensor references.
- Number of detected objects.
- Individual object detection records.

Each detection preserves:

- Object class and class ID.
- Confidence score.
- 3D position (x, y, z).
- 3D dimensions (dx, dy, dz).
- Orientation (yaw).
- Velocity components (vx, vy).

The 3D coordinates and dimensions are represented in the LiDAR coordinate system.

All prediction confidence scores were retained without applying an additional confidence threshold during evidence extraction.

**Note:** BEVFusion generates detections using fused camera and LiDAR information. Individual detections should not be interpreted as independent predictions from each camera.

## 8. Evidence Extraction Statistics

| Statistic | Result |
|---|---:|
| Validation samples | 81 |
| Unique sample IDs | 81 |
| Total detections | 16,161 |
| Camera references per sample | 6 |
| LiDAR references per sample | 1 |

### Class-wise detections

| Object Class | Count |
|---|---:|
| Pedestrian | 10,194 |
| Car | 3,706 |
| Traffic cone | 661 |
| Truck | 511 |
| Motorcycle | 455 |
| Bicycle | 349 |
| Barrier | 90 |
| Bus | 79 |
| Construction vehicle | 64 |
| Trailer | 52 |

These are model prediction counts, not ground-truth object counts.

## 9. Evidence JSON Validation

The extracted JSON was checked for structural consistency.

Validation checks included:
- Total sample count.
- Unique sample IDs.
- Detection count consistency.
- Availability of six camera references.
- Valid confidence scores.
- Valid object coordinates.

**Validation output:**

```text
Total samples: 81
Unique sample IDs: 81
Total detections: 16161
Incorrect detection counts: 0
Samples without 6 cameras: 0
Invalid confidence scores: 0
Invalid coordinates: 0

FINAL STATUS: PASS
```

This confirms that the extracted evidence passed the implemented structural validation checks. It does not establish that every detection is correct.

## 10. Role in the EVI-VLA Pipeline

This module provides structured 3D object evidence for the broader EVI-VLA system.

The extracted evidence will be used in subsequent development stages:

1. **Evidence Fusion:** Combine compatible evidence from different models and sources.
2. **Consistency Checking:** Identify agreement, disagreement, and missing information across evidence sources.
3. **Uncertainty Estimation:** Evaluate prediction reliability using calibration and uncertainty metrics.
4. **Sensor Reliability:** Study the effects of camera and LiDAR degradation on model performance.
5. **System Integration:** Connect the structured evidence output with the other EVI-VLA modules.

Planned uncertainty metrics include Expected Calibration Error (ECE), Brier Score, Negative Log-Likelihood (NLL), reliability diagrams, and risk-coverage analysis.

Planned sensor degradation experiments include camera dropout, image blur, simulated fog, and LiDAR point reduction.

**Important:** nuScenes is an autonomous-driving dataset. Its object detections provide sensor and object-level evidence, not direct confirmation of an accident or other incident.

## 11. Current Status

| Component | Status |
|---|---|
| nuScenes-mini preparation | Completed |
| BEVFusion environment setup | Completed |
| Pretrained model execution | Completed |
| Validation evaluation | Completed |
| Evidence JSON generation | Completed |
| Evidence validation | Passed |
| Evidence Fusion Engine | Planned |
| Consistency checking | Planned |
| Uncertainty estimation | Planned |
| Sensor degradation experiments | Planned |

## 12. Experiment Files

The experiment produces the following main outputs:

| File | Description |
|---|---|
| `nuscenes_mini_predictions.pkl` | Raw BEVFusion prediction output |
| `evaluation_metrics.json` | Evaluation metrics |
| `bevfusion_evidence.json` | Structured evidence extracted from predictions |

Large datasets, checkpoints, and prediction files are stored separately in Google Drive to keep the GitHub repository lightweight.

The evaluation metrics and experiment documentation are maintained in this repository.

## 13. Conclusion

The initial BEVFusion experiment successfully established a camera-LiDAR 3D object detection pipeline using pretrained weights on nuScenes-mini.

The model achieved **57.38% mAP and 58.02% NDS** on the 81-sample validation split.

A total of **16,161 object detections** were extracted into structured JSON records, and the evidence file passed the implemented validation checks.

This establishes the foundation for the next stage of Student 3's work: evidence fusion, consistency analysis, uncertainty estimation, and sensor reliability experiments.

---

**Project:** EVI-VLA  
**Module:** BEVFusion – Evidence Extraction  
**Dataset:** nuScenes-mini  
**Role:** Student 3 – Evidence Fusion, Consistency & Uncertainty
