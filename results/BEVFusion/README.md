# BEVFusion — nuScenes-mini Experiment

## Overview
This experiment evaluates a pretrained BEVFusion 3D object detection model
using camera and LiDAR data from the nuScenes-mini dataset.

## Dataset
- Dataset: nuScenes-mini
- Validation samples: 81
- Input modalities: Camera + LiDAR

## Model
- Model: Pretrained BEVFusion
- Task: 3D object detection
- Radar and map inputs: Disabled

## Evaluation Results

| Metric | Result |
|---|---:|
| mAP | 57.38% |
| NDS | 58.02% |
| mATE | 0.4034 |
| mASE | 0.4466 |
| mAOE | 0.4641 |
| mAVE | 0.4261 |
| mAAE | 0.3267 |

## Important Notes
- Results are from the 81-sample nuScenes-mini validation split.
- These results are a baseline, not full nuScenes validation results.
- The model uses pretrained weights; it was not trained from scratch.
- The depth transformation configuration was modified to disable
  additional depth features for input-channel compatibility.
- The experiment used an isolated Python 3.8 environment in Google Colab.

## Outputs
- `evaluation_metrics.json`: Evaluation metrics.
- `nuscenes_mini_predictions.pkl`: Raw model predictions (stored in Google Drive).
- `bevfusion_evidence.json`: Structured detection evidence (stored in Google Drive).
