# BEVFusion pipeline scripts

These utilities wrap the official BEVFusion implementation and post-process its
outputs. They do not duplicate or vendor the upstream model.

## Scripts
- `prepare_nuscenes.py`: generate nuScenes info files with the official converter.
- `run_inference.py`: call the official BEVFusion test entry point and save predictions.
- `evaluate_model.py`: run the official nuScenes bounding-box evaluation.
- `extract_evidence.py`: convert prediction pickle records into structured JSON.

## Environment
Use the isolated Python 3.8 environment documented in
`results/BEVFusion/README.md`. Run commands from the EVI-VLA repository root.

## Example: prepare dataset metadata

```bash
/content/envs/bevfusion/bin/python src/bevfusion/prepare_nuscenes.py \
  --bevfusion-root /content/EVI-VLA/third_party/bevfusion \
  --data-root /content/nuscenes --version v1.0-mini
```

## Example: run inference

```bash
/content/envs/bevfusion/bin/python src/bevfusion/run_inference.py \
  --bevfusion-root /content/EVI-VLA/third_party/bevfusion \
  --config configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
  --checkpoint /content/EVI-VLA/third_party/bevfusion/pretrained/bevfusion-det.pth \
  --output /content/drive/MyDrive/EVI-VLA/results/BEVFusion/nuscenes_mini_predictions.pkl
```

## Example: extract evidence

```bash
/content/envs/bevfusion/bin/python src/bevfusion/extract_evidence.py \
  --predictions /content/drive/MyDrive/EVI-VLA/results/BEVFusion/nuscenes_mini_predictions.pkl \
  --infos /content/nuscenes/nuscenes_infos_val.pkl \
  --metadata-dir /content/nuscenes/v1.0-mini \
  --data-root /content/nuscenes \
  --output /content/drive/MyDrive/EVI-VLA/results/BEVFusion/bevfusion_evidence.json
```

## Notes
- Keep datasets and checkpoints outside Git.
- Keep prediction pickles and full evidence JSON in Drive or artifact storage.
- Predictions and info records must correspond to the same split and ordering.
- A fused BEVFusion detection is not an independent prediction from each camera.
- The experiment used a local depth-transform compatibility adjustment. Reapply
  and document that adjustment in the upstream checkout when reproducing the run.
