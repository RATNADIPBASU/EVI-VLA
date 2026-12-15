"""Convert BEVFusion predictions into structured JSON evidence records."""
import argparse
import json
import os
import pickle
from datetime import datetime, timezone
import numpy as np

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer",
           "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]

def as_numpy(value):
    if hasattr(value, "tensor"):
        value = value.tensor
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)

def load_scene_lookup(metadata_dir):
    path = os.path.join(metadata_dir, "sample.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        samples = json.load(f)
    return {x["token"]: x.get("scene_token") for x in samples}

def relpath(path, data_root):
    return os.path.relpath(str(path), data_root) if path else None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--infos", required=True)
    p.add_argument("--metadata-dir", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    for path in (a.predictions, a.infos, a.metadata_dir, a.data_root):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with open(a.predictions, "rb") as f:
        predictions = pickle.load(f)
    with open(a.infos, "rb") as f:
        payload = pickle.load(f)
    infos = payload["infos"] if isinstance(payload, dict) else payload
    if len(predictions) != len(infos):
        raise ValueError(f"Predictions ({len(predictions)}) and infos ({len(infos)}) differ")

    scenes = load_scene_lookup(a.metadata_dir)
    records = []
    for pred, info in zip(predictions, infos):
        boxes = as_numpy(pred["boxes_3d"])
        scores = as_numpy(pred["scores_3d"]).reshape(-1)
        labels = as_numpy(pred["labels_3d"]).reshape(-1)
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError(f"Detection array mismatch for {info['token']}")
        if boxes.ndim != 2 or (len(boxes) and boxes.shape[1] < 9):
            raise ValueError(f"Expected 9D boxes; got {boxes.shape}")

        detections = []
        for box, score, label in zip(boxes, scores, labels):
            class_id = int(label)
            class_name = CLASSES[class_id] if 0 <= class_id < len(CLASSES) else f"unknown_{class_id}"
            detections.append({
                "class": class_name, "class_id": class_id, "confidence": float(score),
                "position_lidar": {"x": float(box[0]), "y": float(box[1]), "z": float(box[2])},
                "dimensions_lidar": {"dx": float(box[3]), "dy": float(box[4]), "dz": float(box[5])},
                "yaw_radians": float(box[6]),
                "velocity_lidar": {"vx": float(box[7]), "vy": float(box[8])}
            })

        ts = int(info.get("timestamp", 0))
        cameras = []
        for camera_id, cam in info.get("cams", {}).items():
            camera_path = cam.get("data_path")
            cameras.append({
                "camera_id": camera_id,
                "data_available": bool(camera_path),
                "data_path": relpath(camera_path, a.data_root),
                "sample_data_token": cam.get("sample_data_token")
            })
        lidar_path = info.get("lidar_path")
        records.append({
            "incident_id": None,
            "dataset": "nuScenes-mini",
            "scene_id": scenes.get(info["token"]),
            "sample_id": info["token"],
            "timestamp": datetime.fromtimestamp(ts / 1_000_000, tz=timezone.utc).isoformat(),
            "timestamp_unix_us": ts,
            "model": "BEVFusion",
            "model_role": "3D object detection",
            "fusion_input_modalities": ["camera", "lidar"],
            "sensors": {
                "lidar": {"channel": "LIDAR_TOP", "data_available": bool(lidar_path),
                          "data_path": relpath(lidar_path, a.data_root)},
                "cameras": cameras
            },
            "observation_type": "object_detections",
            "detection_count": len(detections),
            "detections": detections
        })

    output = os.path.abspath(a.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print("Samples:", len(records))
    print("Detections:", sum(x["detection_count"] for x in records))
    print("Saved:", output)

if __name__ == "__main__":
    main()
