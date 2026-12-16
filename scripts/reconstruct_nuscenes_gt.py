
import os
import pickle
import numpy as np

from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import mini_val
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.eval.detection.utils import category_to_detection_name

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_ROOT = r"D:\Evidence Fusion\datasets\nuscenes"

OUTPUT_DIR = (
    r"D:\Evidence Fusion\results\BEVFusion\portable_export"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "nuscenes_infos_val_radar.pkl"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Official nuScenes detection classes
CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]

print("Loading nuScenes-mini...")
nusc = NuScenes(
    version="v1.0-mini",
    dataroot=DATA_ROOT,
    verbose=False
)

# --------------------------------------------------
# SELECT OFFICIAL VALIDATION SCENES
# --------------------------------------------------

val_scene_names = set(mini_val)

val_scene_tokens = {
    scene["token"]
    for scene in nusc.scene
    if scene["name"] in val_scene_names
}

samples = [
    sample
    for sample in nusc.sample
    if sample["scene_token"] in val_scene_tokens
]

# Match chronological ordering
samples.sort(key=lambda x: x["timestamp"])

print("Validation scenes:", len(val_scene_tokens))
print("Validation samples:", len(samples))

if len(samples) != 81:
    raise RuntimeError(
        f"Expected 81 validation samples, found {len(samples)}"
    )

# --------------------------------------------------
# RECONSTRUCT GROUND-TRUTH BOXES
# --------------------------------------------------

infos = []

for index, sample in enumerate(samples):

    lidar_token = sample["data"]["LIDAR_TOP"]

    lidar_data = nusc.get("sample_data", lidar_token)

    ego_pose = nusc.get(
        "ego_pose",
        lidar_data["ego_pose_token"]
    )

    calibrated_sensor = nusc.get(
        "calibrated_sensor",
        lidar_data["calibrated_sensor_token"]
    )

    # Transform global coordinates into LIDAR_TOP coordinates
    global_to_ego = transform_matrix(
        ego_pose["translation"],
        Quaternion(ego_pose["rotation"]),
        inverse=True
    )

    ego_to_lidar = transform_matrix(
        calibrated_sensor["translation"],
        Quaternion(calibrated_sensor["rotation"]),
        inverse=True
    )

    global_to_lidar = ego_to_lidar @ global_to_ego

    boxes = []
    names = []
    velocities = []
    valid_flags = []

    for ann_token in sample["anns"]:

        ann = nusc.get(
            "sample_annotation",
            ann_token
        )

        detection_name = category_to_detection_name(
            ann["category_name"]
        )

        if detection_name not in CLASSES:
            continue

        box = nusc.get_box(ann_token)

        # Transform box centre and orientation into LiDAR coordinates
        box.translate(-np.array(ego_pose["translation"]))
        box.rotate(
            Quaternion(ego_pose["rotation"]).inverse
        )

        box.translate(
            -np.array(calibrated_sensor["translation"])
        )
        box.rotate(
            Quaternion(calibrated_sensor["rotation"]).inverse
        )

        x, y, z = box.center
        width, length, height = box.wlh
        yaw = box.orientation.yaw_pitch_roll[0]

        boxes.append([
            x, y, z,
            width, length, height,
            yaw
        ])

        names.append(detection_name)

        # Velocity transformed from global to LiDAR coordinates
        velocity = nusc.box_velocity(ann_token)

        if np.all(np.isfinite(velocity)):
            velocity_h = np.array([
                velocity[0], velocity[1], velocity[2], 0.0
            ])

            lidar_velocity = global_to_lidar @ velocity_h
            velocities.append(lidar_velocity[:2])
        else:
            velocities.append([0.0, 0.0])

        # Standard nuScenes detection validity: at least one LiDAR point
        valid_flags.append(
    (ann["num_lidar_pts"] + ann["num_radar_pts"]) > 0
)

    infos.append({
        "sample_token": sample["token"],
        "timestamp": sample["timestamp"],
        "scene_token": sample["scene_token"],
        "gt_boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 7),
        "gt_names": np.asarray(names),
        "gt_velocity": np.asarray(
            velocities, dtype=np.float32
        ).reshape(-1, 2),
        "valid_flag": np.asarray(valid_flags, dtype=bool),
    })

    if (index + 1) % 10 == 0 or index + 1 == len(samples):
        print(f"Processed {index + 1}/{len(samples)} samples")

# --------------------------------------------------
# SAVE
# --------------------------------------------------

output = {
    "infos": infos,
    "metadata": {
        "version": "v1.0-mini",
        "split": "mini_val",
        "classes": CLASSES,
        "coordinate_system": "LIDAR_TOP",
        "reconstructed_locally": True,
    }
}

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)

# --------------------------------------------------
# VERIFY
# --------------------------------------------------

with open(OUTPUT_FILE, "rb") as f:
    check = pickle.load(f)

print("\n========== RECONSTRUCTION COMPLETE ==========")
print("Output:", OUTPUT_FILE)
print("Samples:", len(check["infos"]))

total_objects = sum(
    len(info["gt_names"])
    for info in check["infos"]
)

valid_objects = sum(
    int(info["valid_flag"].sum())
    for info in check["infos"]
)

print("Total annotated objects:", total_objects)
print("Valid LiDAR objects:", valid_objects)
print("First sample token:", check["infos"][0]["sample_token"])
print("Last sample token:", check["infos"][-1]["sample_token"])
print("Ground-truth shape:", check["infos"][0]["gt_boxes"].shape)
print("==============================================")
