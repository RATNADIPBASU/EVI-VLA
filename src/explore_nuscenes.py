
from nuscenes.nuscenes import NuScenes

# Load nuScenes Mini
nusc = NuScenes(
    version="v1.0-mini",
    dataroot=r"D:\Evidence Fusion\datasets\nuscenes",
    verbose=True
)

print("\nDataset loaded successfully!")
print("Total scenes:", len(nusc.scene))

print("\nAvailable scenes:")
for i, scene in enumerate(nusc.scene):
    print(f"{i + 1}. {scene['name']}")

# Select the first sample
sample = nusc.sample[0]

print("\nFirst sample token:", sample["token"])
print("Available sensor channels:")
print(list(sample["data"].keys()))

# Visualize the first sample
print("\nOpening first driving sample...")

nusc.render_sample(sample["token"])

# Explore the first sample in detail

sample = nusc.sample[0]

print("\n========== FIRST SAMPLE ==========")

print("Sample token:", sample["token"])

print("\nSensors available in this sample:")

for sensor, token in sample["data"].items():
    data = nusc.get("sample_data", token)

    print("\nSensor:", sensor)
    print("File:", data["filename"])
    print("Timestamp:", data["timestamp"])

print("\nTotal annotations:", len(sample["anns"]))

# Understanding how sensor data is connected

sample = nusc.sample[0]

print("\n========== SENSOR CONNECTIONS ==========")

for channel, token in sample["data"].items():

    sensor_data = nusc.get("sample_data", token)

    print("\nSensor:", channel)
    print("File:", sensor_data["filename"])
    print("Timestamp:", sensor_data["timestamp"])
    print("Is key frame:", sensor_data["is_key_frame"])

    import os
import cv2

# Get the first sample's front camera data
sample = nusc.sample[0]
camera_token = sample["data"]["CAM_FRONT"]

# Get the camera record
camera_data = nusc.get("sample_data", camera_token)

# Build the complete image path
image_path = os.path.join(
    nusc.dataroot,
    camera_data["filename"]
)

# Load the image
image = cv2.imread(image_path)

# Display image information
print("\n========== CAMERA IMAGE ==========")
print("Image path:", image_path)
print("Image dimensions:", image.shape)
print("Image loaded:", image is not None)

# Display the image
cv2.imshow("nuScenes - Front Camera", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Get annotations for the first sample
sample = nusc.sample[0]

print("\n========== OBJECT ANNOTATIONS ==========")

for annotation_token in sample["anns"]:

    annotation = nusc.get(
        "sample_annotation",
        annotation_token
    )

    category = nusc.get(
        "category",
        annotation["category_token"]
    )

    print("\nObject:", category["name"])
    print("Position:", annotation["translation"])
    print("Size:", annotation["size"])
    print("Rotation:", annotation["rotation"])

    # Visualize annotations on the front camera

sample = nusc.sample[0]

print("\nRendering front camera with annotations...")

nusc.render_sample_data(
    sample["data"]["CAM_FRONT"]
)

# Play an entire driving scene

scene = nusc.scene[0]

print("Playing scene:", scene["name"])

nusc.render_scene(
    scene["token"],
    freq=5
)