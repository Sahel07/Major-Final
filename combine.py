from ultralytics import YOLO
import torch
import cv2
import numpy as np

# ---------------- YOLO DETECTION ----------------
model = YOLO("yolov8n.pt")
results = model("images/test.jpeg")

img = cv2.imread("images/test.jpeg")

# ---------------- DEPTH ESTIMATION (MiDaS) ----------------
model_type = "MiDaS_small"

midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
transform = midas_transforms.small_transform

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
input_batch = transform(img_rgb)

with torch.no_grad():
    prediction = midas(input_batch)
    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=img_rgb.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

depth_map = prediction.cpu().numpy()

# ---------------- FOOD DATABASE ----------------
food_db = {
    "rice": {"density": 0.85, "calorie_per_gram": 1.3},
    "chicken": {"density": 1.1, "calorie_per_gram": 2.39},
    "pizza": {"density": 0.9, "calorie_per_gram": 2.66},
    "default": {"density": 0.8, "calorie_per_gram": 1.5}
}

# ---------------- GET YOLO RESULTS ----------------
boxes = results[0].boxes.xyxy.cpu().numpy()
classes = results[0].boxes.cls.cpu().numpy()
names = model.names

# ---------------- COMBINE YOLO + DEPTH ----------------
for box, cls in zip(boxes, classes):

    label = names[int(cls)]
    print("Detected object:", label)

    x1, y1, x2, y2 = map(int, box)

    # Crop depth region
    depth_region = depth_map[y1:y2, x1:x2]

    # Average depth
    avg_depth = np.mean(depth_region)

    # Bounding box area
    area = (x2 - x1) * (y2 - y1)

    # Estimated volume (relative)
    estimated_volume = area * avg_depth

    # Select food parameters
    if label in food_db:
        density = food_db[label]["density"]
        calorie_per_gram = food_db[label]["calorie_per_gram"]
    else:
        density = food_db["default"]["density"]
        calorie_per_gram = food_db["default"]["calorie_per_gram"]

    # Weight and calorie calculation
    estimated_weight = estimated_volume * density
    estimated_calories = estimated_weight * calorie_per_gram

    print("Average depth:", avg_depth)
    print("Bounding box area:", area)
    print("Estimated volume:", estimated_volume)
    print("Estimated weight:", estimated_weight)
    print("Estimated calories:", estimated_calories)
    print("-----------------------------------")

    # Draw detection box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

# ---------------- DISPLAY RESULT ----------------
display_img = cv2.resize(img, (900, 600))

cv2.imshow("Detection + Depth", display_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
