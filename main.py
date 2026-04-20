from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Run detection
results = model("images/test.jpeg")

# Show result manually
img = results[0].plot()
cv2.imshow("Detection", img)

# WAIT until key press
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Detection completed")
