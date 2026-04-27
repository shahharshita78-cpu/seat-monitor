from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Test on a single image
results = model.predict(
    source="SEAT-MONITOR/data/test/images/0001.jpg", 
    conf=0.5, 
    show=True
)
