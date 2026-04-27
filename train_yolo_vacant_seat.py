from ultralytics import YOLO
import yaml
import os
import time

# -------------------------------
# Paths (adjust as per your dataset)
# -------------------------------
train_images = "data/train/images"
val_images = "data/val/images"

yaml_path = "vacant_seat.yaml"

# -------------------------------
# Create YAML configuration
# -------------------------------
data_config = {
    'train': train_images,
    'val': val_images,
    'nc': 2,  # classes: vacant, occupied
    'names': ['vacant', 'occupied']
}

with open(yaml_path, 'w') as f:
    yaml.dump(data_config, f)

print(f"[INFO] YAML config created at {yaml_path}")

# -------------------------------
# Initialize model
# -------------------------------
model = YOLO("yolov8n.pt")  # nano version (fastest)

# -------------------------------
# Train the model (optimized)
# -------------------------------
start_time = time.time()

model.train(
    data=yaml_path,
    epochs=20,          # reduced from 50 → faster
    batch=8,            # increased batch for speed (adjust if memory low)
    imgsz=512,          # smaller image → faster
    device="cpu",       # use CPU
    workers=2,          # fewer dataloading workers for CPU
    name="vacant_seat_fast",
    lr0=0.01,           # good balance for small dataset
    optimizer="Adam",   # faster convergence on CPU
    cos_lr=True,        # smoother learning curve
    patience=5,         # early stop if no improvement
    amp=False,          # disable AMP on CPU
    augment=True,       # use data augmentation
    verbose=True
)

end_time = time.time()
print(f"\n✅ Training complete in {(end_time - start_time)/60:.2f} minutes.")
print("[INFO] Weights saved in 'runs/train/vacant_seat_fast/weights/best.pt'")
