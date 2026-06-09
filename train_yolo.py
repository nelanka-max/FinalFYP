from ultralytics import YOLO
import os

def main():
    print("Starting YOLOv8n-cls training...")
    
    # Path to dataset (YOLOv8 classification format)
    data_dir = r"E:\Nelanka\data"
    
    # Check if dataset directory exists
    if not os.path.exists(data_dir):
        print(f"Error: Dataset directory {data_dir} does not exist. Please run split_dataset.py first.")
        return

    # Load YOLOv8n-cls pre-trained classifier
    # It will automatically download yolov8n-cls.pt from Ultralytics assets if not present
    model = YOLO("yolov8n-cls.pt")
    
    # Train the model
    print("Training YOLOv8 model for 100 epochs on CPU...")
    results = model.train(
        data=data_dir,
        epochs=100,
        imgsz=224,
        batch=16,
        device="cpu",
        workers=0,  # Recommended for CPU training on Windows to avoid multiprocessing overhead/issues
        seed=42,
        project=r"E:\Nelanka\runs",
        name="yolov8_cls",
        exist_ok=True,
        verbose=True
    )
    
    print("YOLOv8 training completed successfully!")
    print(f"Weights and logs are saved in: {os.path.abspath(r'E:\Nelanka\runs\yolov8_cls')}")

if __name__ == "__main__":
    main()
