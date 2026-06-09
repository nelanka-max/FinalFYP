import os
import time

# Import main functions from our scripts
import split_dataset
import train_yolo
import train_resnet
import train_mobilenet
import train_shufflenet
import train_custom
import evaluate_models
import generate_report

def main():
    print("="*60)
    print("      BAG CLASSIFICATION PROJECT: FULL TRAINING PIPELINE")
    print("="*60)
    
    # Cleanup previous runs and results to ensure fresh training
    import shutil
    for path in [r"E:\Nelanka\runs", r"E:\Nelanka\results"]:
        if os.path.exists(path):
            print(f"Cleaning up old directory: {path}")
            shutil.rmtree(path)
            
    start_time = time.time()
    
    # Step 1: Split Dataset
    print("\n--- STEP 1: SPLITTING DATASET ---")
    split_dataset.main()
    
    # Step 2: Train YOLOv8
    print("\n--- STEP 2: TRAINING YOLOv8 (100 EPOCHS) ---")
    train_yolo_start = time.time()
    train_yolo.main()
    train_yolo_end = time.time()
    print(f"YOLOv8 Training Time: {(train_yolo_end - train_yolo_start) / 60:.2f} minutes")
    
    # Step 3: Train ResNet18
    print("\n--- STEP 3: TRAINING RESNET18 (100 EPOCHS) ---")
    train_resnet_start = time.time()
    train_resnet.main()
    train_resnet_end = time.time()
    print(f"ResNet18 Training Time: {(train_resnet_end - train_resnet_start) / 60:.2f} minutes")
    
    # Step 3b: Train MobileNetV3
    print("\n--- STEP 3B: TRAINING MOBILENETV3 (100 EPOCHS) ---")
    train_mobilenet_start = time.time()
    train_mobilenet.main()
    train_mobilenet_end = time.time()
    print(f"MobileNetV3 Training Time: {(train_mobilenet_end - train_mobilenet_start) / 60:.2f} minutes")
    
    # Step 3c: Train ShuffleNet V2
    print("\n--- STEP 3C: TRAINING SHUFFLENET V2 (100 EPOCHS) ---")
    train_shufflenet_start = time.time()
    train_shufflenet.main()
    train_shufflenet_end = time.time()
    print(f"ShuffleNet V2 Training Time: {(train_shufflenet_end - train_shufflenet_start) / 60:.2f} minutes")
    
    # Step 3d: Train CustomBagNet CNN
    print("\n--- STEP 3D: TRAINING CUSTOMBAGNET (100 EPOCHS) ---")
    train_custom_start = time.time()
    train_custom.main()
    train_custom_end = time.time()
    print(f"CustomBagNet Training Time: {(train_custom_end - train_custom_start) / 60:.2f} minutes")
    
    # Step 4: Evaluate Models & Generate Graphs
    print("\n--- STEP 4: EVALUATING MODELS & GENERATING GRAPHS ---")
    evaluate_models.main()
    
    # Step 5: Generate Final Academic Report Section
    print("\n--- STEP 5: GENERATING ACADEMIC REPORT ---")
    generate_report.main()
    
    end_time = time.time()
    print("\n" + "="*60)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {(end_time - start_time) / 60:.2f} minutes!")
    print("="*60)

if __name__ == "__main__":
    main()
