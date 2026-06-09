import os
import time
import torch
import torch.nn as nn
from torchvision import transforms, models

# Try importing OpenCV, with a helpful warning if missing
try:
    import cv2
except ImportError:
    print("=" * 60)
    print("Error: OpenCV (cv2) is not installed.")
    print("Please install OpenCV by running: pip install opencv-python")
    print("=" * 60)
    import sys
    sys.exit(1)

# Try importing YOLO from ultralytics in case it is selected
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# Import CustomBagNet architecture definition
try:
    from train_custom import CustomBagNet
except ImportError:
    print("=" * 60)
    print("Error: Could not find train_custom.py containing the CustomBagNet definition.")
    print("Make sure this script is running from the directory containing train_custom.py.")
    print("=" * 60)
    import sys
    sys.exit(1)

def main():
    # ------------------ CONFIGURATION ------------------
    # Choose which model to use: 
    # 'custom'     -> Our CustomBagNet (~0.47M parameters, trained from scratch)
    # 'resnet18'   -> ResNet18 Baseline (~11.2M parameters, pre-trained on ImageNet)
    # 'mobilenet'  -> MobileNetV3-Small (~1.5M parameters, pre-trained on ImageNet)
    # 'shufflenet' -> ShuffleNet V2 (~2.3M parameters, pre-trained on ImageNet)
    # 'yolov8'     -> YOLOv8 Nano Classifier (~1.4M parameters)
    model_type = 'yolov8'  # CHANGE THIS to select between all 5 algorithms!
    
    class_names = ['Damaged Bags', 'Good Bags', 'No Bags']
    img_size = 224
    
    # --- REGION OF INTEREST (ROI) SETTINGS ---
    # Focus window size percentages (0.0 to 1.0)
    roi_w_pct = 0.5   # Focuses on the middle 50% of the camera width
    roi_h_pct = 0.85  # Focuses on the middle 85% of the camera height
    # --------------------------------------------------
    
    # Device Selection (Use GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=" * 60)
    print("   CUSTOM CONVEYOR BAG QUALITY INSPECTION: WEBCAM DEMO")
    print(f"   Model Selected: {model_type.upper()}")
    print(f"   Device: {device}")
    print("=" * 60)
    
    # Load the Selected Model
    model = None
    yolo_model = None
    
    if model_type == 'custom':
        weights_path = r"E:\Nelanka\runs\custom_cls\best_custom.pth"
        if not os.path.exists(weights_path):
            print(f"Error: Custom model weights not found at {weights_path}.")
            print("Please train the model first by running train_all.py.")
            return
        print("Loading CustomBagNet model...")
        model = CustomBagNet(num_classes=len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device)
        model.eval()
        
    elif model_type == 'resnet18':
        weights_path = r"E:\Nelanka\runs\resnet_cls\best_resnet18.pth"
        if not os.path.exists(weights_path):
            print(f"Error: ResNet18 model weights not found at {weights_path}.")
            print("Please train the model first by running train_all.py.")
            return
        print("Loading ResNet18 model...")
        try:
            model = models.resnet18(weights=None)
        except TypeError:
            model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device)
        model.eval()
        
    elif model_type == 'mobilenet':
        weights_path = r"E:\Nelanka\runs\mobilenet_cls\best_mobilenet.pth"
        if not os.path.exists(weights_path):
            print(f"Error: MobileNetV3 model weights not found at {weights_path}.")
            print("Please train the model first by running train_all.py.")
            return
        print("Loading MobileNetV3-Small model...")
        try:
            model = models.mobilenet_v3_small(weights=None)
        except TypeError:
            model = models.mobilenet_v3_small(pretrained=False)
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_ftrs, len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device)
        model.eval()
        
    elif model_type == 'shufflenet':
        weights_path = r"E:\Nelanka\runs\shufflenet_cls\best_shufflenet.pth"
        if not os.path.exists(weights_path):
            print(f"Error: ShuffleNet V2 model weights not found at {weights_path}.")
            print("Please train the model first by running train_all.py.")
            return
        print("Loading ShuffleNet V2 model...")
        try:
            model = models.shufflenet_v2_x1_0(weights=None)
        except TypeError:
            model = models.shufflenet_v2_x1_0(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device)
        model.eval()
        
    elif model_type == 'yolov8':
        if YOLO is None:
            print("Error: ultralytics package is not installed. Please run: pip install ultralytics")
            return
        weights_path = r"E:\Nelanka\runs\yolov8_cls\weights\best.pt"
        if not os.path.exists(weights_path):
            print(f"Error: YOLOv8 model weights not found at {weights_path}.")
            print("Please train the model first by running train_all.py.")
            return
        print("Loading YOLOv8 model...")
        yolo_model = YOLO(weights_path)
        
    else:
        print(f"Error: Invalid model_type '{model_type}'. Choose 'custom', 'resnet18', 'mobilenet', 'shufflenet', or 'yolov8'.")
        return
        
    print("Model loaded successfully!")
    
    # Image Preprocessing Transforms (for PyTorch models)
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Open Web Camera
    print("\nInitializing webcam... Press 'q' to quit.")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return
        
    prev_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture image from camera.")
            break
            
        height, width, _ = frame.shape
        
        # Calculate ROI coordinates
        roi_w = int(width * roi_w_pct)
        roi_h = int(height * roi_h_pct)
        x1 = (width - roi_w) // 2
        y1 = (height - roi_h) // 2
        x2 = x1 + roi_w
        y2 = y1 + roi_h
        
        # Crop ROI
        roi_crop = frame[y1:y2, x1:x2]
        
        # Run inference based on model selection
        start_inference = time.time()
        
        if model_type == 'yolov8':
            res = yolo_model(roi_crop, verbose=False)[0]
            probs = res.probs.data.cpu().numpy()
            class_idx = int(probs.argmax())
            confidence_val = float(probs[class_idx])
            
        else:
            rgb_roi = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(rgb_roi)
            input_batch = input_tensor.unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(input_batch)
                probabilities = torch.softmax(outputs, dim=1)[0]
                confidence, predicted_idx = torch.max(probabilities, dim=0)
                class_idx = predicted_idx.item()
                confidence_val = confidence.item()
                
        latency = (time.time() - start_inference) * 1000  # Convert to milliseconds
        
        # Extract prediction details
        label = class_names[class_idx]
        conf_percentage = confidence_val * 100
        
        # Set status color: Good = Green, Damaged = Red, No Bags = Cyan
        if label == 'Good Bags':
            text_color = (0, 255, 0)
        elif label == 'Damaged Bags':
            text_color = (0, 0, 255)
        else:
            text_color = (255, 255, 0)
            
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0.0
        prev_time = curr_time
        
        # Highlight focus area and darken surrounding background
        dark_background = frame.copy()
        cv2.rectangle(dark_background, (0, 0), (width, height), (0, 0, 0), -1)
        alpha = 0.4
        frame_display = cv2.addWeighted(dark_background, 1 - alpha, frame, alpha, 0)
        frame_display[y1:y2, x1:x2] = roi_crop
        
        # Draw ROI boundary box
        cv2.rectangle(frame_display, (x1, y1), (x2, y2), text_color, 2)
        cv2.putText(frame_display, f"[{model_type.upper()}] ROI: {label}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
        
        # Overlay top bar
        cv2.rectangle(frame_display, (0, 0), (width, 50), (40, 40, 40), -1)
        
        # Write prediction & camera metrics text
        status_text = f"Inspection: {label} ({conf_percentage:.1f}%)"
        info_text = f"FPS: {fps:.1f} | Latency: {latency:.1f} ms"
        
        cv2.putText(frame_display, status_text, (15, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)
        cv2.putText(frame_display, info_text, (width - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Display the live window
        cv2.imshow('CustomBagNet - Conveyor Live Quality Control', frame_display)
        
        # Press 'q' key to stop the feed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam inference session closed.")

if __name__ == "__main__":
    main()
