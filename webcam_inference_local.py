import os
import sys
import time
import threading
import torch
import torch.nn as nn
from torchvision import transforms, models
from flask import Flask, Response, jsonify, send_from_directory, request

# Try importing serial and list_ports for Arduino communication
try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

# Try importing OpenCV, with a helpful warning if missing
try:
    import cv2
except ImportError:
    print("=" * 60)
    print("Error: OpenCV (cv2) is not installed.")
    print("Please install OpenCV by running: pip install opencv-python")
    print("=" * 60)
    sys.exit(1)

# Try importing psutil for CPU temp monitoring
try:
    import psutil
except ImportError:
    psutil = None

# Try importing YOLO from ultralytics
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# Import CustomBagNet architecture definition
try:
    from train_custom import CustomBagNet
except ImportError:
    print("Warning: Could not find train_custom.py containing the CustomBagNet definition.")
    CustomBagNet = None


# Configure flask application
# Setting static_folder to 'dashboard' allows Flask to serve the static frontend site
app = Flask(__name__, static_folder='dashboard', static_url_path='')


# ==========================================================================
#                         GLOBAL STATE & DATA STRUCTURES
# ==========================================================================
state_lock = threading.Lock()

# Global inspection variables
latest_encoded_frame = None
last_esp32_heartbeat = 0.0
reset_flag = False
estop_reset_grace_until = 0.0  # Epoch timestamp - serial reader ignores ESTOPPED until this time

# Arduino Connection States
arduino_serial = None
arduino_port = None

telemetry_data = {
    "fps": 0.0,
    "latency": 0.0,
    "total_production": 0,
    "good_bags": 0,
    "damaged_bags": 0,
    "system_temp": 40.0,
    "last_prediction": "No Bags",
    "alert_active": False,
    "uptime": "00:00:00",
    "model_name": "yolov8",
    "esp32_online": False,
    "backend_online": True,
    "arduino_connected": False,
    "estop_active": False,
    "system_state": "NORMAL",
    "recent_inspections": []
}


# ==========================================================================
#                   ARDUINO SERIAL PORT ESTABLISHMENT
# ==========================================================================
def init_serial():
    global arduino_serial, arduino_port, telemetry_data
    if serial is None:
        print("[Arduino Error] 'pyserial' package is not installed. Serial communication disabled.")
        return False
        
    try:
        ports = list(serial.tools.list_ports.comports())
        # 1. Search for typical USB-to-Serial / ESP32 bridge chip descriptions
        esp_keywords = ["Arduino", "CH340", "USB Serial", "Genuino", "CP210", "Silicon Labs", "FTDI", "ESP32", "USB-SERIAL"]
        for p in ports:
            if any(kw.lower() in p.description.lower() for kw in esp_keywords):
                print(f"[Arduino] Found ESP32/microcontroller on {p.device} ({p.description})")
                try:
                    arduino_serial = serial.Serial(p.device, 115200, timeout=1)
                    arduino_port = p.device
                    telemetry_data["arduino_connected"] = True
                    return True
                except Exception as e:
                    print(f"[Arduino Error] Failed to open {p.device}: {e}")
                    
        # 2. Prioritized fallback: try COM7 first (user-specified), then scan COM1-COM15
        priority_ports = ["COM7", "COM6", "COM8", "COM5", "COM4", "COM9", "COM10",
                          "COM3", "COM11", "COM12", "COM13", "COM14", "COM15",
                          "COM1", "COM2"]
        for test_port in priority_ports:
            try:
                arduino_serial = serial.Serial(test_port, 115200, timeout=1)
                arduino_port = test_port
                telemetry_data["arduino_connected"] = True
                print(f"[Arduino] Connected to ESP32 on {test_port} (priority fallback)")
                return True
            except:
                pass
                
    except Exception as e:
        print(f"[Arduino Error] Scanning ports failed: {e}")
        
    print("[Arduino Warning] No physical microcontroller found. Running in SIMULATED mode.")
    return False


def send_arduino_command(cmd_str):
    global arduino_serial, telemetry_data
    
    # ESP32 code expects carriage return or newline to process inputs
    if not cmd_str.endswith('\n') and not cmd_str.endswith('\r'):
        cmd_str += '\n'
        
    if arduino_serial and arduino_serial.is_open:
        try:
            arduino_serial.write(cmd_str.encode('utf-8'))
            print(f"[Arduino] Transmitted command: '{cmd_str.strip()}'")
            return True
        except Exception as e:
            print(f"[Arduino Error] Failed to write command '{cmd_str.strip()}': {e}")
            arduino_serial = None
            telemetry_data["arduino_connected"] = False
    else:
        print(f"[Arduino Simulation] Writing command: '{cmd_str.strip()}' (Serial not connected)")
    return False


# ==========================================================================
#                   BACKGROUND SERIAL READER THREAD
# ==========================================================================
def serial_reader_thread():
    global arduino_serial, telemetry_data
    print("[Serial Reader] Thread running...")
    
    while True:
        try:
            if arduino_serial and arduino_serial.is_open:
                line_bytes = arduino_serial.readline()
                if line_bytes:
                    line = line_bytes.decode('utf-8', errors='ignore').strip()
                    if line:
                        # Print microcontroller stdout
                        print(f"[Arduino Board Out] {line}")
                        
                        # Parse safety state machines
                        if "STATUS:ESTOPPED" in line:
                            # Ignore ESTOPPED messages during grace period after admin reset
                            if time.time() > estop_reset_grace_until:
                                with state_lock:
                                    telemetry_data["estop_active"] = True
                                    telemetry_data["system_state"] = "ESTOPPED"
                            else:
                                print(f"[Serial Reader] Ignoring STATUS:ESTOPPED during reset grace period.")
                        elif "STATUS:AWAITING_RUN" in line:
                            with state_lock:
                                telemetry_data["estop_active"] = False
                                telemetry_data["system_state"] = "AWAITING_RUN"
                        elif "STATUS:NORMAL" in line:
                            with state_lock:
                                telemetry_data["estop_active"] = False
                                telemetry_data["system_state"] = "NORMAL"
            else:
                # If disconnected, check serial recovery periodically
                time.sleep(1.5)
        except Exception as e:
            print(f"[Serial Reader Error] Connection disrupted: {e}")
            with state_lock:
                telemetry_data["arduino_connected"] = False
                telemetry_data["estop_active"] = False
            time.sleep(2.0)
            
        time.sleep(0.05)


# ==========================================================================
#                     SYSTEM INFO & CPU TEMPERATURE
# ==========================================================================
def get_cpu_temp():
    if psutil is None:
        return 42.0
        
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for key in temps:
                if temps[key]:
                    return temps[key][0].current
    except AttributeError:
        pass
        
    # Windows/Fallback: Estimate temperature based on CPU load
    cpu_usage = psutil.cpu_percent()
    simulated_temp = 38.0 + (cpu_usage * 0.12) + (time.time() % 3.0)
    return simulated_temp


# ==========================================================================
#                       BACKGROUND INFERENCE LOOP
# ==========================================================================
def webcam_inference_thread():
    global latest_encoded_frame, telemetry_data, reset_flag
    
    # Model configuration
    model_type = 'custom'  # Choose: 'custom', 'resnet18', 'mobilenet', 'shufflenet', 'yolov8'
    class_names = ['Damaged Bags', 'Good Bags', 'No Bags']
    img_size = 224
    
    roi_w_pct = 0.5   # Focuses on the middle 50% of the camera width
    roi_h_pct = 0.85  # Focuses on the middle 85% of the camera height
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Locate weight paths
    weights_path = ""
    model = None
    yolo_model = None
    
    # Setup weights paths
    if model_type == 'custom':
        weights_path = r"E:\Nelanka\runs\custom_cls\best_custom.pth"
        if not os.path.exists(weights_path):
            weights_path = os.path.join(os.path.dirname(__file__), "runs", "custom_cls", "best_custom.pth")
        if not os.path.exists(weights_path) or CustomBagNet is None:
            print("Error loading CustomBagNet weights.")
            return
        model = CustomBagNet(num_classes=len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device).eval()
        
    elif model_type == 'resnet18':
        weights_path = r"E:\Nelanka\runs\resnet_cls\best_resnet18.pth"
        if not os.path.exists(weights_path):
            weights_path = os.path.join(os.path.dirname(__file__), "runs", "resnet_cls", "best_resnet18.pth")
        if not os.path.exists(weights_path):
            print("Error loading ResNet18 weights.")
            return
        try:
            model = models.resnet18(weights=None)
        except TypeError:
            model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device).eval()
        
    elif model_type == 'mobilenet':
        weights_path = r"E:\Nelanka\runs\mobilenet_cls\best_mobilenet.pth"
        if not os.path.exists(weights_path):
            weights_path = os.path.join(os.path.dirname(__file__), "runs", "mobilenet_cls", "best_mobilenet.pth")
        if not os.path.exists(weights_path):
            print("Error loading MobileNet weights.")
            return
        try:
            model = models.mobilenet_v3_small(weights=None)
        except TypeError:
            model = models.mobilenet_v3_small(pretrained=False)
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_ftrs, len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device).eval()
        
    elif model_type == 'shufflenet':
        weights_path = r"E:\Nelanka\runs\shufflenet_cls\best_shufflenet.pth"
        if not os.path.exists(weights_path):
            weights_path = os.path.join(os.path.dirname(__file__), "runs", "shufflenet_cls", "best_shufflenet.pth")
        if not os.path.exists(weights_path):
            print("Error loading ShuffleNet weights.")
            return
        try:
            model = models.shufflenet_v2_x1_0(weights=None)
        except TypeError:
            model = models.shufflenet_v2_x1_0(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model = model.to(device).eval()
        
    elif model_type == 'yolov8':
        if YOLO is None:
            print("Error: ultralytics package not installed.")
            return
        weights_path = r"E:\Nelanka\runs\yolov8_cls\weights\best.pt"
        if not os.path.exists(weights_path):
            weights_path = os.path.join(os.path.dirname(__file__), "runs", "yolov8_cls", "weights", "best.pt")
        if not os.path.exists(weights_path):
            print("Error: YOLOv8 classifier weights not found.")
            return
        yolo_model = YOLO(weights_path)
        
    print(f"[AI Server] Model {model_type.upper()} loaded successfully.")
    
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    is_simulating = False
    placeholder_img = None
    
    if cap.isOpened():
        # Verify that the webcam actually streams data (handles Windows virtual/locked cams)
        ret, frame = cap.read()
        if not ret:
            print("[AI Warning] Webcam device opened but failed to stream frames. Activating simulated video fallback...")
            is_simulating = True
            cap.release()
    else:
        is_simulating = True

    if is_simulating:
        print("[AI Warning] Webcam not found or not streaming. Activating simulated video fallback...")
        placeholder_path = os.path.join(os.path.dirname(__file__), "dashboard", "assets", "conveyor_belt.png")
        if os.path.exists(placeholder_path):
            placeholder_img = cv2.imread(placeholder_path)
        else:
            # Generate black placeholder frame
            import numpy as np
            placeholder_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder_img, "CONVEYOR SIMULATION", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
    # Hysteresis Counter States
    total_production = 0
    good_bags = 0
    damaged_bags = 0
    
    history_window = []
    window_size = 5
    bag_in_view = False
    bag_event_predictions = []
    
    start_time = time.time()
    prev_time = time.time()
    frame_counter = 0
    
    while True:
        # Check for remote reset trigger
        if reset_flag:
            total_production = 0
            good_bags = 0
            damaged_bags = 0
            history_window = []
            bag_in_view = False
            bag_event_predictions = []
            reset_flag = False
            print("[Sensor Reset] Telemetry count buffers cleared.")
            
        if is_simulating:
            # Simulate 30fps capture delay
            time.sleep(0.033)
            frame = placeholder_img.copy()
            height, width, _ = frame.shape
            
            # Animate simulated bags moving across the conveyor
            frame_counter += 1
            cycle_frames = 120
            active_frame = frame_counter % cycle_frames
            
            roi_w = int(width * roi_w_pct)
            roi_h = int(height * roi_h_pct)
            x1 = (width - roi_w) // 2
            y1 = (height - roi_h) // 2
            
            if 20 <= active_frame <= 85:
                # Bag event is active
                bag_id = frame_counter // cycle_frames
                simulated_is_damaged = (bag_id % 4 == 0) # 25% damaged rate in simulation
                
                # Animate transit progress
                progress = (active_frame - 20) / 65.0
                bag_w, bag_h = 110, 160
                bag_x = int(x1 + (roi_w - bag_w) * progress)
                bag_y = y1 + (roi_h - bag_h) // 2
                
                # Bounding box color
                color = (0, 0, 255) if simulated_is_damaged else (0, 255, 0)
                
                # Draw simulated conveyor bag
                cv2.rectangle(frame, (bag_x, bag_y), (bag_x + bag_w, bag_y + bag_h), (80, 80, 80), -1)
                cv2.rectangle(frame, (bag_x, bag_y), (bag_x + bag_w, bag_y + bag_h), color, 2)
                cv2.putText(frame, "BAG IN SCAN GATE", (bag_x + 5, bag_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                class_idx = 0 if simulated_is_damaged else 1
                confidence_val = 0.93 + (time.time() % 0.06)
            else:
                class_idx = 2  # No Bags
                confidence_val = 0.98 + (time.time() % 0.01)
                
            latency = 5.0 + (time.time() % 2.0)
            ret = True
        else:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
                
            height, width, _ = frame.shape
            
            roi_w = int(width * roi_w_pct)
            roi_h = int(height * roi_h_pct)
            x1 = (width - roi_w) // 2
            y1 = (height - roi_h) // 2
            
            roi_crop = frame[y1:y1+roi_h, x1:x1+roi_w]
            
            # Model inference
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
                    
            latency = (time.time() - start_inference) * 1000

        # Calculations for bounding boxes
        x2 = x1 + roi_w
        y2 = y1 + roi_h
        
        # Windows-based hysteresis counting
        history_window.append(class_idx)
        if len(history_window) > window_size:
            history_window.pop(0)
            
        majority_class = max(set(history_window), key=history_window.count)
        
        if majority_class in [0, 1]:
            if not bag_in_view:
                bag_in_view = True
                bag_event_predictions = []
                
            bag_event_predictions.append(class_idx)
        else:
            if bag_in_view:
                bag_in_view = False
                filtered_preds = [p for p in bag_event_predictions if p != 2]
                if filtered_preds:
                    final_prediction = max(set(filtered_preds), key=filtered_preds.count)
                    total_production += 1
                    status_str = "Good Bags" if final_prediction == 1 else "Damaged Bags"
                    
                    if final_prediction == 1:
                        good_bags += 1
                    elif final_prediction == 0:
                        damaged_bags += 1
                        send_arduino_command("d")
                        
                    # Safely log this event into the rolling recent inspections array
                    with state_lock:
                        recent_list = telemetry_data["recent_inspections"]
                        new_log = {
                            "id": total_production,
                            "time": time.strftime("%H:%M:%S"),
                            "status": status_str,
                            "confidence": float(conf_percentage)
                        }
                        recent_list.append(new_log)
                        if len(recent_list) > 8:
                            recent_list.pop(0)
                        telemetry_data["recent_inspections"] = recent_list
                        
                bag_event_predictions = []
                
        label = class_names[class_idx]
        conf_percentage = confidence_val * 100
        
        # Layout drawings
        text_color = (0, 255, 0) if label == 'Good Bags' else (0, 0, 255) if label == 'Damaged Bags' else (255, 255, 0)
        
        dark_background = frame.copy()
        cv2.rectangle(dark_background, (0, 0), (width, height), (0, 0, 0), -1)
        frame_display = cv2.addWeighted(dark_background, 0.55, frame, 0.45, 0)
        frame_display[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
        
        # Apply red tint if a damaged bag is currently in view
        if bag_in_view and class_idx == 0:
            red_tint = frame_display.copy()
            red_tint[:] = (0, 0, 255)  # Solid red color in BGR
            frame_display = cv2.addWeighted(red_tint, 0.3, frame_display, 0.7, 0)
            
        # Bounding boxes
        cv2.rectangle(frame_display, (x1, y1), (x2, y2), text_color, 2)
        cv2.putText(frame_display, f"[{model_type.upper()}] SCAN GATE", (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)
        
        if bag_in_view and class_idx == 0:
            cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(frame_display, "WARNING: DEFECT DETECTED", (x1 + 10, y2 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        # FPS Calculations
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 30.0
        prev_time = curr_time
        
        # Top HUD bar overlay
        cv2.rectangle(frame_display, (0, 0), (width, 45), (25, 25, 25), -1)
        hud_label = f"Inspection: {label} ({conf_percentage:.1f}%)"
        hud_perf = f"FPS: {fps:.1f} | Latency: {latency:.1f} ms"
        cv2.putText(frame_display, hud_label, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2, cv2.LINE_AA)
        cv2.putText(frame_display, hud_perf, (width - 230, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Resize visual overlay for dashboard client loading bandwidth
        scale_w = 480
        scale_h = int(height * (scale_w / width))
        frame_resized = cv2.resize(frame_display, (scale_w, scale_h))
        
        # Encode overlay to JPEG bytes
        _, buffer = cv2.imencode('.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 70])
        jpeg_bytes = buffer.tobytes()
        
        # Calculate uptime clock
        elapsed = int(curr_time - start_time)
        hours = elapsed // 3600
        minutes = (elapsed % 3600) // 60
        seconds = elapsed % 60
        uptime_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        
        # Update shared variables safely using Threading Lock
        with state_lock:
            latest_encoded_frame = jpeg_bytes
            
            telemetry_data["fps"] = float(fps)
            telemetry_data["latency"] = float(latency)
            telemetry_data["total_production"] = int(total_production)
            telemetry_data["good_bags"] = int(good_bags)
            telemetry_data["damaged_bags"] = int(damaged_bags)
            telemetry_data["system_temp"] = float(get_cpu_temp())
            telemetry_data["last_prediction"] = str(label)
            telemetry_data["alert_active"] = bool(bag_in_view and (class_idx == 0))
            telemetry_data["uptime"] = uptime_str
            telemetry_data["model_name"] = f"{model_type} classifier"
            telemetry_data["esp32_online"] = (curr_time - last_esp32_heartbeat) < 8.0


# ==========================================================================
#                          FLASK ROUTING HANDLERS
# ==========================================================================

@app.route('/')
def index():
    return send_from_directory('dashboard', 'index.html')

@app.route('/<path:path>')
def send_static(path):
    return send_from_directory('dashboard', path)

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            # Yield latest JPEG overlay frame in multipart standard
            if latest_encoded_frame is not None:
                generate_frame = latest_encoded_frame
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + generate_frame + b'\r\n')
            time.sleep(0.04)  # throttle visual client update frequency to ~25fps
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/telemetry')
def telemetry():
    with state_lock:
        return jsonify(telemetry_data)

@app.route('/api/esp32_heartbeat', methods=['GET', 'POST'])
def esp32_heartbeat():
    global last_esp32_heartbeat
    last_esp32_heartbeat = time.time()
    return jsonify({"status": "received", "timestamp": last_esp32_heartbeat})

@app.route('/api/control', methods=['GET', 'POST'])
def control_system():
    global reset_flag, telemetry_data
    cmd = request.args.get('cmd', '').lower()
    
    if cmd == 'start':
        send_arduino_command("R")
        return jsonify({"status": "started", "msg": "Sent Start command 'R' to Arduino."})
        
    elif cmd == 'stop':
        send_arduino_command("S")
        return jsonify({"status": "stopped", "msg": "Sent Stop command 'S' to Arduino."})
        
    elif cmd == 'reset' or cmd == 'reset_counters':
        # Send reset command to Arduino serial port
        send_arduino_command("reset")
        return jsonify({"status": "reset", "msg": "Sent reset command to Arduino."})
        
    elif cmd == 'reset_estop':
        passwd = request.args.get('pass', '')
        if passwd == '123456':
            send_arduino_command("reset")
            # Grant 5-second grace period so serial reader won't immediately re-lock from Arduino heartbeats
            global estop_reset_grace_until
            estop_reset_grace_until = time.time() + 5.0
            with state_lock:
                telemetry_data["estop_active"] = False
                telemetry_data["system_state"] = "AWAITING_RUN"
            return jsonify({"status": "reset_success", "msg": "E-STOP recovery command sent to Arduino."})
        else:
            return jsonify({"status": "denied", "msg": "INVALID ADMIN CODE. Reset rejected."}), 403
            
    # Simulation Triggers for UI evaluation without Arduino hardware
    elif cmd == 'trigger_estop':
        with state_lock:
            telemetry_data["estop_active"] = True
            telemetry_data["system_state"] = "ESTOPPED"
        return jsonify({"status": "estop_tripped", "msg": "Simulated emergency stop activated."})
        
    elif cmd == 'clear_estop_sim':
        with state_lock:
            telemetry_data["estop_active"] = False
            telemetry_data["system_state"] = "NORMAL"
        return jsonify({"status": "estop_cleared", "msg": "Simulated emergency stop cleared."})
        
    return jsonify({"status": "error", "msg": "Invalid control command."}), 400


# ==========================================================================
#                             SERVER STARTUP
# ==========================================================================
if __name__ == '__main__':
    # Initialize serial port connection to Arduino
    init_serial()
    
    # Start Serial Reader thread
    reader_thread = threading.Thread(target=serial_reader_thread, daemon=True)
    reader_thread.start()
    
    # Start AI processing thread in background as a daemon
    ai_thread = threading.Thread(target=webcam_inference_thread, daemon=True)
    ai_thread.start()
    
    print("=" * 60)
    print("      CONVEYOR INSPECTION SYSTEM - LOCAL SERVER STARTED")
    print("      Dashboard URL: http://localhost:5000")
    print("      Inference: running in background thread")
    print("      Press Ctrl+C to terminate.")
    print("=" * 60)
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\nStopping Local Inspection Server...")
        sys.exit(0)
