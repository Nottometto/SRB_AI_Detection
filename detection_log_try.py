import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import os
import numpy as np
import cv2
import time
import hailo
import json
import paramiko
import paho.mqtt.client as mqtt
from hailo_rpi_common import (
    get_caps_from_pad,
    get_numpy_from_buffer,
    app_callback_class,
    SOURCE_PIPELINE,
    INFERENCE_PIPELINE,
    USER_CALLBACK_PIPELINE,
    DISPLAY_PIPELINE,
    GStreamerApp,
    dummy_callback,
    disable_qos,
)
from torchvision import transforms
from PIL import Image
import onnxruntime
from scipy.special import softmax
import threading
import queue
import sys
import traceback

# -----------------------------------------------------------------------------------------------
# Helper function to load labels (previously in detection_pipeline.py, now static)
# -----------------------------------------------------------------------------------------------
def load_labels(labels_path):
    if labels_path.endswith('.json'):
        # Directly load JSON labels
        with open(labels_path, 'r') as f:
            labels_data = json.load(f)
    elif labels_path.endswith('.txt'):
        # Example: If a .txt is used, convert it to JSON or handle accordingly
        with open('labels.json', 'r') as f:
            config = json.load(f)
            labels = config['labels']
        labels_data = {"labels": labels}
        temp_json_path = labels_path.replace('.txt', '_temp.json')
        with open(temp_json_path, 'w') as f:
            json.dump(labels_data, f, indent=4)
        labels_path = temp_json_path
    else:
        raise ValueError("Unsupported label file format. Use .json or .txt.")
    return labels_path

def handle_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
        
    error_log = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    print(f"[UNHANDLED ERROR]\n{error_log}")
    
    mqtt_client.publish("srb/log", error_log)
  
sys.excepthook = handle_exception

# -----------------------------------------------------------------------------------------------
# Derived GStreamer Application Class (Static configuration)
# -----------------------------------------------------------------------------------------------
class GStreamerDetectionApp(GStreamerApp):
    def __init__(self, app_callback, user_data):
        # Instead of parsing arguments, set everything statically here.
        # Static configuration:
        self.hef_path = "resources/yolov8s.hef"  # Replace with your actual HEF path
        self.labels_file = "resources/labels.json"  # Replace with your actual labels JSON
        # For simplicity, we assume these exist and are correct

        super().__init__(user_data)
        self.batch_size = 1
        self.network_format = "RGB"
        nms_score_threshold = 0.55
        nms_iou_threshold = 0.1

        self.post_process_so = os.path.join(self.current_path, './resources/libpostprocess.so')

        # Load labels (static)
        self.labels_path = load_labels(self.labels_file)

        self.app_callback = app_callback

        self.thresholds_str = (
            f"nms-score-threshold={nms_score_threshold} "
            f"nms-iou-threshold={nms_iou_threshold} "
            f"output-format-type=HAILO_FORMAT_TYPE_FLOAT32"
        )

        self.create_pipeline()
        self.start_heartbeat()
        
    def start_heartbeat(self):
        def heartbeat_loop():
            while True:
                if not self.pipeline_paused:
                    try:
                        self.mqtt_client.publish("srb/status", "alive")
                    except Exception as e:
                        print(f"[HEARTBEAT ERROR] {e}")
                time.sleep(10)
        threading.Thread(target=heartbeat_loop, daemon=True).start()
        

    def get_pipeline_string(self):
        source_pipeline = SOURCE_PIPELINE(video_source="rpi")
        detection_pipeline = INFERENCE_PIPELINE(
            hef_path=self.hef_path,
            post_process_so=self.post_process_so,
            batch_size=self.batch_size,
            config_json=self.labels_path,
            additional_params=self.thresholds_str)
        user_callback_pipeline = USER_CALLBACK_PIPELINE()
        display_pipeline = DISPLAY_PIPELINE()
        pipeline_string = (
            f'{source_pipeline} '
            f'{detection_pipeline} ! '
            f'{user_callback_pipeline} ! '
            f'{display_pipeline}'
        )
        print(pipeline_string)
        return pipeline_string

# -----------------------------------------------------------------------------------------------
# User-defined class to be used in the callback function
# -----------------------------------------------------------------------------------------------
class user_app_callback_class(app_callback_class):
    def __init__(self):
        super().__init__()
        self.last_sleep_command = False
        self.last_resume_command = True

        self.detection_history = []
        self.frame_count = 0
        self.last_detection_time = time.time()
        self.last_bin_time = time.time()
        self.timeout_seconds = 600  # Timeout duration in seconds
        self.binFlagTime = 20
        self.pipeline_paused = False
        self.app = None
        self.constantDetTime = 1.5
        self.already_published = False
        self.detection_start_time = None
        self.inductiveSensor = False
        self.binStatus = False
        
        # -----------------Multi-Detect--------------------#
        self.multi_queue = []
        self.multi_results = {}
        self.multi_index = 0
        self.multi_mode = False
        self.multi_active = False

        # MQTT Settings - static
        mqtt_username = "raspberrypi"
        mqtt_password = "ProjectCEN2M24378"
        mqtt_host = "21be7b7891f540b79302d07822b51558.s1.eu.hivemq.cloud"
        mqtt_port = 8883
        mqtt_ca_cert = "./resources/isrgrootx1.pem"

        # Initialize MQTT client
        self.mqtt_client = mqtt.Client()
        self.mqtt_client.on_disconnect = self.on_disconnect
        self.mqtt_client.on_connect = self.on_connect
        self.mqtt_client.on_message = self.on_message

        try:
            self.mqtt_client.username_pw_set(mqtt_username, mqtt_password)
            self.mqtt_client.tls_set(ca_certs=mqtt_ca_cert)
            self.mqtt_client.connect(mqtt_host, mqtt_port, keepalive=60)
            self.mqtt_client.loop_start()
        except Exception as e:
            print(f"Failed to connect to MQTT broker: {e}")

        # Load the classification models as ONNX
        # Static paths to the models
        self.session1 = self.load_onnx_model("./resources/ResNeXt-50.onnx")
        self.session2 = self.load_onnx_model("./resources/MobileNetV2.14.onnx")
        self.session3 = self.load_onnx_model("./resources/Vit-Tiny.onnx")
        self.session4 = self.load_onnx_model("./resources/EfficientNet-B0.onnx")

        # Class names for classification
        self.class_names = ["cardboard", "ewaste", "metal", "paper", "plastic"]

        # Preprocessing transform
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        # Initialize classification queue and worker thread
        self.classification_queue = queue.Queue()
        self.classification_thread = threading.Thread(target=self.classification_worker, daemon=True)
        self.classification_thread.start()

        # To store the latest classification result
        self.latest_classification_result = None
        self.result_lock = threading.Lock()
        
    def check_and_resume(self):
        if self.pipeline_paused:
            print("[RESUME] Restarting pipeline and reloading ONNX sessions...")
            if self.app:
                self.app.resume_pipeline()
            self.session1 = self.load_onnx_model("./resources/ResNeXt-50.onnx")
            self.session2 = self.load_onnx_model("./resources/MobileNetV2.14.onnx")
            self.session3 = self.load_onnx_model("./resources/Vit-Tiny.onnx")
            self.session4 = self.load_onnx_model("./resources/EfficientNet-B0.onnx")
            self.pipeline_paused = False
            self.last_resume_command = True
            self.last_sleep_command = False
            
    def check_and_shutdown(self):
        if self.app and not self.pipeline_paused:
            print("[SLEEP] Stopping pipeline and unloading ONNX sessions...")
            self.app.stop_pipeline()
            self.pipeline_paused = True
            self.session1 = None
            self.session2 = None
            self.session3 = None
            self.session4 = None
            self.last_sleep_command = True
            self.last_resume_command = False

    def load_onnx_model(self, model_path):
        session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        return session

    def preprocess_image_for_classification(self, image):
        tensor = self.preprocess(image)
        input_numpy = tensor.unsqueeze(0).numpy()
        return input_numpy

    def run_onnx_inference(self, session, input_numpy):
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: input_numpy})
        return outputs[0]
    

    def classify_cropped_frame(self, cropped_frame):
        if cropped_frame is not None:
            cropped_image = Image.fromarray(cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB))
            input_numpy = self.preprocess_image_for_classification(cropped_image)

            # Model 1
            output1 = self.run_onnx_inference(self.session1, input_numpy)
            probabilities1 = softmax(output1[0])
            confidence1 = np.max(probabilities1)
            predicted_class1 = np.argmax(probabilities1)
            label1 = self.class_names[predicted_class1]
            confidence_dict1 = {self.class_names[i]: probabilities1[i] for i in range(len(self.class_names))}

            # Model 2
            output2 = self.run_onnx_inference(self.session2, input_numpy)
            probabilities2 = softmax(output2[0])
            confidence2 = np.max(probabilities2)
            predicted_class2 = np.argmax(probabilities2)
            label2 = self.class_names[predicted_class2]
            confidence_dict2 = {self.class_names[i]: probabilities2[i] for i in range(len(self.class_names))}

            # Model 3
            output3 = self.run_onnx_inference(self.session3, input_numpy)
            probabilities3 = softmax(output3[0])
            confidence3 = np.max(probabilities3)
            predicted_class3 = np.argmax(probabilities3)
            label3 = self.class_names[predicted_class3]
            confidence_dict3 = {self.class_names[i]: probabilities3[i] for i in range(len(self.class_names))}

            # Model 4
            output4 = self.run_onnx_inference(self.session4, input_numpy)
            probabilities4 = softmax(output4[0])
            confidence4 = np.max(probabilities4)
            predicted_class4 = np.argmax(probabilities4)
            label4 = self.class_names[predicted_class4]
            confidence_dict4 = {self.class_names[i]: probabilities4[i] for i in range(len(self.class_names))}

            return {
                "model1": {
                    "label": label1,
                    "confidence": float(confidence1),
                    "all_confidences": {k: float(v) for k, v in confidence_dict1.items()},
                },
                "model2": {
                    "label": label2,
                    "confidence": float(confidence2),
                    "all_confidences": {k: float(v) for k, v in confidence_dict2.items()},
                },
                "model3": {
                    "label": label3,
                    "confidence": float(confidence3),
                    "all_confidences": {k: float(v) for k, v in confidence_dict3.items()},
                },
                "model4": {
                    "label": label4,
                    "confidence": float(confidence4),
                    "all_confidences": {k: float(v) for k, v in confidence_dict4.items()},
                }
            }

        return {"model1": None, "model2": None, "model3": None, "model4": None}

    def send_next_multi_command(self):
        if self.multi_index < len(self.multi_queue):
            material = self.multi_queue[self.multi_index]
            topic = f"srb/{material}/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78"
            message = {"command": "multi-detect"}
            self.mqtt_client.publish(topic, json.dumps(message))
            print(f"[Multi] Sent multi-detect to {topic}")
        else:
            print("[Multi] Multi-detect complete. Results:")
            for mat, val in self.multi_results.items():
                print(f" - {mat}: {val}")
            self.multi_mode = False
            self.multi_active = False
            self.binStatus = True

    def attach_app(self, app):
        self.app = app

    def on_disconnect(self, client, userdata, rc):
        print("MQTT disconnected. Attempting to reconnect...")
        while True:
            try:
                client.reconnect()
                print("MQTT reconnected.")
                break
            except Exception as e:
                print(f"Reconnect failed: {e}")
                time.sleep(5)

    def on_connect(self, client, userdata, flags, rc):
        print("MQTT connected with result code: " + str(rc))
        self.mqtt_client.subscribe("pipeline/control")
        self.mqtt_client.subscribe("srb/#")

    def on_message(self, client, userdata, msg):
        if msg.topic == "pipeline/control":
            payload = msg.payload.decode()
            if payload == "sleep" and not self.last_sleep_command:
                self.check_and_shutdown()
            elif payload == "resume" and not self.last_resume_command:
                self.check_and_resume()
        elif msg.topic == "pipeline/control" and msg.payload.decode() == "0":
            self.inductiveSensor=True
        elif msg.topic == "pipeline/control" and msg.payload.decode() == "1":
            self.inductiveSensor=False
        elif msg.topic.startswith("srb/") and msg.payload.decode() == "{'command': 'closedetection'}":
            self.binStatus=False
        elif msg.topic.startswith("srb/") and msg.payload.decode() == "{'command': 'stopdetection'}":
            self.binStatus = False
            if self.multi_active:
                print("[Multi] Force-stop detected. Ending multi-detect early.")
                self.multi_active = False
                self.multi_mode = False
                self.multi_queue = []
                self.multi_results = {}
                self.multi_index = 0

        elif msg.topic.startswith("srb/total/") and self.multi_active:
            try:
                print(f"[Multi] Received from {msg.topic}: {msg.payload.decode()}")
                data = json.loads(msg.payload.decode())
                weight = float(data["value"])

                if self.multi_index < len(self.multi_queue):
                    material = self.multi_queue[self.multi_index]
                    self.multi_results[material] = weight
                    self.multi_index += 1

                    if self.multi_index < len(self.multi_queue):
                        self.send_next_multi_command()
                    else:
                        print("[Multi] Multi-detect complete. Results:")
                        total_weight = 0.0
                        for mat, val in self.multi_results.items():
                            print(f" - {mat}: {val}")
                            total_weight += val
                        print(f"[Multi] Total weight: {total_weight:.2f}g")
                        
                        ##-----------------Publish to Paper-------------##
                        paper_topic = "srb/paper/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78"
                        paper_payload = json.dumps({"value": total_weight})
                        result = self.client.publish(paper_topic, paper_payload)
                        print(f"[Multi] Published to {paper_topic}: {paper_payload} -> {'Success' if result else 'Failed'}")
                        


                        self.multi_mode = False
                        self.multi_active = False
                        self.binStatus = True

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"[Multi] Error parsing total message: {e}")
                
        elif msg.topic.startswith("srb/") and msg.payload.decode() == "{'command': 'off'}":
            os.system("sudo shutdown now")
            


    def update_detection_history(self, detection_label):
        self.frame_count += 1
        if detection_label != "No Detection":
            self.last_detection_time = time.time()
        if not self.detection_history or self.detection_history[-1]["label"] != detection_label:
            self.detection_history = [{"label": detection_label, "count": 1}]
            self.detection_start_time = time.time() if detection_label != "No Detection" else None
            self.already_published = False
        else:
            self.detection_history[-1]["count"] += 1

    def is_detection_consistent(self, constantDetTime):
        if self.detection_start_time and time.time() - self.detection_start_time >= constantDetTime:
            return True
        return False
        
    def reset_binflag(self):
        if time.time() - self.last_bin_time >= self.binFlagTime:
            self.binStatus=False

    def check_and_shutdown(self):
        if self.app and not self.pipeline_paused:
            self.app.stop_pipeline()
            self.pipeline_paused = True
    
    def upload_via_scp(self, image, file_name, remote_host, remote_user, remote_password, remote_path):
        temp_file_path = f"./tmp/{file_name}"
        if image is None or not isinstance(image, np.ndarray):
            print("Error: The image is invalid or not a numpy array.")
            return
        success = cv2.imwrite(temp_file_path, image)
        if not success:
            print(f"Error: Failed to write the image to '{temp_file_path}'.")
            return

        if not os.path.exists(temp_file_path):
            print(f"Error: Temporary file '{temp_file_path}' was not created.")
            return

        try:
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(remote_host, username=remote_user, password=remote_password)
            sftp = ssh.open_sftp()
            remote_file_path = os.path.join(remote_path, file_name)
            print(f"Uploading '{temp_file_path}' to '{remote_host}:{remote_file_path}'")
            sftp.put(temp_file_path, remote_file_path)
            print(f"File '{file_name}' uploaded successfully to {remote_host}:{remote_file_path}")
            sftp.close()
            ssh.close()
            os.remove(temp_file_path)
        except Exception as e:
            print(f"SCP upload failed: {e}")

    def update_detection_message(self, overlay_name, text):
        if self.app:
            self.app.update_text_message(overlay_name, text)
            
    def clear_text(self, overlay_name):
        if self.app:
            self.app.clear_text(overlay_name)

    def enqueue_classification(self, cropped_frame):
        self.classification_queue.put(cropped_frame)

    def classification_worker(self):
        while True:
            cropped_frame = self.classification_queue.get()
            if cropped_frame is None:
                break  # Sentinel to stop the thread
            classification_results = self.classify_cropped_frame(cropped_frame)
            with self.result_lock:
                self.latest_classification_result = classification_results
            self.classification_queue.task_done()

    def get_latest_classification_result(self):
        with self.result_lock:
            return self.latest_classification_result

# -----------------------------------------------------------------------------------------------
# User-defined callback function
# -----------------------------------------------------------------------------------------------
def app_callback(pad, info, user_data):
    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    user_data.increment()
    format, width, height = get_caps_from_pad(pad)
    frame = get_numpy_from_buffer(buffer, format, width, height)

    roi = hailo.get_roi_from_buffer(buffer)
    detections = roi.get_objects_typed(hailo.HAILO_DETECTION)


    #DETECTION AND CLASSIFICATION BLOCK
    #============================================================================================
    if len(detections) == 0:
        detection_label = "No Detection"
        user_data.clear_text("overlay_warning")


    elif len(detections) > 1:
        if user_data.is_detection_consistent(user_data.constantDetTime):
            detection_label=""
            global classifications
            global class_list
            global ewaste_condition
            global metal_condition
            global paper_condition
            global plastic_condition
            classifications=""
            class_list=[]
            ewaste_condition = metal_condition = paper_condition = plastic_condition = False
            
            for i, item in enumerate(detections):
                item_label = str(item.get_label())
                #detection_label += (item.get_label() + " |")

                if item_label == "Unknown":
                    item.set_bbox(hailo.HailoBBox(xmin=0.0, ymin=0.0, width=0.0, height=0.0))

                user_data.clear_text("overlay_warning")

                user_data.update_detection_history(item_label)
                user_data.reset_binflag()

                if user_data.is_detection_consistent(user_data.constantDetTime):
                    if not user_data.already_published:
                        if item_label != "Unknown":
                            print(f"\n\nABOUT TO DRAW BOUND, STATUS: {user_data.binStatus}")
                            print("\n" + f"\033[1mConsistent detection for {user_data.constantDetTime} seconds\033[0m")

                            if frame is not None:
                                print(f"DRAWING BOUNDING BOX ")
                                bbox = detections[i].get_bbox()
                                x1_norm = bbox.xmin()
                                y1_norm = bbox.ymin()
                                x2_norm = bbox.xmax()
                                y2_norm = bbox.ymax()
                                x1 = int(x1_norm * width)
                                y1 = int(y1_norm * height)
                                x2 = int(x2_norm * width)
                                y2 = int(y2_norm * height)
                                cropped_frame = frame[y1:y2, x1:x2]
                                frame_bgr = cv2.cvtColor(cropped_frame, cv2.COLOR_RGB2BGR)

                                REMOTE_HOST = "192.168.1.3"
                                REMOTE_USER = "tp2m24378"
                                REMOTE_PASSWORD = "2201261"
                                REMOTE_PATH = "/home/tp2m24378/Images/"

                                if cropped_frame.size == 0:
                                    print("Cropped frame is empty. Skipping.")
                                    continue

                                else:

                                    classification_results = user_data.classify_cropped_frame(cropped_frame)
                                    model1_result = classification_results["model1"]
                                    model2_result = classification_results["model2"]
                                    model3_result = classification_results["model3"]
                                    model4_result = classification_results["model4"]

                                    aggregated_confidences = {class_name: 0.0 for class_name in user_data.class_names if class_name not in ["paper", "cardboard"]}
                                    aggregated_confidences["paper&cardboard"] = 0.0

                                    if model1_result["label"] is not None:
                                        print(
                                            f"Model - Label: {model1_result['label']}, Confidence: {model1_result['confidence']:.2f}")
                                        for class_name, confidence in model1_result["all_confidences"].items():
                                            print(f"{class_name}: {confidence * 100:.4f}")
                                            if class_name in ["paper", "cardboard"]:
                                                aggregated_confidences["paper&cardboard"] += confidence
                                            else:
                                                aggregated_confidences[class_name] += confidence

                                    # Models 2,3,4
                                    for model_result in [model2_result, model3_result, model4_result]:
                                        if model_result["label"] is not None:
                                            print(f"\nModel - Label: {model_result['label']}, Confidence: {model_result['confidence']:.2f}")
                                            for class_name, confidence in model_result["all_confidences"].items():
                                                print(f"{class_name}: {confidence * 100:.4f}")
                                                if class_name in ["paper", "cardboard"]:
                                                    aggregated_confidences["paper&cardboard"] += confidence
                                                else:
                                                    aggregated_confidences[class_name] += confidence
                                                    
                                    print(f"CONFIDENCE BIN CHECK: {user_data.binStatus}")

                                    print("\nAggregated Confidences Across All Models:")
                                    
                                    confidence_list=[]
                                    confidence_names=[]
                                    
                                    for class_name, total_confidence in aggregated_confidences.items():
                                        scaled_confidence = (total_confidence / 4) * 100
                                        confidence_list.append(scaled_confidence)
                                        confidence_names.append(class_name)
                                        print(f"{class_name}: {scaled_confidence:.2f}%")
                                    
                                    max_index=max(range(len(confidence_list)),key=confidence_list.__getitem__)
                                    #max_confidence_class = max(aggregated_confidences)
                                    #max_confidence_value = (aggregated_confidences[max_confidence_class] / 4) * 100
                                    max_confidence_class = confidence_names[max_index]
                                    max_confidence_value = confidence_list[max_index]
                                    print(f"\n\nCLASS:{max_confidence_class}\nVALUE:{max_confidence_value:.2f}%\n\n")

                                    if max_confidence_value > 50:
                                        print(
                                            "\n" + f"\033[1mHighest classified as: {max_confidence_class} with {max_confidence_value:.2f}% confidence\033[0m")
                                        print(f"LOOP CHECK: {user_data.binStatus}")
                                        if not user_data.binStatus:
                                            print("\n\nINSIDE CONDITION CONTROL\n\n")
                                            if max_confidence_class == 'ewaste':
                                                #global ewaste_condition
                                                ewaste_condition = True
                                                print("CURRENT ITEM IS: EWASTE")
                                                print("\n" * 3)
                                                classifications += ("ewaste" + " | ")
                                                
                                            elif max_confidence_class == 'plastic':
                                                #global plastic_condition
                                                plastic_condition = True
                                                print("CURRENT ITEM IS: PLASTIC")
                                                print("\n" * 3)
                                                classifications += ("plastic" + " | ")
                                                
                                            elif max_confidence_class == 'metal':
                                                #global metal_condition
                                                metal_condition = True
                                                print("CURRENT ITEM IS: METAL")
                                                print("\n" * 3)
                                                classifications += ("metal" + " | ")
                                                
                                            elif max_confidence_class == "paper&cardboard":
                                                #global paper_condition
                                                paper_condition = True
                                                print("CURRENT ITEM IS: PAPER")
                                                print("\n" * 3)
                                                classifications += ("paper" + " | ")

                                    if max_confidence_value < 90:
                                        file_name = f"detection_{max_confidence_class}_{user_data.get_count()}_{i}.jpg"
                                        #user_data.upload_via_scp(frame_bgr, file_name, REMOTE_HOST, REMOTE_USER, REMOTE_PASSWORD, REMOTE_PATH)

                                    else:
                                        print("\033[1mUnable to classify: Confidence below 50% threshold\033[0m")
                                        max_confidence_class="General Waste"
                                        if not user_data.binStatus:
                                            general_condition = True
                                            file_name = f"detection_GeneralWaste_{user_data.get_count()}_{i}.jpg"
                                            #user_data.upload_via_scp(frame_bgr, file_name, REMOTE_HOST, REMOTE_USER, REMOTE_PASSWORD, REMOTE_PATH)

            # FOR LOOP ITERATIONS END HERE
            

            if not user_data.binStatus:
                detected_bins = []
                if plastic_condition: detected_bins.append("plastic")
                if ewaste_condition or metal_condition: detected_bins.append("general")
                if paper_condition: detected_bins.append("paper")

                preferred_order = ["plastic", "general", "paper"]
                filtered_queue = [m for m in preferred_order if m in detected_bins]

                if len(filtered_queue) > 1:
                    user_data.multi_queue = filtered_queue
                    user_data.multi_results = {}
                    user_data.multi_index = 0
                    user_data.multi_mode = True
                    user_data.multi_active = True
                    print(f"[Multi] Starting multi-detect with queue: {user_data.multi_queue}")
                    user_data.send_next_multi_command()
                    user_data.last_bin_time = time.time()
                    user_data.binStatus = True
                    user_data.already_published = True

            if not user_data.is_detection_consistent(user_data.constantDetTime):
                user_data.already_published = False
            #user_data.already_published=False
            return Gst.PadProbeReturn.OK


    else:
        detection = detections[0]
        detection_label = detection.get_label()

        if detection_label == "Unknown":
            detection.set_bbox(hailo.HailoBBox(xmin=0.0, ymin=0.0, width=0.0, height=0.0))
            user_data.clear_text("overlay_warning")

        user_data.update_detection_history(detection_label)
        user_data.reset_binflag()

        if user_data.is_detection_consistent(user_data.constantDetTime):
            if not user_data.already_published:
                if detection_label != "Unknown":
                    print(user_data.binStatus)
                    print("\n" + f"\033[1mConsistent detection for {user_data.constantDetTime} seconds\033[0m")
                    if frame is not None and len(detections) == 1:
                        bbox = detections[0].get_bbox()
                        x1_norm = bbox.xmin()
                        y1_norm = bbox.ymin()
                        x2_norm = bbox.xmax()
                        y2_norm = bbox.ymax()
                        x1 = int(x1_norm * width)
                        y1 = int(y1_norm * height)
                        x2 = int(x2_norm * width)
                        y2 = int(y2_norm * height)
                        cropped_frame = frame[y1:y2, x1:x2]

                        frame_bgr = cv2.cvtColor(cropped_frame, cv2.COLOR_RGB2BGR)
                        REMOTE_HOST = "192.168.1.3"
                        REMOTE_USER = "tp2m24378"
                        REMOTE_PASSWORD = "2201261"
                        REMOTE_PATH = "/home/tp2m24378/Images/"

                        if cropped_frame.size == 0:
                            print("Cropped frame is empty. Skipping.")
                            return Gst.PadProbeReturn.OK

                        classification_results = user_data.classify_cropped_frame(cropped_frame)
                        model1_result = classification_results["model1"]
                        model2_result = classification_results["model2"]
                        model3_result = classification_results["model3"]
                        model4_result = classification_results["model4"]

                        aggregated_confidences = {class_name: 0.0 for class_name in user_data.class_names if
                                                  class_name not in ["paper", "cardboard"]}
                        aggregated_confidences["paper&cardboard"] = 0.0

                        if model1_result["label"] is not None:
                            print(
                                f"Model - Label: {model1_result['label']}, Confidence: {model1_result['confidence']:.2f}")
                            for class_name, confidence in model1_result["all_confidences"].items():
                                print(f"{class_name}: {confidence * 100:.4f}")
                                if class_name in ["paper", "cardboard"]:
                                    aggregated_confidences["paper&cardboard"] += confidence
                                else:
                                    aggregated_confidences[class_name] += confidence

                        # Models 2,3,4
                        for model_result in [model2_result, model3_result, model4_result]:
                            if model_result["label"] is not None:
                                print(
                                    f"\nModel - Label: {model_result['label']}, Confidence: {model_result['confidence']:.2f}")
                                for class_name, confidence in model_result["all_confidences"].items():
                                    print(f"{class_name}: {confidence * 100:.4f}")
                                    if class_name in ["paper", "cardboard"]:
                                        aggregated_confidences["paper&cardboard"] += confidence
                                    else:
                                        aggregated_confidences[class_name] += confidence

                        print("\nAggregated Confidences Across All Models:")
                        for class_name, total_confidence in aggregated_confidences.items():
                            scaled_confidence = (total_confidence / 4) * 100
                            print(f"{class_name}: {scaled_confidence:.2f}%")

                        # Only consider allowed classes based on inductive sensor state
                        if user_data.inductiveSensor:
                            allowed_keys = ["ewaste", "metal"]
                        else:
                            allowed_keys = ["paper&cardboard", "plastic"]

                        # Filter aggregated_confidences to only the allowed keys
                        filtered_confidences = {k: aggregated_confidences[k] for k in allowed_keys}

                        # Determine the maximum confidence among the allowed classes
                        max_confidence_class = max(filtered_confidences, key=filtered_confidences.get)
                        max_confidence_value = (filtered_confidences[max_confidence_class] / 4) * 100

                        message = {"command": "detect"}
                        if max_confidence_value > 50:
                            print(
                                "\n" + f"\033[1mClassified as: {max_confidence_class} with {max_confidence_value:.2f}% confidence\033[0m")
                            if max_confidence_class == "paper&cardboard":
                                if user_data.binStatus == False:
                                    user_data.mqtt_client.publish("srb/paper/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78",
                                                                  json.dumps(message))
                                    print(
                                        f"Published detection: {message} to topic: srb/paper/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78")
                                    user_data.last_bin_time = time.time()
                                    user_data.binStatus = True
                            else:
                                if user_data.binStatus == False:
                                    user_data.mqtt_client.publish(
                                        f"srb/{max_confidence_class}/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78",
                                        json.dumps(message))
                                    print(
                                        f"Published detection: {message} to topic: srb/{max_confidence_class}/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78")
                                    user_data.last_bin_time = time.time()
                                    user_data.binStatus = True
                            user_data.update_detection_message("overlay_detection", f"{max_confidence_class}")

                            if max_confidence_value < 90:
                                file_name = f"detection_{max_confidence_class}_{user_data.get_count()}.jpg"
                                # cv2.imwrite(file_name, frame_bgr)
                                user_data.upload_via_scp(frame_bgr, file_name, REMOTE_HOST, REMOTE_USER,
                                                         REMOTE_PASSWORD, REMOTE_PATH)
                        else:
                            print("\033[1mUnable to classify: Confidence below 50% threshold\033[0m")
                            if user_data.binStatus == False:
                                user_data.mqtt_client.publish("srb/general/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78",
                                                              json.dumps(message))
                                print(
                                    f"Published detection: {message} to topic: srb/general/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78")
                                user_data.last_bin_time = time.time()
                                user_data.binStatus = True
                            user_data.update_detection_message("overlay_detection", "General Waste")
                            file_name = f"detection_GeneralWaste_{user_data.get_count()}.jpg"
                            # cv2.imwrite(file_name, frame_bgr)
                            user_data.upload_via_scp(frame_bgr, file_name, REMOTE_HOST, REMOTE_USER, REMOTE_PASSWORD,
                                                     REMOTE_PATH)

                        user_data.already_published = True
                else:
                    user_data.update_detection_message("overlay_warning", "AI cannot detect this object")

        if not user_data.is_detection_consistent(user_data.constantDetTime):
            user_data.already_published = False
    return Gst.PadProbeReturn.OK


# -----------------------------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    Gst.init(None)
    user_data = user_app_callback_class()
    app = GStreamerDetectionApp(app_callback, user_data)
    user_data.attach_app(app)
    app.run()




