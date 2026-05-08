import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import os
import numpy as np
import cv2
import time
import hailo
import json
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


# -----------------------------------------------------------------------------------------------
# Single Model Callback Class with Multi-Detect Logic
# -----------------------------------------------------------------------------------------------
class SingleModelAppCallback(app_callback_class):
    def __init__(self):
        super().__init__()
        self.detection_history = []
        self.constantDetTime = 3
        self.already_published = False
        self.detection_start_time = None
        self.last_bin_time = time.time()
        self.binStatus = False
        self.binFlagTime = 20
        self.pipeline_paused = False
        self.app = None

        # Multi-detect state
        self.multi_queue = []
        self.multi_results = {}
        self.multi_index = 0
        self.multi_mode = False
        self.multi_active = False

        # MQTT Settings
        mqtt_username = "raspberrypi"
        mqtt_password = "ProjectCEN2M24378"
        mqtt_host = "21be7b7891f540b79302d07822b51558.s1.eu.hivemq.cloud"
        mqtt_port = 8883
        mqtt_ca_cert = "./resources/isrgrootx1.pem"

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



    def attach_app(self, app):
        self.app = app

    def on_disconnect(self, client, userdata, rc):
        print("MQTT disconnected, reconnecting...")
        while True:
            try:
                client.reconnect()
                print("MQTT reconnected")
                break
            except Exception as e:
                print(f"Reconnect failed: {e}")
                time.sleep(5)

    def on_connect(self, client, userdata, flags, rc):
        print("MQTT connected with result code: " + str(rc))
        self.mqtt_client.subscribe("pipeline/control")
        self.mqtt_client.subscribe("srb/#")

    def on_message(self, client, userdata, msg):
        topic = msg.topic
        payload = msg.payload.decode()
        if topic == "pipeline/control":
            if payload == "resume" and self.app and self.pipeline_paused:
                self.app.resume_pipeline()
                self.pipeline_paused = False
                self.last_detection_time = time.time()
                print("Pipeline resumed via MQTT")
            elif payload == "sleep" and self.app and not self.pipeline_paused:
                self.app.stop_pipeline()
                self.pipeline_paused = True
                print("Pipeline paused via MQTT")
            elif payload == "0":
                self.inductiveSensor = True
            elif payload == "1":
                self.inductiveSensor = False
        elif topic.startswith("srb/") and "closedetection" in payload:
            self.binStatus = False
        elif topic.startswith("srb/total/") and self.multi_active and self.multi_mode:
            try:
                data = json.loads(payload)
                weight = float(data.get("value", 0))
                if self.multi_index < len(self.multi_queue):
                    material = self.multi_queue[self.multi_index]
                    self.multi_results[material] = weight
                    self.multi_index += 1
                    self.send_next_multi_command()
            except Exception as e:
                print(f"Multi-detect parsing error: {e}")

    def send_next_multi_command(self):
        if self.multi_index < len(self.multi_queue):
            material = self.multi_queue[self.multi_index]
            topic = f"srb/{material}/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78"
            message = {"command": "multi-detect"}
            self.mqtt_client.publish(topic, json.dumps(message))
            print(f"[Multi] Sent multi-detect to {topic}")
        else:
            print("[Multi] Complete. Results:", self.multi_results)
            self.multi_mode = False
            self.multi_active = False
            self.binStatus = True

    def update_detection_history(self, label):
        if not self.detection_history or self.detection_history[-1]["label"] != label:
            self.detection_history = [{"label": label, "count": 1}]
            self.detection_start_time = time.time() if label != "No Detection" else None
            self.already_published = False
        else:
            self.detection_history[-1]["count"] += 1

    def is_detection_consistent(self):
        return self.detection_start_time and (time.time() - self.detection_start_time >= self.constantDetTime)

    def reset_binflag(self):
        if time.time() - self.last_bin_time >= self.binFlagTime:
            self.binStatus = False

    def check_and_shutdown(self):
        if self.app and not self.pipeline_paused:
            self.app.stop_pipeline()
            self.pipeline_paused = True

# -----------------------------------------------------------------------------------------------
# GStreamer App Class
# -----------------------------------------------------------------------------------------------
class GStreamerDetectionApp(GStreamerApp):
    def __init__(self, app_callback, user_data):
        self.hef_path = "resources/yolov8m.hef"
        self.labels_file = "resources/labels.json"
        super().__init__(user_data)
        self.batch_size = 1
        self.network_format = "RGB"
        self.post_process_so = os.path.join(self.current_path, "resources/libpostprocess.so")
        self.app_callback = app_callback
        self.thresholds_str = "nms-score-threshold=0.5 nms-iou-threshold=0.1 output-format-type=HAILO_FORMAT_TYPE_FLOAT32"
        self.create_pipeline()

    def get_pipeline_string(self):
        src = SOURCE_PIPELINE(video_source="rpi")
        det = INFERENCE_PIPELINE(
            hef_path=self.hef_path,
            post_process_so=self.post_process_so,
            batch_size=self.batch_size,
            config_json=self.labels_file,
            additional_params=self.thresholds_str
        )
        user_cb = USER_CALLBACK_PIPELINE()
        disp = DISPLAY_PIPELINE()
        return f"{src} {det} ! {user_cb} ! {disp}"

# -----------------------------------------------------------------------------------------------
# Pad Callback
# -----------------------------------------------------------------------------------------------
def app_callback(pad, info, user_data):
    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    format, width, height = get_caps_from_pad(pad)
    frame = get_numpy_from_buffer(buffer, format, width, height)
    roi = hailo.get_roi_from_buffer(buffer)
    detections = roi.get_objects_typed(hailo.HAILO_DETECTION)

    # No detections
    if not detections:
        user_data.update_detection_history("No Detection")
        return Gst.PadProbeReturn.OK

    # Multiple detections (multi mode)
    if len(detections) > 1:
        user_data.update_detection_history("Multiple")
        user_data.reset_binflag()
        plastic = ewaste_flag = metal_flag = paper_flag = False
        for det in detections:
            label = det.get_label()
            conf = det.get_confidence() * 100
            if conf >= 50:
                if label == "plastic":
                    plastic = True
                elif label in ["ewaste", "metal"]:
                    ewaste_flag = True
                    metal_flag = True
                elif label in ["paper", "cardboard"]:
                    paper_flag = True

        detected = []
        if plastic:
            detected.append("plastic")
        if ewaste_flag or metal_flag:
            detected.append("general")
        if paper_flag:
            detected.append("paper")

        preferred = ["plastic", "general", "paper"]
        queue = [m for m in preferred if m in detected]
        if len(queue) > 1:
            user_data.multi_queue = queue
            user_data.multi_results = {}
            user_data.multi_index = 0
            user_data.multi_mode = True
            user_data.multi_active = True
            print(f"[Multi] Starting multi-detect: {queue}")
            user_data.send_next_multi_command()
            user_data.last_bin_time = time.time()
            user_data.binStatus = True
            user_data.already_published = True
        return Gst.PadProbeReturn.OK

    # Single detection
    det = detections[0]
    label = det.get_label()
    conf = det.get_confidence() * 100

    user_data.update_detection_history(label)
    user_data.reset_binflag()

    if user_data.is_detection_consistent():
        if not user_data.already_published:
            cmd = {"command": "detect"}
            if conf >= 50 and label != "Unknown":
                topic_label = "paper" if label in ["paper", "cardboard"] else label
                topic = f"srb/{topic_label}/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78"
            else:
                topic = "srb/general/eabc24b6-ca1c-4c94-86e1-2ebbc4952a78"
            user_data.mqtt_client.publish(topic, json.dumps(cmd))
            print(f"Published to {topic}: {cmd}")
            user_data.last_bin_time = time.time()
            user_data.binStatus = True
            user_data.already_published = True

    return Gst.PadProbeReturn.OK

# -----------------------------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    Gst.init(None)
    user_data = SingleModelAppCallback()
    app = GStreamerDetectionApp(app_callback, user_data)
    user_data.attach_app(app)
    app.run()
