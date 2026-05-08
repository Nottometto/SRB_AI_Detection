import gi
import time
import threading
import base64
import cv2
import websocket
import paho.mqtt.client as mqtt
import os

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GObject

# Global references
ws_global = None
pipeline = None

# MQTT credentials (same as detection.py)
MQTT_USERNAME = "raspberrypi_streamer"
MQTT_PASSWORD = "ProjectCEN2M24378"
MQTT_HOST = "21be7b7891f540b79302d07822b51558.s1.eu.hivemq.cloud"
MQTT_PORT = 8883
MQTT_CA_CERT = "./resources/isrgrootx1.pem"

def on_new_sample(appsink, data):
    global ws_global

    sample = appsink.emit("pull-sample")
    if not sample:
        return Gst.FlowReturn.ERROR

    buf = sample.get_buffer()
    caps = sample.get_caps()

    success, mapinfo = buf.map(Gst.MapFlags.READ)
    if not success:
        print("Error mapping GstBuffer")
        return Gst.FlowReturn.ERROR

    frame_data = mapinfo.data
    buf.unmap(mapinfo)

    structure = caps.get_structure(0)
    width = structure.get_value("width")
    height = structure.get_value("height")

    import numpy as np
    frame_array = np.frombuffer(frame_data, dtype=np.uint8)

    expected_size = width * height * 3
    if len(frame_array) != expected_size:
        print(f"Buffer mismatch: got {len(frame_array)} bytes, expected {expected_size}.")
        return Gst.FlowReturn.ERROR

    frame_array = frame_array.reshape((height, width, 3))

    ret, jpeg_buf = cv2.imencode(".jpeg", frame_array)
    if not ret:
        print("Failed to encode frame as JPEG.")
        return Gst.FlowReturn.ERROR

    frame_base64 = base64.b64encode(jpeg_buf)

    if ws_global:
        try:
            ws_global.send(frame_base64)
        except Exception as e:
            print(f"Error sending frame: {e}")
            return Gst.FlowReturn.ERROR
    else:
        print("WebSocket is not open.")
        return Gst.FlowReturn.ERROR

    return Gst.FlowReturn.OK

def build_gst_pipeline():
    pipeline_str = (
        "udpsrc address=0.0.0.0 port=5000 "
        "caps=application/x-rtp,media=video,encoding-name=H264,payload=96 ! "
        "queue ! rtph264depay ! queue ! avdec_h264 ! queue ! videoconvert ! "
        "queue ! videoscale ! video/x-raw,format=BGR,width=640,height=480 ! "
        "appsink name=my_sink emit-signals=true sync=false max-buffers=1 drop=true"
    )
    return Gst.parse_launch(pipeline_str)

def start_gstreamer():
    global pipeline
    pipeline = build_gst_pipeline()
    appsink = pipeline.get_by_name("my_sink")
    appsink.set_property("emit-signals", True)
    appsink.connect("new-sample", on_new_sample, None)
    pipeline.set_state(Gst.State.PLAYING)
    print("GStreamer pipeline started, listening on UDP:5000 for H.264...")

# MQTT Callbacks
def on_mqtt_connect(client, userdata, flags, rc):
    print(f"Sender MQTT connected with result code: {rc}")
    client.subscribe("pipeline/control")

def on_mqtt_message(client, userdata, msg):
    global pipeline
    payload = msg.payload.decode().strip().lower()
    print(f"[MQTT] Received on topic '{msg.topic}': {payload}")

    if not pipeline:
        print("Pipeline not initialized.")
        return

    if payload == "sleep":
        print("[MQTT] Pausing pipeline...")
        pipeline.set_state(Gst.State.PAUSED)
    elif payload == "resume":
        print("[MQTT] Resuming pipeline...")
        pipeline.set_state(Gst.State.PLAYING)

def start_mqtt():
    client = mqtt.Client()
    client.on_connect = on_mqtt_connect
    client.on_message = on_mqtt_message

    try:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)
        client.tls_set(ca_certs=MQTT_CA_CERT)
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_start()
        print("MQTT loop started.")
    except Exception as e:
        print(f"Failed to connect to MQTT broker: {e}")

# WebSocket setup
def on_open(ws):
    print("WebSocket connection established.")

def on_error(ws, error):
    print(f"WebSocket error: {error}")

def on_close(ws, close_status_code, close_msg):
    print("WebSocket connection closed. Reconnecting in 5 seconds...")
    time.sleep(5)
    start_streaming()

def start_streaming():
    global ws_global
    receiver_url = "ws://0.0.0.0:8000"
    ws = websocket.WebSocketApp(receiver_url, on_open=on_open, on_error=on_error, on_close=on_close)
    ws_global = ws
    ws_thread = threading.Thread(target=ws.run_forever)
    ws_thread.daemon = True
    ws_thread.start()

def main():
    GObject.threads_init()
    Gst.init(None)

    start_mqtt()
    start_gstreamer()
    start_streaming()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Exiting...")
    finally:
        if pipeline:
            pipeline.set_state(Gst.State.NULL)

if __name__ == "__main__":
    main()
