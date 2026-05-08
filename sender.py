import gi
import time
import threading
import base64
import cv2
import websocket

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GObject

# Global references
ws_global = None   # We'll store the active WebSocket here
pipeline = None    # GStreamer pipeline reference

def on_new_sample(appsink, data):
    """
    Called each time the appsink has a new decoded frame.
    We map the buffer to a NumPy array, encode to JPEG, base64 it, and send via WebSocket.
    """
    global ws_global

    sample = appsink.emit("pull-sample")
    if not sample:
        return Gst.FlowReturn.ERROR

    buf = sample.get_buffer()
    caps = sample.get_caps()
    # Debug: print(caps.to_string())  # Helps see the actual caps

    # Map the GstBuffer for read access
    success, mapinfo = buf.map(Gst.MapFlags.READ)
    if not success:
        print("Error mapping GstBuffer")
        return Gst.FlowReturn.ERROR

    frame_data = mapinfo.data  # raw bytes
    buf.unmap(mapinfo)

    # Parse out the width/height from caps
    structure = caps.get_structure(0)
    width = structure.get_value("width")
    height = structure.get_value("height")

    # Typically BGR or RGB if we forced format
    # We'll assume 3 channels, 8 bits each.
    import numpy as np
    frame_array = np.frombuffer(frame_data, dtype=np.uint8)

    # The total bytes should match width*height*3
    expected_size = width * height * 3
    if len(frame_array) != expected_size:
        print(f"Buffer mismatch: got {len(frame_array)} bytes, expected {expected_size}.")
        return Gst.FlowReturn.ERROR

    # Reshape to (height, width, 3)
    frame_array = frame_array.reshape((height, width, 3))

    # Encode frame as JPEG with OpenCV
    ret, jpeg_buf = cv2.imencode(".jpeg", frame_array)
    if not ret:
        print("Failed to encode frame as JPEG.")
        return Gst.FlowReturn.ERROR

    # Convert to base64
    #frame_base64 = base64.b64encode(jpeg_buf).decode('utf-8')
    frame_base64 = base64.b64encode(jpeg_buf)
    # Debug: Check the base64 length to ensure it's a reasonable size
    #print(f"Base64 frame size: {len(frame_base64)} characters.")
    
    # OPTIONAL: print the base64 data itself (be cautious with large images)
#    print(f"Base64 frame data: {frame_base64[:100000]}")  # Print only the first 100 characters to avoid huge output

    # Send via WebSocket if open
    if ws_global:
        try:
            #print("Sending frame...")  # Debug: Check before sending
            ws_global.send(frame_base64)  # Send the base64-encoded JPEG image
            #print("Frame sent successfully.")
        except Exception as e:
            print(f"Error sending frame: {e}")
            return Gst.FlowReturn.ERROR
    else:
        print("WebSocket is not open.")
        return Gst.FlowReturn.ERROR

    return Gst.FlowReturn.OK


def build_gst_pipeline():
    """
    Build a GStreamer pipeline that:
      - Receives H.264 RTP from UDP port 5000
      - Decodes to raw video
      - Converts to BGR
      - Enforces a known resolution: 640x480
      - Outputs to an appsink named 'my_sink'
    """
    pipeline_str = (
        "udpsrc address=0.0.0.0 port=5000 "
        "caps=application/x-rtp,media=video,encoding-name=H264,payload=96 ! "
        "queue ! rtph264depay ! queue ! avdec_h264 ! queue ! videoconvert ! "
        "queue ! videoscale ! video/x-raw,format=BGR,width=640,height=480 ! "
        "appsink name=my_sink emit-signals=true sync=false max-buffers=1 drop=true"
    )

    pipeline = Gst.parse_launch(pipeline_str)
    return pipeline


def start_gstreamer():
    """
    Initialize GStreamer pipeline, set PLAYING, connect the appsink's new-sample signal.
    """
    global pipeline
    pipeline = build_gst_pipeline()

    # Grab the appsink element
    appsink = pipeline.get_by_name("my_sink")
    appsink.set_property("emit-signals", True)
    appsink.connect("new-sample", on_new_sample, None)

    pipeline.set_state(Gst.State.PLAYING)
    print("GStreamer pipeline started, listening on UDP:5000 for H.264...")


# -- WebSocket Setup --

def on_open(ws):
    print("WebSocket connection established (Python ? Node).")


def on_error(ws, error):
    print(f"WebSocket error: {error}")


def on_close(ws, close_status_code, close_msg):
    print("WebSocket connection closed.")
    print("Attempting to reconnect in 5 seconds...")
    time.sleep(5)
    start_streaming()


def start_streaming():
    global ws_global
    receiver_url = "ws://0.0.0.0:8000"  # Receiver IP and port

    ws = websocket.WebSocketApp(
        receiver_url,
        on_open=on_open,
        on_error=on_error,
        on_close=on_close
    )

    ws_global = ws

    # Run WebSocket in a separate thread so it doesn't block
    ws_thread = threading.Thread(target=ws.run_forever)
    ws_thread.daemon = True
    ws_thread.start()

def main():
        
    GObject.threads_init()
    Gst.init(None)

    start_gstreamer()
    start_streaming()

    # Keep the main thread alive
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
