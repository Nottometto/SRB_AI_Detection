import html
import sys
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib, GObject
import os
import multiprocessing
import numpy as np
import setproctitle
import cv2
import time
import signal
import subprocess
from screeninfo import get_monitors
import threading

try:
    import hailo
except ImportError:
    sys.exit("Failed to import hailo python module. Make sure you are in hailo virtual environment.")

class app_callback_class:
    def __init__(self):
        self.frame_count = 0
        self.use_frame = True
        self.frame_queue = multiprocessing.Queue(maxsize=3)
        self.running = True

    def increment(self):
        self.frame_count += 1

    def get_count(self):
        return self.frame_count

    def set_frame(self, frame):
        if not self.frame_queue.full():
            self.frame_queue.put(frame)

    def get_frame(self):
        if not self.frame_queue.empty():
            return self.frame_queue.get()
        else:
            return None

def dummy_callback(pad, info, user_data):
    return Gst.PadProbeReturn.OK

def detect_hailo_arch():
    try:
        result = subprocess.run(['hailortcli', 'fw-control', 'identify'], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error running hailortcli: {result.stderr}")
            return None
        for line in result.stdout.split('\n'):
            if "Device Architecture" in line:
                if "HAILO8L" in line:
                    return "hailo8l"
                elif "HAILO8" in line:
                    return "hailo8"
        print("Could not determine Hailo architecture from device information.")
        return None
    except Exception as e:
        print(f"An error occurred while detecting Hailo architecture: {e}")
        return None

def get_caps_from_pad(pad: Gst.Pad):
    caps = pad.get_current_caps()
    if caps:
        structure = caps.get_structure(0)
        if structure:
            format = structure.get_value('format')
            width = structure.get_value('width')
            height = structure.get_value('height')
            return format, width, height
    return None, None, None

def display_user_data_frame(user_data: app_callback_class):
    while user_data.running:
        frame = user_data.get_frame()
        if frame is not None:
            cv2.imshow("User Frame", frame)
        cv2.waitKey(1)
    cv2.destroyAllWindows()

def QUEUE(name, max_size_buffers=3, max_size_bytes=0, max_size_time=0, leaky='downstream'):
    return f'queue name={name} leaky={leaky} max-size-buffers={max_size_buffers} max-size-bytes={max_size_bytes} max-size-time={max_size_time} '

def SOURCE_PIPELINE(video_source='rpi', video_format='RGB', name='source'):
    # Static camera and pipeline configuration
    crop_width = int(4608 * 0.245)
    crop_height = int(2592 * 0.150)
    source_pipeline = (
        f'libcamerasrc name={name} camera-name="/base/axi/pcie@120000/rp1/i2c@80000/imx708@1a" auto-focus-mode=2 !'
        f'video/x-raw, format=RGB, width=4608, height=2592, framerate=14/1 ! '
        f'{QUEUE(name=f"{name}_scale_q")} ! '
        f'videocrop left={crop_width} right={crop_width} ! '
        f'videocrop top={crop_height} bottom={crop_height} ! '
        f'videoscale name={name}_videoscale n-threads=2 ! '
        f'{QUEUE(name=f"{name}_convert_q")} ! '
        f'videoconvert n-threads=3 name={name}_convert qos=false ! '
        f'videobalance name={name}_vb saturation=0.5 ! '
        f'video/x-raw, format={video_format}, pixel-aspect-ratio=1/1 ! '
    )
    return source_pipeline

def INFERENCE_PIPELINE(hef_path, post_process_so, batch_size=1, config_json=None, post_function_name=None, additional_params='', name='inference'):
    if config_json is not None:
        config_str = f' config-path={config_json} '
    else:
        config_str = ''
    if post_function_name is not None:
        function_name_str = f' function-name={post_function_name} '
    else:
        function_name_str = ''
    inference_pipeline = (
        f'{QUEUE(name=f"{name}_scale_q")} ! '
        f'videoscale name={name}_videoscale n-threads=2 qos=false ! '
        f'{QUEUE(name=f"{name}_convert_q")} ! '
        f'video/x-raw, pixel-aspect-ratio=1/1 ! '
        f'videoconvert name={name}_videoconvert n-threads=2 ! '
        f'{QUEUE(name=f"{name}_hailonet_q")} ! '
        f'hailonet name={name}_hailonet hef-path={hef_path} batch-size={batch_size} {additional_params} force-writable=true ! '
        f'{QUEUE(name=f"{name}_hailofilter_q")} ! '
        f'hailofilter name={name}_hailofilter so-path={post_process_so} {config_str} {function_name_str} qos=false '
    )
    return inference_pipeline

def USER_CALLBACK_PIPELINE(name='identity_callback'):
    user_callback_pipeline = (
        f'{QUEUE(name=f"{name}_q")} ! '
        f'identity name={name} '
    )
    return user_callback_pipeline

def DISPLAY_PIPELINE(
    video_sink='xvimagesink force-aspect-ratio=true', 
    sync='false', 
    show_fps='false', 
    name='hailo_display', 
    udp_host='0.0.0.0',
    udp_port=5000
):
    display_pipeline = (
        f'{QUEUE(name=f"{name}_hailooverlay_q")} ! '
        f'hailooverlay name={name}_hailooverlay ! '
        f'{QUEUE(name=f"{name}_videoconvert_q")} ! '
        f'videoconvert name={name}_videoconvert n-threads=2 qos=false ! '
        f'videoscale ! '
        f'aspectratiocrop aspect-ratio=1185185/1000000 ! '
        f'textoverlay name=overlay_warning text=\"\" font-desc=\"Segoe UI, 20\" '
        f'halignment=left valignment=top xpad=5 ypad=0 ! '
        f'textoverlay name=overlay_timestamp text=\"\" font-desc=\"Segoe UI, 10\" '
        f'halignment=right valignment=bottom xpad=5 ypad=0 ! '
        f'textoverlay name=overlay_detection text=\"Detection: \" font-desc=\"Segoe UI, 16\" '
        f'halignment=left valignment=bottom xpad=5 ypad=0 ! '
        f'tee name={name}_tee ! '
        f'queue name={name}_display_q leaky=no max-size-buffers=3 max-size-time=0 ! '
        f'fpsdisplaysink name={name}_fpsdisplay video-sink="{video_sink}" sync={sync} text-overlay={show_fps} signal-fps-measurements=true '
        f'{name}_tee. ! '
        f'queue name={name}_udp_q leaky=downstream max-size-buffers=3 max-size-time=0 ! '
        f'videoconvert ! video/x-raw,format=I420 ! x264enc tune=zerolatency bitrate=500 key-int-max=15 ! video/x-h264,stream-format=byte-stream ! '
        f'rtph264pay ! application/x-rtp,media=video,encoding-name=H264,payload=96 ! '
        f'udpsink host={udp_host} port={udp_port}'
    )
    return display_pipeline

class GStreamerApp:
    def __init__(self, user_data: app_callback_class):
        setproctitle.setproctitle("Hailo Python App")
        signal.signal(signal.SIGINT, self.shutdown)

        # Hardcoding all values
        self.current_path = os.path.dirname(os.path.abspath(__file__))
        self.postprocess_dir = os.environ.get('TAPPAS_POST_PROC_DIR', '')
        if self.postprocess_dir == '':
            print("TAPPAS_POST_PROC_DIR environment variable is not set. Please set it.")
            exit(1)

        self.video_source = "rpi"
        self.source_type = "rpi"
        self.user_data = user_data
        self.pipeline = None
        self.loop = None
        self.batch_size = 1
        self.network_format = "RGB"
        self.app_callback = None

        # Static setting for frames and FPS
        self.sync = "false"
        self.show_fps = "true"

    def create_pipeline(self):
        Gst.init(None)
        pipeline_string = self.get_pipeline_string()
        try:
            self.pipeline = Gst.parse_launch(pipeline_string)
            print("GStreamer pipeline created successfully.")
        except Exception as e:
            print(f"Failed to create pipeline: {e}")
            print(f"Pipeline string: {pipeline_string}")
            sys.exit(1)
        self.loop = GLib.MainLoop()

    def bus_call(self, bus, message, loop):
        t = message.type
        if t == Gst.MessageType.EOS:
            print("End-of-stream")
            self.on_eos()
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"Error: {err}, {debug}")
            self.shutdown()
        return True

    def on_eos(self):
        # No file looping since source is rpi camera
        self.shutdown()

    def shutdown(self, signum=None, frame=None):
        print("Shutting down gracefully...")
        
        if self.loop:
            self.loop.quit()
        
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline.get_state(Gst.CLOCK_TIME_NONE)
            print("Pipeline set to NULL state.")

        # Additional cleanup if needed
        self.user_data.running = False

    def stop_pipeline(self):
        if self.pipeline:
            def change_state():
                print("No detection for timeout duration. Stopping the pipeline...")
                self.pipeline.send_event(Gst.Event.new_flush_start())
                self.pipeline.send_event(Gst.Event.new_flush_stop(False))

                # Change the pipeline state to PAUSED, READY, and NULL
                self.pipeline.set_state(Gst.State.PAUSED)
                GLib.usleep(100000)  # 0.1 second delay

                self.pipeline.set_state(Gst.State.READY)
                GLib.usleep(100000)  # 0.1 second delay

                self.pipeline.set_state(Gst.State.NULL)
                self.pipeline.get_state(Gst.CLOCK_TIME_NONE)
            
                self.kill_processes_using_device()
            
                self.user_data.running = False
                print("Pipeline flushed and shut down.")
                return False  # Returning False removes the idle handler

            # Schedule the state change in the main thread
            GLib.idle_add(change_state)
                
    def resume_pipeline(self):
        if self.pipeline:
            def change_state():
                print("Resuming the pipeline...")
                self.user_data.running = True
                                
                # Flush buffers to clear stale data
                print("Flushing pipeline buffers...")
                self.pipeline.send_event(Gst.Event.new_flush_start())
                self.pipeline.send_event(Gst.Event.new_flush_stop(False))
                self.start_timestamp_updater()

                # Check current state
                current_state = self.pipeline.get_state(0).state
                print(f"Current pipeline state before resuming: {Gst.Element.state_get_name(current_state)}")

                # Transition to READY if needed
                if current_state == Gst.State.NULL:
                    print("Pipeline is in NULL state. Transitioning to READY...")
                    self.pipeline.set_state(Gst.State.READY)
                    GLib.usleep(500000)  # 0.5 second delay to allow resources to stabilize

                # Transition to PAUSED
                print("Transitioning pipeline to PAUSED state...")
                self.pipeline.set_state(Gst.State.PAUSED)
                GLib.usleep(500000)  # 0.5 second delay

                # Transition to PLAYING
                print("Transitioning pipeline to PLAYING state...")
                result = self.pipeline.set_state(Gst.State.PLAYING)
                if result == Gst.StateChangeReturn.FAILURE:
                    print("Failed to transition pipeline to PLAYING state.")
                else:
                    print("Pipeline resumed successfully.")
                return False  # Remove the idle handler after execution

            GLib.idle_add(change_state)

    def kill_processes_using_device(self, device="/dev/hailo0"):
        try:
            # Step 1: Find processes using the device with lsof
            lsof_command = ["sudo", "lsof", "-t", device]
            result = subprocess.run(lsof_command, capture_output=True, text=True)

            if result.returncode == 0 and result.stdout.strip():
                # Step 2: Extract PIDs and kill them
                pids = result.stdout.strip().split("\n")
                for pid in pids:
                    print(f"Terminating process {pid} using {device}")
                    subprocess.run(["sudo", "kill", "-9", pid])
                print(f"All processes using {device} have been terminated.")
            else:
                print(f"No processes are using {device}.")
        except Exception as e:
            print(f"An error occurred: {e}")

    def get_pipeline_string(self):
        # This should be overridden by the child class
        return ""

    def dump_dot_file(self):
        print("Dumping dot file...")
        Gst.debug_bin_to_dot_file(self.pipeline, Gst.DebugGraphDetails.ALL, "pipeline")
        return False

    def set_overlay_text(self, overlay_name, text):
        """
        Sets the text property of a specified textoverlay element.
        """
        overlay = self.pipeline.get_by_name(overlay_name)
        if overlay:
            GLib.idle_add(overlay.set_property, "text", text)
        else:
            print(f"Cannot set text. Overlay '{overlay_name}' not found.")

    def update_text_message(self, overlay_name, text):
        """
        Updates the detection overlay message.
        """
        # Get the overlay by name
        overlay = self.pipeline.get_by_name(overlay_name)
        
        if overlay:
            if overlay_name == "overlay_detection":
                # Escape the text and prepend "Detection: "
                escaped_text = f"Detection: {html.escape(text)}"
                # Set the text on the overlay
                GLib.idle_add(overlay.set_property, "text", f"{escaped_text}")
                
                # Set a timer to clear the text after 5 seconds
                if text:  # Ensure the text is not empty
                    timer = threading.Timer(5.0, self.clear_text, args=(overlay_name,))
                    timer.start()

            elif overlay_name == "overlay_warning":
                # Escape the text and prepend "Warning: "
                escaped_text = f"Warning: {html.escape(text)}"
                # Set the text on the warning overlay (static change)
                GLib.idle_add(overlay.set_property, "text", f"{escaped_text}")
                
        #else:
            #print(f"Cannot set text. Overlay '{overlay_name}' not found.")
        
    def clear_text(self, overlay_name):
        """
        Clears the overlay text.
        """
        if overlay_name == "overlay_detection":
            escaped_text = "Detection: "
        else:
            escaped_text = ""
        overlay = self.pipeline.get_by_name(overlay_name)
        if overlay:
            GLib.idle_add(overlay.set_property, "text", f"{escaped_text}")
            #print("Cleared detection text.")
        #else:
            #print(f"Cannot clear text. Overlay not found.")


    def start_timestamp_updater(self):
        """
        Starts a separate thread that updates the timestamp overlay every second.
        """
        def update_timestamp():
            while self.user_data.running:
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                self.set_overlay_text("overlay_timestamp", f"{timestamp}")
                time.sleep(1)
        
        timestamp_thread = threading.Thread(target=update_timestamp, daemon=True)
        timestamp_thread.start()
        print("Timestamp updater thread started.")

    def run(self):
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.bus_call, self.loop)

        identity = self.pipeline.get_by_name("identity_callback")
        if identity is None:
            print("Warning: identity_callback element not found in pipeline.")
        else:
            identity_pad = identity.get_static_pad("src")
            identity_pad.add_probe(Gst.PadProbeType.BUFFER, self.app_callback, self.user_data)

        hailo_display = self.pipeline.get_by_name("hailo_display")
        if hailo_display is not None:
            xvimagesink = hailo_display.get_by_name("autovideosink")
            if xvimagesink is not None:
                xvimagesink.set_property("qos", False)

        disable_qos(self.pipeline)

        # Start the timestamp updater
        self.start_timestamp_updater()

        # If you need to display frames, you can start the display process here
        # user_data.use_frame indicates if we should use the frame display
        if self.user_data.use_frame:
            display_process = multiprocessing.Process(target=display_user_data_frame, args=(self.user_data,))
            display_process.start()

        self.pipeline.set_state(Gst.State.PLAYING)
        print("Pipeline set to PLAYING state.")
        self.loop.run()
        self.user_data.running = False
        self.pipeline.set_state(Gst.State.NULL)
        print("Pipeline set to NULL state.")
        if self.user_data.use_frame:
            display_process.terminate()
            display_process.join()

# -----------------------------------------------------------------------------------------------
# Helper Functions for Video Format Handling
# -----------------------------------------------------------------------------------------------
def handle_rgb(map_info, width, height):
    return np.ndarray(shape=(height, width, 3), dtype=np.uint8, buffer=map_info.data).copy()

def handle_nv12(map_info, width, height):
    y_plane_size = width * height
    uv_plane_size = width * height // 2
    y_plane = np.ndarray(shape=(height, width), dtype=np.uint8, buffer=map_info.data[:y_plane_size]).copy()
    uv_plane = np.ndarray(shape=(height//2, width//2, 2), dtype=np.uint8, buffer=map_info.data[y_plane_size:]).copy()
    return y_plane, uv_plane

def handle_yuyv(map_info, width, height):
    return np.ndarray(shape=(height, width, 2), dtype=np.uint8, buffer=map_info.data).copy()

FORMAT_HANDLERS = {
    'RGB': handle_rgb,
    'NV12': handle_nv12,
    'YUYV': handle_yuyv,
}

def get_numpy_from_buffer(buffer, format, width, height):
    success, map_info = buffer.map(Gst.MapFlags.READ)
    if not success:
        raise ValueError("Buffer mapping failed")
    try:
        handler = FORMAT_HANDLERS.get(format)
        if handler is None:
            raise ValueError(f"Unsupported format: {format}")
        return handler(map_info, width, height)
    finally:
        buffer.unmap(map_info)

def disable_qos(pipeline):
    if not isinstance(pipeline, Gst.Pipeline):
        print("Not a GStreamer Pipeline")
        return
    it = pipeline.iterate_elements()
    while True:
        try:
            result, element = it.next()
            if result != Gst.IteratorResult.OK:
                break
            if 'qos' in GObject.list_properties(element):
                element.set_property('qos', False)
                print(f"Set qos to False for {element.get_name()}") 
        except StopIteration:
            break
