import os
import sys

# --- PATCH START ---
# Fix for 'DistributedDatasetInterface' error in newer TensorFlow versions
import tensorflow as tf

try:
    import tensorflow.python.distribute.input_lib as input_lib

    if not hasattr(input_lib, 'DistributedDatasetInterface'):
        class DistributedDatasetInterface:
            pass


        input_lib.DistributedDatasetInterface = DistributedDatasetInterface
except ImportError:
    pass
# --- PATCH END ---

import tornado.ioloop
import tornado.web
import tornado.websocket
import json
import base64
import cv2
import numpy as np

# Add 'code' folder to path to allow imports from your existing modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))

# Import the live inference wrapper
from live_inference import LivePulsePredictor


class MainHandler(tornado.web.RequestHandler):
    def get(self):
        self.render("index.html")


class WSHandler(tornado.websocket.WebSocketHandler):
    predictor = None

    def open(self):
        print("WebSocket opened: Client connected")
        # Initialize the predictor for this session
        try:
            self.predictor = LivePulsePredictor()
        except Exception as e:
            print(f"Error initializing predictor: {e}")
            self.close()

    def on_message(self, message):
        if not self.predictor:
            return

        try:
            # Parse JSON message
            data = json.loads(message)
            image_data = data.get('image')
            client_fps = data.get('fps', 30.0)  # Get FPS from client, default to 30

            if image_data:
                # Decode Base64 image to OpenCV format
                header, encoded = image_data.split(",", 1)
                nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is not None:
                    # Process the frame and get BPM
                    # We flip the frame because webcams are often mirrored
                    frame = cv2.flip(frame, 1)

                    # Pass client_fps to the predictor
                    bpm = self.predictor.process_frame(frame, client_fps)

                    # If we have a valid BPM reading, send it back
                    if bpm is not None:
                        self.write_message(json.dumps({'bpm': float(bpm)}))
        except Exception as e:
            print(f"Error processing frame: {e}")

    def on_close(self):
        print("WebSocket closed")


def make_app():
    settings = {
        "template_path": os.path.dirname(__file__),
        "static_path": os.path.join(os.path.dirname(__file__), "static"),
    }
    return tornado.web.Application([
        (r"/", MainHandler),
        (r"/ws", WSHandler),
    ], **settings)


if __name__ == "__main__":
    app = make_app()
    # Use the port expected by Hugging Face Spaces
    port = 7860
    # Listen on all network interfaces
    app.listen(port, address="0.0.0.0")
    print(f"Starting server at http://0.0.0.0:{port}")
    tornado.ioloop.IOLoop.current().start()
