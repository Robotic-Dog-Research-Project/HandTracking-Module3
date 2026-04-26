import os
import time
import urllib.request
import pyrealsense2 as rs

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
#mqtt stuff
import paho.mqtt.client as mqtt


#mqtt stuff
MQTT_HOST = os.environ.get("MQTT_HOST", "raspberrypi.local")
#mqtt stuff
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
#mqtt stuff
MQTT_TOPIC_LEFT_LEG = "robosense/left_leg"
#mqtt stuff
MQTT_TOPIC_RIGHT_LEG = "robosense/right_leg"

#mqtt
import json, paho.mqtt.client as mqtt
client = mqtt.Client()
client.connect("192.168.50.2", 1883, 60)
client.loop_start()




POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
POSE_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "pose_landmarker_full.task"
)

WIDTH, HEIGHT, FPS = 640, 480, 30
POSE_LABELS = {"left": "Left arm", "right": "Right arm"}


def ensure_pose_model() -> None:
    if not os.path.exists(POSE_MODEL_PATH):
        print(f"Downloading pose model to {POSE_MODEL_PATH} ...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)


def make_pose_landmarker() -> vision.PoseLandmarker:
    base_options = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)


def clamp_point(x: float, y: float) -> tuple[int, int]:
    px = int(np.clip(x * WIDTH, 0, WIDTH - 1))
    py = int(np.clip(y * HEIGHT, 0, HEIGHT - 1))
    return px, py


def landmark_visible(landmark, min_visibility: float = 0.5, min_presence: float = 0.5) -> bool:
    visibility = getattr(landmark, "visibility", 1.0)
    presence = getattr(landmark, "presence", 1.0)
    return visibility >= min_visibility and presence >= min_presence


def arm_is_raised(shoulder, elbow, wrist) -> bool:
    if not all(landmark_visible(lm) for lm in (shoulder, elbow, wrist)):
        return False

    vertical_margin = 0.03
    elbow_above_shoulder = elbow.y < shoulder.y - vertical_margin
    wrist_above_shoulder = wrist.y < shoulder.y - vertical_margin
    wrist_above_elbow = wrist.y < elbow.y - 0.02
    return wrist_above_shoulder and (elbow_above_shoulder or wrist_above_elbow)


def quadrant_from_point(y_px: int, width: int, height: int) -> tuple[str, tuple[int, int, int, int]]:
    mid_y = height // 2

    if y_px < mid_y:
        return "up", (0, 0, width, mid_y)
    return "down", (0, mid_y, width, height)


def draw_pose(frame: np.ndarray, landmarks) -> None:
    for lm in landmarks:
        x = int(lm.x * WIDTH)
        y = int(lm.y * HEIGHT)
        cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)

    # Optional: draw a few key connections manually
    connections = [
        (11, 13), (13, 15),  # left arm
        (12, 14), (14, 16),  # right arm
        (11, 12),            # shoulders
    ]

    for a, b in connections:
        x1, y1 = int(landmarks[a].x * WIDTH), int(landmarks[a].y * HEIGHT)
        x2, y2 = int(landmarks[b].x * WIDTH), int(landmarks[b].y * HEIGHT)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)


def annotate_arm(frame: np.ndarray, arm_name: str, wrist, color: tuple[int, int, int], raised: bool) -> str:
    wrist_x, wrist_y = clamp_point(wrist.x, wrist.y)
    quadrant_name, (qx1, qy1, qx2, qy2) = quadrant_from_point(wrist_y, WIDTH, HEIGHT)

    cv2.circle(frame, (wrist_x, wrist_y), 9, color, -1)
    if raised:
        cv2.rectangle(frame, (qx1, qy1), (qx2, qy2), color, 3)

    state = "raised" if raised else "down"
    #
    ##
    #added print herer
    ##
    #
    #print(f'{arm_name.capitalize()}:{state}.')

    text = f"{POSE_LABELS[arm_name]} ({state}): {quadrant_name}"
    text_y = wrist_y - 14 if wrist_y > 30 else wrist_y + 24
    cv2.putText(
        frame,
        text,
        (max(10, wrist_x - 120), text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )
    return quadrant_name


def open_camera():
    ctx = rs.context()
    if len(ctx.query_devices()) > 0:
        try:
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
            pipeline.start(config)
            print("Using RealSense camera.")
            return "realsense", pipeline
        except RuntimeError as exc:
            print(f"RealSense start failed ({exc}); falling back to webcam.")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    if not cap.isOpened():
        raise RuntimeError("No RealSense device and webcam could not be opened.")
    print("Using default webcam (cv2.VideoCapture(0)).")
    return "webcam", cap


#mqtt stuff
def make_mqtt_client() -> mqtt.Client | None:
    try:
        client = mqtt.Client()
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_start()
        print(f"MQTT connected to {MQTT_HOST}:{MQTT_PORT}")
        return client
    except Exception as exc:
        print(f"MQTT connect failed ({exc}); continuing without MQTT.")
        return None


def main() -> None:
    ensure_pose_model()

    source, cam = open_camera()
    #mqtt stuff
    mqtt_client = make_mqtt_client()

    landmarker = make_pose_landmarker()
    start = time.monotonic()

    try:
        while True:
            if source == "realsense":
                frames = cam.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                frame = np.asanyarray(color_frame.get_data())
            else:
                ok, frame = cam.read()
                if not ok:
                    continue
                if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
                    frame = cv2.resize(frame, (WIDTH, HEIGHT))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((time.monotonic() - start) * 1000)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            cv2.line(frame, (0, HEIGHT // 2), (WIDTH, HEIGHT // 2), (255, 255, 255), 1)

            hands_info = []
            #mqtt stuff
            left_code = "00"
            #mqtt stuff
            right_code = "00"

            # Only one person will be detected since num_poses=1
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_pose(frame, landmarks)

                left_shoulder = landmarks[11]
                right_shoulder = landmarks[12]
                left_elbow = landmarks[13]
                right_elbow = landmarks[14]
                left_wrist = landmarks[15]
                right_wrist = landmarks[16]

                if landmark_visible(left_wrist):
                    raised = arm_is_raised(left_shoulder, left_elbow, left_wrist)
                    quad = annotate_arm(frame, "left", left_wrist, (0, 255, 0), raised)
                    hands_info.append(f"L:{quad}")
                    #mqtt stuff
                    if quad == "up" and left_code != "10":
                        left_code = "10"
                    elif quad == "down" and left_code == "00":
                        left_code = "01"

                if landmark_visible(right_wrist):
                    raised = arm_is_raised(right_shoulder, right_elbow, right_wrist)
                    quad = annotate_arm(frame, "right", right_wrist, (0, 165, 255), raised)
                    hands_info.append(f"R:{quad}")
                    # Right leg is mechanically reversed relative to left leg.
                    # Swap the meanings so that a user's hand placed 'up' causes the
                    # opposite command on the right leg compared to the left.
                    # (i.e. invert up/down mapping)
                    if quad == "up" and right_code != "01":
                        # when user's right hand is up, send the 'down' code for right leg
                        right_code = "01"
                    elif quad == "down" and right_code == "00":
                        # when user's right hand is down, send the 'up' code for right leg
                        right_code = "10"

            if mqtt_client is not None:
                mqtt_client.publish(MQTT_TOPIC_LEFT_LEG, left_code)
                mqtt_client.publish(MQTT_TOPIC_RIGHT_LEG, right_code)

            status = "Hands: " + (" | ".join(hands_info) if hands_info else "none")
            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("robosense", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        landmarker.close()
        if source == "realsense":
            cam.stop()
        else:
            cam.release()
        #mqtt stuff
        if mqtt_client is not None:
            #mqtt stuff
            mqtt_client.loop_stop()
            #mqtt stuff
            mqtt_client.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
