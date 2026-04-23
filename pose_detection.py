import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# RealSense setup
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
#config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)

# Align depth to color
align = rs.align(rs.stream.color)

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        # MediaPipe expects RGB
        rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_image)

        if results.pose_landmarks:
            # Draw skeleton on the color image
            mp_drawing.draw_landmarks(
                color_image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
            )

            # Get 3D position of specific landmarks using depth
            h, w, _ = color_image.shape
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                if landmark.visibility < 0.5:
                    continue

                cx, cy = int(landmark.x * w), int(landmark.y * h)

                # Clamp to frame bounds
                cx = max(0, min(cx, w - 1))
                cy = max(0, min(cy, h - 1))

                # Get real-world depth at this joint
                depth_m = depth_frame.get_distance(cx, cy)

                # Label a few key joints
                key_joints = {
                    0: "Nose",
                    11: "L Shoulder",
                    12: "R Shoulder",
                    13: "L Elbow",
                    14: "R Elbow",
                    15: "L Wrist",
                    16: "R Wrist",
                    23: "L Hip",
                    24: "R Hip",
                    25: "L Knee",
                    26: "R Knee",
                }
                if idx in key_joints and depth_m > 0:
                    label = f"{key_joints[idx]}: {depth_m:.2f}m"
                    cv2.putText(color_image, label, (cx, cy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.imshow("RealSense D435 - Pose Detection", color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    pose.close()
    cv2.destroyAllWindows()
