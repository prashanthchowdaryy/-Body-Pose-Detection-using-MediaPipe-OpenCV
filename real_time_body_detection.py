import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# ---------------- LOAD MODELS ----------------
yolo = YOLO("yolov8n.pt")

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

input_video = r"C:\Users\Prashanth\Videos\real_life_videos\sward Project.mp4"
cap = cv2.VideoCapture(input_video)

prev_wrist = None
trail_points = []
bbox = None
frame_count = 0

SLOW_DELAY = 60  # Increase to slow video

with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6) as pose:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1

        # ---------------- YOLO DETECTION ----------------
        results = yolo(frame, verbose=False)[0]
        person_boxes = []

        for box in results.boxes:
            cls = int(box.cls[0])
            if results.names[cls] == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                person_boxes.append((area, (x1, y1, x2, y2)))

        # ---------------- PEOPLE COUNT ----------------
        people_count = len(person_boxes)

        cv2.putText(frame,
                    f"People Count: {people_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        if person_boxes:
            # Sort by area (largest first)
            person_boxes.sort(reverse=True)
            main_area, main_bbox = person_boxes[0]

            # Draw background people (green)
            for area, bbox_temp in person_boxes[1:]:
                x1g, y1g, x2g, y2g = bbox_temp
                cv2.rectangle(frame, (x1g, y1g), (x2g, y2g),
                              (0, 255, 0), 2)

            # Draw main person (red)
            x1, y1, x2, y2 = main_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (0, 0, 255), 3)

            person_crop = frame[y1:y2, x1:x2]

            rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(rgb)

            if pose_results.pose_landmarks:

                mp_draw.draw_landmarks(
                    person_crop,
                    pose_results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                h, w, _ = person_crop.shape
                wrist = pose_results.pose_landmarks.landmark[
                    mp_pose.PoseLandmark.RIGHT_WRIST
                ]

                cx = int(wrist.x * w)
                cy = int(wrist.y * h)

                # ---------------- SMOOTHING ----------------
                alpha = 0.7
                if prev_wrist is not None:
                    cx = int(alpha * cx + (1 - alpha) * prev_wrist[0])
                    cy = int(alpha * cy + (1 - alpha) * prev_wrist[1])

                trail_points.append((cx, cy))
                if len(trail_points) > 25:
                    trail_points.pop(0)

                # ---------------- NEON GLOW EFFECT ----------------
                glow_layer = person_crop.copy()

                for i in range(1, len(trail_points)):
                    thickness = max(2, int(15 * (i / len(trail_points))))

                    cv2.line(
                        glow_layer,
                        trail_points[i - 1],
                        trail_points[i],
                        (255, 0, 255),  # Neon pink
                        thickness
                    )

                # Blur glow for smooth neon
                glow_layer = cv2.GaussianBlur(glow_layer, (21, 21), 0)

                # Blend glow with original
                person_crop = cv2.addWeighted(
                    glow_layer, 0.6,
                    person_crop, 0.8,
                    0
                )

                prev_wrist = (cx, cy)

            frame[y1:y2, x1:x2] = person_crop

        cv2.imshow("AI Sword Tracking - Final Version", frame)

        if cv2.waitKey(SLOW_DELAY) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()