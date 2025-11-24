import cv2
import mediapipe as mp
import numpy as np
import paho.mqtt.client as mqtt
import time
import math

# === CONFIG: EDIT THESE ===
RTSP_URL = "rtsp://hellobye:12345678@192.168.1.83:554/stream1"

MQTT_HOST = "192.168.1.69"   # your Home Assistant IP
MQTT_PORT = 1883
MQTT_USER = "mqttt"
MQTT_PASS = "Vmalik1203"
MQTT_TOPIC = "gesture_volume"

ANGLE_THRESHOLD = 50.0       # degrees of rotation to trigger one step
COOLDOWN = 0.4               # seconds between events
MIN_DELTA = 2.0              # ignore tiny jitters
FLIP_IGNORE = 12.0           # ignore small opposite flicks

# === MEDIAPIPE SETUP ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

client = mqtt.Client()
client.username_pw_set(MQTT_USER, MQTT_PASS)
client.connect(MQTT_HOST, MQTT_PORT, 60)
client.loop_start()

cap = cv2.VideoCapture(RTSP_URL)

prev_angle = None
accum = 0.0
last_event_time = 0.0
current_dir = 0  # 0 = none, +1 = clockwise, -1 = counter-clockwise


def angle_from_landmarks(lm):
    """
    Compute 2D angle (degrees) of the index finger relative to horizontal.
    Uses index MCP (landmark 5) -> index tip (landmark 8).
    """
    x1, y1 = lm[5].x, lm[5].y
    x2, y2 = lm[8].x, lm[8].y
    dx = x2 - x1
    dy = y2 - y1
    # image y axis is downward, so invert y for intuitive angle
    angle = math.degrees(math.atan2(-dy, dx))
    return angle


print("Starting finger-rotate detection (Ctrl+C to stop).")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No frame from RTSP, check camera.")
        time.sleep(0.5)
        continue

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        angle = angle_from_landmarks(hand_landmarks.landmark)

        if prev_angle is not None:
            # normalize delta into [-180, 180] to handle wrap-around
            delta = angle - prev_angle
            while delta > 180:
                delta -= 360
            while delta < -180:
                delta += 360

            # ignore very tiny jitters
            if abs(delta) < MIN_DELTA:
                prev_angle = angle
                continue

            delta_sign = 1 if delta > 0 else -1

            if current_dir == 0:
                # first meaningful movement
                current_dir = delta_sign
                accum = delta
            elif delta_sign == current_dir:
                # same direction → accumulate
                accum += delta
            else:
                # opposite direction:
                # if it's a small flick, treat as noise
                if abs(delta) < FLIP_IGNORE:
                    prev_angle = angle
                    continue
                else:
                    # real direction change → reset accumulator
                    current_dir = delta_sign
                    accum = delta

            now = time.time()
            if now - last_event_time > COOLDOWN:
                if current_dir == 1 and accum > ANGLE_THRESHOLD:
                    client.publish(MQTT_TOPIC, "up")
                    print(f"Volume UP (accum={accum:.1f})")
                    accum = 0.0
                    last_event_time = now
                elif current_dir == -1 and accum < -ANGLE_THRESHOLD:
                    client.publish(MQTT_TOPIC, "down")
                    print(f"Volume DOWN (accum={accum:.1f})")
                    accum = 0.0
                    last_event_time = now

        prev_angle = angle
    else:
        # no hand visible → decay accumulator and direction
        if abs(accum) > 0.1:
            accum *= 0.8
        else:
            accum = 0.0
            current_dir = 0

# OPTIONAL debug window:
#     cv2.imshow("Rotate", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

cap.release()
client.loop_stop()
client.disconnect()
# cv2.destroyAllWindows()
