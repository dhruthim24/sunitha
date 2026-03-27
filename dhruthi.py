import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)

count = 0
object_inside = False

# ROI
x1, y1 = 200, 150
x2, y2 = 450, 400

# Stability + cooldown
inside_frames = 0
required_frames = 5   # must stay inside for 5 frames
last_count_time = 0
cooldown = 1.5       # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Improve low light
    frame = cv2.GaussianBlur(frame, (5, 5), 0)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # BLUE color range
    lower_blue = np.array([100, 120, 70])
    upper_blue = np.array([140, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Morphology (noise reduction)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected = False
    cx, cy = -1, -1

    if contours:
        # Take largest contour (best object)
        cnt = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(cnt)

        if area > 1500:
            x, y, w, h = cv2.boundingRect(cnt)

            cx = x + w // 2
            cy = y + h // 2

            # Draw box + centroid
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

            if x1 < cx < x2 and y1 < cy < y2:
                detected = True

    # -------- SMART TRIGGER LOGIC --------
    current_time = time.time()

    if detected:
        inside_frames += 1
    else:
        inside_frames = 0

    # ENTRY (only if stable)
    if inside_frames >= required_frames and not object_inside:
        object_inside = True

    # EXIT → COUNT
    elif not detected and object_inside:
        if current_time - last_count_time > cooldown:
            count += 1
            last_count_time = current_time
        object_inside = False

    # Draw ROI
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Display info
    cv2.putText(frame, f'Objects Counted: {count}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.putText(frame, f'Stability Frames: {inside_frames}', (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Advanced Color Tracking Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()