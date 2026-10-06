import os
import time
import cv2

SPLIT = "test"   # first session: "train".  Second session: change to "test"
ROI_SIZE = 300
SAVE_FOLDER = os.path.join("dataset", "webcam-" + SPLIT)

# Which key saves which gesture
CLASS_KEYS = {"r": "rock", "p": "paper", "s": "scissors"}

# Make the folders if they don't exist yet
for class_name in CLASS_KEYS.values():
    os.makedirs(os.path.join(SAVE_FOLDER, class_name), exist_ok=True)


def count_images():
    counts = {}
    for class_name in CLASS_KEYS.values():
        counts[class_name] = len(os.listdir(os.path.join(SAVE_FOLDER, class_name)))
    return counts


camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    print("Could not open the webcam.")
    raise SystemExit

print("Saving into:", SAVE_FOLDER)
print("Press R = rock, P = paper, S = scissors, ESC = quit.")

counts = count_images()

failed_reads = 0
while True:
    success, frame = camera.read()
    if not success:
        failed_reads += 1
        if failed_reads > 60:
            print("Camera stopped giving frames.")
            break
        time.sleep(0.05)
        continue
    failed_reads = 0

    frame = cv2.flip(frame, 1)

    frame_height, frame_width = frame.shape[:2]
    left = (frame_width - ROI_SIZE) // 2
    top = (frame_height - ROI_SIZE) // 2
    right = left + ROI_SIZE
    bottom = top + ROI_SIZE

    # Draw on a copy; save from the clean frame
    display = frame.copy()
    cv2.rectangle(display, (left, top), (right, bottom), (0, 255, 0), 3)
    cv2.putText(display, "R=rock  P=paper  S=scissors  ESC=quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display, "rock " + str(counts["rock"]) +
                "   paper " + str(counts["paper"]) +
                "   scissors " + str(counts["scissors"]), (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Capture", display)

    key = cv2.waitKey(1)
    if key == 27:   # ESC
        break
    if key != -1:
        letter = chr(key & 0xFF).lower()
        if letter in CLASS_KEYS:
            class_name = CLASS_KEYS[letter]
            roi = frame[top:bottom, left:right]
            file_name = str(int(time.time() * 1000)) + ".png"
            cv2.imwrite(os.path.join(SAVE_FOLDER, class_name, file_name), roi)
            counts[class_name] += 1

camera.release()
cv2.destroyAllWindows()