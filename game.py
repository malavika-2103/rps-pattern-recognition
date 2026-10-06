import pickle
import random
import time
import cv2
import os
import numpy as np

ROI_SIZE = 300          # the hand box is 300 x 300 pixels
COUNTDOWN_SECONDS = 3
HOLD_SECONDS = 0.7      # time to hold the gesture after the countdown ends
RESULT_SECONDS = 2.5    # how long the big result message stays
IMAGE_SIZE = 64
CLASS_NAMES = ["rock", "paper", "scissors"]   # same order as in train.py
PANEL_WIDTH = 320       # width of the info panel on the right
BOTTOM_HEIGHT = 90      # height of the score bar at the bottom

# Colors are (blue, green, red)
BACKGROUND = (30, 30, 30)
WHITE = (255, 255, 255)
GRAY = (170, 170, 170)
YELLOW = (0, 220, 255)
GREEN = (80, 200, 80)
RED = (70, 70, 230)

# Rock beats scissors, scissors beats paper, paper beats rock
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
RESULT_TEXT = {"win": "YOU WIN!", "lose": "YOU LOSE!", "draw": "DRAW!"}
RESULT_COLOR = {"win": GREEN, "lose": RED, "draw": YELLOW}


# Copied EXACTLY from train.py: training and the game must preprocess identically.
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    flat = small.flatten().astype(np.float32)
    standardized = (flat - flat.mean()) / (flat.std() + 1e-8)
    return standardized


def predict_gesture(roi):
    features = preprocess_image(roi).reshape(1, -1)   # one sample, 4096 features
    reduced = pca.transform(features)                  # 4096 -> 50
    class_index = knn.predict(reduced)[0]              # KNN vote
    return CLASS_NAMES[class_index]


def decide_winner(player, computer):
    if player == computer:
        return "draw"
    if BEATS[player] == computer:
        return "win"
    return "lose"


def draw_text(image, text, x, y, size, color, thickness=2):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color,
                thickness, cv2.LINE_AA)


# Load the model saved by train.py
with open("model.pkl", "rb") as file:
    model = pickle.load(file)
pca = model["pca"]
knn = model["knn"]

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    print("Could not open the webcam.")
    raise SystemExit

print("Webcam opened. SPACE = play a round, R = reset score, ESC = quit.")

state = "waiting"          # "waiting", "countdown" or "result"
state_start = 0
score = {"win": 0, "lose": 0, "draw": 0}
last_player = "-"
last_computer = "-"
last_result = ""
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

    frame = cv2.flip(frame, 1)   # mirror, same as capture.py
    frame_height, frame_width = frame.shape[:2]

    # The hand box, centered in the frame
    left = (frame_width - ROI_SIZE) // 2
    top = (frame_height - ROI_SIZE) // 2
    right = left + ROI_SIZE
    bottom = top + ROI_SIZE

    # Draw on a COPY so the clean frame stays untouched for the model
    display = frame.copy()
    cv2.rectangle(display, (left, top), (right, bottom), GREEN, 3)

    if state == "waiting":
        draw_text(display, "Place your hand in the box", (left - 20), top - 40, 0.8, WHITE)
        draw_text(display, "then press SPACE", left + 40, top - 12, 0.8, WHITE)

    elif state == "countdown":
        seconds_passed = time.time() - state_start
        seconds_left = COUNTDOWN_SECONDS - int(seconds_passed)
        if seconds_left > 0:
            draw_text(display, str(seconds_left), left + ROI_SIZE // 2 - 50,
                      top + ROI_SIZE // 2 + 55, 5, YELLOW, 10)
        elif seconds_passed < COUNTDOWN_SECONDS + HOLD_SECONDS:
            # Countdown over: tell the player to hold the gesture still
            draw_text(display, "HOLD!", left + 40, top + ROI_SIZE // 2 + 25,
                      2.5, YELLOW, 6)
        else:
            # Now crop the box from the CLEAN frame and predict
            roi = frame[top:bottom, left:right]
            player_move = predict_gesture(roi)

            # Diagnostic: keep the picture, with the model's answer in the name
            os.makedirs("captures", exist_ok=True)
            cv2.imwrite("captures/" + str(int(time.time() * 1000)) + "_" + player_move + ".png", roi)

            computer_move = random.choice(CLASS_NAMES)
            outcome = decide_winner(player_move, computer_move)

            score[outcome] += 1
            last_player = player_move
            last_computer = computer_move
            last_result = outcome
            print("You:", player_move, "| Computer:", computer_move, "|", outcome)

            state = "result"
            state_start = time.time()

    elif state == "result":
        draw_text(display, RESULT_TEXT[last_result], left, top - 15, 1.3,
                  RESULT_COLOR[last_result], 3)
        if time.time() - state_start > RESULT_SECONDS:
            state = "waiting"

    # Build the whole game screen: dark canvas + camera + side panel + score bar
    canvas = np.full((frame_height + BOTTOM_HEIGHT, frame_width + PANEL_WIDTH, 3),
                     BACKGROUND, np.uint8)
    canvas[0:frame_height, 0:frame_width] = display

    x = frame_width + 25
    draw_text(canvas, "ROCK PAPER", x, 45, 0.9, WHITE, 2)
    draw_text(canvas, "SCISSORS", x, 80, 0.9, WHITE, 2)
    draw_text(canvas, "YOU", x, 140, 0.7, GRAY)
    draw_text(canvas, last_player.upper(), x, 180, 1.1, YELLOW, 3)
    draw_text(canvas, "COMPUTER", x, 240, 0.7, GRAY)
    draw_text(canvas, last_computer.upper(), x, 280, 1.1, YELLOW, 3)
    if last_result != "":
        draw_text(canvas, RESULT_TEXT[last_result], x, 350, 1.1,
                  RESULT_COLOR[last_result], 3)

    score_text = ("Wins: " + str(score["win"]) + "    Losses: " + str(score["lose"])
                  + "    Draws: " + str(score["draw"]))
    draw_text(canvas, score_text, 25, frame_height + 40, 0.9, WHITE)
    draw_text(canvas, "SPACE = play    R = reset score    ESC = quit",
              25, frame_height + 75, 0.6, GRAY, 1)

    cv2.imshow("Rock Paper Scissors", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:                                   # ESC
        break
    elif key == 32 and state == "waiting":          # SPACE
        state = "countdown"
        state_start = time.time()
    elif key == ord("r") or key == ord("R"):        # reset score
        score = {"win": 0, "lose": 0, "draw": 0}
        last_player = "-"
        last_computer = "-"
        last_result = ""

camera.release()
cv2.destroyAllWindows()