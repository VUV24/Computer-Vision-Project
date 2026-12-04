# 1. Import the library
from inference_sdk import InferenceHTTPClient, InferenceConfiguration
import cv2
from ultralytics import YOLO
import numpy as np
import time
import os


#this worked for me with the inference_sdk with python 3.8.10 but python 3.14.10 did not work

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Connect to your workflow
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="1jumzqLeCrIJgt5Gneuq"
).configure(InferenceConfiguration())
    #api_key_transport="header"  # header-based auth (inference v1.5.0+)
#))

#cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "NathanBBall.mov"))
#cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "KlayThompson.mp4"))
cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "KevinDurant.mp4"))

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(os.path.join(SCRIPT_DIR, "output.mp4"), fourcc, fps, (width, height))

made_counter = 0
frame_index = 0
above_frame = None
rim = None

while True:
    
    ret, frame = cap.read()
    if not ret:
        break
    frame_index += 1
# 3. Run your workflow on an image
    # Retry up to 3 times if the Roboflow server errors (e.g. 502 Bad Gateway)
    result = None
    for attempt in range(3):
        try:
            result = client.run_workflow(
                workspace_name="veds-workspace-n76ap",
                workflow_id="basketball-shot-tracker-u5mlf-1-rfdetr-small-t1-vbasketball-shot-tracker-u5mlf-1-rfdetr-small-t1-logic",
                images={
                    "image": frame
                },
                use_cache=False
            )
            break
        except Exception as e:
            print(f"Frame {frame_index}: request failed ({e.__class__.__name__}), retry {attempt + 1}/3")
            time.sleep(1)

    # Still failed after 3 tries: skip detection for this frame but keep the video in sync
    if result is None:
        cv2.putText(frame, f"Shots Made: {made_counter}", (600, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        out.write(frame)
        continue
    #print(result)
    #break
    predictions = result[0]["predictions"]["predictions"]
    ball = None
    for prediction in predictions:
        x = prediction["x"]
        y = prediction["y"]
        w = prediction["width"]
        h = prediction["height"]

        class_name = prediction["class"]
        confidence = prediction["confidence"]

        x1 = int(x - w / 2)
        y1 = int(y - h / 2)
        x2 = int(x + w / 2)
        y2 = int(y + h / 2)
        if class_name == "Basketball":
            color = (0, 255, 0)
            ball = (prediction["x"], prediction["y"])
        else:
            color = (255, 0, 0)
            rim = (prediction["x"], prediction["y"], prediction["width"], prediction["height"])

        label = f"{class_name}: {confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Runs once per frame, after all detections have been processed
    if ball is not None and rim is not None:
        ball_x, ball_y = ball
        rim_x, rim_y, rim_w, rim_h = rim

        if abs(ball_x - rim_x) < rim_w / 2 and rim_y - 2 * rim_h < ball_y and ball_y < rim_y:
            above_frame = frame_index
        elif abs(ball_x - rim_x) < rim_w / 2 and rim_y < ball_y and ball_y < rim_y + 2 * rim_h:
            if above_frame and frame_index - above_frame < fps:
                made_counter += 1
                above_frame = None

    cv2.putText(frame, f"Shots Made: {made_counter}", (600, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    out.write(frame)  # Write the frame with detections to the output video

    cv2.imshow("Basketball Video Output", frame)
    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
out.release()  # Release the VideoWriter
cv2.destroyAllWindows()
