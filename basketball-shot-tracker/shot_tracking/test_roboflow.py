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

cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "NathanBBall.mov"))
#cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "KlayThompson.mp4"))

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(os.path.join(SCRIPT_DIR, "output.mp4"), fourcc, fps, (width, height))


while True:
    
    ret, frame = cap.read()
    if not ret:
        break
# 3. Run your workflow on an image
    result = client.run_workflow(
        workspace_name="veds-workspace-n76ap",
        workflow_id="basketball-shot-tracker-u5mlf-1-rfdetr-small-t1-vbasketball-shot-tracker-u5mlf-1-rfdetr-small-t1-logic",
        images={
            "image": frame # Path to your image file
        },
        use_cache=False # Speeds up repeated requests
    )
    #print(result)
    #break
    predictions = result[0]["predictions"]["predictions"]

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
        else:
            color = (255, 0, 0)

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


    out.write(frame)  # Write the frame with detections to the output video

    cv2.imshow("Basketball Video Output", frame)
    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
out.release()  # Release the VideoWriter
cv2.destroyAllWindows()
