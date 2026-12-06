#1. Import the library
from inference_sdk import InferenceHTTPClient, InferenceConfiguration
import cv2
import numpy as np
import time
import os


#this worked for me with the inference_sdk with python 3.8.10 but python 3.14.10 did not work

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

#2. Connect to the workflow
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="1jumzqLeCrIJgt5Gneuq"
).configure(InferenceConfiguration())
    #api_key_transport="header"  #header-based auth (inference v1.5.0+)
#))

#This section just identifies the specific video file that we want
#to run with the roboflow model. Loads the input video.
cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "NathanBBall.mov"))
#cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "KlayThompson.mp4"))
#cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "cornerguy.mp4"))
#cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "LBJ.mp4"))

#Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(os.path.join(SCRIPT_DIR, "output.mp4"), fourcc, fps, (width, height))

#Initialize the different tracking variables and counters that we will
#use to track the ball, rim, and current frame while
#the video is running.
made_counter = 0
total_counter = 0
attempt_frame = None
frame_index = 0
above_frame = None
rim = None
rim_tolerance = 1


#Two balls give us a lot of trouble as the python code doesnt distinguish between two different balls or 
#two different rims.
#Also a side head on view is bad because the ball passing beside the rim can count as a make.
#It appears best videos come when standing behind the person shooting the ball so that the camera
#is lined up directly with the rim.
#Also can say that the confidence score of a basketball moves up and down accurately which is good.
#Like in devin booker video the ball in the air is clearly a basketball and has over 0.9
#but the light in the sky is .43 and the ball in the guys arm is 0.75.

#Can write roboflow training worked so well that it recognized a painting of a rim on the wall
#with 80 percent confidence.

#Seems that the closer the rim, the more accurate the code and shot maker is. Also, works best when
#rim is lined up with camera or from the side, so a corner three or a free throw or top of the key.

#The system best identifies the ball when it is moving and when there is no orange background.

#For voice over and project can use LBJ video as example where its from the corner with one ball
#and one rim but then it becomes multiple balls and multiple rims and the shot maker isnt as accurate.

#Next step is try different angles when there is only 1 ball and rim


#This is the main loop of the project that processes
#the video one frame at a time until the end of the video.
while True:
    
    ret, frame = cap.read()
    if not ret:
        break
    frame_index += 1
#3.Run the workflow on an image
    #Retry up to 3 times if the Roboflow server errors (e.g. 502 Bad Gateway)
    result = None
    #For loop basically just sends the frames to Roboflow workflow
    #for object detection.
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

    #Still failed after 3 tries: skip detection for this frame but keep the video in sync
    if result is None:
        cv2.putText(frame, f"Shots Made: {made_counter}", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        out.write(frame)
        continue

    #The predictions line extracts the object detection predictions
    #that Roboflow returns. The ball line resets the basketball variable
    #before processing an individual frame.    
    predictions = result[0]["predictions"]["predictions"]
    ball = None

    #Go through each detected object (rim and ball) and identify their
    #coordinates, dimensions for their box around them, labels, and confidence
    #score.
    for prediction in predictions:
        x = prediction["x"]
        y = prediction["y"]
        w = prediction["width"]
        h = prediction["height"]

        class_name = prediction["class"]
        confidence = prediction["confidence"]

        #Calculate the coordinates of the bounding boxes that will be placed
        #around the ball and rim.
        x1 = int(x - w / 2)
        y1 = int(y - h / 2)
        x2 = int(x + w / 2)
        y2 = int(y + h / 2)
        #Draw center circles for the ball and the rim. Also provides
        #labels for the label and confidence scores.
        if class_name == "Basketball":
            color = (0, 255, 0)
            ball = (prediction["x"], prediction["y"])
            cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)
        else:
            color = (255, 0, 0)
            rim = (prediction["x"], prediction["y"], prediction["width"], prediction["height"])
            cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 255), -1)

        label = f"{class_name}: {confidence:.2f}"

        #Display labels, bounding boxes, and confidence scores above the object
        #in the video.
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

    #Runs once per frame, after all detections have been processed.
    if ball is not None and rim is not None:
        
        ball_x, ball_y = ball
        rim_x, rim_y, rim_w, rim_h = rim
        #Calculate scoring region
        left_boundary = int(rim_x - (rim_w / 2) * rim_tolerance)
        right_boundary = int(rim_x + (rim_w / 2) * rim_tolerance)

        top_boundary = int(rim_y - 2 * rim_h)
        bottom_boundary = int(rim_y + 2 * rim_h)

        #Draw scoring region as yellow box above and below
        #the rim.
        cv2.rectangle(
            frame,
            (left_boundary, top_boundary),
            (right_boundary, bottom_boundary),
            (0, 255, 255),
            2
        )

        #Horizontal distance from the center of the rim must be < 1.5 times
        #the rim width. Also, vertical position must be above rim but within
        #1.5 times rim widths of its center.
        #This is basically just saying was the ball detected near the rim and that 
        #is what classifies as a shot. If the ball is extremely far
        #away from the rim, it is not considered a shot.
        in_attempt_zone = abs(ball_x - rim_x) < 1.5 * rim_w and rim_y - 1.5 * rim_w < ball_y < rim_y
        if in_attempt_zone:
            if attempt_frame is None or frame_index - attempt_frame > fps:
                total_counter += 1
                print("SHOT ATTEMPT:", total_counter, "at frame", frame_index)
            attempt_frame = frame_index

        #Copilot helped us in this shot making detection part of our code by helping us understand how to detect
        #what is a make and what is a miss.
        #Above region tracking that will flow into the else if and say ok
        #was the ball in the above region and then was it in the below region
        #within a few frames. If it was then that means the counts
        #and the made counter should be updated.
        
        if abs(ball_x - rim_x) < (rim_w / 2) * rim_tolerance and rim_y - 2 * rim_h < ball_y and ball_y < rim_y:
            if above_frame is None:
                print("BALL ENTERED ABOVE REGION:", frame_index)

            above_frame = frame_index

        elif abs(ball_x - rim_x) < (rim_w / 2) * rim_tolerance and rim_y < ball_y and ball_y < rim_y + 2 * rim_h:
            print("BALL IN BELOW REGION:", frame_index, "Above frame:", above_frame)

            if above_frame is not None and frame_index - above_frame < fps:
                made_counter += 1
                print("SHOT COUNTED!", made_counter)
                above_frame = None

    cv2.putText(frame, f"Shots Made: {made_counter}", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(frame, f"Total Shots: {total_counter}", (200, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(frame, f"Shots Missed: {total_counter - made_counter}", (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    out.write(frame)  #Write the frame with detections to the output video

    cv2.imshow("Basketball Video Output", frame)
    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
out.release()  #Release the VideoWriter
cv2.destroyAllWindows()
