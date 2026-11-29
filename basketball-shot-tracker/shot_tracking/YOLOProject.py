import cv2
from ultralytics import YOLO
import numpy as np
import time
import os

# Resolve files relative to this script, not the current working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

cap = cv2.VideoCapture(os.path.join(SCRIPT_DIR, "NathanBBall.mov"))
class_label_map = {
    0: "basketball",
    1: "rim"
}
model = YOLO(os.path.join(SCRIPT_DIR, "best.pt"))

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(os.path.join(SCRIPT_DIR, "output.mp4"), fourcc, fps, (width, height))

start_time = time.time()
prevY = 0
prevX = 0
rimX = 0
rimY = 0
counter = 0
miss_counter = 0
while True:
    elapsed_time = time.time() - start_time
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, device="cpu")
    result = results[0]
    bboxes = np.array(result.boxes.xyxy.cpu(), dtype="int")
    classes = np.array(result.boxes.cls.cpu(), dtype="int")
    scores = np.array(result.boxes.conf.cpu(), dtype="float")
    
    poslistX = []
    poslistY = []
    basketball_count = []
    for cls, bbox, score in zip(classes, bboxes, scores):
        (x1, y1, x2, y2) = bbox #could do this where  it looks at the center of the ball instead of 
                              #looking at the top left corner which it currently does
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        if cls in class_label_map and score > 0.7:
            label = class_label_map[cls]
            confidence = f"{score:.2f}"  # Convert confidence score to string with 2 decimal places
            
            #Checking for prediction
            if label == 'basketball':
                basketball_count.append([center_x,center_y,score])
                #if more than one basketball
                #if len(basketball_count) > 1:
                #    for var in basketball_count:
                #        if var[2] > score:
                #            print(x)
                #            score = var[2]
                #            x = var[0]
                #            y = var[1]
                cv2.putText(frame, f"Rim Height: {rimY}", (600,200), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(frame, f"Rim X: {rimX}", (600,150), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(frame, f"Prev Ball X: {prevX}", (600,100), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(frame, f"Prev ball Y: {prevY}", (600,50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(frame, f"Shots Made: {counter}", (600,250), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(frame, f"Shots Missed: {miss_counter}", (600,300), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                if counter > 0 or miss_counter > 0:
                    cv2.putText(frame, f"Percent Made: {round(counter / (miss_counter + counter), 2) * 100}%", (600,350), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                if center_y > rimY and prevY < rimY:
                    cv2.putText(frame, f"Ball height: {center_y}", (200,200), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                    cv2.putText(frame, f"Rim height: {rimY}", (200,300), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                    if center_x > rimX - 10 and center_x < rimX + 10:
                        cv2.putText(frame, "IN", (500,500), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)  
                        if elapsed_time > 5:
                            counter += 1
                            print("Shots Made Counter: ", counter)
                            start_time = time.time()
                        break  
                    else:
                        if elapsed_time > 4:
                            miss_counter += 1
                            print("Shots Missed Counter: ", miss_counter)
                            start_time = time.time()
                        cv2.putText(frame, "OUT", (500,500), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)  
                prevX = center_x
                prevY = center_y
            else:
                rimX = center_x
                rimY = center_y
                
            text = f"{label} ({confidence}) {center_x}, {center_y}"  # Combine label and confidence score
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            #cv2.circle(frame, (center_x, center_y), 4, (0, 255, 0), -1)
            cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
            if label == 'basketball':
                cv2.circle(frame, (center_x, center_y), 4, (0, 255, 0), -1)
            else:
                #rimX = center_x
                #rimY = center_y
                cv2.circle(frame, (center_x, center_y), 4, (255, 0, 0), -1)
        

    out.write(frame)  # Write the frame with detections to the output video

    cv2.imshow("Imp", frame)
    key = cv2.waitKey(1)
    if key == 27:
        break

    time.sleep(0.000001)

print("Shots Made Counter: ", counter)
print("Shots Missed Counter: ", miss_counter)
cap.release()
out.release()  # Release the VideoWriter
cv2.destroyAllWindows()