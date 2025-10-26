import cv2
import numpy
from ultralytics import YOLO
cap = cv2.VideoCapture("bottle-detection.mp4")
model= YOLO("yolov8n.pt")
unique_ids=set()  # To store unique object IDs  
while True:
    ret, frame = cap.read() 
    results = model.track(frame,classes=[39],persist=True,verbose=False) # Track only 'bottle' class (class ID 39)
    annotated_frame = results[0].plot()
    if results[0].boxes.id is not None: # Check if IDs are available
        ids= results[0].boxes.id.numpy() # Extract object IDs as a numpy array
        for oid in ids: # Add each ID to the set
            unique_ids.add(oid) # Store unique object IDs
    cv2.putText(annotated_frame, f"count: {len(unique_ids)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Object Counting", annotated_frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Exit on 'Esc' key
        break
cap.release()
cv2.destroyAllWindows()
