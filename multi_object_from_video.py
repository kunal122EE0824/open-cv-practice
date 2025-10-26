import cv2
from ultralytics import YOLO
cap = cv2.VideoCapture("video.mp4")
model= YOLO("yolov8n.pt")# Load pre-trained YOLOv8 model
while True:
    ret, frame = cap.read() 
    results = model(frame,classes=[0]) # Detect only person class (class ID 0)
    annotated_frame = results[0].plot()
    cv2.imshow("video Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Exit on 'Esc' key
        break
cap.release()
cv2.destroyAllWindows()
