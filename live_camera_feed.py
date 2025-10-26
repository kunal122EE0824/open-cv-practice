import cv2
from ultralytics import YOLO
cap = cv2.VideoCapture(0)
model= YOLO("yolov8n.pt")
while True:
    ret, frame = cap.read() 
    results = model(frame) 
    annotated_frame = results[0].plot()
    cv2.imshow("Live Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Exit on 'Esc' key
        break
cap.release()
cv2.destroyAllWindows()
