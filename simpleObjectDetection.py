import cv2
from ultralytics import YOLO

model= YOLO("yolov8n.pt")

image= cv2.imread("copy.jpg") 
results = model(image)


annotated_frame = results[0].plot()
cv2.imshow("Object Detection", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()