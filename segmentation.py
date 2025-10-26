import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO("yolov8n-seg.pt")
cap = cv2.VideoCapture("45686-446485357_tiny.mp4")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    # run segmentation tracker on the frame for 'person' class
    results = model.track(source=frame, classes=[0], persist=True, verbose=False)

    # annotated copy of the frame to draw on
    annotated_frame = frame.copy()

    # results may contain multiple result objects (one per model output); we
    # iterate through them and draw masks/boxes if available
    for result in results:
        # use 'result' (single element) rather than 'results' (the whole list)
        if getattr(result, 'masks', None) is not None and getattr(result, 'boxes', None) is not None and getattr(result.boxes, 'id', None) is not None:
            # masks.data usually contains a list/array of boolean masks per object
            masks = result.masks.data.numpy()
            boxes = result.boxes.xyxy.numpy()
            ids = result.boxes.id.numpy()

            # masks may be smaller than the original frame; we resize each mask
            # to the frame size before finding contours
            for i, mask in enumerate(masks):
                person_id = ids[i]
                x1, y1, x2, y2 = boxes[i].astype(int)

                # ensure mask is a single-channel uint8 image scaled to 0/255
                mask_uint8 = (mask.astype(np.uint8) * 255)
                mask_resized = cv2.resize(mask_uint8, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

                # find contours on the mask and draw them on the annotated frame
                contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(annotated_frame, contours, -1, (0, 255, 0), 2)

                # draw ID text just above the bounding box, with white text on
                # a filled black background for readability
                label = f'ID: {person_id}'
                tx, ty = int(x1), max(int(y1) - 10, 10)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated_frame, (tx, ty - th - 4), (tx + tw + 4, ty + 4), (0, 0, 0), -1)
                cv2.putText(annotated_frame, label, (tx + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # display the annotated frame once per input frame
    cv2.imshow("Segmented Frame", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()