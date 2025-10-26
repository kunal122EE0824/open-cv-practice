import cv2
from ultralytics import YOLO
import numpy as np
from collections import defaultdict, deque


# ---------------------------------------------------------------------------
# people_with_trail.py
#
# Simple demo that runs YOLOv8 tracking on a video and draws per-object
# bounding boxes, ID labels and trailing paths (history of centroids).
#
# Key behaviors:
# - Each tracked object gets an internal YOLO tracker id (oid). After the
#   object is observed for a few frames (controlled by `appear` counters), we
#   assign a stable numeric SID (sid) exposed on-screen.
# - Trails are stored as deques of recent centroids and drawn as lines.
# - Objects not seen for `MISSING_TIMEOUT` frames are pruned so old trails
#   don't pile up indefinitely.
# - Colors are generated deterministically from the SID so the same object
#   keeps the same color each time it appears.
#
# Edit MISSING_TIMEOUT and the deque maxlen to tune trail persistence.
# ---------------------------------------------------------------------------

# load model and video file
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("45686-446485357_tiny.mp4")

# mapping from tracker object id (oid) -> displayed numeric id (sid)
id_map = {}
nex_id = 1

# trail: oid -> deque of recent (cx, cy) points
trail = defaultdict(lambda: deque(maxlen=30))  # maxlen controls trail length

# simple counters and bookkeeping
appear = defaultdict(int)      # how many frames we've seen this oid
last_seen = defaultdict(int)   # last frame index where oid was observed
frame_idx = 0                  # running frame counter
MISSING_TIMEOUT = 60           # prune objects not seen for this many frames


# Deterministic color generator for SIDs
def color_for_id(sid: int):
    """Return a visible BGR color tuple for a given sid deterministically.

    We avoid calling np.random.seed to not change the global RNG state.
    """
    h = hash(int(sid))
    # keep values in a visible range (60..255)
    r = 60 + (h & 0xFF)
    g = 60 + ((h >> 8) & 0xFF)
    b = 60 + ((h >> 16) & 0xFF)
    return (int(r % 196) + 60, int(g % 196) + 60, int(b % 196) + 60)


while True:
    # read a frame from the video; break at EOF or read error
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    # run YOLO tracker for 'person' class (class id 0). persist=True keeps the
    # internal tracker state across frames so res[0].boxes.id contains consistent
    # tracker OIDs.
    res = model.track(frame, classes=[0], persist=True, verbose=False)

    # make a copy for drawing annotations
    annotated_frame = frame.copy()

    # check that detection/tracking produced boxes with ids
    if len(res) > 0 and getattr(res[0].boxes, 'id', None) is not None:
        boxes = res[0].boxes.xyxy.numpy()  # Nx4 array [x1,y1,x2,y2]
        ids = res[0].boxes.id.numpy()     # Nx1 array of internal tracker ids

        # iterate each detection
        for box, oid in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # centroid

            # record this observation
            appear[oid] += 1
            last_seen[oid] = frame_idx

            # only assign a displayed SID after we've seen a stable number of
            # frames. This reduces flicker from spurious / short detections.
            if appear[oid] >= 5 and oid not in id_map:
                id_map[oid] = nex_id
                nex_id += 1

            # if this oid has an assigned SID, append centroid to its trail
            if oid in id_map:
                sid = id_map[oid]
                trail[oid].append((cx, cy))

                # draw bounding box with the SID's color
                box_color = color_for_id(sid)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)

                # draw a filled label background and then black text on top for
                # readability regardless of the video background
                label = f"ID: {sid}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                # position label just above the box, but clamp to frame top
                lx = max(x1, 0)
                ly = max(y1 - h - 6, 0)
                cv2.rectangle(annotated_frame, (lx, ly), (lx + w + 6, ly + h + 6), box_color, -1)
                cv2.putText(annotated_frame, label, (lx + 3, ly + h + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                # small dot at centroid to make the trail origin clearer
                cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1)

    # draw trails for all active objects (requires at least 2 points)
    for oid, points in trail.items():
        if len(points) >= 2 and oid in id_map:
            sid = id_map.get(oid)
            trail_color = color_for_id(sid)
            pts = list(points)
            for i in range(1, len(pts)):
                cv2.line(annotated_frame, pts[i - 1], pts[i], trail_color, 2)

    # prune objects that haven't been seen recently to prevent old trails
    # from accumulating. We remove their trail, counters, and assigned SID so
    # if they reappear later they will get a fresh SID.
    to_remove = []
    for oid in list(trail.keys()):
        if frame_idx - last_seen.get(oid, -9999) > MISSING_TIMEOUT:
            to_remove.append(oid)
    for oid in to_remove:
        trail.pop(oid, None)
        appear.pop(oid, None)
        last_seen.pop(oid, None)
        id_map.pop(oid, None)

    # show the annotated frame once per iteration
    cv2.imshow("People with Trail", annotated_frame)
    if cv2.waitKey(1) & 0xFF == 27:  # press Esc to quit
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
            