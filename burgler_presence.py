import cv2

# Start webcam capture
cap = cv2.VideoCapture(0)

frames = []   # Store recent grayscale frames
gap = 5       # Gap between frames for motion comparison
count = 0     # Frame counter

while True:
    ret, frame = cap.read()  # ret=True if frame read successfully, frame = current image
    if not ret:
        break  # Stop if camera feed fails

    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert frame to grayscale
    frames.append(grey)

    # Keep only (gap + 1) frames for comparison
    if len(frames) > gap + 1:
        frames.pop(0)

    # Display frame count on video
    cv2.putText(frame, f"Frame count:{count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Start motion detection once enough frames collected
    if len(frames) > gap:
        diff = cv2.absdiff(frames[0], frames[-1])  # Difference between oldest & latest frame

        # Convert to binary image: highlight motion areas
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        # (ignore first output: threshold value used)

        # Find contours (object boundaries) in the thresholded image
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        # contours = outlines of white areas (motion)
        # _ = hierarchy (ignored since unused)

        for cnt in contours:
            if cv2.contourArea(cnt) < 1000:  # Skip small irrelevant movements
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, "Burglar Alert!", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Check if significant motion is present
        motion = any(cv2.contourArea(cnt) >= 1000 for cnt in contours)
        if motion:
            cv2.putText(frame, "Motion Detected", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imwrite(f"burglar_{count}.jpg", frame)
            print("Burglar detected! Image saved.")

    # Show video with annotations
    cv2.imshow("Burglar Detection", frame)
    count += 1

    # Exit when 'Esc' key is pressed
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()


"""
----------------- SUMMARY OF DISCUSSIONS -----------------

ret, frame = cap.read()
    → ret = True/False (whether frame captured)
      frame = actual image (NumPy array)
    → Prevents errors if camera fails

cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    → Converts grayscale 'diff' into black-white mask
      Pixels > 30 → 255 (white), else 0 (black)
    → '_' ignores the returned threshold value

cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    → Finds outlines (boundaries) of white motion regions
    → contours = list of detected shapes
      _ = hierarchy info (ignored)
----------------------------------------------------------
"""
