import cv2
import numpy as np

# Create a black canvas of size 512x512 with 3 color channels (RGB)
canvas = np.zeros((512, 512, 3), dtype=np.uint8)

# Draw a blue line from top-left (0,0) to bottom-right (511,511)
cv2.line(canvas, (0, 0), (511, 511), (0, 255, 0), 15)

# Draw a red rectangle in the top-right corner
cv2.rectangle(canvas, (384, 0), (510, 128), (255, 0, 0), -1)

# Add white text at the bottom of the canvas
cv2.putText(canvas, "OpenCV text addition", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

# Display the image in a window
cv2.imshow("Canvas with shapes", canvas)

# Wait indefinitely until a key is pressed
cv2.waitKey(0)

# Close all OpenCV windows
cv2.destroyAllWindows()
