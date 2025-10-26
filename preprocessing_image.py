import cv2
import sys

# --- Configuration ---
# NOTE: This script requires an image file named 'sreedath.jpeg' to be in the same folder.
IMAGE_FILE = 'copy.jpg'
RESIZE_DIMENSIONS = (640, 480) # Width, Height

# 1. Read the original image
# cv2.imread loads the image in BGR format
img = cv2.imread(IMAGE_FILE)

# Check if the image was loaded successfully
if img is None:
    print(f"Error: Could not load image file '{IMAGE_FILE}'.")
    print("Please make sure the image file exists in the current directory.")
    sys.exit()

# --- Image Processing Operations ---

# 2. Resize the image to 640x480 pixels
resizing = cv2.resize(img, RESIZE_DIMENSIONS)

# 3. Convert the original image to grayscale (Grey)
grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. Apply Gaussian Blur to the original image (Blurring)
# Kernel size is (2, 2), standard deviation in X and Y directions is 0 (auto-calculated)
blurring = cv2.GaussianBlur(img, (5, 5), 0)

# 5. Detect edges using the Canny algorithm (Edges)
# The last two arguments are the threshold values (minVal=100, maxVal=200)
edges = cv2.Canny(img, 100, 200)


# --- Display Results ---

# Display all processed images in separate windows
cv2.imshow('Original Image', img)
cv2.imshow('Resized Image (640x480)', resizing)
cv2.imshow('Grey Image', grey)
cv2.imshow('Blurring Image', blurring)
cv2.imshow('Edges Image (Canny)', edges)

# Wait indefinitely until a key is pressed (0 means wait forever)
cv2.waitKey(0)

# Close all the image windows
cv2.destroyAllWindows()

print("All image windows closed.")