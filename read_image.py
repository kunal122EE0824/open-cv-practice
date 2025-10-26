import cv2

IMG1=cv2.imread(r"C:\Users\Kunal\Desktop\kunal\cpp\linked list\hands_on_cv\hands_on_cv\lecture_1\k1.jpg")
cv2.imshow("Image",IMG1)
cv2.waitKey(0)

cv2.imwrite("copy.jpg",IMG1) 