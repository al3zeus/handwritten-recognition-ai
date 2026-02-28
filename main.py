import os
import cv2 as cv
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model(f'models\handwritten.keras')

canvas = np.ones((28, 28), dtype="uint8") * 255
drawing = False

print("DISCLAIMER")
print("It can makes mistakes.")
print("Press 'p' to predict")
print("Press 'q' to exit")
print("Press 'c' toc clear the canvas")

def draw(event, x, y, flags, param):
    global drawing
    if event == cv.EVENT_LBUTTONDOWN:
        drawing = True
        canvas[y, x] = 0
    elif event == cv.EVENT_MOUSEMOVE:
        if drawing:
            canvas[y, x] = 0
    elif event == cv.EVENT_LBUTTONUP:
        drawing = False

win_name = "Handwritten digits recognition."
cv.namedWindow(win_name, cv.WINDOW_NORMAL)
cv.setMouseCallback(win_name, draw)

while True:
    cv.imshow(win_name, canvas)
    key = cv.waitKey(1) & 0xFF

    if key == ord('q'):
        print("Thanks for trying it!")
        break
    elif key == ord('c'):
        canvas[:] = 255
    elif key == ord('p'):
        img = np.invert(np.array([canvas]))
        img = tf.keras.utils.normalize(img, axis=1)
        
        prediction = model.predict(img, verbose=0)
        print(f"Prediction: {np.argmax(prediction)}")

cv.destroyAllWindows()
