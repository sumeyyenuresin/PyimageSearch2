import cv2
import numpy as np
import imutils
from imutils import paths
import argparse

def detect_barcode(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gradX = cv2.Sobel(gray, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    gradY = cv2.Sobel(gray, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=-1)

    gradient = cv2.subtract(gradX, gradY)
    gradient = cv2.convertScaleAbs(gradient)

    blurred = cv2.blur(gradient, (9, 9))
    _, thresh = cv2.threshold(blurred, 225, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    closed = cv2.erode(closed, None, iterations=4)
    closed = cv2.dilate(closed, None, iterations=4)

    cnts = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    if not cnts:
        return None, None

    c = sorted(cnts, key=cv2.contourArea, reverse=True)[0]

    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    box = np.int0(box)

    return box, closed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="path to input image")
    ap.add_argument("-o", "--output", required=False, help="optional output path")
    args = vars(ap.parse_args())

    image = cv2.imread(args["image"])
    if image is None:
        raise SystemExit("Image not found: {}".format(args["image"]))

    image = imutils.resize(image, width=800)

    box, processed = detect_barcode(image)
    if box is None:
        print("Barkod bulunamadı.")
        cv2.imshow("Processed", processed if processed is not None else np.zeros((10,10), dtype="uint8"))
        cv2.waitKey(0)
        return

    output = image.copy()
    cv2.drawContours(output, [box], -1, (0, 255, 0), 3)
    cv2.imshow("Output", output)
    cv2.imshow("Processed", processed)
    cv2.waitKey(0)

    if args.get("output"):
        cv2.imwrite(args["output"], output)
        print("Saved:", args["output"])

if __name__ == "__main__":
    main()