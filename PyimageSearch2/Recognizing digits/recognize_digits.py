from imutils.perspective import four_point_transform
from imutils import contours
import imutils
import cv2
import numpy as np
import argparse

DIGITS_LOOKUP = {
    (1, 1, 1, 0, 1, 1, 1): 0,
    (0, 0, 1, 0, 0, 1, 0): 1,
    (1, 0, 1, 1, 1, 1, 0): 2,
    (1, 0, 1, 1, 0, 1, 1): 3,
    (0, 1, 1, 1, 0, 1, 0): 4,
    (1, 1, 0, 1, 0, 1, 1): 5,
    (1, 1, 0, 1, 1, 1, 1): 6,
    (1, 0, 1, 0, 0, 1, 0): 7,
    (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9
}

def main(imagePath):
    image = cv2.imread(imagePath)
    if image is None:
        raise SystemExit("Image not found: {}".format(imagePath))

    image = imutils.resize(image, height=500)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blurred, 50, 200, 255)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    displayCnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            displayCnt = approx
            break

    if displayCnt is None:
        raise SystemExit("Could not find display contour")

    warped = four_point_transform(gray, displayCnt.reshape(4,2))
    output = four_point_transform(image, displayCnt.reshape(4,2))

    thresh = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1,5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    digitCnts = []
    for c in cnts:
        (x,y,w,h) = cv2.boundingRect(c)
        if w >= 15 and h >= 30:
            digitCnts.append(c)

    digitCnts = contours.sort_contours(digitCnts, method="left-to-right")[0]

    digits = []
    for c in digitCnts:
        (x,y,w,h) = cv2.boundingRect(c)
        roi = thresh[y:y+h, x:x+w]
        (roiH, roiW) = roi.shape
        dW = int(roiW * 0.25)
        dH = int(roiH * 0.15)
        dHC = int(roiH * 0.05)

        segments = [
            ((0, 0), (w, dH)),                     
            ((0, 0), (dW, h//2)),                 
            ((w - dW, 0), (w, h//2)),             
            ((0, (h//2) - dHC), (w, (h//2) + dHC)),
            ((0, h//2), (dW, h)),                 
            ((w - dW, h//2), (w, h)),             
            ((0, h - dH), (w, h))                 
        ]

        on = []
        for (i, ((xA, yA), (xB, yB))) in enumerate(segments):
            segROI = roi[yA:yB, xA:xB]
            total = cv2.countNonZero(segROI)
            area = (xB - xA) * (yB - yA)
            if area == 0:
                on.append(0)
            else:
                if (total / float(area)) > 0.5:
                    on.append(1)
                else:
                    on.append(0)

        onTuple = tuple(on)
        digit = DIGITS_LOOKUP.get(onTuple, None)
        digits.append((digit, (x,y,w,h)))
        cv2.rectangle(output, (x,y), (x+w, y+h), (0,255,0), 1)
        text = str(digit) if digit is not None else "?"
        cv2.putText(output, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)

    print("Detected digits:", [d for (d,_) in digits])
    cv2.imshow("Input", image)
    cv2.imshow("Warped / Threshold", thresh)
    cv2.imshow("Output", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=False, default="example.jpg",
        help="path to input image")
    args = vars(ap.parse_args())
    main(args["image"])