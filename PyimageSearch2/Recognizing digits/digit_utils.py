import cv2
import numpy as np
from imutils import contours
import imutils

def preprocess_image(image, height=500):
    image = imutils.resize(image, height=height)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blurred, 50, 200, 255)
    return image, gray, blurred, edged

def find_display_contour(edged):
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
    return displayCnt

def apply_threshold_and_morphology(warped):
    thresh = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1,5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return thresh

def find_digit_contours(thresh, min_width=15, min_height=30):
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    digitCnts = []
    for c in cnts:
        (x,y,w,h) = cv2.boundingRect(c)
        if w >= min_width and h >= min_height:
            digitCnts.append(c)

    digitCnts = contours.sort_contours(digitCnts, method="left-to-right")[0]
    return digitCnts

def extract_segments(roi, w, h):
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
    return segments

def analyze_segments(roi, segments, threshold=0.5):
    on = []
    for (i, ((xA, yA), (xB, yB))) in enumerate(segments):
        segROI = roi[yA:yB, xA:xB]
        total = cv2.countNonZero(segROI)
        area = (xB - xA) * (yB - yA)
        if area == 0:
            on.append(0)
        else:
            if (total / float(area)) > threshold:
                on.append(1)
            else:
                on.append(0)
    return tuple(on)

def recognize_digit(segment_pattern, digits_lookup):
    return digits_lookup.get(segment_pattern, None)