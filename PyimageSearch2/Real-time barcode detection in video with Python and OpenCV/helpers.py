import cv2
import numpy as np
from pyzbar.pyzbar import decode

def crop_rotated_rect(image, box):
    rect = cv2.minAreaRect(box)
    box_pts = cv2.boxPoints(rect)
    box_pts = np.float32(box_pts)

    width = int(rect[1][0])
    height = int(rect[1][1])
    if width == 0 or height == 0:
        return None

    dst = np.array([[0, height-1],
                    [0, 0],
                    [width-1, 0],
                    [width-1, height-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(box_pts, dst)
    warped = cv2.warpPerspective(image, M, (width, height))
    return warped

def decode_barcodes(warped):
    decoded = decode(warped)
    results = []
    for d in decoded:
        results.append((d.type, d.data.decode("utf-8"), d.rect))
    return results