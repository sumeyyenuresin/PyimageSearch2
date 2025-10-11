import numpy as np
import cv2
import imutils

class MultiImageStitcher:
    def __init__(self):
        self.single_stitcher = None
    
    def set_stitcher(self, stitcher):
        self.single_stitcher = stitcher
    
    def stitch_multiple(self, images, show_intermediate=False):
        if len(images) < 2:
            return None
        
        result = images[0]
        
        for i in range(1, len(images)):
            if self.single_stitcher is None:
                return None
                
            stitched = self.single_stitcher.stitch([result, images[i]], 
                                                 ratio=0.75, 
                                                 reprojThresh=4.0, 
                                                 showMatches=False)
            
            if stitched is None:
                return result
            
            result = stitched
        
        return result

def crop_panorama(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)[1]
    
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    c = max(cnts, key=cv2.contourArea)
    
    mask = np.zeros(thresh.shape, dtype="uint8")
    (x, y, w, h) = cv2.boundingRect(c)
    cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    
    minRect = mask.copy()
    sub = mask.copy()
    
    while cv2.countNonZero(sub) > 0:
        minRect = cv2.erode(minRect, None)
        sub = cv2.subtract(minRect, thresh)
    
    cnts = cv2.findContours(minRect.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    c = max(cnts, key=cv2.contourArea)
    (x, y, w, h) = cv2.boundingRect(c)
    
    return image[y:y + h, x:x + w]

def create_sample_overlapping_images():
    img_width, img_height = 400, 300
    
    imageA = np.random.randint(0, 255, (img_height, img_width, 3), dtype=np.uint8)
    imageB = np.random.randint(0, 255, (img_height, img_width, 3), dtype=np.uint8)
    
    overlap_width = 100
    imageA[:, -overlap_width:] = imageB[:, :overlap_width]
    
    cv2.rectangle(imageA, (50, 50), (150, 150), (255, 0, 0), -1)
    cv2.rectangle(imageA, (200, 100), (300, 200), (0, 255, 0), -1)
    cv2.rectangle(imageB, (0, 80), (100, 180), (0, 0, 255), -1)
    cv2.rectangle(imageB, (150, 50), (250, 150), (255, 255, 0), -1)
    
    for i in range(20):
        x = np.random.randint(0, img_width)
        y = np.random.randint(0, img_height)
        cv2.circle(imageA, (x, y), 5, (255, 255, 255), -1)
        cv2.circle(imageB, (x, y), 5, (255, 255, 255), -1)
    
    return imageA, imageB