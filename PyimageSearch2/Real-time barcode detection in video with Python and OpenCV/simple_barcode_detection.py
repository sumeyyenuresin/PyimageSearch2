import numpy as np
import cv2
import imutils

def detect(image):
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	
	ddepth = cv2.cv.CV_32F if imutils.is_cv2() else cv2.CV_32F
	gradX = cv2.Sobel(gray, ddepth=ddepth, dx=1, dy=0, ksize=-1)
	gradY = cv2.Sobel(gray, ddepth=ddepth, dx=0, dy=1, ksize=-1)
	
	gradient = cv2.subtract(gradX, gradY)
	gradient = cv2.convertScaleAbs(gradient)
	
	blurred = cv2.blur(gradient, (9, 9))
	
	# Birden fazla eşik değeri dene
	thresholds = [225, 200, 180, 160, 140]
	for threshold_val in thresholds:
		(_, thresh) = cv2.threshold(blurred, threshold_val, 255, cv2.THRESH_BINARY)
		
		# Farklı kernel boyutları dene
		kernels = [(21, 7), (15, 5), (25, 9), (11, 3)]
		for kw, kh in kernels:
			kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
			closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
			
			# Daha az agresif erosion/dilation
			closed = cv2.erode(closed, None, iterations=2)
			closed = cv2.dilate(closed, None, iterations=2)
			
			cnts = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL,
				cv2.CHAIN_APPROX_SIMPLE)
			cnts = imutils.grab_contours(cnts)
			
			if len(cnts) > 0:
				# En büyük konturun alanını kontrol et
				c = sorted(cnts, key=cv2.contourArea, reverse=True)[0]
				area = cv2.contourArea(c)
				
				# Minimum alan kontrolü (çok küçük alanları filtrele)
				if area > 500:  # Minimum 500 piksel alan
					rect = cv2.minAreaRect(c)
					box = cv2.cv.BoxPoints(rect) if imutils.is_cv2() else cv2.boxPoints(rect)
					box = np.array(box, dtype=np.int32)
					return box
	
	return None