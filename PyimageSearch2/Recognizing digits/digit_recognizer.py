from imutils.perspective import four_point_transform
import cv2
from digit_utils import *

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

class DigitRecognizer:
    def __init__(self):
        self.digits_lookup = DIGITS_LOOKUP
    
    def process_image(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image, gray, blurred, edged = preprocess_image(image)
        
        displayCnt = find_display_contour(edged)
        if displayCnt is None:
            raise ValueError("Could not find display contour")
        
        warped = four_point_transform(gray, displayCnt.reshape(4,2))
        output = four_point_transform(image, displayCnt.reshape(4,2))
        
        thresh = apply_threshold_and_morphology(warped)
        
        digitCnts = find_digit_contours(thresh)
        
        digits = []
        for c in digitCnts:
            (x,y,w,h) = cv2.boundingRect(c)
            roi = thresh[y:y+h, x:x+w]
            
            segments = extract_segments(roi, w, h)
            segment_pattern = analyze_segments(roi, segments)
            digit = recognize_digit(segment_pattern, self.digits_lookup)
            
            digits.append((digit, (x,y,w,h)))
            
            cv2.rectangle(output, (x,y), (x+w, y+h), (0,255,0), 1)
            text = str(digit) if digit is not None else "?"
            cv2.putText(output, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)
        
        return {
            'original': image,
            'threshold': thresh,
            'output': output,
            'digits': [d for (d,_) in digits],
            'positions': [(x,y,w,h) for (_,(x,y,w,h)) in digits]
        }

def main():
    recognizer = DigitRecognizer()
    try:
        result = recognizer.process_image("example.jpg")
        
        print("Detected digits:", result['digits'])
        
        cv2.imshow("Input", result['original'])
        cv2.imshow("Threshold", result['threshold'])
        cv2.imshow("Output", result['output'])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()