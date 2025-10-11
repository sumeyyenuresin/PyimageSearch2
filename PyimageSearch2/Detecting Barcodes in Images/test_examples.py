import cv2
import numpy as np
from detect_barcode import detect_barcode

def test_single_image():
    image_path = "test_barcode.jpg"
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Görüntü bulunamadı: {image_path}")
        return
    
    box, processed = detect_barcode(image)
    
    if box is None:
        print("Barkod bulunamadı.")
        cv2.imshow("Processed", processed)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    
    output = image.copy()
    cv2.drawContours(output, [box], -1, (0, 255, 0), 3)
    
    cv2.imshow("Original", image)
    cv2.imshow("Processed", processed)
    cv2.imshow("Detected Barcode", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def test_multiple_images():
    import os
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    current_dir = os.path.dirname(__file__)
    
    for file in os.listdir(current_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            print(f"Testing: {file}")
            
            image = cv2.imread(os.path.join(current_dir, file))
            if image is None:
                continue
                
            box, processed = detect_barcode(image)
            
            if box is not None:
                output = image.copy()
                cv2.drawContours(output, [box], -1, (0, 255, 0), 3)
                output_filename = f"detected_{file}"
                cv2.imwrite(output_filename, output)
                print(f"  Barkod bulundu! Sonuç kaydedildi: {output_filename}")
            else:
                print("  Barkod bulunamadı.")

def create_sample_barcode():
    try:
        from barcode import Code128
        from barcode.writer import ImageWriter
        
        code = Code128('123456789012', writer=ImageWriter())
        code.save('sample_barcode')
        print("Örnek barkod oluşturuldu: sample_barcode.png")
        
    except ImportError:
        print("python-barcode kütüphanesi bulunamadı.")
        print("Kurulum için: pip install python-barcode[images]")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "multiple":
            test_multiple_images()
        elif sys.argv[1] == "create":
            create_sample_barcode()
        else:
            print("Kullanım: python test_examples.py [multiple|create]")
    else:
        test_single_image()