import cv2
import numpy as np
from simple_barcode_detection import detect

# Test için basit bir barkod resmi oluştur (dikey çizgiler)
def create_test_barcode():
    # 200x100 piksel boyutunda beyaz görüntü
    img = np.ones((100, 200, 3), dtype=np.uint8) * 255
    
    # Dikey siyah çizgiler ekle (barkod benzeri)
    for i in range(10, 190, 20):
        cv2.rectangle(img, (i, 20), (i+5, 80), (0, 0, 0), -1)
        cv2.rectangle(img, (i+10, 20), (i+12, 80), (0, 0, 0), -1)
    
    return img

# Test görüntüsü oluştur
test_img = create_test_barcode()

# Tespit et
print("Test barkod görüntüsü oluşturuluyor...")
box = detect(test_img)

if box is not None:
    print(" TEST BAŞARILI: Barkod tespit edildi!")
    cv2.drawContours(test_img, [box], -1, (0, 255, 0), 2)
    cv2.imshow("Test Barcode", test_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(" TEST BAŞARISIZ: Barkod tespit edilemedi!")

cv2.imwrite("test_barcode.png", test_img)
print("Test görüntüsü 'test_barcode.png' olarak kaydedildi.")