import cv2
import numpy as np
import imutils
from imutils.perspective import four_point_transform
from imutils import contours

def debug_contour_detection(imagePath):
    print(f"Görüntü yükleniyor: {imagePath}")
    image = cv2.imread(imagePath)
    
    if image is None:
        print("❌ Görüntü bulunamadı!")
        return
    
    print("✅ Görüntü başarıyla yüklendi")
    
    # Ön işleme
    image = imutils.resize(image, height=500)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    
    # Farklı Canny parametreleri deneyelim
    edge_params = [
        (30, 150),   # Düşük eşik
        (50, 200),   # Varsayılan
        (100, 300),  # Yüksek eşik
    ]
    
    for i, (low, high) in enumerate(edge_params):
        print(f"\n--- Canny Parametreleri: {low}, {high} ---")
        edged = cv2.Canny(blurred, low, high, 255)
        
        # Konturları bul
        cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        
        print(f"Toplam kontur sayısı: {len(cnts)}")
        
        # En büyük 5 konturu kontrol et
        for j, c in enumerate(cnts[:5]):
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            
            print(f"Kontur {j+1}: Alan={area:.0f}, Köşe sayısı={len(approx)}")
            
            if len(approx) == 4:
                print(f"✅ 4 köşeli kontur bulundu! (Kontur {j+1})")
                
                # Bu konturu göster
                result_img = image.copy()
                cv2.drawContours(result_img, [approx], -1, (0, 255, 0), 3)
                cv2.imshow(f"Bulunan LCD Kontur - Canny({low},{high})", result_img)
                cv2.imshow(f"Kenar Görüntüsü - Canny({low},{high})", edged)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                return approx
    
    print("❌ Hiçbir parametreyle 4 köşeli kontur bulunamadı!")
    
    # Son deneme: Daha esnek yaklaşım
    print("\n--- Esnek Yaklaşım Deneniyor ---")
    edged = cv2.Canny(blurred, 30, 150)
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    
    for j, c in enumerate(cnts[:10]):  # İlk 10 konturu kontrol et
        peri = cv2.arcLength(c, True)
        # Daha esnek tolerans
        for epsilon in [0.01, 0.02, 0.03, 0.05]:
            approx = cv2.approxPolyDP(c, epsilon * peri, True)
            if len(approx) == 4:
                print(f"✅ Esnek yaklaşımla bulundu! Kontur {j+1}, Epsilon: {epsilon}")
                result_img = image.copy()
                cv2.drawContours(result_img, [approx], -1, (0, 255, 0), 3)
                cv2.imshow("Bulunan LCD Kontur (Esnek)", result_img)
                cv2.imshow("Kenar Görüntüsü", edged)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                return approx
    
    print("❌ Hiçbir yöntemle LCD kontur bulunamadı!")
    print("📸 Lütfen şu özelliklerde bir görüntü kullanın:")
    print("  - Dikdörtgen LCD ekran çerçevesi")
    print("  - İyi kontrast")
    print("  - Net kenarlar")
    print("  - Düz açıdan çekilmiş")

# Test et
if __name__ == "__main__":
    debug_contour_detection("example.jpg")