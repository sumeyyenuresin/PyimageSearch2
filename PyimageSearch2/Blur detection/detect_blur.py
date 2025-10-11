#!/usr/bin/env python3
"""
Klasör Tabanlı Bulanıklık Tespiti
PyImageSearch örneği - Klasördeki tüm resimleri kontrol etme

Kullanım:
    python detect_blur.py --images path/to/images --threshold 100
    python detect_blur.py -i C:/path/to/images -t 150
    
Çalıştırmadan önce: pip install opencv-python imutils
"""

from imutils import paths
import argparse
import cv2
import os

def variance_of_laplacian(image):
    """
    Görüntünün Laplacian varyansını hesaplar
    
    Args:
        image: Grayscale görüntü (numpy array)
    
    Returns:
        float: Laplacian varyans değeri (odak ölçüsü)
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()

def detect_blur_in_directory(images_path, threshold=100.0, show_images=False):
    """
    Bir klasördeki tüm görüntüleri analiz eder
    
    Args:
        images_path: Görüntülerin bulunduğu klasör yolu
        threshold: Bulanıklık eşiği (varsayılan: 100.0)
        show_images: Görüntüleri ekranda göster (varsayılan: False)
    
    Returns:
        list: Analiz sonuçları
    """
    # Görüntü dosyalarını bul
    image_paths = []
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    
    if os.path.isdir(images_path):
        for filename in os.listdir(images_path):
            if filename.lower().endswith(supported_formats):
                image_paths.append(os.path.join(images_path, filename))
    else:
        print(f"Klasör bulunamadı: {images_path}")
        return []
    
    if not image_paths:
        print(f"Desteklenen görüntü formatı bulunamadı: {images_path}")
        return []
    
    print(f"Toplam {len(image_paths)} görüntü bulundu.")
    print("-" * 80)
    print(f"{'Dosya Adı':<30} | {'Durum':<8} | {'FM Değeri':<10}")
    print("-" * 80)
    
    results = []
    
    for imagePath in image_paths:
        try:
            # Görüntüyü oku
            image = cv2.imread(imagePath)
            if image is None:
                print(f"Okunamadı: {imagePath}")
                continue
            
            # Grayscale'e çevir
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Laplacian varyansını hesapla
            fm = variance_of_laplacian(gray)
            
            # Sınıflandır
            is_blurry = fm < threshold
            label = "Bulanık" if is_blurry else "Net"
            
            result = {
                'filename': os.path.basename(imagePath),
                'path': imagePath,
                'focus_measure': fm,
                'is_blurry': is_blurry,
                'label': label
            }
            results.append(result)
            
            print(f"{os.path.basename(imagePath):<30} | {label:<8} | {fm:<10.2f}")
            
            # Görüntüyü göster (isteğe bağlı)
            if show_images:
                display = image.copy()
                cv2.putText(display, f"{label}: {fm:.2f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                cv2.imshow(os.path.basename(imagePath), display)
                key = cv2.waitKey(0) & 0xFF
                cv2.destroyWindow(os.path.basename(imagePath))
                if key == ord('q'):
                    break
                    
        except Exception as e:
            print(f"Hata ({os.path.basename(imagePath)}): {e}")
    
    # Özet istatistikler
    if results:
        print("-" * 80)
        total_count = len(results)
        blurry_count = sum(1 for r in results if r['is_blurry'])
        sharp_count = total_count - blurry_count
        avg_fm = sum(r['focus_measure'] for r in results) / total_count
        
        print(f"ÖZET İSTATİSTİKLER:")
        print(f"Toplam görüntü: {total_count}")
        print(f"Net görüntü: {sharp_count} (%{sharp_count/total_count*100:.1f})")
        print(f"Bulanık görüntü: {blurry_count} (%{blurry_count/total_count*100:.1f})")
        print(f"Ortalama FM: {avg_fm:.2f}")
        print(f"Kullanılan eşik: {threshold}")
    
    return results

def main():
    """Ana fonksiyon - command line arguments ile çalışır"""
    ap = argparse.ArgumentParser(description='Klasördeki görüntülerde bulanıklık tespiti')
    ap.add_argument("-i", "--images", required=True,
                    help="Görüntülerin bulunduğu klasör yolu")
    ap.add_argument("-t", "--threshold", type=float, default=100.0,
                    help="Bulanıklık eşiği (varsayılan: 100.0)")
    ap.add_argument("-s", "--show", action="store_true",
                    help="Görüntüleri ekranda göster")
    args = ap.parse_args()
    
    print("Klasör Tabanlı Bulanıklık Tespiti")
    print("=" * 50)
    print(f"Klasör: {args.images}")
    print(f"Eşik: {args.threshold}")
    print("=" * 50)
    
    # Analizi çalıştır
    results = detect_blur_in_directory(args.images, args.threshold, args.show)
    
    return results

if __name__ == "__main__":
    main()