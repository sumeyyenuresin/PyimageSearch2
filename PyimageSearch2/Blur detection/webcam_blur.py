#!/usr/bin/env python3
"""
Webcam Bulanıklık Tespiti
PyImageSearch örneği - Canlı kamera ile anlık bulanıklık tespiti

Kullanım:
    python webcam_blur.py
    python webcam_blur.py --threshold 150 --camera 1
    
Çalıştırmadan önce: pip install opencv-python numpy matplotlib
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse

def variance_of_laplacian(image):
    """
    Görüntünün Laplacian varyansını hesaplar
    
    Args:
        image: Grayscale görüntü (numpy array)
    
    Returns:
        float: Laplacian varyans değeri (odak ölçüsü)
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()

def webcam_blur_detection(threshold=100.0, src=0, max_duration=None):
    """
    Webcam ile canlı bulanıklık tespiti
    
    Args:
        threshold: Bulanıklık eşiği
        src: Kamera kaynağı (0: varsayılan kamera)
        max_duration: Maksimum çalışma süresi (saniye) - None ise sınırsız
    
    Returns:
        list: Focus measure değerleri listesi
    """
    print(f"Kamera başlatılıyor... (Kamera: {src})")
    print(f"Eşik değeri: {threshold}")
    if max_duration:
        print(f"Maksimum süre: {max_duration} saniye")
    print("Çıkmak için 'q' tuşuna basın")
    print("-" * 50)
    
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Kamera {src} açılamadı!")
        # Alternatif kamera kaynaklarını dene
        for alt_src in range(1, 5):
            print(f"Kamera {alt_src} deneniyor...")
            cap = cv2.VideoCapture(alt_src)
            if cap.isOpened():
                print(f"Alternatif kamera bulundu: {alt_src}")
                break
        else:
            print("Hiçbir kamera kaynağı bulunamadı!")
            return []
    
    # Kamera ayarları
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    start_time = time.time()
    frame_count = 0
    focus_measures = []
    
    print("Kamera aktif - Canlı bulanıklık tespiti başlatıldı")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kare okunamadı!")
                break
            
            # Grayscale'e çevir
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Focus measure hesapla
            fm = variance_of_laplacian(gray)
            focus_measures.append(fm)
            
            # Sınıflandır
            label = "NET" if fm >= threshold else "BULANIK"
            color = (0, 255, 0) if fm >= threshold else (0, 0, 255)  # Yeşil: Net, Kırmızı: Bulanık
            
            # Text overlay
            text = f"{label}: {fm:.2f}"
            cv2.putText(frame, text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Eşik çizgisi göster
            cv2.putText(frame, f"Esik: {threshold}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Frame sayısı ve süre
            elapsed = time.time() - start_time
            cv2.putText(frame, f"Sure: {elapsed:.1f}s Frame: {frame_count+1}", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            frame_count += 1
            
            # Her 30 frame'de bir konsola rapor ver
            if frame_count % 30 == 0:
                avg_fm = np.mean(focus_measures[-30:])
                print(f"Süre: {elapsed:.1f}s | Frame: {frame_count} | Ortalama FM: {avg_fm:.2f} | Son: {label}")
            
            # Pencerede göster
            cv2.imshow("Webcam Bulaniklik Tespiti (Cikmak icin 'q')", frame)
            
            # Klavye kontrolü
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Kullanıcı tarafından durduruldu")
                break
            elif key == ord('s'):
                # Screenshot kaydet
                filename = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Screenshot kaydedildi: {filename}")
            
            # Maksimum süre kontrolü
            if max_duration and elapsed > max_duration:
                print(f"{max_duration} saniye tamamlandı, test sonlandırılıyor...")
                break
                
    except KeyboardInterrupt:
        print("\nKeyboard interrupt ile durduruldu")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
    
    # İstatistikler
    if focus_measures:
        print("\n" + "=" * 60)
        print("TEST İSTATİSTİKLERİ")
        print("=" * 60)
        print(f"Toplam frame: {len(focus_measures)}")
        print(f"Test süresi: {elapsed:.1f} saniye")
        print(f"Ortalama FPS: {len(focus_measures)/elapsed:.1f}")
        print(f"Ortalama FM: {np.mean(focus_measures):.2f}")
        print(f"Min FM: {np.min(focus_measures):.2f}")
        print(f"Max FM: {np.max(focus_measures):.2f}")
        print(f"Standart sapma: {np.std(focus_measures):.2f}")
        
        # Bulanıklık oranı
        blurry_count = sum(1 for fm in focus_measures if fm < threshold)
        sharp_count = len(focus_measures) - blurry_count
        print(f"Net frame: {sharp_count} (%{sharp_count/len(focus_measures)*100:.1f})")
        print(f"Bulanık frame: {blurry_count} (%{blurry_count/len(focus_measures)*100:.1f})")
        
        # Grafik çiz
        plt.figure(figsize=(12, 8))
        
        # Zaman serisi
        plt.subplot(2, 2, 1)
        time_points = np.linspace(0, elapsed, len(focus_measures))
        plt.plot(time_points, focus_measures, 'b-', alpha=0.7, linewidth=1)
        plt.axhline(y=threshold, color='r', linestyle='--', label=f'Eşik: {threshold}')
        plt.xlabel('Zaman (saniye)')
        plt.ylabel('Focus Measure')
        plt.title('Zaman İçinde Focus Measure')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Histogram
        plt.subplot(2, 2, 2)
        plt.hist(focus_measures, bins=30, alpha=0.7, edgecolor='black')
        plt.axvline(x=threshold, color='r', linestyle='--', label=f'Eşik: {threshold}')
        plt.axvline(x=np.mean(focus_measures), color='g', linestyle='-', 
                   label=f'Ortalama: {np.mean(focus_measures):.2f}')
        plt.xlabel('Focus Measure')
        plt.ylabel('Frekans')
        plt.title('Focus Measure Dağılımı')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Hareketli ortalama
        plt.subplot(2, 2, 3)
        window_size = min(50, len(focus_measures) // 10)
        if window_size > 1:
            moving_avg = np.convolve(focus_measures, np.ones(window_size)/window_size, mode='valid')
            time_avg = np.linspace(0, elapsed, len(moving_avg))
            plt.plot(time_avg, moving_avg, 'g-', linewidth=2, label=f'Hareketli Ort. ({window_size} frame)')
            plt.axhline(y=threshold, color='r', linestyle='--', label=f'Eşik: {threshold}')
            plt.xlabel('Zaman (saniye)')
            plt.ylabel('Focus Measure')
            plt.title('Hareketli Ortalama')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Bulanıklık oranı pasta grafiği
        plt.subplot(2, 2, 4)
        labels = ['Net', 'Bulanık']
        sizes = [sharp_count, blurry_count]
        colors = ['lightgreen', 'lightcoral']
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('Net vs Bulanık Frame Oranı')
        
        plt.tight_layout()
        plt.show()
        
        return focus_measures
    
    return []

def main():
    """Ana fonksiyon - command line arguments ile çalışır"""
    parser = argparse.ArgumentParser(description='Webcam ile canlı bulanıklık tespiti')
    parser.add_argument("-t", "--threshold", type=float, default=100.0,
                       help="Bulanıklık eşiği (varsayılan: 100.0)")
    parser.add_argument("-c", "--camera", type=int, default=0,
                       help="Kamera kaynağı (varsayılan: 0)")
    parser.add_argument("-d", "--duration", type=int, default=None,
                       help="Maksimum test süresi (saniye)")
    
    args = parser.parse_args()
    
    print("Webcam Bulanıklık Tespiti")
    print("=" * 40)
    
    # Test başlat
    results = webcam_blur_detection(
        threshold=args.threshold,
        src=args.camera,
        max_duration=args.duration
    )
    
    if results:
        print(f"\nTest tamamlandı. {len(results)} frame analiz edildi.")
    else:
        print("Test başarısız oldu veya hiç frame analiz edilemedi.")

if __name__ == "__main__":
    main()