#!/usr/bin/env python3
"""
Eşik Değeri Analizi ve Optimizasyonu
PyImageSearch örneği - Farklı bulanıklık seviyelerinde FM analizi

Kullanım:
    python threshold_analysis.py
    python threshold_analysis.py --save-plots
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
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

def analyze_blur_threshold(save_plots=False):
    """Farklı Gaussian blur seviyelerinde FM değerlerini analiz eder"""
    
    print("Eşik Değeri Analizi Başlatılıyor...")
    print("=" * 50)
    
    # Daha detaylı test görüntüsü oluştur
    base_image = np.zeros((400, 400), dtype=np.uint8)
    
    # Karmaşık desenler ekle
    for i in range(5):
        cv2.rectangle(base_image, (50*i, 50*i), (350-50*i, 350-50*i), 50*(i+1), 2)
    
    # Çizgiler ve daireler ekle
    cv2.line(base_image, (0, 200), (400, 200), 128, 2)
    cv2.line(base_image, (200, 0), (200, 400), 128, 2)
    cv2.circle(base_image, (200, 200), 100, 200, 2)
    cv2.circle(base_image, (200, 200), 50, 255, 2)
    
    # Metin ekle
    cv2.putText(base_image, 'TEST', (150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    
    # Farklı blur seviyelerini test et
    blur_levels = [0, 1, 3, 5, 7, 9, 11, 15, 21, 31]
    blur_results = []
    
    print("Blur seviyelerini test ediliyor...")
    
    # Blur analizini görselleştir
    fig, axes = plt.subplots(2, 5, figsize=(15, 8))
    axes = axes.flatten()
    
    for i, blur_size in enumerate(blur_levels):
        if blur_size == 0:
            blurred = base_image.copy()
            title = "Orijinal"
        else:
            # Gaussian blur uygula (blur_size tek sayı olmalı)
            blurred = cv2.GaussianBlur(base_image, (blur_size, blur_size), blur_size/3)
            title = f"Blur: {blur_size}"
        
        # FM hesapla
        fm = variance_of_laplacian(blurred)
        blur_results.append((blur_size, fm))
        
        print(f"Blur seviyesi {blur_size:2d}: FM = {fm:8.2f}")
        
        # Görüntüyü göster
        axes[i].imshow(blurred, cmap='gray')
        axes[i].set_title(f'{title}\\nFM: {fm:.1f}')
        axes[i].axis('off')
    
    plt.suptitle('Farklı Blur Seviyelerinde Focus Measure Değerleri', fontsize=14)
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('blur_levels_comparison.png', dpi=300, bbox_inches='tight')
        print("Blur seviyesi karşılaştırması kaydedildi: blur_levels_comparison.png")
    
    plt.show()
    
    # FM değerlerini analiz et
    blur_sizes = [x[0] for x in blur_results]
    fm_values = [x[1] for x in blur_results]
    
    # Analiz grafikleri
    plt.figure(figsize=(15, 10))
    
    # FM değişimini çiz
    plt.subplot(2, 2, 1)
    plt.plot(blur_sizes, fm_values, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Blur Seviyesi (Gaussian Kernel Size)')
    plt.ylabel('Focus Measure (Laplacian Variance)')
    plt.title('Blur Seviyesi vs Focus Measure')
    plt.grid(True, alpha=0.3)
    
    # Önerilen eşik değerlerini göster
    max_fm = max(fm_values)
    min_fm = min(fm_values)
    
    # Eşik önerileri
    conservative_threshold = max_fm * 0.3  # Muhafazakar
    balanced_threshold = max_fm * 0.2      # Dengeli
    aggressive_threshold = max_fm * 0.1    # Agresif
    
    plt.axhline(y=conservative_threshold, color='g', linestyle='--', alpha=0.7, 
                label=f'Muhafazakar: {conservative_threshold:.1f}')
    plt.axhline(y=balanced_threshold, color='orange', linestyle='--', alpha=0.7,
                label=f'Dengeli: {balanced_threshold:.1f}')
    plt.axhline(y=aggressive_threshold, color='r', linestyle='--', alpha=0.7,
                label=f'Agresif: {aggressive_threshold:.1f}')
    
    plt.legend()
    
    # Log scale analizi
    plt.subplot(2, 2, 2)
    plt.semilogy(blur_sizes, fm_values, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('Blur Seviyesi')
    plt.ylabel('Focus Measure (Log Scale)')
    plt.title('Focus Measure - Log Scale')
    plt.grid(True, alpha=0.3)
    
    # Sınıflandırma sonuçları
    plt.subplot(2, 2, 3)
    
    thresholds = [conservative_threshold, balanced_threshold, aggressive_threshold]
    threshold_names = ['Muhafazakar', 'Dengeli', 'Agresif']
    colors = ['green', 'orange', 'red']
    
    for j, (thresh, name, color) in enumerate(zip(thresholds, threshold_names, colors)):
        classifications = ['Net' if fm >= thresh else 'Bulanık' for fm in fm_values]
        
        y_pos = [j] * len(blur_sizes)
        scatter_colors = ['red' if c == 'Bulanık' else 'blue' for c in classifications]
        
        plt.scatter(blur_sizes, y_pos, c=scatter_colors, s=100, alpha=0.7)
    
    plt.xlabel('Blur Seviyesi')
    plt.ylabel('Eşik Stratejisi')
    plt.yticks(range(3), threshold_names)
    plt.title('Farklı Eşik Değerleriyle Sınıflandırma\\n(Kırmızı: Bulanık, Mavi: Net)')
    plt.grid(True, alpha=0.3)
    
    # FM değişim hızı
    plt.subplot(2, 2, 4)
    if len(fm_values) > 1:
        fm_diff = np.diff(fm_values)
        blur_mid = [(blur_sizes[i] + blur_sizes[i+1])/2 for i in range(len(blur_sizes)-1)]
        plt.plot(blur_mid, fm_diff, 'go-', linewidth=2, markersize=6)
        plt.xlabel('Blur Seviyesi (Orta Nokta)')
        plt.ylabel('FM Değişim Hızı')
        plt.title('Focus Measure Değişim Hızı')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('threshold_analysis.png', dpi=300, bbox_inches='tight')
        print("Eşik analizi grafiği kaydedildi: threshold_analysis.png")
    
    plt.show()
    
    # Sonuçları tablo halinde göster
    print("\\n" + "="*80)
    print("BLUR SEVİYESİ ANALİZİ")
    print("="*80)
    print(f"{'Blur Seviyesi':<15} {'Focus Measure':<15} {'Muhafazakar':<12} {'Dengeli':<12} {'Agresif':<12}")
    print("-"*80)
    
    for blur_size, fm in blur_results:
        cons_result = "Net" if fm >= conservative_threshold else "Bulanık"
        bal_result = "Net" if fm >= balanced_threshold else "Bulanık"
        agg_result = "Net" if fm >= aggressive_threshold else "Bulanık"
        
        print(f"{blur_size:<15} {fm:<15.1f} {cons_result:<12} {bal_result:<12} {agg_result:<12}")
    
    # Detaylı analiz sonuçları
    print("\\n" + "="*80)
    print("EŞİK ÖNERİLERİ VE ANALİZ")
    print("="*80)
    print(f"Muhafazakar eşik: {conservative_threshold:.1f} (Az false positive, daha katı)")
    print(f"Dengeli eşik:     {balanced_threshold:.1f} (Genel kullanım önerilir)")
    print(f"Agresif eşik:     {aggressive_threshold:.1f} (Az false negative, daha esnek)")
    print(f"\\nMax FM: {max_fm:.1f}")
    print(f"Min FM: {min_fm:.1f}")
    print(f"Dinamik aralık: {max_fm - min_fm:.1f}")
    print(f"Oran (Max/Min): {max_fm/min_fm:.1f}")
    
    # Öneriler
    print("\\n" + "="*80)
    print("KULLANIM ÖNERİLERİ")
    print("="*80)
    
    if max_fm/min_fm > 10:
        print("✓ Yüksek dinamik aralık - Eşik belirleme kolay")
    else:
        print("⚠ Düşük dinamik aralık - Eşik belirleme dikkatli yapılmalı")
    
    print(f"\\nFotoğraf kalite kontrolü için: {balanced_threshold:.0f}")
    print(f"Güvenlik kameraları için: {conservative_threshold:.0f}")
    print(f"Otomatik odaklama için: {aggressive_threshold:.0f}")
    
    # CSV çıktısı
    if save_plots:
        import csv
        csv_filename = 'blur_analysis_results.csv'
        with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Blur_Seviyesi', 'Focus_Measure', 'Muhafazakar', 'Dengeli', 'Agresif'])
            
            for blur_size, fm in blur_results:
                cons_result = "Net" if fm >= conservative_threshold else "Bulanık"
                bal_result = "Net" if fm >= balanced_threshold else "Bulanık"
                agg_result = "Net" if fm >= aggressive_threshold else "Bulanık"
                writer.writerow([blur_size, f"{fm:.2f}", cons_result, bal_result, agg_result])
        
        print(f"\\nSonuçlar CSV dosyasına kaydedildi: {csv_filename}")
    
    return blur_results, {
        'conservative': conservative_threshold,
        'balanced': balanced_threshold,
        'aggressive': aggressive_threshold,
        'max_fm': max_fm,
        'min_fm': min_fm,
        'dynamic_range': max_fm - min_fm
    }

def main():
    """Ana fonksiyon"""
    parser = argparse.ArgumentParser(description='Blur threshold analizi ve optimizasyonu')
    parser.add_argument('--save-plots', action='store_true',
                       help='Grafikleri ve sonuçları dosyaya kaydet')
    
    args = parser.parse_args()
    
    print("Eşik Değeri Analizi ve Optimizasyonu")
    print("PyImageSearch - Variance of Laplacian")
    print("=" * 50)
    
    # Analizi çalıştır
    blur_data, thresholds = analyze_blur_threshold(save_plots=args.save_plots)
    
    print("\\nAnaliz tamamlandı!")
    if args.save_plots:
        print("Grafikler ve CSV dosyası kaydedildi.")
    
    return blur_data, thresholds

if __name__ == "__main__":
    main()