#!/usr/bin/env python3
"""
ROI Tabanlı Bulanıklık Tespiti
PyImageSearch örneği - Bölgesel odak analizi

Kullanım:
    python roi_blur_detection.py --image path/to/image.jpg
    python roi_blur_detection.py --image image.jpg --threshold 100 --roi 100,100,200,200
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json

def variance_of_laplacian(image):
    """
    Görüntünün Laplacian varyansını hesaplar
    
    Args:
        image: Grayscale görüntü (numpy array)
    
    Returns:
        float: Laplacian varyans değeri (odak ölçüsü)
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()

def roi_blur_detection(image, roi_regions=None):
    """
    Belirli bölgelerde (ROI) bulanıklık tespiti yapar
    
    Args:
        image: Girdi görüntüsü
        roi_regions: ROI listesi [(x, y, w, h), ...] formatında
                    None ise otomatik merkez bölge seçilir
    
    Returns:
        dict: Her ROI için FM değerleri ve genel sonuç
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    h, w = gray.shape
    
    # Varsayılan ROI bölgeleri
    if roi_regions is None:
        roi_regions = [
            (w//4, h//4, w//2, h//2),           # Merkez bölge
            (w//6, h//6, w//3, h//3),           # Sol üst
            (2*w//3, h//6, w//3, h//3),         # Sağ üst
            (w//6, 2*h//3, w//3, h//3),         # Sol alt
            (2*w//3, 2*h//3, w//3, h//3),       # Sağ alt
        ]
    
    results = {}
    roi_images = []
    
    for i, (x, y, roi_w, roi_h) in enumerate(roi_regions):
        # ROI sınırlarını kontrol et
        x = max(0, min(x, w - roi_w))
        y = max(0, min(y, h - roi_h))
        roi_w = min(roi_w, w - x)
        roi_h = min(roi_h, h - y)
        
        # ROI'yi çıkar
        roi = gray[y:y+roi_h, x:x+roi_w]
        roi_images.append((roi, (x, y, roi_w, roi_h)))
        
        # FM hesapla
        fm = variance_of_laplacian(roi)
        
        results[f'ROI_{i+1}'] = {
            'coordinates': (x, y, roi_w, roi_h),
            'focus_measure': fm,
            'area': roi_w * roi_h
        }
    
    # Genel FM (tüm görüntü)
    full_fm = variance_of_laplacian(gray)
    results['Full_Image'] = {
        'coordinates': (0, 0, w, h),
        'focus_measure': full_fm,
        'area': w * h
    }
    
    return results, roi_images, gray

def analyze_image_with_roi(image_path, roi_regions=None, threshold=100.0, save_results=False):
    """Görüntüyü ROI analizi ile incele"""
    
    # Görüntüyü yükle
    image = cv2.imread(image_path)
    if image is None:
        print(f"Görüntü yüklenemedi: {image_path}")
        return None
    
    print(f"Görüntü analizi: {image_path}")
    print(f"Görüntü boyutu: {image.shape}")
    print(f"Eşik değeri: {threshold}")
    print("=" * 60)
    
    # ROI analizi yap
    roi_results, roi_images, gray_image = roi_blur_detection(image, roi_regions)
    
    # Sonuçları yazdır
    print(f"{'Bölge':<15} {'Koordinatlar':<25} {'Alan':<10} {'FM':<10} {'Durum':<10}")
    print("-" * 80)
    
    analysis_summary = {
        'image_path': image_path,
        'image_shape': image.shape,
        'threshold': threshold,
        'roi_results': {}
    }
    
    for roi_name, roi_data in roi_results.items():
        coords = roi_data['coordinates']
        area = roi_data['area']
        fm = roi_data['focus_measure']
        status = "Net" if fm >= threshold else "Bulanık"
        
        coord_str = f"({coords[0]},{coords[1]},{coords[2]},{coords[3]})"
        print(f"{roi_name:<15} {coord_str:<25} {area:<10} {fm:<10.2f} {status:<10}")
        
        analysis_summary['roi_results'][roi_name] = {
            'coordinates': coords,
            'area': area,
            'focus_measure': fm,
            'is_blurry': fm < threshold,
            'status': status
        }
    
    # Görselleştirme
    visualize_roi_analysis(image, roi_results, roi_images, threshold, save_results)
    
    # JSON çıktısı
    if save_results:
        json_filename = image_path.replace('.', '_roi_analysis.') + '.json'
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(analysis_summary, f, indent=2, ensure_ascii=False)
        print(f"\\nAnaliz sonuçları kaydedildi: {json_filename}")
    
    return analysis_summary

def visualize_roi_analysis(image, roi_results, roi_images, threshold, save_plot=False):
    """ROI analizini görselleştir"""
    
    # Ana görselleştirme
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Orijinal görüntü
    ax1 = plt.subplot(2, 3, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image_rgb)
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # 2. ROI bölgeleriyle birlikte
    ax2 = plt.subplot(2, 3, 2)
    display_image = image.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    roi_names = [name for name in roi_results.keys() if name != 'Full_Image']
    for i, roi_name in enumerate(roi_names):
        roi_data = roi_results[roi_name]
        x, y, w, h = roi_data['coordinates']
        color = colors[i % len(colors)]
        
        # ROI çerçevesi çiz
        cv2.rectangle(display_image, (x, y), (x + w, y + h), color, 3)
        
        # ROI etiketini ekle
        fm = roi_data['focus_measure']
        status = "NET" if fm >= threshold else "BLUR"
        label = f"{roi_name}: {status}"
        cv2.putText(display_image, label, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    plt.imshow(cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB))
    plt.title('ROI Bölgeleri')
    plt.axis('off')
    
    # 3. Focus Measure bar grafiği
    ax3 = plt.subplot(2, 3, 3)
    roi_names_all = list(roi_results.keys())
    fm_values = [roi_results[name]['focus_measure'] for name in roi_names_all]
    
    colors_bar = ['red' if fm < threshold else 'green' for fm in fm_values]
    bars = plt.bar(range(len(roi_names_all)), fm_values, color=colors_bar, alpha=0.7)
    plt.axhline(y=threshold, color='orange', linestyle='--', linewidth=2, label=f'Eşik: {threshold}')
    plt.xlabel('ROI Bölgeleri')
    plt.ylabel('Focus Measure')
    plt.title('ROI Focus Measure Karşılaştırması')
    plt.xticks(range(len(roi_names_all)), roi_names_all, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4-6. İlk 3 ROI'yi ayrı ayrı göster
    for i, (roi, coords) in enumerate(roi_images[:3]):
        ax = plt.subplot(2, 3, 4 + i)
        plt.imshow(roi, cmap='gray')
        roi_name = f'ROI_{i+1}'
        fm = roi_results[roi_name]['focus_measure']
        status = "NET" if fm >= threshold else "BULANIK"
        plt.title(f'{roi_name}: {status}\\nFM: {fm:.2f}')
        plt.axis('off')
    
    plt.tight_layout()
    
    if save_plot:
        plot_filename = 'roi_analysis_visualization.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Görselleştirme kaydedildi: {plot_filename}")
    
    plt.show()
    
    # İkinci grafik - detaylı analiz
    if len(roi_images) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # ROI'lar histogram
        roi_only_fm = [roi_results[name]['focus_measure'] 
                      for name in roi_results.keys() if name != 'Full_Image']
        
        axes[0, 0].hist(roi_only_fm, bins=max(5, len(roi_only_fm)//2), 
                       alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].axvline(x=threshold, color='red', linestyle='--', label=f'Eşik: {threshold}')
        if roi_only_fm:
            axes[0, 0].axvline(x=np.mean(roi_only_fm), color='green', 
                              linestyle='-', label=f'Ortalama: {np.mean(roi_only_fm):.2f}')
        axes[0, 0].set_xlabel('Focus Measure')
        axes[0, 0].set_ylabel('ROI Sayısı')
        axes[0, 0].set_title('ROI Focus Measure Dağılımı')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Alan vs FM scatter
        areas = [roi_results[name]['area'] for name in roi_results.keys() if name != 'Full_Image']
        axes[0, 1].scatter(areas, roi_only_fm, c=colors_bar[:-1], s=100, alpha=0.7)
        axes[0, 1].set_xlabel('ROI Alanı (piksel)')
        axes[0, 1].set_ylabel('Focus Measure')
        axes[0, 1].set_title('ROI Alanı vs Focus Measure')
        axes[0, 1].grid(True, alpha=0.3)
        
        # ROI konumları
        x_coords = [roi_results[name]['coordinates'][0] for name in roi_results.keys() if name != 'Full_Image']
        y_coords = [roi_results[name]['coordinates'][1] for name in roi_results.keys() if name != 'Full_Image']
        
        axes[1, 0].scatter(x_coords, y_coords, c=roi_only_fm, s=100, cmap='RdYlGn')
        axes[1, 0].set_xlabel('X Koordinatı')
        axes[1, 0].set_ylabel('Y Koordinatı')
        axes[1, 0].set_title('ROI Konumları (Renk: FM)')
        axes[1, 0].invert_yaxis()  # Y eksenini ters çevir (görüntü koordinatları)
        
        # Pasta grafiği - Net/Bulanık oranı
        blurry_count = sum(1 for fm in roi_only_fm if fm < threshold)
        sharp_count = len(roi_only_fm) - blurry_count
        
        if sharp_count > 0 or blurry_count > 0:
            labels = ['Net', 'Bulanık']
            sizes = [sharp_count, blurry_count]
            colors_pie = ['lightgreen', 'lightcoral']
            
            axes[1, 1].pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title(f'Net vs Bulanık ROI Oranı\\n(Toplam: {len(roi_only_fm)} ROI)')
        
        plt.tight_layout()
        
        if save_plot:
            plt.savefig('roi_detailed_analysis.png', dpi=300, bbox_inches='tight')
        
        plt.show()

def create_demo_image():
    """Demo için karma görüntü oluştur"""
    
    # Karmaşık test görüntüsü oluştur
    test_image = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Sol taraf: Net bölge
    left_region = test_image[:, :300]
    cv2.rectangle(left_region, (50, 50), (250, 350), (255, 255, 255), 2)
    cv2.rectangle(left_region, (75, 75), (225, 325), (128, 128, 128), 2)
    cv2.circle(left_region, (150, 200), 75, (200, 200, 200), 2)
    cv2.putText(left_region, 'NET', (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Sağ taraf: Bulanık bölge
    right_region = left_region.copy()
    right_region = cv2.GaussianBlur(right_region, (15, 15), 5)
    test_image[:, 300:] = right_region
    
    # Sağ tarafa metin ekle
    cv2.putText(test_image[:, 300:], 'BULANIK', (50, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Demo görüntüyü kaydet
    demo_filename = 'demo_image.jpg'
    cv2.imwrite(demo_filename, test_image)
    print(f"Demo görüntü oluşturuldu: {demo_filename}")
    
    return demo_filename

def main():
    """Ana fonksiyon"""
    parser = argparse.ArgumentParser(description='ROI tabanlı bulanıklık tespiti')
    parser.add_argument('-i', '--image', type=str,
                       help='Analiz edilecek görüntü dosyası')
    parser.add_argument('-t', '--threshold', type=float, default=100.0,
                       help='Bulanıklık eşiği (varsayılan: 100.0)')
    parser.add_argument('-r', '--roi', type=str,
                       help='ROI koordinatları: x,y,w,h formatında (örn: 100,100,200,200)')
    parser.add_argument('--save', action='store_true',
                       help='Sonuçları ve grafikleri kaydet')
    parser.add_argument('--demo', action='store_true',
                       help='Demo görüntüsü oluştur ve analiz et')
    
    args = parser.parse_args()
    
    print("ROI Tabanlı Bulanıklık Tespiti")
    print("=" * 50)
    
    # Demo modu
    if args.demo:
        print("Demo modu - karma görüntü oluşturuluyor...")
        demo_image_path = create_demo_image()
        args.image = demo_image_path
        print(f"Demo görüntü: {demo_image_path}")
    
    # Görüntü kontrolü
    if not args.image:
        print("Hata: Görüntü dosyası belirtilmeli!")
        print("Kullanım: python roi_blur_detection.py --image path/to/image.jpg")
        print("Demo için: python roi_blur_detection.py --demo")
        return
    
    # ROI parsing
    roi_regions = None
    if args.roi:
        try:
            coords = [int(x.strip()) for x in args.roi.split(',')]
            if len(coords) == 4:
                roi_regions = [tuple(coords)]
                print(f"Özel ROI kullanılıyor: {roi_regions[0]}")
            else:
                print("Hata: ROI formatı x,y,w,h olmalı")
                return
        except ValueError:
            print("Hata: ROI koordinatları sayı olmalı")
            return
    
    # Analizi çalıştır
    result = analyze_image_with_roi(
        args.image, 
        roi_regions, 
        args.threshold, 
        args.save
    )
    
    if result:
        print("\\nAnaliz tamamlandı!")
        
        # Özet istatistikler
        roi_results = result['roi_results']
        total_rois = len([k for k in roi_results.keys() if k != 'Full_Image'])
        blurry_rois = len([k for k, v in roi_results.items() 
                          if k != 'Full_Image' and v['is_blurry']])
        
        print(f"\\nÖZET:")
        print(f"Toplam ROI: {total_rois}")
        print(f"Bulanık ROI: {blurry_rois}")
        print(f"Net ROI: {total_rois - blurry_rois}")
        print(f"Bulanıklık oranı: %{blurry_rois/total_rois*100:.1f}")
    else:
        print("Analiz başarısız!")

if __name__ == "__main__":
    main()