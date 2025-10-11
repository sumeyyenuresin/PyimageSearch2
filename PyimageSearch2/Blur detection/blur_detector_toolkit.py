#!/usr/bin/env python3
"""
Pratik Bulanıklık Tespiti Araçları
PyImageSearch örneği - Kapsamlı bulanıklık analizi ve tespit araçları

Kullanım:
    python blur_detector_toolkit.py --image path/to/image.jpg
    python blur_detector_toolkit.py --batch path/to/folder/
    python blur_detector_toolkit.py --analyze path/to/image.jpg --detailed
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import json
import time
from pathlib import Path

class BlurDetector:
    """
    Pratik bulanıklık tespiti sınıfı
    Farklı yöntemler ve ayarlarla kullanılabilir
    """
    
    def __init__(self, method='laplacian', threshold=100.0):
        """
        Args:
            method: 'laplacian', 'sobel', 'tenengrad', 'brenner'
            threshold: Bulanıklık eşiği
        """
        self.method = method
        self.threshold = threshold
        self.history = []
        
        # Desteklenen yöntemler
        self.supported_methods = ['laplacian', 'sobel', 'tenengrad', 'brenner']
        if method not in self.supported_methods:
            raise ValueError(f"Desteklenmeyen yöntem: {method}. Seçenekler: {self.supported_methods}")
    
    def calculate_focus_measure(self, image):
        """Focus measure hesapla"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if self.method == 'laplacian':
            return cv2.Laplacian(gray, cv2.CV_64F).var()
        elif self.method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            return np.sqrt(sobelx**2 + sobely**2).var()
        elif self.method == 'tenengrad':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            return np.sqrt(sobelx**2 + sobely**2).mean()
        elif self.method == 'brenner':
            # Brenner Gradient (2 piksel aralık)
            diff = np.abs(gray[2:, :].astype(np.float64) - gray[:-2, :].astype(np.float64))
            return (diff**2).sum()
        else:
            raise ValueError(f"Desteklenmeyen yöntem: {self.method}")
    
    def is_blurry(self, image):
        """Görüntünün bulanık olup olmadığını kontrol et"""
        fm = self.calculate_focus_measure(image)
        self.history.append(fm)
        return fm < self.threshold, fm
    
    def batch_analyze(self, images_or_paths, show_progress=True):
        """Birden fazla görüntüyü toplu analiz et"""
        results = []
        
        # String path'leri görüntülere çevir
        if isinstance(images_or_paths[0], str):
            images = []
            paths = images_or_paths
            for path in paths:
                img = cv2.imread(path)
                if img is not None:
                    images.append(img)
                else:
                    print(f"Uyarı: {path} yüklenemedi")
        else:
            images = images_or_paths
            paths = [f"image_{i}" for i in range(len(images))]
        
        for i, (image, path) in enumerate(zip(images, paths)):
            if show_progress and (i % 10 == 0 or i == len(images) - 1):
                print(f"İşleniyor: {i+1}/{len(images)}")
            
            try:
                is_blur, fm = self.is_blurry(image)
                results.append({
                    'index': i,
                    'path': path,
                    'is_blurry': is_blur,
                    'focus_measure': fm,
                    'label': 'Bulanık' if is_blur else 'Net',
                    'image_shape': image.shape
                })
            except Exception as e:
                print(f"Hata ({path}): {e}")
                results.append({
                    'index': i,
                    'path': path,
                    'error': str(e)
                })
        
        return results
    
    def auto_threshold(self, sample_images, percentile=20):
        """Örnek görüntülerden otomatik eşik belirle"""
        fm_scores = []
        for img in sample_images:
            try:
                fm = self.calculate_focus_measure(img)
                fm_scores.append(fm)
            except Exception as e:
                print(f"Eşik belirleme hatası: {e}")
        
        if fm_scores:
            # Alt percentile'ı eşik olarak kullan
            self.threshold = np.percentile(fm_scores, percentile)
            print(f"Otomatik eşik belirlendi: {self.threshold:.2f}")
            return self.threshold
        else:
            print("Eşik belirlenemedi - yeterli geçerli görüntü yok")
            return None
    
    def get_statistics(self):
        """Geçmiş analizlerin istatistiklerini ver"""
        if not self.history:
            return {}
        
        return {
            'count': len(self.history),
            'mean': np.mean(self.history),
            'std': np.std(self.history),
            'min': np.min(self.history),
            'max': np.max(self.history),
            'median': np.median(self.history),
            'blurry_count': sum(1 for fm in self.history if fm < self.threshold),
            'sharp_count': sum(1 for fm in self.history if fm >= self.threshold),
            'blurry_percentage': sum(1 for fm in self.history if fm < self.threshold) / len(self.history) * 100
        }

def analyze_image_quality(image_path_or_array, detailed=True):
    """
    Kapsamlı görüntü kalitesi analizi
    
    Args:
        image_path_or_array: Dosya yolu veya numpy array
        detailed: Detaylı analiz yapılsın mı
    
    Returns:
        dict: Analiz sonuçları
    """
    # Görüntüyü yükle
    if isinstance(image_path_or_array, str):
        image = cv2.imread(image_path_or_array)
        if image is None:
            return {'error': 'Görüntü yüklenemedi'}
        image_path = image_path_or_array
    else:
        image = image_path_or_array.copy()
        image_path = "memory_image"
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Temel analiz - birden fazla yöntemle
    results = {
        'image_path': image_path,
        'image_shape': image.shape,
        'analysis_time': time.time(),
        'focus_measures': {},
        'recommendations': []
    }
    
    # Farklı yöntemlerle FM hesapla
    methods = ['laplacian', 'sobel', 'tenengrad', 'brenner']
    for method in methods:
        try:
            detector = BlurDetector(method=method, threshold=100.0)
            is_blur, fm = detector.is_blurry(image)
            results['focus_measures'][method] = {
                'value': fm,
                'is_blurry': is_blur,
                'threshold': 100.0
            }
        except Exception as e:
            print(f"Yöntem {method} başarısız: {e}")
    
    if detailed:
        # Detaylı görüntü analizi
        
        # 1. Temel istatistikler
        results['brightness'] = float(gray.mean())
        results['contrast'] = float(gray.std())
        results['dynamic_range'] = int(gray.max()) - int(gray.min())
        
        # 2. Histogram analizi
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        results['histogram_peak'] = int(np.argmax(hist))
        results['histogram_variance'] = float(np.var(hist))
        
        # 3. Kenar analizi
        edges = cv2.Canny(gray, 50, 150)
        results['edge_density'] = float((edges > 0).sum() / edges.size)
        results['edge_count'] = int((edges > 0).sum())
        
        # 4. Gürültü tahmini
        blurred_img = cv2.GaussianBlur(gray, (5, 5), 1)
        noise_estimate = float(np.abs(gray.astype(np.float32) - blurred_img.astype(np.float32)).mean())
        results['noise_estimate'] = noise_estimate
        
        # 5. Gradient analizi
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        results['gradient_mean'] = float(gradient_magnitude.mean())
        results['gradient_std'] = float(gradient_magnitude.std())
        
        # 6. Frekans domain analizi (basit)
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        results['frequency_content'] = float(magnitude_spectrum.std())
        
        # 7. Öneriler oluştur
        if results['brightness'] < 50:
            results['recommendations'].append('Görüntü çok karanlık - ışıklandırmayı artırın')
        elif results['brightness'] > 200:
            results['recommendations'].append('Görüntü çok parlak - pozlamayı azaltın')
        
        if results['contrast'] < 30:
            results['recommendations'].append('Düşük kontrast - kontrast artırımı gerekebilir')
        elif results['contrast'] > 80:
            results['recommendations'].append('Yüksek kontrast - iyi detay seviyesi')
        
        if results['edge_density'] < 0.02:
            results['recommendations'].append('Az detay - daha yakın çekim veya daha net odaklama')
        elif results['edge_density'] > 0.1:
            results['recommendations'].append('Yüksek detay seviyesi - iyi odaklama')
        
        if noise_estimate > 15:
            results['recommendations'].append('Yüksek gürültü - ISO değerini düşürün')
        elif noise_estimate < 5:
            results['recommendations'].append('Düşük gürültü - temiz görüntü')
        
        # Genel bulanıklık değerlendirmesi
        laplacian_blur = results['focus_measures'].get('laplacian', {}).get('is_blurry', False)
        if laplacian_blur:
            results['recommendations'].append('Bulanık görüntü tespit edildi - odaklamayı kontrol edin')
        else:
            results['recommendations'].append('Net görüntü - iyi odaklama')
        
        # Kalite skoru (0-100)
        quality_score = 0
        if not laplacian_blur: quality_score += 25
        if results['contrast'] > 30: quality_score += 20
        if results['edge_density'] > 0.03: quality_score += 20
        if noise_estimate < 10: quality_score += 15
        if 60 < results['brightness'] < 180: quality_score += 20
        
        results['quality_score'] = quality_score
    
    return results

def batch_directory_analysis(directory_path, output_dir=None, detailed=False):
    """Klasördeki tüm görüntüleri analiz et"""
    
    directory_path = Path(directory_path)
    if not directory_path.exists():
        print(f"Klasör bulunamadı: {directory_path}")
        return None
    
    # Desteklenen format listesi
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Görüntü dosyalarını bul
    image_files = []
    for format_ext in supported_formats:
        image_files.extend(directory_path.glob(f"*{format_ext}"))
        image_files.extend(directory_path.glob(f"*{format_ext.upper()}"))
    
    if not image_files:
        print(f"Desteklenen görüntü dosyası bulunamadı: {directory_path}")
        return None
    
    print(f"Toplam {len(image_files)} görüntü bulundu")
    print("=" * 60)
    
    # Output klasörünü hazırla
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
    
    # Analiz sonuçları
    all_results = []
    detector = BlurDetector(method='laplacian', threshold=100.0)
    
    start_time = time.time()
    
    for i, image_file in enumerate(image_files):
        print(f"İşleniyor ({i+1}/{len(image_files)}): {image_file.name}")
        
        try:
            # Görüntü analizi
            if detailed:
                result = analyze_image_quality(str(image_file), detailed=True)
            else:
                # Sadece temel bulanıklık tespiti
                image = cv2.imread(str(image_file))
                if image is not None:
                    is_blur, fm = detector.is_blurry(image)
                    result = {
                        'image_path': str(image_file),
                        'filename': image_file.name,
                        'focus_measure': fm,
                        'is_blurry': is_blur,
                        'label': 'Bulanık' if is_blur else 'Net'
                    }
                else:
                    result = {'error': f'Görüntü yüklenemedi: {image_file}'}
            
            all_results.append(result)
            
            # Konsol çıktısı
            if 'error' not in result:
                if detailed:
                    fm = result['focus_measures']['laplacian']['value']
                    is_blur = result['focus_measures']['laplacian']['is_blurry']
                    quality = result.get('quality_score', 0)
                    print(f"  → {'Bulanık' if is_blur else 'Net'} | FM: {fm:.2f} | Kalite: {quality}/100")
                else:
                    print(f"  → {result['label']} | FM: {result['focus_measure']:.2f}")
            else:
                print(f"  → HATA: {result['error']}")
                
        except Exception as e:
            error_result = {
                'image_path': str(image_file),
                'filename': image_file.name,
                'error': str(e)
            }
            all_results.append(error_result)
            print(f"  → HATA: {e}")
    
    elapsed_time = time.time() - start_time
    
    # Özet istatistikler
    successful_results = [r for r in all_results if 'error' not in r]
    
    if successful_results:
        print("\\n" + "=" * 80)
        print("ÖZET İSTATİSTİKLER")
        print("=" * 80)
        
        if detailed:
            blurry_count = sum(1 for r in successful_results 
                             if r['focus_measures']['laplacian']['is_blurry'])
            avg_quality = np.mean([r.get('quality_score', 0) for r in successful_results])
            avg_fm = np.mean([r['focus_measures']['laplacian']['value'] for r in successful_results])
        else:
            blurry_count = sum(1 for r in successful_results if r['is_blurry'])
            avg_fm = np.mean([r['focus_measure'] for r in successful_results])
        
        sharp_count = len(successful_results) - blurry_count
        
        print(f"Toplam görüntü: {len(image_files)}")
        print(f"Başarıyla analiz edilen: {len(successful_results)}")
        print(f"Net görüntü: {sharp_count} (%{sharp_count/len(successful_results)*100:.1f})")
        print(f"Bulanık görüntü: {blurry_count} (%{blurry_count/len(successful_results)*100:.1f})")
        print(f"Ortalama Focus Measure: {avg_fm:.2f}")
        
        if detailed:
            print(f"Ortalama kalite skoru: {avg_quality:.1f}/100")
        
        print(f"İşlem süresi: {elapsed_time:.1f} saniye")
        print(f"Ortalama işlem hızı: {len(successful_results)/elapsed_time:.1f} görüntü/saniye")
    
    # Sonuçları kaydet
    if output_dir and successful_results:
        # JSON çıktısı
        json_file = output_path / "analysis_results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
        
        # CSV çıktısı
        csv_file = output_path / "analysis_summary.csv"
        import csv
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            if detailed and successful_results:
                fieldnames = ['filename', 'laplacian_fm', 'is_blurry', 'quality_score', 
                            'brightness', 'contrast', 'edge_density', 'noise_estimate']
            else:
                fieldnames = ['filename', 'focus_measure', 'is_blurry', 'label']
            
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in successful_results:
                if detailed:
                    row = {
                        'filename': Path(result['image_path']).name,
                        'laplacian_fm': result['focus_measures']['laplacian']['value'],
                        'is_blurry': result['focus_measures']['laplacian']['is_blurry'],
                        'quality_score': result.get('quality_score', 0),
                        'brightness': result.get('brightness', 0),
                        'contrast': result.get('contrast', 0),
                        'edge_density': result.get('edge_density', 0),
                        'noise_estimate': result.get('noise_estimate', 0)
                    }
                else:
                    row = {
                        'filename': result['filename'],
                        'focus_measure': result['focus_measure'],
                        'is_blurry': result['is_blurry'],
                        'label': result['label']
                    }
                writer.writerow(row)
        
        print(f"\\nSonuçlar kaydedildi:")
        print(f"  - {json_file}")
        print(f"  - {csv_file}")
    
    return all_results

def main():
    """Ana fonksiyon"""
    parser = argparse.ArgumentParser(description='Kapsamlı bulanıklık tespiti araç seti')
    
    # Ana işlem modları
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', type=str, help='Tek görüntü analizi')
    group.add_argument('--batch', type=str, help='Klasör toplu analizi')
    group.add_argument('--analyze', type=str, help='Detaylı görüntü kalite analizi')
    
    # Ek parametreler
    parser.add_argument('--method', type=str, default='laplacian',
                       choices=['laplacian', 'sobel', 'tenengrad', 'brenner'],
                       help='Focus measure yöntemi')
    parser.add_argument('--threshold', type=float, default=100.0,
                       help='Bulanıklık eşiği')
    parser.add_argument('--detailed', action='store_true',
                       help='Detaylı analiz yap')
    parser.add_argument('--output', type=str,
                       help='Çıktı klasörü (toplu analiz için)')
    parser.add_argument('--save-plots', action='store_true',
                       help='Grafikleri kaydet')
    
    args = parser.parse_args()
    
    print("Pratik Bulanıklık Tespiti Araç Seti")
    print("PyImageSearch - Variance of Laplacian")
    print("=" * 50)
    
    if args.image:
        # Tek görüntü analizi
        print(f"Görüntü analizi: {args.image}")
        detector = BlurDetector(method=args.method, threshold=args.threshold)
        
        image = cv2.imread(args.image)
        if image is None:
            print(f"Hata: Görüntü yüklenemedi - {args.image}")
            return
        
        is_blur, fm = detector.is_blurry(image)
        print(f"Yöntem: {args.method}")
        print(f"Focus Measure: {fm:.2f}")
        print(f"Eşik: {args.threshold}")
        print(f"Sonuç: {'Bulanık' if is_blur else 'Net'}")
        
        # Görsel çıktı
        plt.figure(figsize=(10, 6))
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(f'Görüntü: {"Bulanık" if is_blur else "Net"}\\nFM: {fm:.2f}')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        plt.imshow(gray, cmap='gray')
        plt.title(f'Grayscale\\nEşik: {args.threshold}')
        plt.axis('off')
        
        if args.save_plots:
            plt.savefig('single_image_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    elif args.batch:
        # Toplu analiz
        print(f"Toplu analiz: {args.batch}")
        results = batch_directory_analysis(
            args.batch, 
            args.output, 
            args.detailed
        )
        
    elif args.analyze:
        # Detaylı analiz
        print(f"Detaylı analiz: {args.analyze}")
        result = analyze_image_quality(args.analyze, detailed=True)
        
        if 'error' in result:
            print(f"Hata: {result['error']}")
            return
        
        # Sonuçları yazdır
        print("\\n" + "=" * 60)
        print("DETAYLI ANALİZ SONUÇLARI")
        print("=" * 60)
        
        print(f"Görüntü: {result['image_path']}")
        print(f"Boyut: {result['image_shape']}")
        print(f"Kalite skoru: {result.get('quality_score', 'N/A')}/100")
        
        print("\\nFocus Measure Sonuçları:")
        for method, fm_data in result['focus_measures'].items():
            status = "Bulanık" if fm_data['is_blurry'] else "Net"
            print(f"  {method.capitalize()}: {fm_data['value']:.2f} ({status})")
        
        if 'brightness' in result:
            print(f"\\nGörüntü İstatistikleri:")
            print(f"  Parlaklık: {result['brightness']:.1f}")
            print(f"  Kontrast: {result['contrast']:.1f}")
            print(f"  Kenar yoğunluğu: {result['edge_density']:.4f}")
            print(f"  Gürültü tahmini: {result['noise_estimate']:.1f}")
        
        print(f"\\nÖneriler:")
        for rec in result['recommendations']:
            print(f"  • {rec}")
        
        # Görselleştirme
        image = cv2.imread(args.analyze)
        if image is not None:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # Orijinal görüntü
            axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axes[0, 0].set_title(f'Orijinal\\nKalite: {result.get("quality_score", "N/A")}/100')
            axes[0, 0].axis('off')
            
            # Grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            axes[0, 1].imshow(gray, cmap='gray')
            axes[0, 1].set_title(f'Grayscale\\nParlaklık: {result.get("brightness", 0):.1f}')
            axes[0, 1].axis('off')
            
            # Kenar tespiti
            edges = cv2.Canny(gray, 50, 150)
            axes[1, 0].imshow(edges, cmap='gray')
            axes[1, 0].set_title(f'Kenarlar\\nYoğunluk: {result.get("edge_density", 0):.4f}')
            axes[1, 0].axis('off')
            
            # Focus measure karşılaştırması
            methods = list(result['focus_measures'].keys())
            fm_values = [result['focus_measures'][m]['value'] for m in methods]
            
            axes[1, 1].bar(methods, fm_values)
            axes[1, 1].set_title('Focus Measure Karşılaştırması')
            axes[1, 1].set_ylabel('FM Değeri')
            axes[1, 1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            
            if args.save_plots:
                plt.savefig('detailed_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()

if __name__ == "__main__":
    main()