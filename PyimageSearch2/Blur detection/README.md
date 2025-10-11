# Variance of Laplacian ile Bulanıklık Tespiti

PyImageSearch makalesinden esinlenerek hazırlanan kapsamlı bulanıklık tespit araçları.

## 📁 Dosya Açıklamaları

### 1. `basic_blur_detection.py`
**Temel bulanıklık tespiti örneği**
- Variance of Laplacian yönteminin basit kullanımı
- Net ve bulanık örnek görüntüler oluşturma
- Görselleştirme ile sonuç gösterimi

```bash
python basic_blur_detection.py
```

### 2. `detect_blur.py`
**Klasör tabanlı bulanıklık tespiti**
- Bir klasördeki tüm görüntüleri analiz etme
- Command line arguments desteği
- Toplu işleme ve istatistikler

```bash
python detect_blur.py --images path/to/images --threshold 100
python detect_blur.py -i C:/path/to/images -t 150 --show
```

### 3. `webcam_blur.py`
**Canlı kamera bulanıklık tespiti**
- Webcam ile gerçek zamanlı analiz
- Focus measure istatistikleri
- Grafik ve histogram görselleştirme

```bash
python webcam_blur.py
python webcam_blur.py --threshold 150 --camera 1 --duration 30
```

### 4. `threshold_analysis.py`
**Eşik değeri analizi ve optimizasyonu**
- Farklı blur seviyelerinde FM analizi
- Eşik önerileri (muhafazakar, dengeli, agresif)
- Detaylı grafik çıktıları ve CSV export

```bash
python threshold_analysis.py
python threshold_analysis.py --save-plots
```

### 5. `roi_blur_detection.py`
**ROI (Region of Interest) tabanlı analiz**
- Bölgesel bulanıklık tespiti
- Özel ROI koordinatları desteği
- Demo görüntü oluşturma ve analiz

```bash
python roi_blur_detection.py --image path/to/image.jpg
python roi_blur_detection.py --demo --save
python roi_blur_detection.py -i image.jpg -r 100,100,200,200
```

### 6. `blur_detector_toolkit.py`
**Kapsamlı bulanıklık analiz araç seti**
- Birden fazla focus measure yöntemi
- Detaylı görüntü kalite analizi
- Toplu klasör işleme
- JSON ve CSV çıktı desteği

```bash
# Tek görüntü analizi
python blur_detector_toolkit.py --image path/to/image.jpg

# Toplu klasör analizi
python blur_detector_toolkit.py --batch path/to/folder/ --output results/

# Detaylı kalite analizi
python blur_detector_toolkit.py --analyze path/to/image.jpg --detailed --save-plots
```

## 🚀 Hızlı Başlangıç

### Gereksinimler
```bash
pip install opencv-python numpy matplotlib imutils
```

### Temel Kullanım
```python
import cv2
from blur_detector_toolkit import BlurDetector

# Bulanıklık detektörü oluştur
detector = BlurDetector(method='laplacian', threshold=100.0)

# Görüntüyü analiz et
image = cv2.imread('your_image.jpg')
is_blurry, focus_measure = detector.is_blurry(image)

print(f"Bulanık mı: {is_blurry}")
print(f"Focus Measure: {focus_measure:.2f}")
```

## 📊 Desteklenen Yöntemler

1. **Laplacian Variance** (Varsayılan)
   - Hızlı ve etkili
   - Genel kullanım için önerilen

2. **Sobel Variance**
   - Gradient tabanlı
   - Gürültüye dayanıklı

3. **Tenengrad**
   - Sobel magnitude ortalaması
   - Yüksek performans

4. **Brenner Gradient**
   - 2-piksel aralık gradient
   - Alternatif yaklaşım

## ⚙️ Parametreler

### Eşik Değerleri (Önerilen)
- **Muhafazakar**: ~150-200 (az false positive)
- **Dengeli**: ~100-150 (genel kullanım)
- **Agresif**: ~50-100 (az false negative)

### Kullanım Alanlarına Göre Eşikler
- **Fotoğraf kalite kontrolü**: 100-120
- **Güvenlik kameraları**: 80-100
- **Otomatik odaklama**: 60-80
- **Medikal görüntüleme**: 150-200

## 📈 Örnek Çıktılar

### Temel Analiz
```
Net görüntü - Laplacian varyansı: 245.67
Bulanık görüntü - Laplacian varyansı: 12.34
Fark: 233.33
```

### Toplu Analiz
```
Toplam görüntü: 50
Net görüntü: 32 (%64.0)
Bulanık görüntü: 18 (%36.0)
Ortalama FM: 156.78
```

### ROI Analizi
```
ROI_1    (150,150,200,200)    40000    187.45    Net
ROI_2    (100,300,150,150)    22500    45.23     Bulanık
Full_Image    (0,0,800,600)   480000   98.67     Net
```

## 🎯 İyi Uygulamalar

### 1. Eşik Belirleme
- Kendi veri setinizle test edin
- A/B testleri yapın
- `threshold_analysis.py` ile optimize edin

### 2. ROI Kullanımı
- Önemli bölgeleri hedefleyin
- Arka plan karışıklığını önleyin
- Yüz tespiti ile otomatik ROI

### 3. Performans Optimizasyonu
- Görüntü boyutunu standartlaştırın
- Batch işleme kullanın
- Uygun yöntemi seçin

### 4. Hata Ayıklama
- Farklı yöntemleri karşılaştırın
- Histogram analizini inceleyin
- Edge density kontrolü yapın

## 🔧 Sorun Giderme

### Kamera Açılmıyor
```bash
# Farklı kamera ID'leri deneyin
python webcam_blur.py --camera 0
python webcam_blur.py --camera 1
```

### Düşük Performans
- Görüntü boyutunu küçültün
- Batch size'ı ayarlayın
- Basit yöntem kullanın (laplacian)

### Yanlış Sonuçlar
- Eşik değerini ayarlayın
- ROI tabanlı analiz deneyin
- Alternatif yöntemleri test edin

## 📖 Referanslar

- PyImageSearch: "Blur detection with OpenCV"
- Laplacian Variance method
- Computer Vision: Algorithms and Applications

## 📄 Lisans

Bu proje eğitim amaçlı hazırlanmıştır. PyImageSearch makalesinden esinlenilmiştir.

---

**Son güncelleme**: Ekim 2025  
**Versiyon**: 1.0.0