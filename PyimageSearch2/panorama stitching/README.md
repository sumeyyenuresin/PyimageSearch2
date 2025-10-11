# Panorama Stitching Projesi

Bu proje, OpenCV kullanarak panorama dikişi (image stitching) tekniklerini gösterir.

## Dosya Yapısı

- `stitcher.py` - Ana Stitcher sınıfı
- `stitch.py` - Komut satırı uygulaması  
- `utils.py` - Yardımcı fonksiyonlar
- `test_stitching.py` - Test süiti
- `panorama_stitching.ipynb` - Detaylı Jupyter Notebook rehberi

## Kurulum

Gerekli kütüphaneleri yükleyin:

```bash
pip install opencv-python opencv-contrib-python
pip install imutils numpy matplotlib
```

## Kullanım

### Komut Satırından

```bash
python stitch.py --first images/left.jpg --second images/right.jpg
```

### Python Kodunda

```python
from stitcher import Stitcher
import cv2
import imutils

# Görüntüleri yükle
imageA = cv2.imread('image1.jpg')
imageB = cv2.imread('image2.jpg')

# Boyutları ayarla
imageA = imutils.resize(imageA, width=400)
imageB = imutils.resize(imageB, width=400)

# Stitcher oluştur ve çalıştır
stitcher = Stitcher()
result = stitcher.stitch([imageA, imageB], showMatches=True)

if result is not None:
    panorama, matches = result
    cv2.imshow("Panorama", panorama)
    cv2.waitKey(0)
```

## Özellikler

- **SIFT özellik tespiti** - Anahtar nokta bulma
- **Keypoint matching** - Özellik eşleştirme
- **RANSAC homografi** - Güvenilir dönüşüm hesaplama
- **Perspektif warping** - Görüntü hizalama
- **Çoklu görüntü desteği** - 2+ görüntü birleştirme
- **Parametre optimizasyonu** - Ayarlanabilir parametreler

## Parametreler

- `ratio` (0.5-0.9): Lowe ratio test eşiği
- `reprojThresh` (1.0-8.0): RANSAC reprojection toleransı

## Önerilen Değerler

- **Yüksek kalite görüntüler**: ratio=0.75, reprojThresh=4.0
- **Gürültülü görüntüler**: ratio=0.8, reprojThresh=6.0
- **Katı eşleşme**: ratio=0.6, reprojThresh=2.0

## Yaygın Sorunlar

1. **"Yeterli eşleşme yok"**: Görüntüler arasında %20+ örtüşme olmalı
2. **SIFT bulunamadı**: opencv-contrib-python yükleyin
3. **Distortion**: reprojThresh değerini düşürün
4. **Seam çizgileri**: Işık koşullarını normalize edin

## Test Etme

```bash
python test_stitching.py
```

## Jupyter Notebook

Detaylı açıklamalar ve interaktif örnekler için:

```bash
jupyter notebook panorama_stitching.ipynb
```