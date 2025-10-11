##  Gereksinimler

Aşağıdaki Python kütüphanelerini kurmanız gerekiyor:

```bash
pip install opencv-python
pip install imutils
pip install numpy
pip install pyzbar  # Opsiyonel - Barkod okuma için
```

##  Dosya Yapısı

- `simple_barcode_detection.py` - Ana barkod tespit fonksiyonu
- `detect_barcode.py` - Webcam/video sürücü scripti
- `helpers.py` - Barkod kırpma ve decode yardımcı fonksiyonları
- `barkod_tespit_tutorial.ipynb` - Jupyter Notebook tutorial
- `README.md` - Bu dosya

##  Kullanım

### Webcam ile Gerçek Zamanlı Tespit

```bash
python detect_barcode.py
```

### Video Dosyası ile Tespit

```bash
python detect_barcode.py --video path/to/video.mp4
```

##  Nasıl Çalışır?

Barkod tespiti aşağıdaki görüntü işleme adımlarını takip eder:

1. **Griye Çevirme**: BGR görüntüyü gri tonlamaya çevir
2. **Gradyan Hesaplama**: X ve Y yönlerinde Sobel gradyanları hesapla
3. **Gradyan Farkı**: Yatay güçlü - dikey zayıf bölgeleri vurgula (barkod deseni)
4. **Blur ve Eşikleme**: Gürültüyü azalt ve ikili görüntü elde et
5. **Morfolojik Closing**: Barkod çizgilerini birleştir
6. **Erosion/Dilation**: Küçük gürültüleri temizle
7. **Kontur Bulma**: Potansiyel barkod bölgelerini tespit et
8. **MinAreaRect**: En büyük kontur için döndürülmüş bounding box oluştur

##  Parametreler

`simple_barcode_detection.py` dosyasındaki temel parametreler:

- **Blur Kernel**: `(9, 9)` - Gürültü azaltma
- **Threshold**: `225` - İkili görüntü eşiği
- **Morfoloji Kernel**: `(21, 7)` - Yatay closing kernel
- **Erosion/Dilation**: `4` iterasyon - Gürültü temizleme

Farklı koşullar için bu değerleri ayarlayabilirsiniz.

##  Jupyter Notebook

`barkod_tespit_tutorial.ipynb` dosyası ile:
- Adım adım öğrenme
- İnteraktif kod çalıştırma
- Parametre ayarlama örnekleri
- Farklı test senaryoları

##  Kontroller

- **'q' tuşu**: Programdan çıkış
- **ESC**: Alternatif çıkış

##  İpuçları

1. **Aydınlatma**: İyi aydınlatma tespit başarısını artırır
2. **Mesafe**: Barkod yeterince büyük olmalı (minimum 50x20 piksel)
3. **Açı**: Barkod mümkünse yatay konumda olmalı
4. **Kontrast**: Yüksek kontrast daha iyi sonuç verir
5. **Arka Plan**: Düz, kontraslı arka plan tercih edin

##  Parametre Ayarlama

Farklı koşullarda daha iyi sonuç için:

### Düşük Kontrast Ortamlar
```python
# Threshold değerini azaltın
threshold = 180
```

### Küçük Barkodlar
```python
# Kernel boyutunu küçültün
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
```

### Gürültülü Ortamlar
```python
# Erosion/dilation iterasyonunu artırın
iterations = 6
```

##  Desteklenen Barkod Türleri

PyZbar kullanıldığında desteklenen formatlar:
- EAN/UPC
- Code 128
- Code 39
- Code 93
- Codabar
- ITF
- Data Matrix (2D)
- PDF417 (2D)
- QR Code (2D)

##  Sınırlamalar

1. Çok küçük barkodlar tespit edilemeyebilir
2. Düşük kontrast zor tespit edilir
3. Aşırı yansıma tespit performansını düşürür
4. Çok eğik açılar problematik olabilir

##  Referanslar

Bu proje PyImageSearch makalesine dayanmaktadır:
- Orijinal makale tekniklerini kullanır
- OpenCV görüntü işleme yöntemleri
- Klasik bilgisayar görüsü yaklaşımı

##  Lisans

Bu proje eğitim amaçlıdır. Ticari kullanım için gerekli lisansları kontrol edin.

##  Sorun Giderme

### Webcam Açılmıyor
```bash
# Webcam index'ini değiştirin
vs = VideoStream(src=1).start()  # src=0 yerine src=1
```

### PyZbar Kurulum Sorunu
```bash
# Windows için
pip install pyzbar[scripts]

# Linux için
sudo apt-get install libzbar0
pip install pyzbar
```

### Düşük Performans
- Görüntü boyutunu küçültün
- Threading kullanın
- Frame atlama uygulayın

##  Destek

Sorunlarınız için:
1. Parametreleri ayarlamayı deneyin
2. Jupyter Notebook'taki örnekleri inceleyin
3. Farklı aydınlatma koşullarını test edin