# Barkod Tespit Projesi

Bu proje, makine öğrenmesi kullanmadan basit görüntü işleme teknikleriyle barkod bölgelerini tespit etmek için geliştirilen algoritmaları içerir.

## Gerekli Kütüphaneler

```bash
pip install opencv-python
pip install imutils  
pip install numpy
pip install matplotlib
pip install pyzbar
pip install python-barcode[images]
```

## Dosyalar

1. **barcode_detection_tutorial.ipynb** - Jupyter notebook ile adım adım açıklama
2. **detect_barcode.py** - Ana barkod tespit algoritması
3. **decode_after_detect.py** - Tespit edilen barkodu okuma kodu
4. **test_examples.py** - Test ve örnek kullanım kodları

## Kullanım

### Tek Görüntü Tespiti
```bash
python detect_barcode.py -i test_barcode.jpg -o result.png
```

### Barkod Okuma
```bash
python decode_after_detect.py -i test_barcode.jpg
```

### Test Komutları
```bash
# Tek görüntü test
python test_examples.py

# Çoklu görüntü test
python test_examples.py multiple

# Örnek barkod oluştur
python test_examples.py create
```

## Algoritma Adımları

1. **Gradyan Hesaplama**: Sobel operatörleri ile x ve y gradyanları
2. **Gradyan Farkı**: Yatay gradyanlardan dikey gradyanları çıkar  
3. **Blur ve Eşikleme**: Gürültüyü azaltmak için
4. **Morfolojik İşlemler**: Yatay kernel ile closing, erosion, dilation
5. **Kontur Bulma**: En büyük konturu seç
6. **Sınırlayıcı Kutu**: minAreaRect ile döndürülmüş kutu çiz

## Parametre Notları

- **Threshold değeri (225)**: Görüntü kontrastına göre ayarlanmalı
- **Kernel boyutu (21,7)**: Görüntü çözünürlüğüne göre değiştirilebilir
- **Erosion/dilation iterasyonları (4,4)**: Gürültü seviyesine göre ayarlanabilir