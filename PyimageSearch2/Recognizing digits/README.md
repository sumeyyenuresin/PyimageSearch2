# Yedi-Segment Ekran Rakam Tanıma (Seven-Segment Digit Recognition)

Bu proje, klasik yedi-segment ekranlardaki rakamları (termostat, dijital saat gibi) makine öğrenmesi kullanmadan saf görüntü işleme teknikleriyle tespit eder.

## 🎯 Özellikler

- **Makine Öğrenmesi Gerektirmez**: Saf OpenCV ve görüntü işleme teknikleri
- **Otomatik Perspektif Düzeltme**: Eğik çekilmiş ekranları otomatik olarak düzeltir  
- **Güçlü Segment Analizi**: Değişen ışık koşullarına dayanıklı
- **Modüler Tasarım**: Kolay özelleştirme ve genişletme

## 📁 Dosya Yapısı

```
Recognizing digits/
├── seven_segment_digit_recognition.ipynb  # Detaylı Jupyter notebook
├── recognize_digits.py                    # Ana uygulama scripti
├── digit_recognizer.py                    # Nesne yönelimli implementasyon
├── digit_utils.py                         # Yardımcı fonksiyonlar
├── requirements.txt                       # Gerekli paketler
└── README.md                             # Bu dosya
```

## 🚀 Kurulum

1. **Gerekli paketleri yükleyin:**
```bash
pip install -r requirements.txt
```

2. **Manuel kurulum:**
```bash
pip install opencv-python imutils numpy matplotlib
```

## 💻 Kullanım

### Komut Satırından Kullanım

```bash
# Varsayılan görüntü (example.jpg) ile
python recognize_digits.py

# Belirli bir görüntü ile
python recognize_digits.py -i your_image.jpg
```

### Python Kodu İçinde Kullanım

```python
from digit_recognizer import DigitRecognizer

recognizer = DigitRecognizer()
result = recognizer.process_image("your_image.jpg")

print("Tespit edilen rakamlar:", result['digits'])
```

### Jupyter Notebook ile

`seven_segment_digit_recognition.ipynb` dosyasını açarak adım adım öğrenebilirsiniz.

## 🧠 Algoritma Nasıl Çalışır?

1. **Görüntü Ön İşleme**: Boyutlandırma → Gri tonlama → Bulanıklaştırma → Kenar tespiti
2. **Ekran Tespiti**: En büyük dikdörtgen konturu bulma (LCD ekran)
3. **Perspektif Dönüşümü**: Ekranın düz görünümünü çıkarma
4. **Eşikleme**: OTSU ile ikili dönüşüm + morfolojik temizleme
5. **Rakam Segmentasyonu**: Bireysel rakam bölgelerini bulma
6. **Yedi-Segment Analizi**: Her segmenti kontrol etme (üst, üst-sol, üst-sağ, orta, alt-sol, alt-sağ, alt)
7. **Desen Eşleştirme**: Segment desenlerini rakamlarla eşleştirme

## 📊 Yedi-Segment Deseni

```
 AAA
F   B
F   B  
 GGG
E   C
E   C
 DDD
```

Her rakam için aktif segmentler:
- **0**: A,B,C,D,E,F (G kapalı)
- **1**: B,C (diğerleri kapalı)  
- **2**: A,B,G,E,D (F,C kapalı)
- **8**: Tüm segmentler aktif
- vb...

## 🔧 Parametreler

Farklı görüntü koşulları için ayarlanabilir parametreler:

- **Minimum rakam boyutu**: `w >= 15 and h >= 30`
- **Segment eşiği**: `threshold = 0.5`
- **Canny kenar parametreleri**: `(50, 200)`
- **Gaussian blur**: `(5,5)`

## 📝 Kullanım Notları

### LCD Bulunamıyorsa
- Canny eşik değerlerini ayarlayın (50, 200)
- approxPolyDP toleransını değiştirin (0.02)
- Yansıma veya düşük kontrast kontrolü yapın

### Yanlış Segment Tespiti
- Segment eşik oranını ayarlayın (> 0.5)
- Segment bölgelerini genişletin
- Farklı morfolojik kernel boyutları deneyin

### Zor Koşullar
- Parlak yansımalar veya segment bozuklukları için
- Machine learning yaklaşımı (SVM/HOG, CNN) düşünün

## 🛠️ API Referansı

### DigitRecognizer Sınıfı

```python
class DigitRecognizer:
    def process_image(self, image_path):
        """
        Görüntüyü işler ve rakamları tespit eder
        
        Returns:
            dict: {
                'original': Orijinal görüntü,
                'threshold': Eşiklenmiş görüntü, 
                'output': Sonuç görüntüsü,
                'digits': Tespit edilen rakamlar listesi,
                'positions': Rakam pozisyonları
            }
        """
```

### Yardımcı Fonksiyonlar

- `preprocess_image()`: Görüntü ön işleme
- `find_display_contour()`: LCD bölgesi tespiti
- `apply_threshold_and_morphology()`: Eşikleme ve temizleme
- `extract_segments()`: Segment bölgelerini çıkarma
- `analyze_segments()`: Segment aktivitesi analizi

## 📸 Örnek Sonuçlar

Algoritma başarıyla şunları tespit edebilir:
- Dijital termometre okumalarını
- Dijital saat görüntülerini  
- Kalibrasyon cihazı değerlerini
- LED/LCD panel rakamlarını

## 🤝 Katkıda Bulunma

1. Projeyi fork edin
2. Feature branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add amazing feature'`)
4. Branch'inizi push edin (`git push origin feature/amazing-feature`)
5. Pull Request oluşturun

## 📄 Lisans

Bu proje MIT lisansı altında lisanslanmıştır.

## 🙏 Teşekkürler

Bu proje PyImageSearch tutorial'larından ilham alınmıştır.