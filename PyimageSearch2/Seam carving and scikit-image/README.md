# Seam Carving (İçerik Duyarlı Görüntü Yeniden Boyutlandırma)

Bu proje **Seam Carving** tekniğini Python ile uygulamalı olarak gösterir. Avidan & Shamir (2007) tarafından geliştirilen bu teknik, görüntülerin önemli bölgelerini koruyarak boyut küçültmeyi sağlar.

## 📁 Dosya Yapısı

```
📦 Seam carving and scikit-image/
├── 📒 Seam_Carving_Tutorial.ipynb     # Ana Jupyter Notebook
├── 🐍 Python Örnek Dosyaları:
│   ├── 1_import_libraries.py          # Kütüphane içe aktarma
│   ├── 2_load_display_image.py        # Görüntü yükleme ve gösterim
│   ├── 3_create_energy_map.py         # Enerji haritası oluşturma
│   ├── 4_basic_seam_carving.py        # Temel seam carving
│   ├── 5_progressive_seam_removal.py  # Progresif seam kaldırma
│   ├── 6_protected_region_seam_carving.py # Korumalı bölge seam carving
│   ├── 7_resize_comparison.py         # Resize yöntemlerini karşılaştırma
│   ├── 8_horizontal_seam_carving.py   # Horizontal seam carving
├── 🚀 PyImageSearch Örnekleri:
│   ├── seam_carving.py               # Komut satırı seam carving
│   ├── seam_carving_protect.py       # Mask ile korumalı seam carving
├── 🎮 main_demo.py                    # Tüm örnekleri çalıştıran ana program
├── 📋 requirements.txt               # Gerekli kütüphaneler
└── 📖 README.md                      # Bu dosya
```

## 🔧 Kurulum

### 1. Gerekli Kütüphaneleri Yükleyin

```bash
pip install -r requirements.txt
```

Veya tek tek:
```bash
pip install opencv-python scikit-image matplotlib numpy jupyter
```

### 2. Projeyi Çalıştırın

#### Jupyter Notebook ile:
```bash
jupyter notebook Seam_Carving_Tutorial.ipynb
```

#### Python Script'leri ile:
```bash
# Tüm örnekleri sırasıyla çalıştır
python main_demo.py

# Tek tek çalıştır
python 1_import_libraries.py
python 2_load_display_image.py
# ... diğer dosyalar
```

#### PyImageSearch Örnekleri:
```bash
# Temel seam carving (kendi görüntünüzle)
python seam_carving.py --image your_image.jpg --direction vertical

# Korumalı seam carving
python seam_carving_protect.py --image input.jpg --mask protect_mask.png --num 60
```

## 🎯 Özellikler

### ✅ Temel Seam Carving
- Vertical ve horizontal seam kaldırma
- Sobel filtresi ile enerji haritası oluşturma
- Scikit-image seam_carve fonksiyonu kullanımı

### ✅ Gelişmiş Özellikler
- **Korumalı Bölge Seam Carving**: Mask kullanarak belirli alanları koruma
- **Progresif Demonstrasyon**: Farklı seam sayılarının etkisini gösterme
- **Karşılaştırmalı Analiz**: Standart resize vs seam carving

### ✅ Görselleştirme
- Matplotlib ile detaylı görüntü gösterimi
- Enerji haritası visualizasyonu
- Yan yana karşılaştırma grafikleri

## 🧠 Seam Carving Nasıl Çalışır?

1. **Enerji Haritası**: Sobel filtresi ile kenar tespiti
2. **Seam Bulma**: Dinamik programlama ile en düşük enerjili yol
3. **Seam Kaldırma**: Bağlantılı piksel zincirini görüntüden çıkarma
4. **Tekrar**: İstenilen boyut elde edilene kadar

### 🔍 Avantajları:
- ✅ İçerik duyarlı boyutlandırma
- ✅ Önemli bölgeleri koruma
- ✅ Daha az deformasyon

### ⚠️ Sınırlamaları:
- ❌ Çok fazla seam kaldırmak bozulmaya yol açar
- ❌ Uniform dokular için daha az etkili
- ❌ Sadece küçültme (scikit-image ile)

## 📊 Örnek Kullanım Senaryoları

### 1. Temel Kullanım
```python
from skimage import transform, filters
from skimage.data import astronaut
import cv2

# Görüntü yükle
image = astronaut()

# Enerji haritası oluştur
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")
energy = filters.sobel(gray)

# 50 vertical seam kaldır
carved = transform.seam_carve(image.astype("float"), energy, "vertical", 50)
```

### 2. Korumalı Bölge ile
```python
# Koruma maskesi oluştur
mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
mask[50:250, 150:350] = 255  # Yüz bölgesi

# Enerjiyi artır
protected_energy = energy + (mask/255.0) * energy.max() * 1000

# Korumalı seam carving
carved = transform.seam_carve(image.astype("float"), protected_energy, "vertical", 50)
```

## 🎓 Öğrenme Yolu

1. **Başlangıç**: `Seam_Carving_Tutorial.ipynb` notebook'unu açın
2. **Teori**: Seam carving prensiplerini öğrenin
3. **Pratik**: Python script'lerini tek tek çalıştırın
4. **Deneyim**: Kendi görüntülerinizle test edin
5. **Gelişim**: Parametre değerlerini değiştirip deneyin

## 📚 Kaynaklar

- **Orijinal Makale**: Avidan & Shamir (2007) - "Seam carving for content-aware image resizing"
- **Scikit-image Dokümantasyonu**: https://scikit-image.org/docs/stable/api/skimage.transform.html#seam-carve
- **PyImageSearch Tutorial**: Detaylı implementasyon rehberleri

## 🐛 Sorun Giderme

### Sık Karşılaşılan Hatalar:

1. **Import Hatası**: `pip install scikit-image opencv-python` çalıştırın
2. **Görüntü Açılmıyor**: Dosya yolunu kontrol edin
3. **Enerji Haritası Sorunu**: Görüntünün float tipinde olduğundan emin olun

### İpuçları:
- Aşırı seam kaldırmayın (görüntü genişliğinin %30'undan fazla değil)
- Enerji boost faktörünü (1000.0) görüntüye göre ayarlayın
- Mask'ların 0-255 aralığında olduğundan emin olun

## 🤝 Katkıda Bulunma

Bu proje eğitim amaçlıdır. Geliştirmeler ve öneriler için:
1. Fork edin
2. Yeni özellik ekleyin
3. Test edin
4. Pull request oluşturun

## 📄 Lisans

Bu proje eğitim amaçlı oluşturulmuştur. PyImageSearch rehberlerine dayanmaktadır.

---
**⭐ Faydalı buldunuz mu? Star vermeyi unutmayın!**