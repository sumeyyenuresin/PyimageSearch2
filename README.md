# OpenCV Görüntü İşleme Uygulamaları 🔬

[PyImageSearch](https://pyimagesearch.com) makalelerinden esinlenerek hazırladığım, her biri kendi açıklaması ve Jupyter notebook'u olan 6 görüntü işleme projesi.
Projelerin hiçbiri makine öğrenmesi kullanmıyor; hepsi klasik görüntü işleme teknikleriyle çalışıyor.

*Six classical image processing projects with Python & OpenCV — each with its own README and Jupyter notebook.*

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit--image](https://img.shields.io/badge/scikit--image-F7931E)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
[![syntax check](https://github.com/sumeyyenuresin/PyimageSearch2/actions/workflows/syntax.yml/badge.svg)](https://github.com/sumeyyenuresin/PyimageSearch2/actions/workflows/syntax.yml)

## 📚 Projeler

| Proje | Ne yapıyor? |
|---|---|
| [Panorama Stitching](PyimageSearch2/panorama%20stitching) | Birden çok fotoğrafı özellik eşleme ve homografi ile birleştirip panorama oluşturma |
| [Yedi-segment rakam tanıma](PyimageSearch2/Recognizing%20digits) | Termostat, dijital saat gibi yedi-segment ekranlardaki rakamları okuma |
| [Seam Carving](PyimageSearch2/Seam%20carving%20and%20scikit-image) | Önemli bölgeleri koruyarak içerik duyarlı görüntü yeniden boyutlandırma |
| [Bulanıklık tespiti](PyimageSearch2/Blur%20detection) | Laplacian varyansı ile bulanık fotoğrafları tespit etme; bölgesel ve webcam üzerinde analiz |
| [Resimde barkod tespiti](PyimageSearch2/Detecting%20Barcodes%20in%20Images) | Gradyan ve morfolojik işlemlerle barkod bölgesini bulma, ardından çözme |
| [Videoda gerçek zamanlı barkod tespiti](PyimageSearch2/Real-time%20barcode%20detection%20in%20video%20with%20Python%20and%20OpenCV) | Webcam veya video üzerinde canlı barkod tespiti |

Her proje klasöründe ayrıntılı bir README ve adım adım anlatan bir `.ipynb` notebook bulunur.

## 🚀 Kurulum

```bash
git clone https://github.com/sumeyyenuresin/PyimageSearch2.git
cd PyimageSearch2
pip install -r requirements.txt
```

> **Not:** Barkod çözme için `pyzbar`, sistemde `zbar` kütüphanesinin kurulu olmasını ister
> (Ubuntu: `sudo apt install libzbar0`, macOS: `brew install zbar`).

## 🛠 Kullanılan teknolojiler

Python · OpenCV · NumPy · imutils · scikit-image · Matplotlib · pyzbar · Jupyter
