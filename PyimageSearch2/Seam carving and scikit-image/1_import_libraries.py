import_libraries.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import transform, filters, img_as_ubyte
from skimage.data import astronaut
import warnings
warnings.filterwarnings('ignore')

# Matplotlib ayarları
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['image.cmap'] = 'gray'

print("Kütüphaneler başarıyla içe aktarıldı!")

if __name__ == "__main__":
    print("Bu dosya kütüphaneleri test etmek için çalıştırılıyor...")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"NumPy version: {np.__version__}")
    print("Tüm kütüphaneler başarıyla yüklendi! ✓")