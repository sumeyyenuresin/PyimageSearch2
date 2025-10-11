import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters
from skimage.data import astronaut

def create_energy_map(image):
    """
    Sobel filtresi kullanarak enerji haritası oluştur
    
    Parameters:
    - image: RGB görüntü
    
    Returns:
    - gray: Gri tonlamalı görüntü
    - energy: Enerji haritası
    """
    # Görüntüyü gri tonlamalıya çevir
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")

    # Sobel filtresi ile enerji haritası oluştur
    energy = filters.sobel(gray)

    print(f"Enerji haritası boyutu: {energy.shape}")
    print(f"Enerji değerleri aralığı: {energy.min():.3f} - {energy.max():.3f}")
    
    return gray, energy

def visualize_energy_map(image, gray, energy):
    """Orijinal görüntü, gri tonlamalı ve enerji haritasını görüntüle"""
    # Orijinal ve enerji haritasını yan yana göster
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title('Orijinal Görüntü')
    axes[0].axis('off')

    axes[1].imshow(gray, cmap='gray')
    axes[1].set_title('Gri Tonlamalı')
    axes[1].axis('off')

    axes[2].imshow(energy, cmap='hot')
    axes[2].set_title('Enerji Haritası (Sobel)')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Görüntüyü yükle
    image = astronaut()
    
    # Enerji haritası oluştur
    gray, energy = create_energy_map(image)
    
    # Sonuçları görüntüle
    visualize_energy_map(image, gray, energy)