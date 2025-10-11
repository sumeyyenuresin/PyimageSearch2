import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import transform, filters, img_as_ubyte
from skimage.data import astronaut

def perform_seam_carving(image, energy, direction="vertical", num_seams=50):
    """
    Seam carving uygula
    
    Parameters:
    - image: Giriş görüntüsü
    - energy: Enerji haritası
    - direction: 'vertical' veya 'horizontal'
    - num_seams: Kaldırılacak seam sayısı
    
    Returns:
    - Seam carving uygulanmış görüntü
    """
    # Görüntüyü float tipine çevir
    image_float = image.astype("float")
    
    # Seam carving uygula
    carved = transform.seam_carve(image_float, energy, direction, num_seams)
    
    # Uint8 tipine geri çevir
    if carved.dtype != np.uint8:
        carved = img_as_ubyte(np.clip(carved/255.0, 0.0, 1.0))
    
    return carved

def demonstrate_basic_seam_carving():
    """Temel seam carving demonstrasyonu"""
    # Görüntüyü yükle
    image = astronaut()
    
    # Enerji haritası oluştur
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")
    energy = filters.sobel(gray)
    
    # 50 vertical seam kaldır
    num_seams = 50
    carved_image = perform_seam_carving(image, energy, "vertical", num_seams)

    print(f"Orijinal boyut: {image.shape}")
    print(f"Seam carving sonrası: {carved_image.shape}")
    print(f"Genişlik değişimi: {image.shape[1] - carved_image.shape[1]} piksel")

    # Sonuçları göster
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].imshow(image)
    axes[0].set_title(f'Orijinal Görüntü\n{image.shape[1]}x{image.shape[0]}')
    axes[0].axis('off')

    axes[1].imshow(carved_image)
    axes[1].set_title(f'{num_seams} Vertical Seam Kaldırıldı\n{carved_image.shape[1]}x{carved_image.shape[0]}')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
    
    return image, energy, carved_image

if __name__ == "__main__":
    # Temel seam carving demonstrasyonu
    image, energy, carved_image = demonstrate_basic_seam_carving()
    print("Temel seam carving başarıyla tamamlandı! ✓")