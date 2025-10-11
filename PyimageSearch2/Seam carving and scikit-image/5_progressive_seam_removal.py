import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import transform, filters, img_as_ubyte
from skimage.data import astronaut

def perform_seam_carving(image, energy, direction="vertical", num_seams=50):
    """Seam carving uygula"""
    image_float = image.astype("float")
    carved = transform.seam_carve(image_float, energy, direction, num_seams)
    
    if carved.dtype != np.uint8:
        carved = img_as_ubyte(np.clip(carved/255.0, 0.0, 1.0))
    
    return carved

def progressive_seam_removal_demo():
    """Farklı sayıda seam kaldırma demonstrasyonu"""
    # Görüntüyü yükle ve enerji haritası oluştur
    image = astronaut()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")
    energy = filters.sobel(gray)
    
    # Farklı sayıda seam kaldırarak sonuçları karşılaştır
    seam_counts = [20, 40, 60, 80, 100, 120]
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    results = []
    
    for i, num_seams in enumerate(seam_counts):
        # Seam carving uygula
        carved = perform_seam_carving(image, energy, "vertical", num_seams)
        results.append(carved)
        
        # Sonucu göster
        axes[i].imshow(carved)
        axes[i].set_title(f'{num_seams} Vertical Seam Kaldırıldı\n'
                          f'Boyut: {carved.shape[1]}x{carved.shape[0]}\n'
                          f'Genişlik kaybı: %{(num_seams/image.shape[1]*100):.1f}')
        axes[i].axis('off')
        
        print(f"[INFO] {num_seams} seam kaldırıldı -> yeni boyut: {carved.shape[1]}x{carved.shape[0]}")

    plt.suptitle('Farklı Sayıda Vertical Seam Kaldırma Sonuçları', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    
    return image, energy, results

if __name__ == "__main__":
    # Progresif seam kaldırma demonstrasyonu
    image, energy, results = progressive_seam_removal_demo()
    print(f"Progresif seam kaldırma tamamlandı! {len(results)} farklı sonuç oluşturuldu. ✓")