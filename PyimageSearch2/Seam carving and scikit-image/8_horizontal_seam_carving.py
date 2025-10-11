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

def demonstrate_directional_seam_carving():
    """Farklı yönlerde seam carving demonstrasyonu"""
    # Görüntüyü yükle ve enerji haritası oluştur
    image = astronaut()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")
    energy = filters.sobel(gray)
    
    # Horizontal seam carving uygula
    horizontal_seams = 60

    # Vertical ve horizontal seam carving karşılaştırması
    vertical_carved = perform_seam_carving(image, energy, "vertical", 60)
    horizontal_carved = perform_seam_carving(image, energy, "horizontal", horizontal_seams)

    # Sonuçları göster
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))

    axes[0,0].imshow(image)
    axes[0,0].set_title(f'Orijinal Görüntü\n{image.shape[1]}W x {image.shape[0]}H piksel')
    axes[0,0].axis('off')

    axes[0,1].imshow(vertical_carved)
    axes[0,1].set_title(f'Vertical Seam Carving\n{vertical_carved.shape[1]}W x {vertical_carved.shape[0]}H piksel\n'
                        f'(Genişlik azaldı)')
    axes[0,1].axis('off')

    axes[1,0].imshow(horizontal_carved)
    axes[1,0].set_title(f'Horizontal Seam Carving\n{horizontal_carved.shape[1]}W x {horizontal_carved.shape[0]}H piksel\n'
                        f'(Yükseklik azaldı)')
    axes[1,0].axis('off')

    # Her iki yönde de seam carving uygula
    both_carved = perform_seam_carving(vertical_carved, 
                                     filters.sobel(cv2.cvtColor(vertical_carved, cv2.COLOR_RGB2GRAY).astype("float")), 
                                     "horizontal", horizontal_seams)

    axes[1,1].imshow(both_carved)
    axes[1,1].set_title(f'Her İki Yönde Seam Carving\n{both_carved.shape[1]}W x {both_carved.shape[0]}H piksel\n'
                        f'(Hem genişlik hem yükseklik azaldı)')
    axes[1,1].axis('off')

    plt.suptitle('Farklı Yönlerde Seam Carving', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

    print(f"Orijinal: {image.shape[1]}x{image.shape[0]}")
    print(f"Sadece vertical: {vertical_carved.shape[1]}x{vertical_carved.shape[0]}")
    print(f"Sadece horizontal: {horizontal_carved.shape[1]}x{horizontal_carved.shape[0]}")
    print(f"Her ikisi: {both_carved.shape[1]}x{both_carved.shape[0]}")
    
    return {
        'original': image,
        'vertical_carved': vertical_carved,
        'horizontal_carved': horizontal_carved,
        'both_carved': both_carved
    }

if __name__ == "__main__":
    # Farklı yönlerde seam carving demonstrasyonu
    results = demonstrate_directional_seam_carving()
    print("Farklı yönlerde seam carving başarıyla tamamlandı! ✓")
    
    # Boyut değişimlerini analiz et
    original = results['original']
    print(f"\nBoyut Değişimleri:")
    for key, result in results.items():
        if key != 'original':
            width_diff = original.shape[1] - result.shape[1]
            height_diff = original.shape[0] - result.shape[0]
            print(f"{key}: Genişlik -{width_diff}, Yükseklik -{height_diff}")