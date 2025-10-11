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

def create_protection_mask(image_shape):
    """
    Astronotun yüz bölgesini korumak için basit bir mask oluştur
    """
    mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)
    
    # Astronotun yüzünün yaklaşık koordinatları (manuel olarak belirlendi)
    # Bu koordinatlar astronaut görüntüsü için optimize edilmiştir
    face_region = {
        'x_start': 150, 'x_end': 350,
        'y_start': 50, 'y_end': 250
    }
    
    mask[face_region['y_start']:face_region['y_end'], 
         face_region['x_start']:face_region['x_end']] = 255
    
    return mask

def create_protected_energy(energy, mask, boost_factor=1000.0):
    """
    Enerji haritasını mask kullanarak manipüle et
    """
    # Maskeyi normalize et [0,1]
    mask_normalized = (mask > 127).astype("float")
    
    # Korumalı bölgelere çok yüksek enerji ver
    protected_energy = energy + (mask_normalized * energy.max() * boost_factor)
    
    return protected_energy

def demonstrate_protected_seam_carving():
    """Korumalı seam carving demonstrasyonu"""
    # Görüntüyü yükle ve enerji haritası oluştur
    image = astronaut()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")
    energy = filters.sobel(gray)
    
    # Koruma maskesi oluştur
    protect_mask = create_protection_mask(image.shape)
    
    # Korumalı enerji haritası oluştur
    protected_energy = create_protected_energy(energy, protect_mask)

    # Mask ve enerji haritalarını göster
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    axes[0,0].imshow(image)
    axes[0,0].set_title('Orijinal Görüntü')
    axes[0,0].axis('off')

    axes[0,1].imshow(protect_mask, cmap='gray')
    axes[0,1].set_title('Koruma Maskesi\n(Beyaz = Korumalı Bölge)')
    axes[0,1].axis('off')

    axes[1,0].imshow(energy, cmap='hot')
    axes[1,0].set_title('Orijinal Enerji Haritası')
    axes[1,0].axis('off')

    axes[1,1].imshow(protected_energy, cmap='hot')
    axes[1,1].set_title('Korumalı Enerji Haritası')
    axes[1,1].axis('off')

    plt.tight_layout()
    plt.show()
    
    # Normal ve korumalı seam carving'i karşılaştır
    num_seams = 80

    # Normal seam carving
    normal_carved = perform_seam_carving(image, energy, "vertical", num_seams)

    # Korumalı seam carving
    protected_carved = perform_seam_carving(image, protected_energy, "vertical", num_seams)

    # Sonuçları karşılaştır
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))

    axes[0].imshow(image)
    axes[0].set_title(f'Orijinal Görüntü\n{image.shape[1]}x{image.shape[0]}')
    axes[0].axis('off')

    axes[1].imshow(normal_carved)
    axes[1].set_title(f'Normal Seam Carving\n{normal_carved.shape[1]}x{normal_carved.shape[0]}\n'
                      f'({num_seams} seam kaldırıldı)')
    axes[1].axis('off')

    axes[2].imshow(protected_carved)
    axes[2].set_title(f'Korumalı Seam Carving\n{protected_carved.shape[1]}x{protected_carved.shape[0]}\n'
                      f'({num_seams} seam kaldırıldı - Yüz korumalı)')
    axes[2].axis('off')

    plt.suptitle('Normal vs Korumalı Seam Carving Karşılaştırması', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

    print("İki yöntem arasındaki farkı gözlemleyin:")
    print("- Normal seam carving: Astronotun yüzü deforme olabilir")
    print("- Korumalı seam carving: Yüz bölgesi daha iyi korunur")
    
    return image, energy, protected_energy, normal_carved, protected_carved

if __name__ == "__main__":
    # Korumalı seam carving demonstrasyonu
    results = demonstrate_protected_seam_carving()
    print("Korumalı seam carving başarıyla tamamlandı! ✓")