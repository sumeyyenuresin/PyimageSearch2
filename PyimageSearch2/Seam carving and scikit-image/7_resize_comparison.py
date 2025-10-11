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

def compare_resize_methods():
    """Standart resize ile seam carving karşılaştırması"""
    # Görüntüyü yükle ve enerji haritası oluştur
    image = astronaut()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("float")
    energy = filters.sobel(gray)
    
    # Standart yeniden boyutlandırma vs Seam carving karşılaştırması
    num_seams = 100

    # Seam carving ile boyut küçültme
    carved_result = perform_seam_carving(image, energy, "vertical", num_seams)

    # Standart resize ile aynı genişliğe getir
    target_width = carved_result.shape[1]
    target_height = image.shape[0]  # Yüksekliği aynı tut
    resized_result = cv2.resize(image, (target_width, target_height))

    # Karşılaştırmalı görüntüleme
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))

    axes[0].imshow(image)
    axes[0].set_title(f'Orijinal Görüntü\n{image.shape[1]} x {image.shape[0]} piksel')
    axes[0].axis('off')

    axes[1].imshow(resized_result)
    axes[1].set_title(f'Standart Resize\n{resized_result.shape[1]} x {resized_result.shape[0]} piksel\n'
                      f'(Uniform ölçekleme)')
    axes[1].axis('off')

    axes[2].imshow(carved_result)
    axes[2].set_title(f'Seam Carving\n{carved_result.shape[1]} x {carved_result.shape[0]} piksel\n'
                      f'(İçerik duyarlı)')
    axes[2].axis('off')

    plt.suptitle('Standart Resize vs Seam Carving Karşılaştırması', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

    print("FARKLARI GÖZLEMLEYİN:")
    print("✓ Standart resize: Tüm görüntü orantılı olarak küçülür - deforme olur")
    print("✓ Seam carving: Sadece 'önemsiz' bölgeler kaldırılır - daha az deformasyon")
    
    return image, resized_result, carved_result

if __name__ == "__main__":
    # Resize yöntemlerini karşılaştır
    image, resized, carved = compare_resize_methods()
    print("Resize karşılaştırması tamamlandı! ✓")
    
    # Sayısal karşılaştırma
    print(f"\nSayısal Karşılaştırma:")
    print(f"Orijinal boyut: {image.shape}")
    print(f"Standart resize: {resized.shape}")
    print(f"Seam carving: {carved.shape}")