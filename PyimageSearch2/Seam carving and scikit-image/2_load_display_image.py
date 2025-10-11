import matplotlib.pyplot as plt
from skimage.data import astronaut

def load_and_display_image():
    """Örnek görüntüyü yükle ve görüntüle"""
    # Örnek görüntüyü yükle
    image = astronaut()  # Scikit-image'den örnek görüntü
    print(f"Orijinal görüntü boyutu: {image.shape}")

    # Görüntüyü göster
    plt.figure(figsize=(10, 6))
    plt.imshow(image)
    plt.title('Orijinal Görüntü - Astronaut')
    plt.axis('off')
    plt.show()
    
    return image

if __name__ == "__main__":
    # Görüntüyü yükle ve göster
    image = load_and_display_image()
    print(f"Görüntü başarıyla yüklendi! Boyut: {image.shape}")