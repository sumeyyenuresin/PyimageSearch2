#!/usr/bin/env python3
"""
Temel Variance of Laplacian Bulanıklık Tespiti
PyImageSearch örneği - Basit kullanım

Kullanım:
    python basic_blur_detection.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def variance_of_laplacian(image):
    """
    Görüntünün Laplacian varyansını hesaplar
    
    Args:
        image: Grayscale görüntü (numpy array)
    
    Returns:
        float: Laplacian varyans değeri (odak ölçüsü)
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()

def create_sample_images():
    """Net ve bulanık örnek görüntüler oluşturur"""
    # Net görüntü (yüksek kontrastlı kenarlar)
    sharp_image = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(sharp_image, (50, 50), (250, 250), 255, 2)
    cv2.rectangle(sharp_image, (100, 100), (200, 200), 128, 2)
    cv2.circle(sharp_image, (150, 150), 50, 200, 2)
    
    # Bulanık görüntü (Gaussian blur uygula)
    blurry_image = cv2.GaussianBlur(sharp_image, (15, 15), 5)
    
    return sharp_image, blurry_image

def main():
    """Ana fonksiyon"""
    print("Variance of Laplacian ile Bulanıklık Tespiti - Temel Örnek")
    print("=" * 60)
    
    # Örnek görüntüleri oluştur
    sharp_img, blurry_img = create_sample_images()
    
    # Variance of Laplacian değerlerini hesapla
    sharp_fm = variance_of_laplacian(sharp_img)
    blurry_fm = variance_of_laplacian(blurry_img)
    
    print(f"Net görüntü - Laplacian varyansı: {sharp_fm:.2f}")
    print(f"Bulanık görüntü - Laplacian varyansı: {blurry_fm:.2f}")
    print(f"Fark: {sharp_fm - blurry_fm:.2f}")
    
    # Eşik değeri ile sınıflandırma
    threshold = 100.0
    sharp_is_blurry = sharp_fm < threshold
    blurry_is_blurry = blurry_fm < threshold
    
    print(f"\nEşik değeri: {threshold}")
    print(f"Net görüntü sınıflandırması: {'Bulanık' if sharp_is_blurry else 'Net'}")
    print(f"Bulanık görüntü sınıflandırması: {'Bulanık' if blurry_is_blurry else 'Net'}")
    
    # Görüntüleri göster
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(sharp_img, cmap='gray')
    axes[0].set_title(f'Net Görüntü\nLaplacian Varyansı: {sharp_fm:.2f}')
    axes[0].axis('off')
    
    axes[1].imshow(blurry_img, cmap='gray')
    axes[1].set_title(f'Bulanık Görüntü\nLaplacian Varyansı: {blurry_fm:.2f}')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()