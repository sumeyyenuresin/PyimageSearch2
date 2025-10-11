import cv2
import numpy as np
import imutils
from stitcher import Stitcher
from utils import MultiImageStitcher, crop_panorama

def test_basic_stitching():
    print("=== Temel Panorama Stitching Testi ===")
    
    imageA = cv2.imread('test_images/image_a.jpg')
    imageB = cv2.imread('test_images/image_b.jpg')
    
    if imageA is None or imageB is None:
        print("Test görüntüleri bulunamadı, örnek görüntüler oluşturuluyor...")
        from utils import create_sample_overlapping_images
        imageA, imageB = create_sample_overlapping_images()
    
    imageA = imutils.resize(imageA, width=400)
    imageB = imutils.resize(imageB, width=400)
    
    stitcher = Stitcher()
    result = stitcher.stitch([imageA, imageB], showMatches=True)
    
    if result is None:
        print("❌ Stitching başarısız!")
        return False
    
    panorama, matches_vis = result
    
    try:
        cropped = crop_panorama(panorama)
        cv2.imwrite('output/test_panorama.jpg', cropped)
        cv2.imwrite('output/test_matches.jpg', matches_vis)
        print("✅ Test başarılı! Sonuçlar 'output' klasöründe.")
        return True
    except Exception as e:
        print(f"❌ Kayıt hatası: {e}")
        return False

def test_multi_image_stitching():
    print("=== Çoklu Görüntü Stitching Testi ===")
    
    images = []
    for i in range(1, 4):
        img = cv2.imread(f'test_images/multi_{i}.jpg')
        if img is None:
            print(f"Görüntü {i} bulunamadı, test atlanıyor...")
            return False
        images.append(imutils.resize(img, width=300))
    
    stitcher = Stitcher()
    multi_stitcher = MultiImageStitcher()
    multi_stitcher.set_stitcher(stitcher)
    
    result = multi_stitcher.stitch_multiple(images)
    
    if result is None:
        print("❌ Çoklu stitching başarısız!")
        return False
    
    try:
        cv2.imwrite('output/multi_test_panorama.jpg', result)
        print("✅ Çoklu stitching başarılı!")
        return True
    except Exception as e:
        print(f"❌ Kayıt hatası: {e}")
        return False

def benchmark_parameters():
    print("=== Parametre Benchmark Testi ===")
    
    from utils import create_sample_overlapping_images
    imageA, imageB = create_sample_overlapping_images()
    
    stitcher = Stitcher()
    
    ratios = [0.5, 0.65, 0.75, 0.85]
    reproj_thresholds = [2.0, 4.0, 6.0, 8.0]
    
    results = []
    
    for ratio in ratios:
        for thresh in reproj_thresholds:
            result = stitcher.stitch([imageA, imageB], 
                                   ratio=ratio, 
                                   reprojThresh=thresh, 
                                   showMatches=False)
            
            success = result is not None
            results.append({
                'ratio': ratio,
                'threshold': thresh,
                'success': success
            })
            
            status = "✅" if success else "❌"
            print(f"Ratio: {ratio}, Threshold: {thresh} -> {status}")
    
    success_count = sum(1 for r in results if r['success'])
    total_count = len(results)
    
    print(f"\nToplam başarı oranı: {success_count}/{total_count} ({success_count/total_count*100:.1f}%)")
    
    return results

if __name__ == "__main__":
    import os
    os.makedirs('output', exist_ok=True)
    
    print("Panorama Stitching Test Süiti Başlatılıyor...\n")
    
    test1_success = test_basic_stitching()
    print()
    
    test2_success = test_multi_image_stitching()
    print()
    
    benchmark_results = benchmark_parameters()
    
    print("\n=== GENEL SONUÇLAR ===")
    print(f"Temel stitching: {'✅' if test1_success else '❌'}")
    print(f"Çoklu stitching: {'✅' if test2_success else '❌'}")
    print("Parametre benchmark tamamlandı.")
    
    if test1_success:
        print("\n🎉 Temel stitching testi başarılı!")
        print("Sonuçları 'output' klasöründe kontrol edebilirsiniz.")
    else:
        print("\n⚠️ Bazı testler başarısız oldu.")
        print("OpenCV ve gerekli kütüphanelerin doğru yüklendiğinden emin olun.")