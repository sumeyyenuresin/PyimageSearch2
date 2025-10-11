import sys
import importlib.util
import os

def run_demo(demo_name, demo_path):
    """Belirtilen demo dosyasını çalıştır"""
    print(f"\n{'='*60}")
    print(f"🚀 {demo_name} çalıştırılıyor...")
    print(f"{'='*60}")
    
    try:
        # Demo modülünü dinamik olarak içe aktar
        spec = importlib.util.spec_from_file_location(demo_name, demo_path)
        demo_module = importlib.util.module_from_spec(spec)
        
        # Modülü çalıştır
        spec.loader.exec_module(demo_module)
        
        print(f"✅ {demo_name} başarıyla tamamlandı!")
        
    except Exception as e:
        print(f"❌ {demo_name} çalışırken hata oluştu: {str(e)}")
        return False
    
    return True

def main():
    """Ana demo fonksiyonu"""
    print(" SEAM CARVING DEMO PROGRAMI")
    print("Bu program tüm seam carving örneklerini sırasıyla çalıştırır.")
    print("Her demo arasında devam etmek için Enter'a basın...\n")
    
    # Demo dosyalarının listesi
    demos = [
        ("1. Kütüphane İçe Aktarma", "1_import_libraries.py"),
        ("2. Görüntü Yükleme ve Gösterim", "2_load_display_image.py"),
        ("3. Enerji Haritası Oluşturma", "3_create_energy_map.py"),
        ("4. Temel Seam Carving", "4_basic_seam_carving.py"),
        ("5. Progresif Seam Kaldırma", "5_progressive_seam_removal.py"),
        ("6. Korumalı Bölge Seam Carving", "6_protected_region_seam_carving.py"),
        ("7. Resize Karşılaştırması", "7_resize_comparison.py"),
        ("8. Horizontal Seam Carving", "8_horizontal_seam_carving.py"),
    ]
    
    # Mevcut dizini al
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    successful_demos = 0
    
    for demo_name, demo_file in demos:
        demo_path = os.path.join(current_dir, demo_file)
        
        if not os.path.exists(demo_path):
            print(f"  {demo_file} dosyası bulunamadı!")
            continue
        
        # Demo'yu çalıştır
        success = run_demo(demo_name, demo_path)
        
        if success:
            successful_demos += 1
        
        # Kullanıcıdan devam onayı al (son demo değilse)
        if demo_file != demos[-1][1]:
            input(f"\n⏯  Devam etmek için Enter'a basın...")
    
    # Sonuçları özetle
    print(f"\n{'='*60}")
    print(f" DEMO SONUÇLARI")
    print(f"{'='*60}")
    print(f"Toplam demo sayısı: {len(demos)}")
    print(f"Başarılı: {successful_demos}")
    print(f"Başarısız: {len(demos) - successful_demos}")
    
    if successful_demos == len(demos):
        print(" Tüm demolar başarıyla tamamlandı!")
    else:
        print("  Bazı demolar çalıştırılamadı. Kütüphanelerin yüklü olduğundan emin olun.")
    
    print("\n Gerekli kütüphaneleri yüklemek için:")
    print("pip install opencv-python scikit-image matplotlib numpy")

if __name__ == "__main__":
    main()