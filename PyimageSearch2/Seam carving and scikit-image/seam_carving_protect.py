# seam_carving_protect.py
# Mask ile korumalı bölge seam carving örneği
import argparse
import cv2
import numpy as np
from skimage import transform, filters, img_as_ubyte

def parse_args():
    """Komut satırı argümanlarını parse et"""
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="path to input image")
    ap.add_argument("-m", "--mask", required=False, help="optional protect mask (white=protect)")
    ap.add_argument("-d", "--direction", default="vertical", choices=("vertical","horizontal"))
    ap.add_argument("-n", "--num", type=int, default=50, help="number of seams to remove")
    ap.add_argument("-o", "--output", default=None)
    return vars(ap.parse_args())

def main():
    """Ana fonksiyon"""
    args = parse_args()
    image = cv2.imread(args["image"])
    
    if image is None:
        raise SystemExit("Could not read image: {}".format(args["image"]))
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("float")
    energy = filters.sobel(gray)

    # Eğer bir mask verilmişse (beyaz pikseller korunacak), enerjiye çok büyük bir değer ekle
    if args.get("mask"):
        mask = cv2.imread(args["mask"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise SystemExit("Could not read mask: {}".format(args["mask"]))
        
        # normalize mask to [0,1]
        maskf = (mask > 127).astype("float")
        
        # boost energy where mask==1 (korunacak bölge)
        # Buradaki 1e3 değeri deneysel — görüntü boyutuna göre ayarlanabilir
        energy = energy + (maskf * energy.max() * 1000.0)

    carved = transform.seam_carve(image.astype("float"), energy, args["direction"], args["num"])
    
    # convert for saving/show
    carved_u8 = img_as_ubyte(np.clip(carved/255.0, 0.0, 1.0)) if carved.dtype != np.uint8 else carved.astype(np.uint8)
    if carved_u8.ndim == 2:
        carved_u8 = cv2.cvtColor(carved_u8, cv2.COLOR_GRAY2BGR)

    cv2.imshow("Original", image)
    cv2.imshow("Carved", carved_u8)
    
    if args["output"]:
        cv2.imwrite(args["output"], carved_u8)
        print("[INFO] saved", args["output"])
        
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()