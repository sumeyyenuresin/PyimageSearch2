# seam_carving.py
# PyImageSearch örneğine sadık temel seam carving script'i
import argparse
import cv2
import numpy as np
from skimage import transform, filters, img_as_ubyte

def parse_args():
    """Komut satırı argümanlarını parse et"""
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="path to input image")
    ap.add_argument("-d", "--direction", type=str, default="vertical",
                    choices=("vertical","horizontal"),
                    help="direction to remove seams (vertical -> change width)")
    ap.add_argument("-o", "--output", default=None, help="optional output path prefix")
    return vars(ap.parse_args())

def main():
    """Ana fonksiyon"""
    args = parse_args()
    image = cv2.imread(args["image"])
    
    if image is None:
        raise SystemExit("Could not read image: {}".format(args["image"]))

    # skimage expects images in [0..1] float or similar; we'll feed uint8 but convert where needed
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("float")
    
    # energy map via Sobel
    energy = filters.sobel(gray)

    cv2.imshow("Original", image)
    cv2.waitKey(500)

    # vary seams removed to demonstrate effect
    for numSeams in range(20, 140, 20):
        carved = transform.seam_carve(image.astype("float"), energy, args["direction"], numSeams)
        
        # seam_carve returns float image in range [0..255] maybe -- convert to uint8 for OpenCV
        carved_u8 = img_as_ubyte(np.clip(carved/255.0, 0.0, 1.0)) if carved.dtype != np.uint8 else carved.astype(np.uint8)
        
        # If img_as_ubyte produced a 2D grayscale for single-channel, ensure 3 channels
        if carved_u8.ndim == 2:
            carved_u8 = cv2.cvtColor(carved_u8, cv2.COLOR_GRAY2BGR)

        print("[INFO] removed {} seams -> new size: w={}, h={}".format(numSeams,
                                                                       carved_u8.shape[1],
                                                                       carved_u8.shape[0]))
        cv2.imshow("Carved ({} seams)".format(numSeams), carved_u8)
        key = cv2.waitKey(0) & 0xFF
        
        # optionally save
        if args["output"]:
            out_path = "{}_{}seams.png".format(args["output"], numSeams)
            cv2.imwrite(out_path, carved_u8)
            print("[INFO] saved", out_path)
            
        # close window for next iteration
        cv2.destroyWindow("Carved ({} seams)".format(numSeams))

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()