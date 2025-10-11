from pyzbar.pyzbar import decode
import cv2
import numpy as np

def crop_rotated_rect(image, box):
    rect = cv2.minAreaRect(box)
    box_points = cv2.boxPoints(rect)
    box_points = np.int0(box_points)
    width = int(rect[1][0])
    height = int(rect[1][1])
    src_pts = box_points.astype("float32")
    
    dst_pts = np.array([[0, height-1],
                        [0, 0],
                        [width-1, 0],
                        [width-1, height-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (width, height))
    return warped

def decode_barcode(image, box):
    if box is None:
        return None
    
    warped = crop_rotated_rect(image, box)
    decoded = decode(warped)
    
    results = []
    for d in decoded:
        result = {
            'type': d.type,
            'data': d.data.decode("utf-8"),
            'rect': d.rect
        }
        results.append(result)
    
    return results

def main():
    import argparse
    from detect_barcode import detect_barcode
    
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="path to input image")
    args = vars(ap.parse_args())
    
    image = cv2.imread(args["image"])
    if image is None:
        raise SystemExit("Image not found: {}".format(args["image"]))
    
    box, _ = detect_barcode(image)
    if box is None:
        print("Barkod bulunamadı.")
        return
    
    results = decode_barcode(image, box)
    if results:
        for result in results:
            print(f"Type: {result['type']}, Data: {result['data']}")
    else:
        print("Barkod tespit edildi ancak okunamadı.")

if __name__ == "__main__":
    main()