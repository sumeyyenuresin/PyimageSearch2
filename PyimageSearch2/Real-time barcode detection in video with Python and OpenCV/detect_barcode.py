from simple_barcode_detection import detect
from imutils.video import VideoStream
import argparse
import time
import cv2
import imutils
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("-v", "--video",
	help="path to the (optional) video file")
args = vars(ap.parse_args())

print("[INFO] Starting barcode detection...")

if not args.get("video", False):
	print("[INFO] Using webcam...")
	vs = VideoStream(src=0).start()
	time.sleep(2.0)
	print("[INFO] Webcam initialized successfully!")
else:
	print(f"[INFO] Loading video file: {args['video']}")
	vs = cv2.VideoCapture(args["video"])
	if not vs.isOpened():
		print("[ERROR] Could not open video file!")
		exit()

print("[INFO] Press 'q' to quit, 'ESC' to exit")
frame_count = 0

try:
	while True:
		frame = vs.read()
		frame = frame[1] if args.get("video") else frame

		if frame is None:
			print("[WARNING] Frame is None - checking camera/video...")
			if args.get("video", False):
				print("[INFO] End of video file reached")
				break
			else:
				print("[ERROR] Camera not accessible - trying different camera index...")
				vs.stop()
				vs = VideoStream(src=1).start()
				time.sleep(2.0)
				continue

		frame_count += 1
		if frame_count % 30 == 0:
			print(f"[INFO] Processed {frame_count} frames")

		# Görüntüyü optimize et
		frame_resized = imutils.resize(frame, width=400)
		
		try:
			box = detect(frame_resized)
			if box is not None:
				# Orijinal boyuta geri ölçeklendir
				ratio = frame.shape[1] / float(frame_resized.shape[1])
				box = box * ratio
				box = np.array(box, dtype=np.int32)
				
				cv2.drawContours(frame, [box], -1, (0, 255, 0), 3)
				print(f"[SUCCESS] Barcode detected at frame {frame_count}")
				
				# Barkod merkezine metin ekle
				M = cv2.moments(box)
				if M["m00"] != 0:
					cx = int(M["m10"] / M["m00"])
					cy = int(M["m01"] / M["m00"])
					cv2.putText(frame, "BARCODE FOUND", (cx-70, cy), 
						cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
		except Exception as e:
			print(f"[ERROR] Detection error: {e}")

		cv2.imshow("Barcode Scanner", frame)
		key = cv2.waitKey(30) & 0xFF

		if key == ord("q") or key == 27:  # 'q' or ESC
			print("[INFO] Exit key pressed")
			break

except KeyboardInterrupt:
	print("\n[INFO] Interrupted by user (Ctrl+C)")
except Exception as e:
	print(f"[ERROR] Unexpected error: {e}")
finally:
	print("[INFO] Cleaning up...")
	if not args.get("video"):
		vs.stop()
	else:
		vs.release()
	cv2.destroyAllWindows()
	print("[INFO] Cleanup completed")