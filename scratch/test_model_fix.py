import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cv2
import numpy as np
from colorizer import Colorizer

def test_opencv_loading():
    print("Testing OpenCV Neural Engine loading...")
    try:
        colorizer = Colorizer()
        if colorizer.net is not None:
            print("[OK] Success: High-Quality OpenCV engine loaded.")
            # Run dummy inference if possible
            dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
            out = colorizer.colorize(dummy_img, model_option="opencv")
            print("[OK] Success: Model forward pass completed.")
        else:
            print("[ERROR] Error: OpenCV engine not loaded. Check model weights size.")
    except Exception as e:
        print(f"[EXCEPTION] Exception: {e}")

if __name__ == "__main__":
    test_opencv_loading()
