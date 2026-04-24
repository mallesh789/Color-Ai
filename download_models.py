import os
import requests
from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Stable mirrors from OpenVINO storage for the Zhang et al. colorization model
files = {
    "colorization_deploy_v2.prototxt": "https://storage.openvinotoolkit.org/repositories/datumaro/models/colorization/colorization_deploy_v2.prototxt",
    "colorization_release_v2.caffemodel": "https://storage.openvinotoolkit.org/repositories/datumaro/models/colorization/colorization_release_v2.caffemodel",
    "pts_in_hull.npy": "https://storage.openvinotoolkit.org/repositories/datumaro/models/colorization/pts_in_hull.npy",
}

for filename, url in files.items():
    target = os.path.join(MODEL_DIR, filename)
    
    # Check if file exists and is not corrupted (caffemodel should be ~129MB)
    if os.path.exists(target):
        size = os.path.getsize(target)
        if "caffemodel" in filename and size < 100000000: # 100MB threshold
            print(f"File {filename} is too small ({size/1024/1024:.2f}MB). Re-downloading...")
        else:
            print(f"Already exists and valid: {filename} ({size/1024/1024:.2f}MB)")
            continue

    print(f"Downloading {filename} from {url}...")
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        
        progress = tqdm(total=total_size, unit='iB', unit_scale=True, desc=filename)
        
        with open(target, "wb") as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    progress.update(len(chunk))
        progress.close()
        print(f"Successfully saved {filename}")
    except Exception as e:
        print(f"Failed to download {filename}: {e}")

print("\nModel acquisition complete. You can now run app.py with the High-Quality engine.")

