# Color AI — Full Stack Image Colorization Project

A polished Flask-based application for AI image colorization with SQLite authentication, user login/signup, dashboard, and upload flow.

## Features

- User registration and login using SQLite
- Secure password hashing with Flask and Werkzeug
- Upload grayscale images and generate colorized results
- Persistent user history and download-ready results
- Profile and history pages for saved colorizations
- Model selection between TensorFlow, OpenCV, or fallback modes
- Clean, responsive UI using Bootstrap

## Project Structure

- `app.py` — Flask application, auth, routes, and upload flow
- `colorizer.py` — AI colorization inference module
- `download_models.py` — download OpenCV colorization model files
- `requirements.txt` — Python dependencies
- `templates/` — HTML pages for login, signup, dashboard, upload, and results
- `static/css/style.css` — custom styling
- `database.db` — SQLite database created automatically

## Setup Instructions

1. Create and activate a Python virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Download the colorization model assets

```powershell
python download_models.py
```

4. Prepare your training dataset

- Put color images into `data/train/`
- Optionally put validation images into `data/val/`
- Use JPEG or PNG files
- The training script resizes images to `256x256`

5. Train the TensorFlow colorization model

```powershell
python train.py --train_dir data/train --val_dir data/val --epochs 20 --batch_size 8
```

- Training creates `models/tf_colorizer.h5`
- The Flask app will load this model automatically if it exists

6. Run the Flask app

```powershell
python app.py
```

7. Open the app in your browser

```text
http://127.0.0.1:5000
```

## Training Commands

If you want to train your own colorization model on a custom dataset:

```powershell
# 1. Prepare dataset folders
mkdir data\train
mkdir data\val

# 2. Copy your color images to data/train/ and data/val/

# 3. Train with default settings (20 epochs, batch size 8, 256x256 images)
python train.py --train_dir data/train --val_dir data/val

# 4. Train with custom parameters
python train.py --train_dir data/train --val_dir data/val --epochs 50 --batch_size 16 --img_size 256

# 5. The trained model saves to:
# models/tf_colorizer.h5

# 6. Restart Flask app to use the new model
python app.py
```

**Training parameters:**
- `--train_dir`: Path to training images (default: `data/train`)
- `--val_dir`: Path to validation images (default: `data/val`)
- `--epochs`: Number of training epochs (default: 20)
- `--batch_size`: Batch size for training (default: 8)
- `--img_size`: Image size for training (default: 256)
- `--save_path`: Where to save the model (default: `models/tf_colorizer.h5`)

## Notes

- The first run creates `database.db` automatically.
- If the OpenCV colorization model files are missing, the app uses a fallback color map.
- Training logs are saved to `logs/colorization/` for TensorBoard visualization.
- For a production deployment, set `SECRET_KEY` as an environment variable and disable debug mode.

## Extra Improvements

- Add email verification
- Save colorization history in the database
- Add user profile management
- Add data augmentation for stronger training
- Build a React or Vue frontend for a more dynamic UX

## Training Dataset

Place color photographs in `data/train/`, and optionally `data/val/`. The training script will convert each image into LAB channels and learn the mapping from grayscale to color.
