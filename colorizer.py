import os
import cv2
import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
TF_MODEL = os.path.join(MODEL_DIR, "tf_colorizer.h5")
PROTOTXT = os.path.join(MODEL_DIR, "colorization_deploy_v2.prototxt")
MODEL_WEIGHTS = os.path.join(MODEL_DIR, "colorization_release_v2.caffemodel")
PTS_HULL = os.path.join(MODEL_DIR, "pts_in_hull.npy")


class Colorizer:
    def __init__(self):
        self.tf_model = None
        self.net = None
        self.pts_in_hull = None
        self._load_models()

    def _load_models(self):
        # Load OpenCV Caffe Model (Priority for Quality)
        if os.path.exists(PROTOTXT) and os.path.exists(MODEL_WEIGHTS) and os.path.exists(PTS_HULL):
            # Check if weight file is valid (High-Quality Weights are ~129MB)
            weight_size = os.path.getsize(MODEL_WEIGHTS)
            if weight_size > 100000000: # 100MB threshold
                try:
                    self._load_opencv_model()
                    print(f"[SUCCESS] High-Quality OpenCV Neural Engine loaded ({weight_size/1024/1024:.1f}MB).")
                except Exception as exc:
                    print(f"[WARNING] OpenCV load failed: {exc}")
            else:
                print(f"[WARNING] OpenCV weights file is incomplete ({weight_size/1024/1024:.1f}MB). Run download_models.py again.")

        # Load TensorFlow Model (Secondary / Fallback)
        if tf is not None and os.path.exists(TF_MODEL):
            try:
                self.tf_model = tf.keras.models.load_model(TF_MODEL, compile=False)
                print(f"[INFO] Custom TensorFlow engine loaded ({os.path.getsize(TF_MODEL)/1024/1024:.1f}MB).")
            except Exception as exc:
                print(f"[WARNING] TensorFlow load failed: {exc}")
                self.tf_model = None

        if self.tf_model is None and self.net is None:
            print("[CRITICAL] All AI engines failed to load. Fallback mode will be used.")

    def _load_opencv_model(self):
        self.net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL_WEIGHTS)
        self.pts_in_hull = np.load(PTS_HULL)
        kernel = self.pts_in_hull.transpose().reshape(2, 313, 1, 1)
        self.net.getLayer(self.net.getLayerId("class8_ab")).blobs = [kernel.astype(np.float32)]
        self.net.getLayer(self.net.getLayerId("conv8_313_rh")).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    def colorize(self, image, model_option="auto", strength=1.0, render_mode="pro"):
        print(f"\n[RESTORE] Processing image with model choice: {model_option}")
        
        # Explicit model selection
        if model_option == "tensorflow" and self.tf_model is not None:
            print(">>> ACTIVE ENGINE: Custom TensorFlow U-Net")
            return self._colorize_with_tf(image, strength=strength, render_mode=render_mode)
            
        if model_option == "opencv" and self.net is not None:
            print(">>> ACTIVE ENGINE: High-Quality OpenCV (Zhang et al.)")
            return self._colorize_with_opencv(image, strength=strength, render_mode=render_mode)
            
        if model_option == "fallback":
            print(">>> ACTIVE ENGINE: Studio Sepia Fallback")
            return self._fallback_colorize(image)
            
        # Smart Auto-Selection logic
        if self.net is not None:
            print(">>> ACTIVE ENGINE: High-Quality OpenCV (Auto-Selected)")
            return self._colorize_with_opencv(image, strength=strength, render_mode=render_mode)
            
        if self.tf_model is not None:
            print(">>> ACTIVE ENGINE: Custom TensorFlow (Auto-Selected)")
            return self._colorize_with_tf(image, strength=strength * 1.1, render_mode=render_mode)
            
        print(">>> ACTIVE ENGINE: Algorithmic Sepia Fallback (All models failed)")
        return self._fallback_colorize(image)


    def _apply_sharpening(self, l_channel):
        """Increase cinematic detail while being gentle on historical grain."""
        # Reduced intensity unsharp mask
        blurred = cv2.GaussianBlur(l_channel, (5, 5), 0.8)
        sharpened = cv2.addWeighted(l_channel, 1.3, blurred, -0.3, 0)
        return np.clip(sharpened, 0, 255)

    def _apply_color_smoothing(self, ab_channel, l_channel):
        """Remove color noise while preserving edges using Bilateral Filtering."""
        # ab_channel is often (H, W, 2) or (H, W). Bilateral expects uint8 or float32.
        # We process each channel separately to ensure clean denoising.
        if len(ab_channel.shape) == 2:
            return cv2.bilateralFilter(ab_channel.astype("float32"), 9, 75, 75)
        else:
            a = cv2.bilateralFilter(ab_channel[:,:,0].astype("float32"), 9, 75, 75)
            b = cv2.bilateralFilter(ab_channel[:,:,1].astype("float32"), 9, 75, 75)
            return np.stack([a, b], axis=-1)

    def _refine_natural_tones(self, l, a, b, strength=1.0, active=True):
        """Smooth-Pro refinement: Sigmoid saturation & Soft-mask skin warming."""
        h, w = l.shape
        
        # 1. SIGMOID VIBRANCY BOOSTER (S-Curve)
        # Prevents clipping and artifacts by using a smooth saturation curve
        def sigmoid_boost(c, s):
            if not active: return c
            # Calculate distance from neutral (128) in [0, 1] range
            dist = (c.astype("float32") - 128.0) / 128.0
            k = 1.2 * s
            boosted = dist * k / (1.0 + np.abs(dist * (k - 1.0)))
            return np.clip(boosted * 128.0 + 128.0, 0, 255)

        a_pro = sigmoid_boost(a, strength)
        b_pro = sigmoid_boost(b, strength)

        if not active:
            return a_pro, b_pro

        # 2. SOFT-MASK SKIN OPTIMIZATION with NEUTRAL SUPPRESSION
        target_a, target_b = 152.0, 156.0
        dist_sq = (a_pro - target_a)**2 + (b_pro - target_b)**2
        
        # Calculate deviation from neutral gray (128, 128)
        # If the AI predicts gray, we shouldn't add 'skin warmth' (prevents global sepia)
        neutral_dist_sq = (a_pro - 128.0)**2 + (b_pro - 128.0)**2
        neutral_trigger = np.clip((neutral_dist_sq / 100.0), 0.0, 1.0) # 0 if gray, 1 if colorful
        
        skin_soft_mask = np.exp(-dist_sq / (2 * (15.0**2))) 
        total_mask = skin_soft_mask * neutral_trigger # Suppress if neutral
        
        a_pro = a_pro + (total_mask * 4.0 * strength)
        b_pro = b_pro + (total_mask * 2.0 * strength)

        return np.clip(a_pro, 0, 255), np.clip(b_pro, 0, 255)

    def _colorize_with_tf(self, image, strength=1.0, render_mode="pro"):
        """
        Ultra-Natural Pro TF Engine.
        """
        h, w = image.shape[:2]
        is_pro = (render_mode == "pro")

        # Convert original image to LAB
        lab_orig = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_orig = lab_orig[:, :, 0]

        # --- STEP 1: SHARPEN CONTRAST ---
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_orig)
        l_final = self._apply_sharpening(l_enhanced) if is_pro else l_orig

        # Resize for model
        l_model = l_final if is_pro else l_orig
        l_resized = cv2.resize(l_model, (256, 256)).astype("float32") / 255.0

        # Predict
        model_input = np.expand_dims(l_resized[..., np.newaxis], axis=0)
        ab_pred = self.tf_model.predict(model_input, verbose=0)[0] 
        ab_pred_resized = cv2.resize(ab_pred, (w, h)) 

        # Denormalize to [0,255]
        a_raw = (ab_pred_resized[:, :, 0] * 128.0) + 128.0
        b_raw = (ab_pred_resized[:, :, 1] * 128.0) + 128.0

        # --- STEP 2: PRO REFINEMENT ---
        a_final, b_final = self._refine_natural_tones(l_final, a_raw, b_raw, strength=strength, active=is_pro)

        # Compose
        lab_out = np.zeros((h, w, 3), dtype="float32")
        lab_out[:, :, 0] = l_final.astype("float32")
        lab_out[:, :, 1] = a_final
        lab_out[:, :, 2] = b_final

        return cv2.cvtColor(lab_out.astype("uint8"), cv2.COLOR_LAB2BGR)

    def _colorize_with_opencv(self, image, strength=1.0, render_mode="pro"):
        """Ultra-Natural Pro OpenCV Engine."""
        h, w = image.shape[:2]
        is_pro = (render_mode == "pro")
        
        scaled = cv2.resize(image, (224, 224))
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
        l_float = lab[:, :, 0].astype("float32") * (100.0 / 255.0) - 50.0

        self.net.setInput(cv2.dnn.blobFromImage(l_float))
        ab = self.net.forward()[0, :, :, :].transpose((1, 2, 0)) 
        ab = cv2.resize(ab, (w, h))

        # Denormalize
        a_raw = ab[:, :, 0] + 128.0
        b_raw = ab[:, :, 1] + 128.0
        
        # Original L channel
        l_orig = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
        l_final = self._apply_sharpening(l_orig) if is_pro else l_orig

        # Refinement Pass
        a_final, b_final = self._refine_natural_tones(l_final.astype("float32"), a_raw, b_raw, strength=strength, active=is_pro)

        lab_out = np.zeros((h, w, 3), dtype="float32")
        lab_out[:, :, 0] = l_final.astype("float32")
        lab_out[:, :, 1] = a_final
        lab_out[:, :, 2] = b_final

        return cv2.cvtColor(lab_out.astype("uint8"), cv2.COLOR_LAB2BGR)


    def _fallback_colorize(self, image):
        """
        Apply a professional 'Studio Sepia' pseudo-colorization as a safe fallback.
        This provides a sophisticated photographic look instead of distracting diagnostic colors.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Create a rich, warm sepia tone using a customized LUT-based approach
        # We blend a warm copper tone with a slight highlight boost
        sepia_filter = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ])
        
        # Apply the sepia transformation pixel-wise (BGR format)
        # Higher performance vectorization
        colorized = cv2.transform(image, sepia_filter)
        
        # Ensure we stay within [0, 255] and maintain the original intensity balance
        colorized = np.clip(colorized, 0, 255).astype("uint8")
        
        return colorized

    def colorize_file(self, input_path, output_path, model_option="auto", strength=1.0, render_mode="pro"):
        image = cv2.imread(input_path)
        if image is None:
            raise ValueError("Could not read the uploaded image file.")
        output = self.colorize(image, model_option=model_option, strength=strength, render_mode=render_mode)
        cv2.imwrite(output_path, output)
