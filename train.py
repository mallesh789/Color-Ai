import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from colorization_model import build_colorization_model


def load_image(path, img_size):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (img_size, img_size))
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l = lab[:, :, 0].astype("float32") / 255.0
    ab = lab[:, :, 1:].astype("float32")
    ab = (ab - 128.0) / 128.0
    return l[..., np.newaxis], ab


def dataset_from_paths(paths, img_size):
    def generator():
        for path in paths:
            l, ab = load_image(path, img_size)
            yield l, ab

    output_signature = (
        tf.TensorSpec(shape=(img_size, img_size, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(img_size, img_size, 2), dtype=tf.float32),
    )
    return tf.data.Dataset.from_generator(generator, output_signature=output_signature)


def prepare_dataset(paths, batch_size, img_size, shuffle=True):
    dataset = dataset_from_paths(paths, img_size)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=max(len(paths), 1))
    
    # Simple data augmentation for better variety
    def augment(l, ab):
        # Random horizontal flip
        if tf.random.uniform(()) > 0.5:
            l = tf.image.flip_left_right(l)
            ab = tf.image.flip_left_right(ab)
        return l, ab

    dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def get_image_paths(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted([p for p in directory.rglob("*.jpg") if p.is_file()] + [p for p in directory.rglob("*.jpeg") if p.is_file()] + [p for p in directory.rglob("*.png") if p.is_file()])


def main():
    parser = argparse.ArgumentParser(description="Train a high-quality colorization model.")
    parser.add_argument("--train_dir", default="data/train", help="Path to training images")
    parser.add_argument("--val_dir", default="data/val", help="Path to validation images")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--img_size", type=int, default=256, help="Output image size for training")
    parser.add_argument("--save_path", default="models/tf_colorizer.h5", help="Where to save the trained model")
    args = parser.parse_args()

    train_paths = get_image_paths(args.train_dir)
    val_paths = get_image_paths(args.val_dir)

    if not train_paths:
        raise ValueError(f"No training images found in {args.train_dir}")

    if not val_paths:
        split_index = int(len(train_paths) * 0.9)
        val_paths = train_paths[split_index:]
        train_paths = train_paths[:split_index]

    print(f"Training images: {len(train_paths)}")
    print(f"Validation images: {len(val_paths)}")

    train_dataset = prepare_dataset(train_paths, batch_size=args.batch_size, img_size=args.img_size, shuffle=True)
    val_dataset = prepare_dataset(val_paths, batch_size=args.batch_size, img_size=args.img_size, shuffle=False)

    model = build_colorization_model(input_shape=(args.img_size, args.img_size, 1))
    
    # Use MAE instead of MSE to prevent color averaging (mean prediction)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="mae", 
        metrics=["mse"],
    )

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    
    # Reduce learning rate when validation loss plateaus
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001)
    
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        args.save_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )
    callbacks = [checkpoint, reduce_lr]

    try:
        tensorboard_dir = os.path.join("logs", "colorization")
        tensorboard = tf.keras.callbacks.TensorBoard(log_dir=tensorboard_dir)
        callbacks.append(tensorboard)
    except Exception as e:
        print(f"[WARNING] TensorBoard not available: {e}")

    print("Starting training with U-Net architecture and MAE loss...")
    model.fit(
        train_dataset,
        epochs=args.epochs,
        validation_data=val_dataset,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"Training complete. Saved high-quality model to {args.save_path}")



if __name__ == "__main__":
    main()
