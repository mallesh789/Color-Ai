import tensorflow as tf
from tensorflow.keras import layers, models


def build_colorization_model(input_shape=(256, 256, 1)):
    # --- ENCODER ---
    inputs = layers.Input(shape=input_shape, name="l_input")

    # Layer 1: 128x128
    e1 = layers.Conv2D(64, kernel_size=3, strides=2, padding="same")(inputs)
    e1 = layers.BatchNormalization()(e1)
    e1 = layers.LeakyReLU(alpha=0.2)(e1)

    # Layer 2: 64x64
    e2 = layers.Conv2D(128, kernel_size=3, strides=2, padding="same")(e1)
    e2 = layers.BatchNormalization()(e2)
    e2 = layers.LeakyReLU(alpha=0.2)(e2)

    # Layer 3: 32x32
    e3 = layers.Conv2D(256, kernel_size=3, strides=2, padding="same")(e2)
    e3 = layers.BatchNormalization()(e3)
    e3 = layers.LeakyReLU(alpha=0.2)(e3)

    # Layer 4: 16x16
    e4 = layers.Conv2D(512, kernel_size=3, strides=2, padding="same")(e3)
    e4 = layers.BatchNormalization()(e4)
    e4 = layers.LeakyReLU(alpha=0.2)(e4)

    # Central layer: 16x16
    x = layers.Conv2D(512, kernel_size=3, padding="same")(e4)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.2)(x)

    # --- DECODER with SKIP CONNECTIONS ---
    # Up 1: 32x32
    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Concatenate()([x, e3]) # Skip link from e3
    x = layers.Conv2D(256, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Up 2: 64x64
    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Concatenate()([x, e2]) # Skip link from e2
    x = layers.Conv2D(128, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Up 3: 128x128
    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Concatenate()([x, e1]) # Skip link from e1
    x = layers.Conv2D(64, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Up 4: 256x256
    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(32, kernel_size=3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Output: 256x256x2 (a, b channels)
    outputs = layers.Conv2D(2, kernel_size=3, activation="tanh", padding="same", name="ab_output")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="colorization_u_net")

