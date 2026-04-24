# Dataset Structure

Place your color training images in the following folders:

- `data/train/` — training images (JPEG, PNG)
- `data/val/` — validation images (optional)

The training script will automatically resize images to `256x256` and convert them into the LAB channels used for colorization.

Example:

```
data/train/image1.jpg
data/train/image2.jpg

data/val/validation1.jpg
```

Use color photographs as ground truth. During training, the model learns to predict the missing `a` and `b` channels from the input `L` channel.
