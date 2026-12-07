"""Albumentations pipeline used in training (same as scripts/train_yolo.py).

Edit here if your training script changes; every candidate in the search uses it
when `albumentations: true` in nas_config.yaml.
"""


def build_augmentations() -> list:
    import albumentations as A

    return [
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), p=0.3),  # shaded canopy
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),  # dark / backlit
        A.CLAHE(clip_limit=3.0, p=0.2),
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(0.01, 0.04),
                        hole_width_range=(0.01, 0.04), p=0.3),  # small leaf-sized occlusions
    ]
