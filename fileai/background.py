"""Background removal: find the subject, look at it again close up, drop smudges, clean the edge colour.

Two local models. BiRefNet-lite is more accurate but needs about 7 GB of free memory, ISNet needs 1-2 GB.
BACKGROUND_MODEL=best or light overrides the automatic choice.
"""
import os

import numpy as np
from PIL import Image, ImageOps

BEST, LIGHT = 'birefnet-general-lite', 'isnet-general-use'
BEST_NEEDS = 8.5e9  # bytes of free memory
MAX_SIDE = 3000


class NoSubject(ValueError):
    pass


def choose_model() -> str:
    choice = os.getenv('BACKGROUND_MODEL', '').strip().lower()
    if choice in {'best', 'light'}:
        return BEST if choice == 'best' else LIGHT
    import psutil
    return BEST if psutil.virtual_memory().available > BEST_NEEDS else LIGHT


def keep_subject(alpha: np.ndarray) -> np.ndarray:
    """Remove faint smudges that are not connected to a solid object, then stretch the contrast."""
    import cv2
    _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > .12).astype(np.uint8), connectivity=8)
    solid = np.bincount(labels[alpha > .85], minlength=len(stats)).astype(float)
    solid[0] = 0  # label 0 is the background
    # rembg stretches every mask to full brightness, so an empty photo gives a large faint cloud with
    # almost nothing solid in it (0-5%; real subjects in our test photos had 54-99%).
    if solid.max() < alpha.size * .002 or solid.sum() < .25 * np.count_nonzero(alpha > .12):
        raise NoSubject
    # A second person or object stays if it is solid and not tiny next to the main one.
    keep = (solid >= solid.max() * .02) & (solid >= .25 * stats[:, cv2.CC_STAT_AREA])
    keep[solid.argmax()] = True
    keep[0] = False
    return np.clip((np.where(keep[labels], alpha, 0) - .08) / .84, 0, 1).astype(np.float32)


def bounds(alpha, margin=.08):
    """Box around the subject with a margin: left, top, right, bottom."""
    ys, xs = np.where(alpha > .3)
    height, width = alpha.shape
    pad = int(max(np.ptp(ys), np.ptp(xs)) * margin) + 8
    return (int(max(0, xs.min() - pad)), int(max(0, ys.min() - pad)),
            int(min(width, xs.max() + pad + 1)), int(min(height, ys.max() + pad + 1)))


def subject_mask(image, predict, closer_below=.7) -> np.ndarray:
    """The model sees 1024x1024 pixels, so a subject that fills less than `closer_below` of the photo
    is cut out and shown to it again."""
    import cv2
    alpha = keep_subject(predict(image))
    left, top, right, bottom = bounds(alpha)
    if (right - left) * (bottom - top) >= closer_below * alpha.size:
        return alpha
    try:
        close = keep_subject(predict(image.crop((left, top, right, bottom))))
    except NoSubject:
        return alpha
    first = alpha[top:bottom, left:right]
    if np.minimum(close, first).sum() < .75 * np.maximum(close, first).sum():
        return alpha  # the close-up shows something else
    # The close-up has sharper edges but can lose an arm or a lock of hair that the first pass saw clearly.
    size = max(3, round(max(first.shape) * .008)) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    lost = cv2.morphologyEx(((first > .6) & (first - close > .25)).astype(np.uint8), cv2.MORPH_OPEN, disk)
    # Blend smoothly so that the border between the two passes is not visible.
    weight = cv2.GaussianBlur(cv2.dilate(lost, disk).astype(np.float32), (0, 0), size / 2)
    result = np.zeros_like(alpha)
    result[top:bottom, left:right] = close + weight * np.maximum(first - close, 0)
    return result


def remove_background(image: Image.Image, model: str) -> Image.Image:
    from rembg import new_session, remove
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    session = new_session(model)

    def predict(picture):
        return np.asarray(remove(picture, session=session, only_mask=True).convert('L'), np.float32) / 255

    # The large model takes about 25 seconds, so it looks twice only at a small subject.
    alpha = subject_mask(image, predict, closer_below=.7 if model == LIGHT else .2)
    return clean_colors(image, alpha)


def clean_colors(image, alpha) -> Image.Image:
    """An edge pixel is a mix of the subject and the old background. Estimate the pure subject colour."""
    from pymatting import estimate_foreground_ml
    rgb = np.asarray(image, np.float64) / 255
    soft = (alpha > 0) & (alpha < 1)
    colors = estimate_foreground_ml(rgb, alpha.astype(np.float64))
    colors = np.where(soft[:, :, None], colors, rgb)  # solid pixels keep their exact colour
    result = np.dstack([colors, alpha])
    return Image.fromarray((np.clip(result, 0, 1) * 255).round().astype(np.uint8), 'RGBA')
