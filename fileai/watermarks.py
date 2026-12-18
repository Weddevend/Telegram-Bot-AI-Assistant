"""Local text overlay detection and restoration for photos and fixed video marks."""
from dataclasses import dataclass

import cv2
import numpy as np

from .storage import ToolError

UNCLEAR = 'Watermark could not be located reliably.'


@dataclass
class Detection:
    mask: np.ndarray
    dark: bool
    score: float
    letter_height: float
    baseline: float | None


def _lines(response, threshold):
    """Group similarly sized components by baseline, then split at large gaps."""
    rows, cols = response.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats((response > threshold).astype(np.uint8))
    x, y, w, h, area = stats[1:].T
    density = area / (w * h)
    valid = ((h >= max(6, min(rows, cols) * .018)) & (h <= rows * .34)
             & (w >= .08 * h) & (w <= 1.75 * h) & (area >= 8)
             & (density > .075) & (density < .94))
    letters = stats[1:][valid]
    if len(letters) < 3 or len(letters) > 600:
        return
    letters = letters[letters[:, 0].argsort()]
    heights = letters[:, 3]
    bases = letters[:, 1] + heights
    seen = set()
    for base, height in zip(bases, heights):
        ids = np.flatnonzero((abs(bases-base) <= max(2, height*.15))
                             & (heights >= height*.59) & (heights <= height*1.65))
        if len(ids) < 3 or tuple(ids) in seen:
            continue
        seen.add(tuple(ids))
        group = letters[ids]
        spaces = np.diff(group[:, 0]) - group[:-1, 2]
        for line in np.split(group, np.flatnonzero(spaces > height * 3)+1):
            if len(line) < 3:
                continue
            left = line[0, 0]
            right = max(line[:, 0]+line[:, 2])
            top = min(line[:, 1])
            bottom = max(line[:, 1]+line[:, 3])
            size = float(np.median(line[:, 3]))
            span = right-left
            if span < size * 1.65 or span < cols * .045:
                continue
            # Scattered highlights and dense textures also produce aligned specks.
            coverage = line[:, 2].sum() / span
            if not .38 <= coverage <= 1.15:
                continue
            if np.any(np.diff(line[:, 0]) < line[:-1, 2] * .55):
                continue
            variation = np.mean(abs(line[:, 3]-size)) / size
            if variation > .22:
                continue
            score = (min(14, len(line)) + 3*span/cols) * (1-variation)
            score *= np.clip((size / (rows * .13)) ** .4, .8, 1.25)
            yield score, (left, top, right, bottom), size


def _detect(small):
    rows, cols = small.shape[:2]
    best = None
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    for dark in (False, True):
        operation = cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT
        for fraction in (.044, .092):
            k = max(7, round(min(rows, cols)*fraction)) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            response = cv2.morphologyEx(small, operation, kernel).mean(axis=2).round().astype(np.uint8)
            for threshold in (36, 18, 65):
                for score, box, size in _lines(response, threshold):
                    if best and score <= best.score:
                        continue
                    mask = _stroke_mask(gray, response, threshold, dark, box, size)
                    if mask is not None:
                        best = Detection(mask, dark, score, size, box[3])
    return best


def _stroke_mask(gray, response, threshold, dark, box, size):
    rows, cols = gray.shape
    left, top, right, bottom = box
    # Counters inside letters (e.g. O) can form a spurious
    # opposite-polarity line. Check against the surrounding band.
    pad = max(3, round(size * .25))
    outer = gray[max(0, top-2*pad):bottom+2*pad, left:right]
    band = gray[max(0, top-pad):bottom+pad, left:right]
    inner = gray[top:bottom, left:right]
    core = response[top:bottom, left:right] > threshold
    background = (float(outer.sum()) - float(band.sum())) / max(1, outer.size-band.size)
    delta = inner[core].mean() - background
    contrast = -delta if dark else delta
    if contrast < threshold * .3:
        return None
    # Include punctuation, accents and a small trailing copyright symbol.
    x0, x1 = max(0, left-pad), min(cols, right+round(size*.95))
    y0, y1 = max(0, top-2*pad), min(rows, bottom+pad)
    ink = response[y0:y1, x0:x1] > threshold*.5
    if ink.mean() > .57:
        return None
    mask = np.zeros((rows, cols), np.uint8)
    mask[y0:y1, x0:x1] = ink * 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def detect(frame, allow_rotation=True):
    """Try horizontal text first, then deskew slanted lettering in both directions."""
    h, w = frame.shape[:2]
    ratio = min(1., 960 / max(h, w))
    size = (max(1, round(w*ratio)), max(1, round(h*ratio)))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    if np.ptp(small, axis=(0, 1)).max() <= 18:
        raise ToolError(UNCLEAR)
    best = _detect(small)
    if allow_rotation and (best is None or best.score < 4.5):
        center = (size[0]/2, size[1]/2)
        for angle in (30, -30, 45, -45, 15, -15):
            rotation = cv2.getRotationMatrix2D(center, angle, 1)
            rotated = cv2.warpAffine(small, rotation, size, borderMode=cv2.BORDER_REPLICATE)
            candidate = _detect(rotated)
            if candidate and candidate.score >= 4.2 and (best is None or candidate.score > best.score):
                candidate.mask = cv2.warpAffine(candidate.mask, rotation, size, flags=cv2.WARP_INVERSE_MAP)
                candidate.baseline = None
                best = candidate
    if best is None:
        raise ToolError(UNCLEAR)
    best.mask = cv2.resize(best.mask, (w, h), interpolation=cv2.INTER_NEAREST)
    best.letter_height /= ratio
    if best.baseline is not None:
        best.baseline /= ratio
    return best


def video_mask(cap):
    """Keep strokes that recur at the same position in a majority of sampled frames."""
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        raise ToolError(UNCLEAR)
    indices = np.linspace(0, count-1, min(7, count), dtype=int)
    votes = None
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            continue
        try:
            mask = detect(frame, allow_rotation=False).mask
        except ValueError:
            continue
        if votes is None:
            votes = np.zeros_like(mask)
        votes += mask > 0
    if votes is None:
        raise ToolError(UNCLEAR)
    stable = (votes > len(indices)//2).astype(np.uint8) * 255
    if cv2.countNonZero(stable) < max(20, .45 * cv2.countNonZero(votes)):
        raise ToolError(UNCLEAR)
    return stable


def remove_text(frame):
    detection = detect(frame)
    if detection.dark:
        return 255 - restore_text(255 - frame, detection)
    return restore_text(frame, detection)


def restore_text(frame, detection):
    """Undo a translucent white overlay using nearby background and a shared ink opacity."""
    mask = detection.mask
    x, y, w, h = cv2.boundingRect(mask)
    radius = max(4, min(32, round(h * .22)))
    right = min(frame.shape[1], x + w + radius)
    bottom = min(frame.shape[0], y + h + radius)
    x, y = max(0, x - radius), max(0, y - radius)
    region = frame[y:bottom, x:right]
    active = mask[y:bottom, x:right] != 0
    if active.size > 1_500_000:
        return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
    surround = region[~active]
    if surround.size and np.all(surround.min(axis=0) == surround.max(axis=0)):
        output = frame.copy()
        output[y:bottom,x:right][active] = surround[0]
        return output
    observed = region.astype(np.float32)
    opacity, best = _estimate_opacity(observed, active.shape, radius)
    strong = active & (best < 7) & (opacity > .14)
    if strong.sum() < 16:
        return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
    counts, edges = np.histogram(opacity[strong], bins=40, range=(0,1))
    peak = int(np.argmax(np.convolve(counts, [1,2,1], mode='same')))
    typical = float(edges[peak]+.0125)
    if typical > .83:
        return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
    if typical >= .5 and detection.baseline is not None and detection.letter_height >= 16:
        baseline = detection.baseline - y
        restored = _restore_strokes(region, active, opacity, best, typical,
                                    detection.letter_height, baseline)
        if restored is not None:
            output = frame.copy()
            output[y:bottom, x:right] = restored
            return output
    # Keep texture inside letters. Protect unrelated detail in the detection area
    # when its color or local contrast is inconsistent with the estimated overlay.
    confidence = np.clip((20-best)/12,0,1) * np.clip((typical+.35-opacity)/.2,0,1)
    alpha = np.minimum(opacity, typical+.035)*confidence*active
    alpha = _smooth_opacity(observed, alpha, active)
    corrected = (observed-255*alpha[:,:,None])/(1-alpha[:,:,None])
    smooth = _smooth_background(observed, active, radius)
    # Fill the narrow residual boundaries of solid letters. Translucent ink
    # in textured areas is kept separate from the broad candidate mask.
    thin = ((alpha > .12) & active).astype(np.uint8)
    thin = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    targets = cv2.dilate(thin, np.ones((3, 3), np.uint8))
    targets = active & ((targets > 0) | (smooth > .7))
    interpolated = cv2.inpaint(region, targets.astype(np.uint8), 4, cv2.INPAINT_NS)
    blend = (smooth * np.clip((typical-.2)*8, 0, 1))[:, :, None]
    residual = np.abs(corrected-interpolated).mean(2)
    # Limit residual streaks where opposite sides predict a similar background.
    consistency = np.clip((25-best)/16, 0, 1) * np.clip((residual-8)/25, 0, 1)
    blend = np.maximum(blend, (consistency * targets * .75)[:, :, None])
    corrected = corrected*(1-blend) + interpolated*blend
    output = frame.copy()
    output[y:bottom,x:right] = np.clip(corrected.round(),0,255).astype(np.uint8)
    return output


def _estimate_opacity(observed, shape, radius):
    # Opposite samples across a stroke estimate the background even on a sloping edge.
    # Prefer the direction whose samples agree and explain a shift towards white.
    padded = cv2.copyMakeBorder(observed, radius,radius,radius,radius,cv2.BORDER_REFLECT)
    height, width = shape
    best = np.full(shape, np.inf, np.float32)
    opacity = np.zeros_like(best)
    for distance in sorted({max(2, radius//3), max(3, radius*2//3), radius}):
        for dx, dy in ((distance,0),(0,distance),(distance,distance),(distance,-distance)):
            before = padded[radius-dy:radius-dy+height, radius-dx:radius-dx+width]
            after = padded[radius+dy:radius+dy+height, radius+dx:radius+dx+width]
            background = (before+after)*.5
            toward_white = 255-background
            shift = observed-background
            alpha = np.clip((shift*toward_white).sum(2)/np.maximum(1,(toward_white**2).sum(2)),0,1)
            error = np.abs(shift-alpha[:,:,None]*toward_white).mean(2)
            cost = error + .22*np.abs(before-after).mean(2) - 8*np.minimum(alpha,.55)
            better = cost < best
            best[better], opacity[better] = cost[better], alpha[better]
    return opacity, best


def _smooth_opacity(observed, alpha, active):
    height, width = active.shape
    # Regularize per-pixel opacity along similarly colored strokes. This fills
    # pinholes from JPEG noise without smoothing the underlying photograph.
    alpha_pad = cv2.copyMakeBorder(alpha.astype(np.float32),2,2,2,2,cv2.BORDER_REFLECT)
    color_pad = cv2.copyMakeBorder(observed,2,2,2,2,cv2.BORDER_REFLECT)
    support = np.zeros_like(alpha)
    weights = np.zeros_like(alpha)
    for j in range(5):
        for i in range(5):
            neighbor = color_pad[j:j+height,i:i+width]
            weight = np.exp(-np.sum((neighbor-observed)**2,axis=2)/500)
            support += weight * alpha_pad[j:j+height,i:i+width]
            weights += weight
    return active * support / weights


def _smooth_background(observed, active, radius):
    # Interpolation removes JPEG halos on smooth backgrounds. On fur or fabric,
    # use the estimated opacity to keep texture visible through the mark.
    clean = (~active).astype(np.float32)
    window = (2*radius+1, 2*radius+1)
    coverage = cv2.blur(clean, window)
    divisor = np.maximum(coverage[:, :, None], 1e-6)
    mean = cv2.blur(clean[:, :, None]*observed, window) / divisor
    square = cv2.blur(clean[:, :, None]*observed**2, window) / divisor
    variation = np.sqrt(np.maximum(0, square-mean**2).mean(2))
    # High-frequency grain is recoverable even when its overall contrast is low.
    grain = np.abs(cv2.Laplacian(observed, cv2.CV_32F)).mean(2)
    clear = cv2.erode(clean, np.ones((3, 3), np.uint8))
    detail = cv2.blur(grain*clear, window) / np.maximum(.01, cv2.blur(clear, window))
    smooth = np.clip((29-variation)/13, 0, 1) * np.clip(coverage/.2, 0, 1)
    smooth *= np.clip((25-detail)/12, 0, 1)
    return smooth


def _disk(radius):
    diameter = radius * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def _restore_strokes(region, active, opacity, cost, typical, height, baseline):
    """Use the intact interiors of transparent strokes and rebuild their compressed edges."""
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # For white ink: 255 - observed = (1 - alpha) * (255 - background).
    # Closing the distance-to-white image gives a second estimate of opacity.
    distance = 255 - gray
    radius = min(24, max(3, round(height * .12)))
    background = cv2.morphologyEx(distance, cv2.MORPH_CLOSE, _disk(radius))
    contrast = 1 - distance / np.maximum(background, 1)
    strokes = active & (contrast > typical * .46) & (contrast < typical + .22)
    seeds = strokes & (np.abs(opacity - typical) < .14) & (cost < 15)
    # A thick junction may exceed the first kernel. A second pass fills
    # those gaps only where both opacity estimates support the same text.
    wide = cv2.morphologyEx(distance, cv2.MORPH_CLOSE, _disk(radius * 2))
    wide_contrast = 1 - distance / np.maximum(wide, 1)
    nearby = cv2.dilate(seeds.astype(np.uint8), _disk(radius)) > 0
    strokes |= nearby & active & (np.abs(wide_contrast - typical) < .17)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8))
    support = np.bincount(labels[seeds], minlength=count)
    valid = support > np.maximum(6, stats[:, cv2.CC_STAT_AREA] * .21)
    valid[0] = False
    if baseline is not None:
        # Reject bright objects above the writing, but retain accents and descenders.
        bottoms = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]
        valid &= (bottoms > baseline - height * 1.13) & (bottoms < baseline + height * .55)
    if np.count_nonzero(valid) < 3:
        return None
    ink = valid[labels].astype(np.uint8)
    if ink.sum() < .45 * seeds.sum():
        return None

    # JPEG chroma bleeding extends past the visible glyph edge. Estimate color from
    # outside this rim and retain recovered luminance only inside solid strokes.
    rim = min(8, max(2, round(height * .09)))
    outer = cv2.dilate(ink, _disk(rim))
    inside = cv2.erode(ink, _disk(max(1, rim // 2)))
    reference = cv2.inpaint(region, outer, 4, cv2.INPAINT_NS).astype(np.float32)
    recovered = np.clip((region.astype(np.float32) - 255 * typical) / (1 - typical), 0, 255)
    luma = cv2.cvtColor(recovered, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(luma, (3, 3), .9)
    base = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    detail = .68 * (smooth - base) + .35 * (luma - smooth)
    corrected = np.clip(reference + detail[:, :, None], 0, 255).astype(np.uint8)
    merged = np.where(inside[:, :, None] > 0, corrected, region)
    filled = cv2.inpaint(merged, outer - inside, 4, cv2.INPAINT_NS).astype(np.float32)
    # Diffuse the narrow transition while keeping the boundary pixels fixed.
    for _ in range(7):
        cv2.copyTo(cv2.GaussianBlur(filled, (3, 3), .75), outer, filled)
    return np.rint(filled).astype(np.uint8)
