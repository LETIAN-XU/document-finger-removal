"""Check for contradictory visible ink before copying from an aligned reference."""

import cv2
import numpy as np


def _ink(image, substrate_kernel):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local_background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, substrate_kernel)
    return cv2.subtract(local_background, gray) >= 28


def _disk(radius):
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def guard(page, other, valid, region, bad):
    """Accept visible ink consistency, with no claim about mutually hidden content.

    ``other`` must already be warped into ``page`` coordinates. Only fully valid
    overlap outside both occlusion masks is used as evidence.
    """
    h, w = page.shape[:2]
    comparable = (valid == 255) & (region == 0) & (bad == 0)
    if max(h, w) > 720:
        scale = 720 / max(h, w)
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        page = cv2.resize(page, (w, h), interpolation=cv2.INTER_AREA)
        other = cv2.resize(other, (w, h), interpolation=cv2.INTER_AREA)
        comparable = cv2.resize(comparable.astype(np.float32), (w, h),
                                interpolation=cv2.INTER_AREA) >= 0.999

    substrate_radius = max(2, round(min(h, w) * .011))
    substrate_kernel = _disk(substrate_radius)
    comparable = cv2.erode(comparable.astype(np.uint8), _disk(2 * substrate_radius),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if np.count_nonzero(comparable) < .25 * h * w:
        return False

    a = _ink(page, substrate_kernel) & comparable
    b = _ink(other, substrate_kernel) & comparable
    min_ink = max(48, round(h * w * .0008))
    if min(np.count_nonzero(a), np.count_nonzero(b)) < min_ink:
        return False

    # Permit roughly one stroke-width of displacement after geometric registration.
    tolerance = _disk(max(1, round(min(h, w) * .003)))
    near_a = cv2.dilate(a.astype(np.uint8), tolerance) > 0
    near_b = cv2.dilate(b.astype(np.uint8), tolerance) > 0
    disagreement = (a & ~near_b).astype(np.float32) + (b & ~near_a)
    evidence = a.astype(np.float32) + b
    if disagreement.sum() > .10 * evidence.sum():
        return False

    # An entire wrong word can vanish in a page average. Check overlapping
    # word-sized windows as well, avoiding windows dominated by missing pixels.
    window = (max(15, round(w * .12)) | 1, max(11, round(h * .036)) | 1)
    local_evidence = cv2.boxFilter(evidence, -1, window, normalize=False)
    local_diff = cv2.boxFilter(disagreement, -1, window, normalize=False)
    local_visibility = cv2.boxFilter(comparable.astype(np.float32), -1, window)
    window_area = window[0] * window[1]
    contradictory = ((local_visibility >= .90) &
                     (local_diff >= max(12, window_area * .018)) &
                     (local_diff > .28 * local_evidence))
    return not bool(np.any(contradictory))
