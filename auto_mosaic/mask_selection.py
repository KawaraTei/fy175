"""Mask selection shared by still images and video frames."""
from __future__ import annotations

import cv2
import numpy as np

from auto_mosaic.image_ops import bounded_mask, box_mask, center_anchored_component, refine_mask

# Thin illustrated vulvas are often boxed with surrounding skin. SAM's highest
# scoring box mask then fills that region. A centered inner prompt recovers the
# narrower slit when the first mask occupies most of the detection box.
WIDE_VAGINA_FILL = 0.40
INNER_BOX_SCALE = 0.55
INNER_RETRY_SCALE = 0.42
INNER_RETRY_FILL = 0.45
INNER_MAX_AREA_RATIO = 0.60
INNER_NESTED_RATIO = 0.85
INNER_THIN_SLACK = 1.25
INNER_AREA_SLACK = 1.30


def select_detection_mask(candidates, shape, box, expansion: int, smoothing: int = 0) -> tuple[np.ndarray, bool]:
    box_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    minimum_area = max(16, int(box_area * 0.04))
    maximum_area = int(box_area * 1.2)
    candidate = None
    best_score = float("-inf")
    for raw_mask, score in candidates:
        anchored = center_anchored_component(bounded_mask(raw_mask, box), box)
        area = int(anchored.sum())
        if minimum_area <= area <= maximum_area and score > best_score:
            candidate = anchored
            best_score = score
    if candidate is None:
        return box_mask(shape, box), True
    return bounded_mask(refine_mask(candidate, expansion, smoothing), box), False


def detection_box_fill(mask, box) -> float:
    box_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    return float(np.count_nonzero(mask)) / box_area


def centered_inner_box(box, scale: float = INNER_BOX_SCALE) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    width = max(1.0, (x2 - x1) * scale)
    height = max(1.0, (y2 - y1) * scale)
    inner = (
        int(round(center_x - width / 2)),
        int(round(center_y - height / 2)),
        int(round(center_x + width / 2)),
        int(round(center_y + height / 2)),
    )
    if inner[2] <= inner[0]:
        inner = (inner[0], inner[1], inner[0] + 1, inner[3])
    if inner[3] <= inner[1]:
        inner = (inner[0], inner[1], inner[2], inner[1] + 1)
    return inner


def vagina_mask_needs_inner_range(mask, box, fallback: bool) -> bool:
    return fallback or detection_box_fill(mask, box) >= WIDE_VAGINA_FILL


def _thin_axis(mask) -> int:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return 0
    return min(int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))


def select_inner_detection_mask(candidates, current, box, expansion: int, smoothing: int = 0):
    """Pick a nested, thinner SAM region inside an oversized detection mask."""
    box_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    minimum_area = max(16, int(box_area * 0.04))
    current_area = max(1, int(np.count_nonzero(current)))
    viable = []
    for raw_mask, score in candidates:
        if not np.isfinite(score):
            continue
        anchored = center_anchored_component(bounded_mask(raw_mask, box), box)
        area = int(anchored.sum())
        if area < minimum_area or area > int(current_area * INNER_MAX_AREA_RATIO):
            continue
        if np.count_nonzero(anchored & current) / area < INNER_NESTED_RATIO:
            continue
        viable.append((float(score), anchored, _thin_axis(anchored), area))
    if not viable:
        return None
    best_thin = min(thin for _score, _mask, thin, _area in viable)
    near = [item for item in viable if item[2] <= best_thin * INNER_THIN_SLACK]
    best_area = min(area for _score, _mask, _thin, area in near)
    compact = [item for item in near if item[3] <= best_area * INNER_AREA_SLACK]
    _score, chosen, _thin, _area = max(compact, key=lambda item: item[0])
    return bounded_mask(refine_mask(chosen, expansion, smoothing), box)


def select_vagina_inner_range(primary, retry, current, box, expansion: int, smoothing: int = 0):
    """Use a tighter inner prompt when the first inner mask still fills the box."""
    inner = select_inner_detection_mask(primary, current, box, expansion, smoothing)
    if inner is None or retry is None or detection_box_fill(inner, box) < INNER_RETRY_FILL:
        return inner
    tighter = select_inner_detection_mask(retry, current, box, expansion, smoothing)
    if tighter is not None and np.count_nonzero(tighter) < np.count_nonzero(inner):
        return tighter
    return inner


def choose_detection_mask(
    box_candidates, shape, box, expansion: int, smoothing: int = 0,
    class_name: str = "", inner_candidates=None,
) -> tuple[np.ndarray, bool]:
    mask, fallback = select_detection_mask(box_candidates, shape, box, expansion, smoothing)
    if class_name != "vagina" or inner_candidates is None:
        return mask, fallback
    base, _ = select_detection_mask(box_candidates, shape, box, 0, 0)
    if not vagina_mask_needs_inner_range(base, box, fallback):
        return mask, fallback
    current = box_mask(shape, box) if fallback else base
    if isinstance(inner_candidates, tuple):
        primary, retry = inner_candidates
    else:
        primary, retry = inner_candidates, None
    inner = select_vagina_inner_range(primary, retry, current, box, expansion, smoothing)
    if inner is None:
        return mask, fallback
    return inner, False


def alternative_prompt_points(mask, box):
    """Sample up to four well-separated interiors outside the original mask."""
    inside = box_mask(mask.shape, box)
    remaining = inside & ~mask
    # A rectangle fallback has no reliable negative point.
    if not remaining.any():
        return [], None
    original = bounded_mask(mask, box)
    negative = None
    if original.any():
        distance = cv2.distanceTransform(original.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        negative = (int(x), int(y))
    distance = cv2.distanceTransform(remaining.astype(np.uint8), cv2.DIST_L2, 5)
    points = []
    radius = max(4, min(box[2] - box[0], box[3] - box[1]) // 3)
    for _ in range(4):
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        if distance[y, x] < 2:
            break
        points.append((int(x), int(y)))
        cv2.circle(distance, (int(x), int(y)), radius, 0, -1)
    return points, negative


def rank_alternative_masks(candidates, original, box, expansion, smoothing):
    """Retain distinct SAM regions, including disconnected visible parts."""
    minimum_area = max(16, int((box[2] - box[0]) * (box[3] - box[1]) * .04))
    result = [original.copy()]
    original_area = np.count_nonzero(original)
    rectangle_fallback = np.array_equal(original, box_mask(original.shape, box))
    for raw, score in sorted(candidates, key=lambda item: item[1], reverse=True):
        if not np.isfinite(score):
            continue
        mask = bounded_mask(raw, box)
        if mask.sum() < minimum_area:
            continue
        if (original_area and not rectangle_fallback
                and np.count_nonzero(mask & original) / original_area >= .5):
            continue
        mask = bounded_mask(refine_mask(mask, expansion, smoothing), box)
        if any(mask_iou(mask, previous) >= .9 for previous in result):
            continue
        result.append(mask)
        if len(result) == 7:
            break
    return result


def mask_iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 1.0
