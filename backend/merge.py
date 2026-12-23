"""Stitch boxes that were cut apart by tile borders. No torch needed."""

from __future__ import annotations

Box = tuple[float, float, float, float]


def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _same_object(a: Box, b: Box, align: float) -> bool:
    ox = _overlap(a[0], a[2], b[0], b[2])
    oy = _overlap(a[1], a[3], b[1], b[3])
    if ox <= 0 or oy <= 0:
        return False
    max_h = max(a[3] - a[1], b[3] - b[1])
    max_w = max(a[2] - a[0], b[2] - b[0])
    if max_h <= 0 or max_w <= 0:
        return False
    # Compare against the LARGER side so crossing ducts are not joined.
    same_row = oy / max_h >= align
    same_col = ox / max_w >= align
    return same_row or same_col


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _containment(small: Box, large: Box) -> float:
    area = _box_area(small)
    if area <= 0:
        return 0.0
    ox = _overlap(small[0], small[2], large[0], large[2])
    oy = _overlap(small[1], small[3], large[1], large[3])
    return (ox * oy) / area


def stitch_fragments(items: list[tuple[Box, float]], align: float = 0.7) -> list[tuple[Box, float]]:
    """items: (box, score) pairs of ONE class, all cut by a tile border."""
    out = list(items)
    i = 0
    while i < len(out):
        for j in range(i + 1, len(out)):
            (a, sa), (b, sb) = out[i], out[j]
            if _same_object(a, b, align):
                union = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                out[i] = (union, max(sa, sb))
                del out[j]
                i = -1  # start over: the bigger box may now match others
                break
        i += 1
    return out


def drop_contained_fragments(
    stitched: list[tuple[Box, float]],
    direct_boxes: list[Box],
    contain: float = 0.7,
) -> list[tuple[Box, float]]:
    """Drop tile-cut/stitched boxes mostly inside a larger same-class box.

    Only candidates from the tile-boundary (is_cut) path are filtered so direct
    overview/interior detections (such as T-junction branch ducts) are never removed.
    """
    all_boxes = direct_boxes + [box for box, _ in stitched]
    kept: list[tuple[Box, float]] = []
    for box, score in stitched:
        area = _box_area(box)
        if area <= 0:
            continue
        is_contained = any(
            other != box
            and _box_area(other) > area * 1.1
            and _containment(box, other) >= contain
            for other in all_boxes
        )
        if not is_contained:
            kept.append((box, score))
    return kept


def is_cut(box: Box, tile: Box, width: int, height: int, tol: float = 2.0) -> bool:
    """True if the box touches a tile edge that is not also the image edge."""
    x1, y1, x2, y2 = box
    tx1, ty1, tx2, ty2 = tile
    return (
        (tx1 > 0 and x1 - tx1 <= tol)
        or (ty1 > 0 and y1 - ty1 <= tol)
        or (tx2 < width and tx2 - x2 <= tol)
        or (ty2 < height and ty2 - y2 <= tol)
    )
