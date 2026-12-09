"""검토한 용접부 경계 주변에서 검사 구역 후보를 만든다."""

import math


def near_boundary(x, y, size, line, maximum_distance):
    x1, y1, x2, y2 = line
    dx, dy = x2 - x1, y2 - y1
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        raise ValueError("용접부 경계선의 길이가 0입니다.")
    cx, cy = x + size / 2, y + size / 2
    projection = ((cx - x1) * dx + (cy - y1) * dy) / length_squared
    if not 0 < projection < 1:
        return False
    distance = math.hypot(cx - (x1 + projection * dx), cy - (y1 + projection * dy))
    return distance <= maximum_distance


def overlap(first, second):
    return max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))


def clipped_labels(annotations, x, y, size, minimum_side, minimum_fraction):
    labels = []
    ambiguous = False
    for annotation in annotations:
        ax, ay, width, height = annotation["bbox"]
        left, top = max(0, ax - x), max(0, ay - y)
        right, bottom = min(size, ax + width - x), min(size, ay + height - y)
        if right <= left or bottom <= top:
            continue
        retained = (right - left) * (bottom - top)
        if min(right - left, bottom - top) < minimum_side or retained / (width * height) < minimum_fraction:
            ambiguous = True
            continue
        labels.append({"category_id": annotation["category_id"],
                       "bbox": [left, top, right - left, bottom - top]})
    return labels, ambiguous


def crop_candidates(tile, annotations, region, settings):
    size, step = settings["size"], settings["grid_step"]
    candidates = []
    for y in range(0, tile["height"] - size + 1, step):
        for x in range(0, tile["width"] - size + 1, step):
            rectangle = [x, y, x + size, y + size]
            if not near_boundary(x, y, size, region["bead_boundary"], settings["boundary_distance"]):
                continue
            if any(overlap(rectangle, excluded) > 0 for excluded in region.get("exclude_rectangles", [])):
                continue
            labels, ambiguous = clipped_labels(annotations, x, y, size,
                                                settings["minimum_box_side"], settings["minimum_box_fraction"])
            if ambiguous:
                continue
            kind = "defect" if labels else "normal"
            if kind not in region["roles"]:
                continue
            candidates.append({"tile": tile, "x": x, "y": y, "kind": kind, "labels": labels})
    return candidates
