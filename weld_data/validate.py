"""생성된 용접 데이터의 미션 필수 항목 8가지를 읽기 전용으로 검사한다."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .fetch import load_config
from .generate import CONDITIONS, METADATA_FIELDS
from .split import source_identity


CHECKS = ["이미지 읽힘·크기·흑백 형식", "결함 바운딩 박스 범위",
          "같은 조각의 변형 복제본 합침", "train/dev/eval 촬영본 겹침 0",
          "정상 구역과 원본 결함 상자 겹침 0", "촬영 조건 값",
          "inspection_id 고유성", "분할별 1차 검사 수량"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(path, fields=None):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError("metadata.csv 열 이름 또는 순서가 다릅니다.")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError("CSV 열 개수가 맞지 않습니다.")
        return rows


def local_image(directory, name):
    # --input 복사본을 검사할 때 원래 폴더의 정상 사진을 대신 읽지 않는다.
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("이미지 경로는 데이터 폴더 안의 상대 경로여야 합니다.")
    if path.parent.name != "images" or path.suffix != ".png":
        raise ValueError("이미지는 images 폴더의 PNG여야 합니다.")
    expected = (directory / "images" / path.name).resolve()
    if not expected.is_relative_to(directory.resolve()):
        raise ValueError("이미지 경로가 데이터 폴더를 벗어납니다.")
    return expected


def reference_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("원본 자료 경로가 저장소를 벗어납니다.")
    return path


def valid_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4:
        return False
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in box):
        return False
    x, y, w, h = box
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height


def intersects(crop, box):
    x, y, w, h = crop
    ax, ay, aw, ah = box
    return min(x + w, ax + aw) > max(x, ax) and min(y + h, ay + ah) > max(y, ay)


def validate(root, dataset):
    errors = [[] for _ in CHECKS]
    counts, skipped = {}, set()
    invalid_only = (dataset / "annotations_invalid.json").is_file() or dataset.name == "invalid_cases"
    splits = ["invalid"] if invalid_only else ["train", "dev", "eval", "dry_run"]
    records, all_ids, source_sets = {}, [], {}
    for split in splits:
        directory = dataset if invalid_only else dataset / split
        if split == "dry_run" and not directory.exists():
            continue
        labels = directory / "annotations_invalid.json" if invalid_only else dataset / "labels" / f"annotations_{split}.json"
        rows = read_table(directory / "metadata.csv", METADATA_FIELDS)
        coco = read_json(labels)
        by_id, by_name = {}, {}
        for image in coco["images"]:
            if image["id"] in by_id or image["file_name"] in by_name:
                errors[1].append(f"{split}: COCO 이미지 ID 또는 경로 중복")
            by_id[image["id"]] = image
            by_name[image["file_name"]] = image
        boxes = defaultdict(list)
        annotation_ids = set()
        for annotation in coco["annotations"]:
            image = by_id.get(annotation["image_id"])
            if annotation["id"] in annotation_ids:
                errors[1].append(f"{split}: COCO 결함 ID 중복")
            annotation_ids.add(annotation["id"])
            if image is None or not valid_box(annotation["bbox"], image["width"], image["height"]):
                errors[1].append(f"{split}: 범위 밖 바운딩 박스 또는 잘못된 COCO 연결")
            if image:
                boxes[image["file_name"]].append(annotation["bbox"])
        names = [row["image_path"] for row in rows]
        if set(names) != set(by_name) or len(names) != len(set(names)):
            errors[1].append(f"{split}: metadata와 COCO 이미지 목록 불일치")
        source_sets[split] = {row["source_photo"] for row in rows}
        for row in rows:
            label = f"{split}/{row['inspection_id']}"
            all_ids.append(row["inspection_id"])
            try:
                path = local_image(directory, row["image_path"])
                image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None or image.shape != (256, 256) or image.dtype != np.uint8:
                    raise ValueError("256×256 흑백 이미지가 아닙니다.")
                if (row["width"], row["height"]) != ("256", "256"):
                    raise ValueError("metadata 크기가 다릅니다.")
            except (OSError, ValueError, cv2.error):
                errors[0].append(f"{label}: 누락 이미지 또는 읽기·형식 오류")
            if row["condition"] not in CONDITIONS:
                errors[5].append(f"{label}: 알 수 없는 조건")
            if row["split"] != split or row["inspection_round"] not in {"1", "2"}:
                errors[7].append(f"{label}: split 또는 inspection_round 오류")
            image = by_name.get(row["image_path"])
            if image and (image["width"], image["height"]) != (256, 256):
                errors[1].append(f"{label}: COCO 구역 크기 오류")
        primary = [row for row in rows if row["inspection_round"] == "1"]
        result = {"round1": len(primary),
                  "defect": sum(bool(boxes[row["image_path"]]) for row in primary)}
        result["normal"] = result["round1"] - result["defect"]
        for condition in CONDITIONS:
            selected = [row for row in primary if row["condition"] == condition]
            result[condition] = len(selected)
            result[condition + "_defect"] = sum(bool(boxes[row["image_path"]]) for row in selected)
        counts[split] = result
        if split in {"dev", "eval"}:
            expected = {"round1": 78, "defect": 36, "normal": 42}
            expected.update({condition: 26 for condition in CONDITIONS})
            expected.update({condition + "_defect": 12 for condition in CONDITIONS})
        elif split == "dry_run":
            expected = {"round1": 8, "defect": 4, "normal": 4}
        else:
            expected = {}
        if any(result[key] != value for key, value in expected.items()):
            errors[7].append(f"{split}: 1차 검사 수량 또는 조건별 결함 수량 불일치")
        records[split] = (rows, boxes)
    duplicates = [identifier for identifier, count in Counter(all_ids).items() if count > 1 or not identifier]
    if duplicates:
        errors[6].append(f"중복 inspection_id 또는 빈 ID: {len(duplicates)}종")
    if invalid_only:
        skipped = {2, 3, 4, 7}
        return errors, counts, skipped

    plan = read_json(dataset / "source_split.json")
    manifest = read_json(dataset / "manifest.json")
    tiles, hashes = {}, set()
    for split in ["train", "dev", "eval"]:
        for tile in plan["tiles"][split]:
            photo, tile_hash = source_identity(Path(tile["path"]).name)
            if tile_hash in hashes or photo != tile["source_photo"] or tile_hash != tile["tile_hash"]:
                errors[2].append(f"{split}: 조각 복제본 또는 원본 식별 정보 불일치")
            hashes.add(tile_hash)
            tiles[(split, tile["path"])] = tile
    allocated = {split: set(plan["source_photos"][split]) for split in ["train", "dev", "eval"]}
    for first, second in [("train", "dev"), ("train", "eval"), ("dev", "eval")]:
        if allocated[first] & allocated[second] or source_sets[first] & source_sets[second]:
            errors[3].append(f"{first}/{second}: 촬영본 겹침")
    if not source_sets.get("dry_run", set()).issubset(allocated["dev"]):
        errors[3].append("dry_run: dev 이외의 촬영본 사용")

    references, used_variants = {}, {}
    for split, (rows, boxes) in records.items():
        origins = manifest["crop_origins"].get(split, {})
        reviews = read_table(dataset / "labels" / f"review_outcomes_{split}.csv")
        normal_welds = {row["weld_id"] for row in reviews if row["final_label"] == "normal"}
        for row in rows:
            label = f"{split}/{row['inspection_id']}"
            origin = origins.get(row["inspection_id"])
            if origin is None:
                errors[2].append(f"{label}: 원본 구역 추적 정보 누락")
                if not boxes[row["image_path"]]:
                    errors[4].append(f"{label}: 정상 구역의 원본 확인 불가")
                continue
            photo, tile_hash = source_identity(Path(origin["source_path"]).name)
            previous = used_variants.setdefault(tile_hash, origin["source_path"])
            if previous != origin["source_path"] or tile_hash != origin["tile_hash"]:
                errors[2].append(f"{label}: 같은 조각의 변형 복제본 사용")
            pool_split = "dev" if split == "dry_run" else split
            tile = tiles.get((pool_split, origin["source_path"]))
            if (tile is None or origin["annotation_file"] != tile["annotation_file"]
                    or origin["annotation_image_id"] != tile["annotation_image_id"]):
                errors[2].append(f"{label}: 분할 계획과 원본 참조 불일치")
            if (photo != row["source_photo"] or photo != origin["source_photo"]
                    or photo not in allocated[pool_split]):
                errors[3].append(f"{label}: 촬영본 이름 또는 배정 불일치")
            if row["weld_id"] in normal_welds and boxes[row["image_path"]]:
                errors[4].append(f"{label}: 정상 검토 결과에 결함 상자가 존재")
            if boxes[row["image_path"]] and row["weld_id"] not in normal_welds:
                continue
            reference = origin["annotation_file"]
            try:
                if reference not in references:
                    raw = read_json(reference_path(root, reference))
                    images = {image["id"]: image for image in raw["images"]}
                    raw_boxes = defaultdict(list)
                    for annotation in raw["annotations"]:
                        raw_boxes[annotation["image_id"]].append(annotation["bbox"])
                    references[reference] = (images, raw_boxes)
                images, raw_boxes = references[reference]
                original = images[origin["annotation_image_id"]]
                if Path(original["file_name"]).name != Path(origin["source_path"]).name:
                    raise ValueError("원본 COCO 이미지 연결 불일치")
                crop = [origin[key] for key in ["x", "y", "width", "height"]]
                if (crop[2:] != [256, 256]
                        or not valid_box(crop, original["width"], original["height"])):
                    raise ValueError("잘못된 원본 구역 좌표")
                if any(intersects(crop, box) for box in raw_boxes[original["id"]]):
                    errors[4].append(f"{label}: 정상 구역이 원본 결함 상자와 겹침")
            except (OSError, ValueError, KeyError, TypeError):
                errors[4].append(f"{label}: 원본 정답·구역 좌표 확인 불가")
    return errors, counts, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/weld_data.yaml"))
    parser.add_argument("--input", type=Path, default=Path("data/weld"))
    args = parser.parse_args(argv)
    try:
        load_config(args.config)
        root = args.config.resolve().parent.parent
        dataset = (root / args.input).resolve()
        errors, counts, skipped = validate(root, dataset)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError, cv2.error):
        print("[Fail] 입력 파일: 설정·metadata·COCO·원본 분할 기록의 형식을 확인해 주세요.")
        return 1
    for index, name in enumerate(CHECKS):
        if index in skipped:
            print(f"[Skip] {index + 1}. {name}: invalid 오류 사례에는 적용하지 않음")
        elif errors[index]:
            details = list(dict.fromkeys(errors[index]))
            print(f"[Fail] {index + 1}. {name}: " + "; ".join(details[:3])
                  + (f" 외 {len(details) - 3}건" if len(details) > 3 else ""))
        else:
            print(f"[Pass] {index + 1}. {name}")
    for split, result in counts.items():
        print(f"split={split} " + " ".join(f"{key}={value}" for key, value in result.items()))
    return int(any(errors[index] for index in range(len(CHECKS)) if index not in skipped))


if __name__ == "__main__":
    raise SystemExit(main())
