"""같은 촬영본과 변형 복제본이 다른 데이터 분할에 섞이지 않도록 배정한다."""

import argparse
import json
import random
import re
from pathlib import Path

import yaml

from .fetch import IMAGE_SUFFIXES, load_config, sha256, valid_file


def source_identity(filename):
    match = re.search(r"(\d{8}_\d{6})", filename)
    pieces = filename.rsplit(".rf.", 1)
    tile_hash = pieces[1].rsplit(".", 1)[0] if len(pieces) == 2 else ""
    if match is None or re.fullmatch(r"[0-9a-f]{32}", tile_hash) is None:
        raise ValueError("원본 촬영본과 조각을 구분할 수 없는 파일 이름입니다.")
    return match.group(1), tile_hash


def assign_sources(images, dev_count, eval_count, seed, reserved_dev):
    if type(seed) is not int or any(type(n) is not int or n < 1 for n in [dev_count, eval_count]):
        raise ValueError("seed는 정수, 개발용·평가용 촬영본 수는 양의 정수여야 합니다.")
    representatives = {}
    for item in sorted(images, key=lambda row: (row["source_folder"] != "test", row["path"])):
        photo, tile_hash = source_identity(Path(item["path"]).name)
        previous = representatives.get(tile_hash)
        if previous is not None and previous["source_photo"] != photo:
            raise ValueError("같은 조각의 원본 촬영본 정보가 서로 다릅니다.")
        if previous is None:
            representatives[tile_hash] = {**item, "source_photo": photo, "tile_hash": tile_hash}

    all_photos = {item["source_photo"] for item in representatives.values()}
    native_photos = {item["source_photo"] for item in representatives.values()
                     if item["source_folder"] == "test"}
    if not reserved_dev.issubset(native_photos) or len(reserved_dev) > dev_count:
        raise ValueError("연습에 사용한 촬영본을 개발용으로 배정할 수 없습니다.")
    if len(native_photos) < dev_count + eval_count:
        raise ValueError("개발용·평가용에 배정할 변형되지 않은 촬영본이 부족합니다.")

    available = sorted(native_photos - reserved_dev)
    random.Random(seed).shuffle(available)
    dev_extra = dev_count - len(reserved_dev)
    dev = set(available[:dev_extra]) | reserved_dev
    evaluation = set(available[dev_extra:dev_extra + eval_count])
    training = all_photos - dev - evaluation
    if not training:
        raise ValueError("학습용에 배정할 촬영본도 남겨 주세요.")
    groups = {"train": training, "dev": dev, "eval": evaluation}
    tiles = {name: [] for name in groups}
    excluded = 0
    for item in sorted(representatives.values(), key=lambda row: row["path"]):
        split = next(name for name, photos in groups.items() if item["source_photo"] in photos)
        # 개발용·평가용은 원래 밝기·모양의 사진으로 조명 조건을 합성할 수 있도록 한다.
        if split in {"dev", "eval"} and item["source_folder"] != "test":
            excluded += 1
            continue
        tiles[split].append(item)

    return {
        "downloaded_images": len(images),
        "unique_tiles": len(representatives),
        "merged_variants": len(images) - len(representatives),
        "source_photo_count": len(all_photos),
        "native_source_photo_count": len(native_photos),
        "excluded_augmented_eval_tiles": excluded,
        "reserved_dev_source_photos": sorted(reserved_dev),
        "source_photos": {name: sorted(photos) for name, photos in groups.items()},
        "tiles": tiles,
    }


def collect_images(raw_dir, manifest):
    references = {}
    for item in manifest["files"]:
        relative = Path(item["path"])
        if relative.name != "_annotations.coco.json":
            continue
        path = raw_dir / relative
        if not valid_file(path, item):
            raise ValueError("원본 정답 파일의 검사값이 다릅니다.")
        data = json.loads(path.read_text(encoding="utf-8"))
        by_name = {Path(image["file_name"]).name: image for image in data["images"]}
        if len(by_name) != len(data["images"]):
            raise ValueError("정답 파일에 같은 이름의 이미지가 중복됩니다.")
        references[relative.parent.as_posix()] = (relative, by_name)

    images = []
    for item in manifest["files"]:
        relative = Path(item["path"])
        if relative.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if not valid_file(raw_dir / relative, item):
            raise ValueError("원본 사진의 검사값이 다릅니다.")
        reference_folder = relative.parent.parent if relative.parent.name == "images" else relative.parent
        annotation_path, by_name = references[reference_folder.as_posix()]
        image = by_name[relative.name]
        images.append({
            "path": (Path("data/raw") / relative).as_posix(),
            "source_folder": relative.parent.as_posix(),
            "sha256": item["sha256"],
            "annotation_file": (Path("data/raw") / annotation_path).as_posix(),
            "annotation_image_id": image["id"],
            "width": image["width"], "height": image["height"],
        })
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/weld_data.yaml"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        settings = config["source_split"]
        root = args.config.resolve().parent.parent
        raw_dir = root / config["raw_dir"]
        manifest_path = raw_dir / "download_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest["complete"] or manifest["failures"]:
            raise ValueError("원본 다운로드가 아직 완료되지 않았습니다.")
        if (manifest["dataset_id"] != config["dataset_id"] or manifest["version"] != config["version"]
                or set(manifest["source_folders"]) != set(config["source_folders"])):
            raise ValueError("설정과 원본 다운로드 기록이 다릅니다.")
        practice_path = root / settings["practice_metadata"]
        practice = json.loads(practice_path.read_text(encoding="utf-8"))
        practice_photo, _ = source_identity(practice["source_image"])
        result = assign_sources(collect_images(raw_dir, manifest), settings["dev_source_photos"],
                                settings["eval_source_photos"], config["seed"], {practice_photo})
        result.update({
            "rule_version": "source-photo-split-v1", "seed": config["seed"],
            "download_manifest_sha256": sha256(manifest_path),
            "practice_metadata_sha256": sha256(practice_path),
            "dataset_id": manifest["dataset_id"], "version": manifest["version"],
            "doi": manifest["doi"], "license": manifest["license"], "citation": manifest["citation"],
        })
        output = root / "data/weld/source_split.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".json.part")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, yaml.YAMLError) as error:
        print(f"[확인 필요] 원본 자료·연습 기록·분할 설정을 확인해 주세요. ({type(error).__name__})")
        return 1

    print("[완료] 원본 촬영본 기준으로 분할 계획을 저장했습니다.")
    for label, name in [("학습용", "train"), ("개발용", "dev"), ("최종 평가용", "eval")]:
        print(f"{label}: 원본 촬영본 {len(result['source_photos'][name])}개 / 사진 조각 {len(result['tiles'][name])}장")
    print(f"변형 복제본을 묶어 제외한 사진: {result['merged_variants']}장")
    print("연습에 사용한 촬영본은 개발용에 배정했고, 분할 간 촬영본 겹침은 없습니다.")
    print("이 단계는 원본 배정이며, 256×256 검사 구역 생성은 다음 단계입니다.")
    print("저장 위치: data/weld/source_split.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
