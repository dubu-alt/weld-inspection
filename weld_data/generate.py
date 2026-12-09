"""수량에 맞는 검사 구역, 재검 짝, 라벨과 모의 검토 결과를 생성한다."""

import argparse
import csv
import io
import json
import platform
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .fetch import load_config, sha256
from .regions import crop_candidates


CONDITIONS = ["standard", "low_light", "glare"]
METADATA_FIELDS = ["inspection_id", "weld_id", "split", "condition", "inspection_round",
                   "pair_id", "source_photo", "width", "height", "image_path"]
PAIR_FIELDS = ["pair_id", "weld_id", "first_inspection_id", "second_inspection_id", "reason"]
REVIEW_FIELDS = ["weld_id", "final_label", "review_note"]


def transform(image, condition, rng):
    if condition == "standard":
        return image.copy(), {}
    if condition == "low_light":
        q = rng.randint(140, 191)
        changed = ((image.astype(np.uint16) * q + 127) // 255).astype(np.uint8)
        return changed, {"q": q}
    if condition != "glare":
        raise ValueError("알 수 없는 촬영 조건입니다.")
    cx, cy = rng.randint(96, 160), rng.randint(104, 152)
    rx, ry = rng.randint(24, 48), rng.randint(8, 20)
    y, x = np.ogrid[:256, :256]
    changed = image.copy()
    changed[((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1] = 255
    return changed, {"center": [cx, cy], "radii": [rx, ry]}


def distributed_pick(candidates, count, rng):
    groups = defaultdict(list)
    for item in candidates:
        category = max(item["labels"], key=lambda a: a["bbox"][2] * a["bbox"][3])["category_id"] if item["labels"] else 0
        groups[(category, item["tile"]["source_photo"])].append(item)
    keys = sorted(groups)
    rng.shuffle(keys)
    for values in groups.values():
        rng.shuffle(values)
    chosen = []
    while len(chosen) < count:
        added = False
        for key in keys:
            if groups[key] and len(chosen) < count:
                chosen.append(groups[key].pop())
                added = True
        if not added:
            raise ValueError(f"검토한 검사 영역의 구역 후보가 부족합니다: 필요 {count}개")
    return chosen


def select_cases(pool, split, settings, seed):
    rng = random.Random(seed + {"train": 11, "dev": 101, "eval": 211, "dry_run": 307}[split])
    counts = {"train": (settings["train_defect"], settings["train_normal"]),
              "dev": (36, 42), "eval": (36, 42), "dry_run": (4, 4)}
    cases = []
    for kind, count in zip(["defect", "normal"], counts[split]):
        selected = distributed_pick([item for item in pool if item["kind"] == kind], count, rng)
        for index, item in enumerate(selected):
            condition = "standard" if split == "train" else CONDITIONS[index % 3]
            cases.append({**item, "condition": condition})
    rng.shuffle(cases)
    return cases


def build_pools(root, plan, reviewed, settings):
    pools, categories, references = {}, None, {}
    for split in ["train", "dev", "eval"]:
        tiles = {item["path"]: item for item in plan["tiles"][split]}
        pool = []
        for region in reviewed["regions"][split]:
            tile = tiles[region["image_path"]]
            if sha256(root / tile["path"]) != tile["sha256"]:
                raise ValueError("검사 영역에 사용한 원본 사진이 변경됐습니다.")
            reference = tile["annotation_file"]
            if reference not in references:
                data = json.loads((root / reference).read_text(encoding="utf-8"))
                by_image = defaultdict(list)
                for annotation in data["annotations"]:
                    by_image[annotation["image_id"]].append(annotation)
                references[reference] = by_image
                current_categories = [c for c in data["categories"] if c["name"] in {"spatter", "slag inclusion", "undercut"}]
                if categories is not None and categories != current_categories:
                    raise ValueError("원본 라벨의 결함 유형이 서로 다릅니다.")
                categories = current_categories
            annotations = references[reference].get(tile["annotation_image_id"], [])
            pool.extend(crop_candidates(tile, annotations, region, settings))
        identities = [(item["tile"]["path"], item["x"], item["y"]) for item in pool]
        if len(set(identities)) != len(identities):
            raise ValueError("검사 영역 설정에 같은 구역이 중복됩니다.")
        pools[split] = pool
    return pools, categories


class OutputWriter:
    def __init__(self, root, previous):
        self.root = root
        self.managed = set(previous.get("managed_files", []))
        self.previous_hashes = dict(previous.get("files", {}))
        self.written = set()
        for name in self.managed:
            path = root / name
            if not path.is_file() or sha256(path) != previous["files"][name]:
                raise ValueError("기존 생성 파일이 변경됐습니다. 사용자 변경을 확인해 주세요.")
        self.origins = dict(previous.get("crop_origins", {}))
        self.counts = dict(previous.get("split_counts", {}))
        self.missing = dict(previous.get("expected_missing_images", {}))

    def write(self, path, data):
        name = path.relative_to(self.root).as_posix()
        if path.exists() and name not in self.managed and path.read_bytes() != data:
            raise ValueError("같은 위치에 기존 파일이 있어 덮어쓰지 않았습니다.")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
        self.managed.add(name)
        self.written.add(name)

    def picture(self, path, image):
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise ValueError("사진을 저장할 수 없습니다.")
        self.write(path, encoded.tobytes())

    def document(self, path, value):
        self.write(path, json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))

    def table(self, path, fields, rows):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if any("," in str(value) or "\n" in str(value) or "\r" in str(value) for value in row.values()):
                raise ValueError("CSV 값에 쉼표 또는 줄바꿈이 있습니다.")
            writer.writerow(row)
        self.write(path, stream.getvalue().encode("utf-8"))

    def remove_stale_generated_files(self, output, splits):
        prefix = output.relative_to(self.root).as_posix()
        directories = [f"{prefix}/{'invalid_cases' if name == 'invalid' else name}/" for name in splits]
        labels = {f"{prefix}/labels/{kind}_{name}.{suffix}" for name in splits if name != "invalid"
                  for kind, suffix in [("annotations", "json"), ("review_outcomes", "csv")]}
        for name in sorted(self.managed - self.written):
            if not any(name.startswith(directory) for directory in directories) and name not in labels:
                continue
            path = self.root / name
            # 이전 manifest와 같은 생성 파일만 정리하고 사용자 파일은 건드리지 않는다.
            if not path.is_file() or sha256(path) != self.previous_hashes[name]:
                raise ValueError("이전 생성 파일이 변경돼 정리를 중단했습니다.")
            path.unlink()
            self.managed.remove(name)


def crop_image(root, case, cache):
    name = case["tile"]["path"]
    if name not in cache:
        image = cv2.imread(str(root / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("원본 사진을 읽을 수 없습니다.")
        cache[name] = image
    return cache[name][case["y"]:case["y"] + 256, case["x"]:case["x"] + 256].copy()


def write_split(root, output, split, cases, categories, writer, seed, cache):
    metadata, pairs, reviews, images, annotations, origins = [], [], [], [], [], {}
    names = {category["id"]: category["name"] for category in categories}
    rng = random.Random(seed + {"train": 17, "dev": 107, "eval": 223, "dry_run": 311}[split])
    for number, case in enumerate(cases, 1):
        weld_id = f"{split}_w{number:04d}"
        first_id = f"{split}_{number:04d}_r1"
        pair_id = f"{split}_p{number:04d}" if case["condition"] != "standard" else ""
        base = crop_image(root, case, cache)
        changed, parameters = transform(base, case["condition"], rng)
        rounds = [(1, first_id, case["condition"], changed, parameters)]
        if pair_id:
            second_id = f"{split}_{number:04d}_r2"
            rounds.append((2, second_id, "standard", base, {}))
            pairs.append(dict(zip(PAIR_FIELDS, [pair_id, weld_id, first_id, second_id, case["condition"]])))
        for inspection_round, identifier, condition, picture, condition_parameters in rounds:
            path = output / split / "images" / f"{identifier}.png"
            writer.picture(path, picture)
            relative = path.relative_to(root).as_posix()
            metadata.append(dict(zip(METADATA_FIELDS, [identifier, weld_id, split, condition,
                inspection_round, pair_id, case["tile"]["source_photo"], 256, 256, relative])))
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": relative, "width": 256, "height": 256})
            for label in case["labels"]:
                box = label["bbox"]
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                    "category_id": label["category_id"], "bbox": box,
                    "area": box[2] * box[3], "iscrowd": 0, "segmentation": []})
            origins[identifier] = {"weld_id": weld_id, "source_path": case["tile"]["path"],
                "source_photo": case["tile"]["source_photo"], "tile_hash": case["tile"]["tile_hash"],
                "annotation_file": case["tile"]["annotation_file"],
                "annotation_image_id": case["tile"]["annotation_image_id"],
                "x": case["x"], "y": case["y"], "width": 256, "height": 256,
                "inspection_round": inspection_round, "condition_parameters": condition_parameters}
        label = max(case["labels"], key=lambda row: row["bbox"][2] * row["bbox"][3]) if case["labels"] else None
        reviews.append(dict(zip(REVIEW_FIELDS, [weld_id, names[label["category_id"]] if label else "normal",
                                               "annotation_based_mock_review"])))
    writer.table(output / split / "metadata.csv", METADATA_FIELDS, metadata)
    writer.table(output / split / "reinspection_pairs.csv", PAIR_FIELDS, pairs)
    writer.table(output / "labels" / f"review_outcomes_{split}.csv", REVIEW_FIELDS, reviews)
    writer.document(output / "labels" / f"annotations_{split}.json",
                    {"images": images, "annotations": annotations, "categories": categories})
    counts = {"round1": len(cases), "defect": sum(case["kind"] == "defect" for case in cases),
              "normal": sum(case["kind"] == "normal" for case in cases)}
    for condition in CONDITIONS:
        counts[condition] = sum(case["condition"] == condition for case in cases)
        counts[condition + "_defect"] = sum(case["condition"] == condition and case["kind"] == "defect" for case in cases)
    writer.counts[split], writer.origins[split] = counts, origins


def write_invalid(root, output, normal, categories, writer, cache):
    directory = output / "invalid_cases"
    metadata, images, annotations, origins = [], [], [], {}
    picture = crop_image(root, normal, cache)
    for number in range(1, 5):
        identifier = f"invalid_{number:04d}_r1"
        path = directory / "images" / f"{identifier}.png"
        if number == 1:
            if path.exists():
                raise ValueError("누락 이미지용 위치에 기존 파일이 있습니다.")
        else:
            writer.picture(path, picture)
        relative = path.relative_to(root).as_posix()
        metadata.append(dict(zip(METADATA_FIELDS, [metadata[0]["inspection_id"] if number == 4 else identifier,
            f"invalid_w{number:04d}", "invalid", "unknown" if number == 3 else "standard",
            1, "", normal["tile"]["source_photo"], 256, 256, relative])))
        origins[metadata[-1]["inspection_id"]] = {"source_path": normal["tile"]["path"],
            "source_photo": normal["tile"]["source_photo"], "tile_hash": normal["tile"]["tile_hash"],
            "annotation_file": normal["tile"]["annotation_file"],
            "annotation_image_id": normal["tile"]["annotation_image_id"],
            "x": normal["x"], "y": normal["y"], "width": 256, "height": 256,
            "inspection_round": 1, "condition_parameters": {}}
        images.append({"id": number, "file_name": relative, "width": 256, "height": 256})
        if number == 2:
            annotations.append({"id": 1, "image_id": number, "category_id": categories[0]["id"],
                                "bbox": [-10, 20, 30, 30], "area": 900, "iscrowd": 0, "segmentation": []})
    writer.table(directory / "metadata.csv", METADATA_FIELDS, metadata)
    writer.document(directory / "annotations_invalid.json",
                    {"images": images, "annotations": annotations, "categories": categories})
    writer.counts["invalid"] = {"cases": 4}
    writer.origins["invalid"] = origins
    writer.missing["invalid"] = [images[0]["file_name"]]


def data_card(plan, settings, counts, cases):
    lines = ["# 용접 검사 데이터 카드", "", "## 출처와 이용 조건", "",
        "- 출처: https://data.mendeley.com/datasets/f7j76vz53p/1",
        "- 데이터셋: Annotated Image Dataset for Shielded Metal Arc Welding (SMAW) Surface Defect Detection",
        "- 인용: Ummah, Mubessirul (2026), Mendeley Data, V1, doi:10.17632/f7j76vz53p.1",
        "- 이용 조건: CC BY 4.0. 저작자 표시와 원본 대비 변경 사항을 함께 기록했다.",
        "- 사이트 하단은 Elsevier 및 권리자의 권리유보를 표시하며, 데이터셋 Licence에는 CC BY 4.0이 표시돼 있다.",
        f"- 원본 확보 날짜: {settings['downloaded_on']} (한국 시간 기준)",
        f"- 확보한 사진: {plan['downloaded_images']}장. 변형 복제본 {plan['merged_variants']}장을 묶어 원본 조각을 선택했다.",
        "- 사용 파일: data/raw/test 및 data/raw/train/train_fold_1. val 폴더는 사용하지 않았다.",
        "- 공개 목록의 학습 폴더당 상한 1,000장을 사용했으며 학습 폴더 전체를 확보했다고 가정하지 않는다.",
        "", "## 분할과 검사 영역", "",
        "- 같은 촬영본은 train/dev/eval 중 하나에만 배정했다. dry_run은 dev의 소규모 연습용 자료이다.",
        "- 이미 실습한 촬영본은 dev에 고정했다. dev/eval에는 변형되지 않은 test 사진만 사용했다.",
        "- configs/inspection_regions.json에 원본 사진을 보고 정한 용접부와 인접 표면의 경계를 기록했다.",
        "- 자, 배경만 보이는 부분, 용접부가 거의 없는 부분과 판단하기 어려운 손상 표면은 검사 영역에서 제외했다.",
        "- 정상 구역은 검토한 경계 주변에 있고 제공된 결함 상자와 전혀 겹치지 않는 부분에서 골랐다.",
        "- 정상 분류는 제공 어노테이션과 시각적 검사 영역에 따른 교육용 분류이며 실제 품질 인증을 뜻하지 않는다.",
        f"- 자르기: {settings['size']}×{settings['size']}, 후보 간격 {settings['grid_step']}픽셀, 경계와 중심 거리 {settings['boundary_distance']}픽셀 이하.",
        f"- 잘린 상자의 한 변이 {settings['minimum_box_side']}픽셀 미만이거나 원 상자 넓이의 {settings['minimum_box_fraction']:.0%} 미만만 남으면 그 구역을 정상·결함 모두에서 제외했다.",
        "- 겹치는 후보 구역이 같은 분할 안에 포함될 수 있다. 서로 다른 촬영본의 독립 평가와 구분한다.",
        "", "## 생성 수량", "", "| 분할 | 1차 검사 구역 | 결함 | 정상 | 실제 사용 촬영본 | 정상 구역 촬영본 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split in ["train", "dev", "eval", "dry_run"]:
        if split in counts:
            c = counts[split]
            used = len({case["tile"]["source_photo"] for case in cases[split]})
            normal_used = len({case["tile"]["source_photo"] for case in cases[split] if case["kind"] == "normal"})
            lines.append(f"| {split} | {c['round1']} | {c['defect']} | {c['normal']} | {used} | {normal_used} |")
    lines.extend(["", "## 원본 대비 변경과 한계", "",
        "- 원본을 흑백으로 바꾸고 검사 구역을 잘랐다. 원본 파일은 수정하지 않았다.",
        "- low_light: (v*q+127)//255, q는 seed로 정한 140~191 정수이다. 밝기와 대비 감소를 흉내 냈다.",
        "- glare: 지정 범위의 타원 안을 255로 바꿨다. 국소적인 밝기 증가와 정보 가림을 흉내 냈다.",
        "- 저조도·반사 구역은 같은 구역의 standard 이미지를 재검 짝으로 저장했다.",
        "- 모의 검토 결과는 어노테이션에서 만들었다. 여러 결함 유형이 있으면 가장 넓게 남은 상자의 유형을 사용했다.",
        "- 학습 구역은 CPU 실습 규모로 정하고 standard만 사용했다. 사전학습 모델의 학습은 아직 수행하지 않았다.",
        "- invalid에는 누락 이미지, 범위 밖 상자, 알 수 없는 조건, 중복 inspection_id를 각각 한 건씩 넣었다.",
        "- 데이터에는 어노테이션 누락 가능성이 있다. 사람과 결과가 다르면 근거를 비교해 판정 불일치로 기록해야 한다.",
        "- 합성 조명 변화에 대한 민감도 실습이며 실제 조선 현장의 조명·초점·거리나 결함 허용 기준을 검증한 결과로 일반화하지 않는다.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/weld_data.yaml"))
    parser.add_argument("--splits", nargs="+", choices=["train", "dev", "eval", "dry_run", "invalid"],
                        default=["train", "dev", "eval", "dry_run", "invalid"])
    parser.add_argument("--output", type=Path, default=Path("data/weld"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if len(set(args.splits)) != len(args.splits):
            raise ValueError("같은 분할을 중복 지정하지 마세요.")
        root = args.config.resolve().parent.parent
        settings = config["generation"]
        if settings["size"] != 256 or settings["grid_step"] <= 0 or not 0 < settings["minimum_box_fraction"] <= 1:
            raise ValueError("구역 크기와 자르기 설정을 확인해 주세요.")
        source_plan_path = root / "data/weld/source_split.json"
        plan = json.loads(source_plan_path.read_text(encoding="utf-8"))
        regions_path = root / settings["inspection_regions"]
        reviewed = json.loads(regions_path.read_text(encoding="utf-8"))
        if reviewed["source_split_sha256"] != sha256(source_plan_path):
            raise ValueError("분할 계획이 바뀌었습니다. 검사 영역을 다시 확인해 주세요.")
        seed = config["seed"] if args.seed is None else args.seed
        output = (root / args.output).resolve()
        if not output.is_relative_to(root):
            raise ValueError("출력은 저장소 안의 경로로 지정해 주세요.")
        manifest_path = output / "manifest.json"
        previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        changed = previous and (previous["seed"] != seed or previous["config_sha256"] != sha256(args.config)
                                or previous["inspection_regions_sha256"] != sha256(regions_path))
        if changed and set(args.splits) != {"train", "dev", "eval", "dry_run", "invalid"}:
            raise ValueError("생성 조건을 바꾸면 새 출력 폴더를 쓰거나 모든 분할을 다시 생성해 주세요.")
        pools, categories = build_pools(root, plan, reviewed, settings)
        cases = {split: select_cases(pools[split], split, settings, seed) for split in ["train", "dev", "eval"]}
        cases["dry_run"] = select_cases(cases["dev"], "dry_run", settings, seed)
        writer = OutputWriter(root, previous)
        cache = {}
        for split in args.splits:
            if split == "invalid":
                write_invalid(root, output, next(case for case in cases["dev"] if case["kind"] == "normal"),
                              categories, writer, cache)
            else:
                write_split(root, output, split, cases[split], categories, writer, seed, cache)
        writer.write(root / "data/DATA_CARD.md", data_card(plan, settings, writer.counts, cases).encode("utf-8"))
        writer.remove_stale_generated_files(output, args.splits)
        files = {name: sha256(root / name) for name in sorted(writer.managed)}
        files[source_plan_path.relative_to(root).as_posix()] = sha256(source_plan_path)
        manifest = {"rule_version": "inspection-crops-v1", "seed": seed,
            "python_version": platform.python_version(),
            "library_versions": {"opencv": cv2.__version__, "numpy": np.__version__, "PyYAML": yaml.__version__},
            "config_sha256": sha256(args.config), "inspection_regions_sha256": sha256(regions_path),
            "split_counts": writer.counts, "crop_origins": writer.origins,
            "expected_missing_images": writer.missing,
            "files": dict(sorted(files.items())), "managed_files": sorted(writer.managed)}
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = manifest_path.with_suffix(".json.part")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, yaml.YAMLError, cv2.error) as error:
        reason = str(error) if type(error) is ValueError else f"원본 자료·검사 영역·설정을 확인해 주세요. ({type(error).__name__})"
        print(f"[확인 필요] {reason}")
        return 1
    print("[완료] 검사 구역과 재검 짝, 라벨을 생성했습니다.")
    for split in args.splits:
        print("split=" + split + " " + " ".join(f"{key}={value}" for key, value in writer.counts[split].items()))
    print("저장 위치: " + output.relative_to(root).as_posix())
    print("데이터 설명: data/DATA_CARD.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
