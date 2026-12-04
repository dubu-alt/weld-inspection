"""공개 용접 데이터의 시험 폴더와 선택한 학습 폴더를 확보한다."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import yaml


ORIGIN = "https://data.mendeley.com"
LIST_LIMIT = 1000
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_component(name):
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("파일이나 폴더 이름이 올바르지 않습니다.")
    return name


def read_json(url, config):
    for attempt in range(config["attempts"]):
        try:
            request = Request(url, headers={"User-Agent": "Codyssey-Weld-Data/1.0"})
            with urlopen(request, timeout=config["timeout_seconds"]) as response:
                return json.load(response)
        except (HTTPError, URLError, HTTPException, OSError, ValueError):
            if attempt + 1 == config["attempts"]:
                raise
            time.sleep(attempt + 1)


def folder_paths(folders):
    by_id = {item["id"]: item for item in folders}
    result = {}
    for identifier in by_id:
        names, seen, current = [], set(), identifier
        while current in by_id:
            if current in seen:
                raise ValueError("폴더 목록이 순환합니다.")
            seen.add(current)
            item = by_id[current]
            names.append(safe_component(item["name"]))
            current = item.get("parent_id")
        result[identifier] = "/".join(reversed(names))
    return result


def build_plan(config):
    base = f"{ORIGIN}/public-api/datasets/{config['dataset_id']}"
    folders = read_json(f"{base}/folders/{config['version']}", config)
    paths = folder_paths(folders)
    selected = config["source_folders"]
    if not set(selected).issubset(set(paths.values())):
        raise ValueError("설정에 적힌 원본 폴더가 없습니다.")
    files, listings = [], []
    for identifier, folder in sorted(paths.items(), key=lambda item: item[1]):
        if not any(folder == root or folder.startswith(root + "/") for root in selected):
            continue
        query = urlencode({"folder_id": identifier, "version": config["version"],
                           "$start": 0, "$limit": LIST_LIMIT})
        rows = read_json(f"{base}/files?{query}", config)
        listings.append({"folder": folder, "count": len(rows), "limit_reached": len(rows) == LIST_LIMIT})
        for row in rows:
            name = safe_component(row["filename"])
            if Path(name).suffix.lower() not in IMAGE_SUFFIXES and name != "_annotations.coco.json":
                continue
            details = row["content_details"]
            digest = details["sha256_hash"].lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("공개 목록의 파일 검사값이 올바르지 않습니다.")
            files.append({"id": row["id"], "path": f"{folder}/{name}",
                          "size": int(row["size"]), "sha256": digest})
    files.sort(key=lambda item: item["path"])
    if not files or len({item["path"] for item in files}) != len(files):
        raise ValueError("파일 목록이 비어 있거나 같은 경로가 중복됩니다.")
    return files, listings


def valid_file(path, item):
    return path.is_file() and path.stat().st_size == item["size"] and sha256(path) == item["sha256"]


def download_file(item, raw_dir, config):
    target = raw_dir / item["path"]
    if target.exists():
        if valid_file(target, item):
            return "cached"
        raise ValueError("기존 파일의 내용이 다릅니다. 덮어쓰지 않았습니다.")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    # 이 공개 주소는 매 요청마다 새 내려받기 주소로 연결하므로 만료된 주소를 저장하지 않는다.
    url = f"{ORIGIN}/public-files/datasets/{config['dataset_id']}/files/{item['id']}/file_downloaded"
    for attempt in range(config["attempts"]):
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset >= item["size"]:
                offset = 0
            headers = {"User-Agent": "Codyssey-Weld-Data/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urlopen(Request(url, headers=headers), timeout=config["timeout_seconds"]) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("이어받기 위치가 다릅니다.")
                if response.status not in {200, 206}:
                    raise ValueError("내려받기 응답을 확인할 수 없습니다.")
                # 서버가 Range를 무시하고 전체 파일을 보내면 처음부터 다시 쓴다.
                with partial.open("ab" if append else "wb") as destination:
                    for block in iter(lambda: response.read(128 * 1024), b""):
                        destination.write(block)
            if not valid_file(partial, item):
                raise ValueError("파일 크기 또는 SHA-256 검사값이 다릅니다.")
            if target.exists():
                raise FileExistsError("내려받는 중 같은 이름의 파일이 생겼습니다.")
            partial.replace(target)
            return "downloaded"
        except (HTTPError, URLError, HTTPException, OSError, ValueError):
            if attempt + 1 == config["attempts"]:
                raise
            time.sleep(attempt + 1)


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config["dataset_id"] != "f7j76vz53p" or config["version"] != 1:
        raise ValueError("이번 미션은 지정된 데이터셋의 버전 1을 사용합니다.")
    selected = config["source_folders"]
    allowed = {"test", *(f"train/train_fold_{number}" for number in range(1, 6))}
    if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(allowed):
        raise ValueError("test와 train의 학습 묶음만 선택할 수 있습니다.")
    if "test" not in selected or not any(name.startswith("train/") for name in selected):
        raise ValueError("시험 폴더와 학습 묶음 하나 이상을 선택해 주세요.")
    for key, low, high in [("workers", 1, 8), ("attempts", 1, 5), ("timeout_seconds", 1, 120)]:
        if not isinstance(config[key], int) or not low <= config[key] <= high:
            raise ValueError(f"{key} 설정은 {low}~{high} 사이의 정수여야 합니다.")
    raw_path = Path(config["raw_dir"])
    if raw_path.is_absolute() or ".." in raw_path.parts or raw_path.as_posix() != "data/raw":
        raise ValueError("원본 저장 위치는 data/raw로 설정해 주세요.")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/weld_data.yaml"))
    parser.add_argument("--list-only", action="store_true", help="내려받을 파일의 개수와 용량만 확인")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        files, listings = build_plan(config)
    except (OSError, HTTPException, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        print(f"[확인 필요] 설정 또는 공개 파일 목록을 읽지 못했습니다. ({type(error).__name__})")
        return 1

    image_count = sum(Path(item["path"]).suffix.lower() in IMAGE_SUFFIXES for item in files)
    total_bytes = sum(item["size"] for item in files)
    print(f"[목록 확인] 사진 {image_count}장 / 정답 파일 {len(files) - image_count}개", flush=True)
    print(f"예상 용량: {total_bytes / (1024 * 1024):.1f} MiB", flush=True)
    for listing in listings:
        if listing["count"]:
            note = " (공개 목록 상한 1,000건)" if listing["limit_reached"] else ""
            print(f"- {listing['folder']}: {listing['count']}개{note}", flush=True)
    if args.list_only:
        return 0

    root = args.config.resolve().parent.parent
    raw_dir = root / config["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "cached": 0}
    failures = []
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        jobs = {pool.submit(download_file, item, raw_dir, config): item for item in files}
        for number, job in enumerate(as_completed(jobs), start=1):
            item = jobs[job]
            try:
                counts[job.result()] += 1
            except (OSError, HTTPException, ValueError) as error:
                failures.append({"path": item["path"], "error_type": type(error).__name__})
            if number % 25 == 0 or number == len(files):
                print(f"진행: {number}/{len(files)}개 / 실패 {len(failures)}개", flush=True)

    manifest = {
        "dataset_id": config["dataset_id"], "version": config["version"],
        "doi": "10.17632/f7j76vz53p.1", "license": "CC BY 4.0",
        "citation": "Ummah, Mubessirul (2026), Mendeley Data, V1, doi:10.17632/f7j76vz53p.1",
        "source_folders": config["source_folders"], "public_list_limit": LIST_LIMIT,
        "folder_listings": listings, "complete": not failures,
        "files": files, "failures": sorted(failures, key=lambda item: item["path"]),
    }
    manifest_path = raw_dir / "download_manifest.json"
    temporary = manifest_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"새로 받은 파일: {counts['downloaded']}개 / 기존 파일 확인: {counts['cached']}개")
    if failures:
        print(f"[확인 필요] 실패 {len(failures)}개. data/raw/download_manifest.json에서 확인해 주세요.")
        return 1
    print(f"[완료] 사진 {image_count}장과 정답 파일 {len(files) - image_count}개를 확보했습니다.")
    print("원본 저장 위치: data/raw / 파일 크기와 SHA-256 검사 완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
