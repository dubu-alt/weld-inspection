import hashlib
import json
from pathlib import Path

import cv2


def draw_candidates(image, candidates):
    marked = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for candidate in candidates:
        left, top, right, bottom = candidate["bbox"]
        cv2.rectangle(marked, (left, top), (right - 1, bottom - 1), (0, 80, 255), 2)
        cv2.putText(marked, str(candidate["number"]),
                    (min(left, image.shape[1] - 16), max(14, top - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 1, cv2.LINE_AA)
    return marked


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"
    candidates_path = folder / "outputs" / "candidate_boxes.json"
    settings_path = folder / "reduction_settings.json"
    output_path = folder / "outputs" / "reduced_candidate_comparison.png"
    if not all(p.is_file() for p in [image_path, candidates_path, settings_path]):
        print("[확인 필요] 사진과 설정 파일을 준비하고 find_candidates.py를 실행해 주세요.")
        return 1

    record = json.loads(candidates_path.read_text(encoding="utf-8"))
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if "settings" not in record or any("area" not in item for item in record["candidates"]):
        print("[확인 필요] 후보 넓이 기록이 필요합니다. find_candidates.py를 다시 실행해 주세요.")
        return 1
    if record["image_sha256"] != hashlib.sha256(image_path.read_bytes()).hexdigest():
        print("[확인 필요] 사진과 후보 기록이 다릅니다. find_candidates.py를 다시 실행해 주세요.")
        return 1

    minimum_area = settings["minimum_area"]
    if minimum_area < record["settings"]["minimum_area"]:
        print("[확인 필요] 이번 실습의 넓이 기준은 기존 기준 이상으로 정해 주세요.")
        return 1
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 사진을 읽지 못했습니다.")
        return 1

    before = record["candidates"]
    after = [candidate for candidate in before if candidate["area"] >= minimum_area]
    comparison = cv2.hconcat([draw_candidates(image, before), draw_candidates(image, after)])
    if not cv2.imwrite(str(output_path), comparison):
        print("[확인 필요] 비교 사진을 저장하지 못했습니다.")
        return 1

    result = {
        "image_sha256": record["image_sha256"],
        "minimum_area": minimum_area,
        "before_count": len(before),
        "after_count": len(after),
        "candidates": after,
    }
    (folder / "outputs" / "reduced_candidate_boxes.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[완료] 작은 밝은 덩어리를 제외한 결과를 비교했습니다.")
    print(f"후보 수: {len(before)}개 → {len(after)}개")
    print(f"제외한 후보: {len(before) - len(after)}개")
    print(f"이번 실습의 최소 넓이: {minimum_area}")
    print(f"비교 사진: {output_path.relative_to(folder)} (왼쪽: 이전 / 오른쪽: 작은 후보 제외 후)")
    print("작은 실제 결함도 제외될 수 있으므로 다른 개발용 사진에서도 확인해야 합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
