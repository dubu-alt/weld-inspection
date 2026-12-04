import hashlib
import json
from pathlib import Path

import cv2


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"
    settings_path = folder / "candidate_settings.json"
    output_path = folder / "outputs" / "candidate_comparison.png"

    if not image_path.is_file() or not settings_path.is_file():
        print("[확인 필요] crop_sample.png와 candidate_settings.json 파일을 확인해 주세요.")
        return 1

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 잘라낸 사진을 읽지 못했습니다.")
        return 1

    _, mask = cv2.threshold(image, settings["brightness_threshold"], 255, cv2.THRESH_BINARY)
    # 가까운 밝은 조각들을 연결한 뒤 덩어리의 테두리를 찾는다.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if cv2.contourArea(c) >= settings["minimum_area"]]
    candidates = sorted(candidates, key=cv2.contourArea, reverse=True)
    candidates = candidates[:settings["maximum_candidates"]]

    original = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    marked = original.copy()
    candidate_boxes = []
    for number, contour in enumerate(candidates, start=1):
        x, y, width, height = cv2.boundingRect(contour)
        candidate_boxes.append({
            "number": number,
            "bbox": [x, y, x + width, y + height],
            "area": cv2.contourArea(contour),
        })
        cv2.rectangle(marked, (x, y), (x + width - 1, y + height - 1), (0, 80, 255), 2)
        cv2.putText(marked, str(number), (min(x, image.shape[1] - 16), max(14, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 1, cv2.LINE_AA)

    comparison = cv2.hconcat([original, marked])
    if not cv2.imwrite(str(output_path), comparison):
        print("[확인 필요] 후보 표시 사진을 저장하지 못했습니다.")
        return 1

    record = {
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "settings": settings,
        "candidates": candidate_boxes,
    }
    (folder / "outputs" / "candidate_boxes.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[완료] 밝은 영역에서 후보 {len(candidates)}개를 표시했습니다.")
    print("숫자는 큰 영역부터 매긴 순서이며, 불량 확률이 아닙니다.")
    print("표시된 곳은 결함 후보이며 불량으로 확정한 결과가 아닙니다.")
    print(f"저장 위치: {output_path.relative_to(folder)}")
    print("비교 사진: 왼쪽은 원래 사진 / 오른쪽은 후보 표시")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
