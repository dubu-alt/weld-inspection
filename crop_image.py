import hashlib
import json
from pathlib import Path

import cv2


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "data" / "raw" / (
        "20230612_101104_jpg.rf.22e0e345732de7c245b495ade0d064f1.jpg"
    )
    output_path = folder / "outputs" / "crop_sample.png"

    if not image_path.is_file():
        print("[확인 필요] 예시 사진이 없습니다. data/raw 폴더를 확인해 주세요.")
        return 1

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 예시 사진을 읽지 못했습니다.")
        return 1

    x, y = 356, 87
    size = 256
    crop = image[y:y + size, x:x + size]
    if crop.shape != (size, size):
        print("[확인 필요] 사진이 작아서 지정한 검사 구역을 자를 수 없습니다.")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), crop):
        print("[확인 필요] 잘라낸 사진을 저장하지 못했습니다.")
        return 1

    metadata = {
        "source_image": image_path.name,
        "crop_x": x,
        "crop_y": y,
        "width": size,
        "height": size,
        "crop_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    (folder / "outputs" / "crop_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[완료] 검사 구역 한 장을 잘라 저장했습니다.")
    print(f"가로: {crop.shape[1]}픽셀")
    print(f"세로: {crop.shape[0]}픽셀")
    print(f"저장 위치: {output_path.relative_to(folder)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
