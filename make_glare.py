import random
from pathlib import Path

import cv2
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"
    glare_path = folder / "outputs" / "crop_glare.png"
    comparison_path = folder / "outputs" / "glare_comparison.png"

    if not image_path.is_file():
        print("[확인 필요] 잘라낸 사진이 없습니다. crop_image.py를 먼저 실행해 주세요.")
        return 1

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 사진을 읽지 못했습니다. crop_sample.png를 확인해 주세요.")
        return 1
    if image.shape != (256, 256):
        print("[확인 필요] 256×256 사진이 필요합니다. crop_image.py를 다시 실행해 주세요.")
        return 1

    seed = 20260901
    rng = random.Random(seed)
    center_x = rng.randint(96, 160)
    center_y = rng.randint(104, 152)
    radius_x = rng.randint(24, 48)
    radius_y = rng.randint(8, 20)

    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    ellipse = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2 <= 1
    glare = image.copy()
    # 타원 안의 점만 가장 밝은 값인 255로 바꾼다.
    glare[ellipse] = 255
    comparison = cv2.hconcat([image, glare])

    if not cv2.imwrite(str(glare_path), glare):
        print("[확인 필요] 강한 반사 사진을 저장하지 못했습니다.")
        return 1
    if not cv2.imwrite(str(comparison_path), comparison):
        print("[확인 필요] 비교 사진을 저장하지 못했습니다.")
        return 1

    print("[완료] 같은 구역의 강한 반사 사진을 만들었습니다.")
    print(f"원래 사진의 평균 밝기: {image.mean():.2f} / 255")
    print(f"반사를 넣은 사진의 평균 밝기: {glare.mean():.2f} / 255")
    print(f"저장 위치: {glare_path.relative_to(folder)}")
    print(f"비교 사진: {comparison_path.relative_to(folder)} (왼쪽: 원래 사진 / 오른쪽: 강한 반사)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
