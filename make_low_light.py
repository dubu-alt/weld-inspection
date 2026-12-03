import random
from pathlib import Path

import cv2
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"
    low_light_path = folder / "outputs" / "crop_low_light.png"
    comparison_path = folder / "outputs" / "brightness_comparison.png"

    if not image_path.is_file():
        print("[확인 필요] 잘라낸 사진이 없습니다. crop_image.py를 먼저 실행해 주세요.")
        return 1

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 사진을 읽지 못했습니다. crop_sample.png를 확인해 주세요.")
        return 1

    seed = 20260901
    q = random.Random(seed).randint(140, 191)
    # 곱셈 중 값이 넘치지 않도록 계산할 때만 더 넓은 숫자 범위를 사용한다.
    low_light = ((image.astype(np.uint16) * q + 127) // 255).astype(np.uint8)
    comparison = cv2.hconcat([image, low_light])

    if not cv2.imwrite(str(low_light_path), low_light):
        print("[확인 필요] 저조도 사진을 저장하지 못했습니다.")
        return 1
    if not cv2.imwrite(str(comparison_path), comparison):
        print("[확인 필요] 비교 사진을 저장하지 못했습니다.")
        return 1

    print("[완료] 같은 구역의 저조도 사진을 만들었습니다.")
    print(f"원래 사진의 평균 밝기: {image.mean():.2f} / 255")
    print(f"어둡게 만든 사진의 평균 밝기: {low_light.mean():.2f} / 255")
    print(f"저장 위치: {low_light_path.relative_to(folder)}")
    print(f"비교 사진: {comparison_path.relative_to(folder)} (왼쪽: 원래 사진 / 오른쪽: 저조도)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
