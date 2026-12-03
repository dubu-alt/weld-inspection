from pathlib import Path

import cv2


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"

    if not image_path.is_file():
        print("[확인 필요] 잘라낸 사진이 없습니다. crop_image.py를 먼저 실행해 주세요.")
        return 1

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 사진을 읽지 못했습니다. crop_sample.png를 확인해 주세요.")
        return 1

    average_brightness = float(image.mean())
    print("[완료] 사진의 평균 밝기를 계산했습니다.")
    print(f"평균 밝기: {average_brightness:.2f} / 255")
    print("0에 가까울수록 어둡고, 255에 가까울수록 밝습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
