import argparse
from pathlib import Path

import cv2


def main():
    sample = Path(__file__).resolve().parent / "data" / "raw" / (
        "20230612_101104_jpg.rf.22e0e345732de7c245b495ade0d064f1.jpg"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=sample)
    image_path = parser.parse_args().image

    if not image_path.is_file():
        print("[확인 필요] 사진 파일이 없습니다. 파일을 준비하거나 위치를 지정해 주세요.")
        return 1

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("[확인 필요] 사진을 읽지 못했습니다. 정상적인 이미지 파일인지 확인해 주세요.")
        return 1

    height, width = image.shape
    print("[완료] 사진을 흑백으로 읽었습니다.")
    print(f"가로: {width}픽셀")
    print(f"세로: {height}픽셀")
    if (width, height) == (640, 640):
        print("예시 사진의 크기 640×640과 일치합니다.")
    else:
        print("예시 사진의 크기 640×640과 다릅니다. 선택한 사진을 확인해 주세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
