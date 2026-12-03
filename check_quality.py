import json
from pathlib import Path

import cv2


def main():
    folder = Path(__file__).resolve().parent
    settings_path = folder / "quality_settings.json"
    if not settings_path.is_file():
        print("[확인 필요] quality_settings.json 파일이 없습니다.")
        return 1

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    dark_threshold = settings["low_light_brightness_threshold"]
    white_threshold = settings["glare_white_percentage_threshold"]
    samples = [
        ("원래 사진", "crop_sample.png"),
        ("어두운 사진", "crop_low_light.png"),
        ("반사를 넣은 사진", "crop_glare.png"),
    ]

    print(f"실습용 임시 기준: 평균 밝기 {dark_threshold} 미만 / 흰색 점 {white_threshold}% 이상")
    for label, filename in samples:
        image_path = folder / "outputs" / filename
        if not image_path.is_file():
            print(f"[확인 필요] {filename} 파일이 없습니다. 앞선 사진 만들기 실습을 실행해 주세요.")
            return 1
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"[확인 필요] {filename} 파일을 읽지 못했습니다.")
            return 1

        brightness = float(image.mean())
        white_percentage = float((image == 255).mean() * 100)
        reasons = []
        if brightness < dark_threshold:
            reasons.append("저조도")
        if white_percentage >= white_threshold:
            reasons.append("강한 반사")

        print(f"\n[{label}]")
        print(f"평균 밝기: {brightness:.2f} / 255")
        print(f"흰색 점 비율: {white_percentage:.2f}%")
        if reasons:
            print(f"사진 상태 판단: 재검 필요 ({'; '.join(reasons)})")
        else:
            print("사진 상태 판단: 이번 기준에서 재검 사유 없음")

    print("\n사진 상태만 확인한 결과이며, 결함 판정은 별도로 진행합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
