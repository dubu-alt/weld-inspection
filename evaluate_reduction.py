import hashlib
import json
from pathlib import Path

from compare_answers import match_boxes


def evaluate(candidates, truth_boxes, threshold):
    _, matched_candidates, matched_truths = match_boxes(candidates, truth_boxes, threshold)
    detected = bool(matched_candidates) if truth_boxes else None
    return {
        "candidate_count": len(candidates),
        "matched_candidates": len(matched_candidates),
        "precision": len(matched_candidates) / len(candidates) if candidates else None,
        "defect_region_detected": detected,
        "region_recall": float(detected) if detected is not None else None,
        "missed_annotations": len(truth_boxes) - len(matched_truths),
    }


def percentage(value):
    return "계산 불가" if value is None else f"{value * 100:.2f}%"


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"
    before_path = folder / "outputs" / "candidate_boxes.json"
    after_path = folder / "outputs" / "reduced_candidate_boxes.json"
    answer_path = folder / "outputs" / "comparison_result.json"
    if not all(p.is_file() for p in [image_path, before_path, after_path, answer_path]):
        print("[확인 필요] 후보 찾기, 작은 후보 제외, 정답 비교 실습을 먼저 실행해 주세요.")
        return 1

    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    answer = json.loads(answer_path.read_text(encoding="utf-8"))
    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if "image_sha256" not in answer:
        print("[확인 필요] 정답 비교 기록을 갱신하도록 compare_answers.py를 다시 실행해 주세요.")
        return 1
    if any(record.get("image_sha256") != image_hash for record in [before, after, answer]):
        print("[확인 필요] 같은 사진의 기록이 아닙니다. 앞선 세 실습을 다시 실행해 주세요.")
        return 1

    result = {
        "scope": "one_practice_region",
        "image_sha256": image_hash,
        "iou_threshold": answer["iou_threshold"],
        "before": evaluate(before["candidates"], answer["truth_boxes"], answer["iou_threshold"]),
        "after": evaluate(after["candidates"], answer["truth_boxes"], answer["iou_threshold"]),
    }
    output_path = folder / "outputs" / "reduction_evaluation.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[완료] 같은 검사 구역에서 후보 제외 전후 결과를 평가했습니다.")
    for label, key in [("이전", "before"), ("작은 후보 제외 후", "after")]:
        metrics = result[key]
        print(f"\n[{label}]")
        print(f"후보: {metrics['candidate_count']}개 / 정답과 일치: {metrics['matched_candidates']}개")
        print(f"정밀도: {percentage(metrics['precision'])}")
        print(f"재현율: {percentage(metrics['region_recall'])}")
    print("\n이 검사 구역 한 개의 결과입니다. 전체 성능은 다른 개발용 사진에서도 확인해야 합니다.")
    print(f"저장 위치: {output_path.relative_to(folder)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
