import hashlib
import json
from pathlib import Path

import cv2


def intersection_over_union(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes(candidates, truth_boxes, threshold):
    overlaps = [[intersection_over_union(candidate["bbox"], truth)
                 for truth in truth_boxes] for candidate in candidates]
    eligible = sorted(
        [(score, i, j) for i, row in enumerate(overlaps)
         for j, score in enumerate(row) if score >= threshold],
        key=lambda item: (-item[0], item[1], item[2]),
    )
    matched_candidates, matched_truths = set(), set()
    for score, i, j in eligible:
        # 같은 정답을 여러 후보가 가리켜도 중복으로 정답 처리하지 않는다.
        if i not in matched_candidates and j not in matched_truths:
            matched_candidates.add(i)
            matched_truths.add(j)

    return overlaps, matched_candidates, matched_truths


def draw_box(image, box, color, label):
    left, top, right, bottom = [round(value) for value in box]
    cv2.rectangle(image, (left, top), (right - 1, bottom - 1), color, 2)
    label_x = min(left, max(0, image.shape[1] - 30))
    cv2.putText(image, label, (label_x, max(14, top - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def main():
    folder = Path(__file__).resolve().parent
    image_path = folder / "outputs" / "crop_sample.png"
    metadata_path = folder / "outputs" / "crop_metadata.json"
    candidates_path = folder / "outputs" / "candidate_boxes.json"
    annotations_path = folder / "data" / "reference" / "_annotations.coco.json"
    if not all(p.is_file() for p in [image_path, metadata_path, candidates_path, annotations_path]):
        print("[확인 필요] 정답 파일과 기록 파일이 필요합니다.")
        print("crop_image.py와 find_candidates.py를 먼저 실행해 주세요.")
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    record = json.loads(candidates_path.read_text(encoding="utf-8"))
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if image_hash != metadata["crop_sha256"] or image_hash != record["image_sha256"]:
        print("[확인 필요] 사진과 기록이 다릅니다. 자르기와 후보 찾기를 다시 실행해 주세요.")
        return 1

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (metadata["height"], metadata["width"]):
        print("[확인 필요] 잘라낸 사진의 크기와 기록을 확인해 주세요.")
        return 1
    source = next((item for item in annotations["images"]
                   if item["file_name"] == metadata["source_image"]), None)
    if source is None:
        print("[확인 필요] 정답 파일에서 원래 사진을 찾지 못했습니다.")
        return 1

    truth_boxes = []
    for annotation in annotations["annotations"]:
        if annotation["image_id"] != source["id"]:
            continue
        x, y, width, height = annotation["bbox"]
        # 원래 사진의 위치를 잘라낸 작은 사진 안의 위치로 옮기고 경계를 자른다.
        left = max(0, x - metadata["crop_x"])
        top = max(0, y - metadata["crop_y"])
        right = min(image.shape[1], x + width - metadata["crop_x"])
        bottom = min(image.shape[0], y + height - metadata["crop_y"])
        if right > left and bottom > top:
            truth_boxes.append([left, top, right, bottom])

    candidates = record["candidates"]
    threshold = 0.3
    overlaps, matched_candidates, matched_truths = match_boxes(candidates, truth_boxes, threshold)

    reference = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for truth in truth_boxes:
        draw_box(reference, truth, (0, 190, 0), "GT")
    marked = reference.copy()
    rows = []
    for i, candidate in enumerate(candidates):
        draw_box(marked, candidate["bbox"], (0, 80, 255), str(candidate["number"]))
        best_iou = max(overlaps[i], default=0.0)
        matched = i in matched_candidates
        rows.append({"number": candidate["number"], "bbox": candidate["bbox"],
                     "best_iou": best_iou, "matched": matched})

    output_path = folder / "outputs" / "answer_comparison.png"
    if not cv2.imwrite(str(output_path), cv2.hconcat([reference, marked])):
        print("[확인 필요] 정답 비교 사진을 저장하지 못했습니다.")
        return 1
    result = {
        "image_sha256": image_hash,
        "iou_threshold": threshold,
        "truth_boxes": truth_boxes,
        "candidates": rows,
        "matched_candidates": len(matched_candidates),
        "unmatched_candidates": len(candidates) - len(matched_candidates),
        "missed_annotations": len(truth_boxes) - len(matched_truths),
    }
    (folder / "outputs" / "comparison_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[완료] 정답 {len(truth_boxes)}곳과 후보 {len(candidates)}곳을 비교했습니다.")
    for row in rows:
        status = "정답과 일치" if row["matched"] else "정답과 일치하지 않음"
        print(f"후보 {row['number']}: IoU {row['best_iou']:.2f} / {status}")
    print(f"정답과 일치한 후보: {result['matched_candidates']}개")
    print(f"정답과 일치하지 않은 후보: {result['unmatched_candidates']}개")
    print(f"놓친 정답: {result['missed_annotations']}곳")
    print("이 사진 한 장의 위치 비교 결과이며 전체 미션 평가 결과는 아닙니다.")
    print(f"비교 사진: {output_path.relative_to(folder)}")
    print("초록색 상자는 제공된 정답 / 주황색 상자는 프로그램의 후보")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
