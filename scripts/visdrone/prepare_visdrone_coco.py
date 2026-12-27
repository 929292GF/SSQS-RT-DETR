"""Convert VisDrone2019-DET (train, val, test-dev) to clean COCO JSONs + full @640 scale audit.

Outputs under <out_dir>:
  - instances_train.json     (valid cat 1..10 mapped to 0..9, score != 0, clipped valid boxes; ignored regions stored separately)
  - instances_val.json       (same for val, used by CocoEvaluator during training)
  - instances_test_dev.json  (same for test-dev)
  - ignored_regions_val.json      (exact raw ignored regions cat==0 and score==0 boxes for official VisDrone ignore-aware eval)
  - ignored_regions_test_dev.json (same for test-dev)
  - visdrone_audit.json      (full stats: image counts, resolutions, per-class counts, @native and @640 S/M/L distribution)
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from PIL import Image

VISDRONE_CLASSES = [
    (0, 'pedestrian'),        # raw 1
    (1, 'people'),            # raw 2
    (2, 'bicycle'),           # raw 3
    (3, 'car'),               # raw 4
    (4, 'van'),               # raw 5
    (5, 'truck'),             # raw 6
    (6, 'tricycle'),          # raw 7
    (7, 'awning-tricycle'),   # raw 8
    (8, 'bus'),               # raw 9
    (9, 'motor'),             # raw 10
]


def convert_split(split_dir: Path, split_name: str, out_dir: Path) -> dict:
    img_dir = split_dir / 'images'
    ann_dir = split_dir / 'annotations'
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])

    images = []
    annotations = []
    ignored_by_img = {}

    ann_id = 1
    raw_cat_counts = Counter()
    score0_in_1_10 = 0
    invalid_boxes = 0
    clipped_boxes = 0
    res_counts = Counter()

    area_native = {'small': 0, 'medium': 0, 'large': 0}
    area_640 = {'small': 0, 'medium': 0, 'large': 0}
    per_class_valid = Counter()

    for img_idx, img_path in enumerate(img_paths, start=1):
        with Image.open(img_path) as im:
            w, h = im.size
        res_counts[f'{w}x{h}'] += 1
        images.append({
            'id': img_idx,
            'file_name': img_path.name,
            'width': w,
            'height': h,
        })

        sx = 640.0 / float(w)
        sy = 640.0 / float(h)

        txt_path = ann_dir / f'{img_path.stem}.txt'
        igr_regions = []
        score0_fg = []

        if txt_path.exists():
            for raw_line in txt_path.read_text(encoding='utf-8').splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(',') if p.strip() != '']
                if len(parts) < 6:
                    continue
                x, y, bw, bh = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                score = int(float(parts[4]))
                cat = int(float(parts[5]))
                raw_cat_counts[cat] += 1

                # Clip box to image boundaries
                x1 = max(0.0, min(float(w), x))
                y1 = max(0.0, min(float(h), y))
                x2 = max(0.0, min(float(w), x + bw))
                y2 = max(0.0, min(float(h), y + bh))
                if x1 != x or y1 != y or x2 != x + bw or y2 != y + bh:
                    clipped_boxes += 1
                cw = x2 - x1
                ch = y2 - y1
                if cw <= 0.0 or ch <= 0.0:
                    invalid_boxes += 1
                    continue

                if cat == 0:
                    igr_regions.append([x1, y1, cw, ch])
                    continue
                if cat == 11:
                    # 'others' class: excluded per official VisDrone-DET evaluation protocol
                    continue
                if 1 <= cat <= 10:
                    if score == 0:
                        score0_in_1_10 += 1
                        score0_fg.append({'bbox': [x1, y1, cw, ch], 'category_id': cat - 1})
                        continue
                    cat0 = cat - 1
                    area = cw * ch
                    annotations.append({
                        'id': ann_id,
                        'image_id': img_idx,
                        'category_id': cat0,
                        'bbox': [x1, y1, cw, ch],
                        'area': area,
                        'iscrowd': 0,
                    })
                    ann_id += 1
                    per_class_valid[cat0] += 1

                    if area < 32.0 * 32.0:
                        area_native['small'] += 1
                    elif area < 96.0 * 96.0:
                        area_native['medium'] += 1
                    else:
                        area_native['large'] += 1

                    a640 = (cw * sx) * (ch * sy)
                    if a640 < 32.0 * 32.0:
                        area_640['small'] += 1
                    elif a640 < 96.0 * 96.0:
                        area_640['medium'] += 1
                    else:
                        area_640['large'] += 1

        ignored_by_img[str(img_idx)] = {
            'file_name': img_path.name,
            'width': w,
            'height': h,
            'ignored_regions': igr_regions,
            'score0_fg': score0_fg,
        }

    coco_obj = {
        'info': {'description': f'VisDrone2019-DET {split_name} (0-indexed 10 classes)'},
        'images': images,
        'annotations': annotations,
        'categories': [{'id': cid, 'name': cname} for cid, cname in VISDRONE_CLASSES],
    }
    (out_dir / f'instances_{split_name}.json').write_text(
        json.dumps(coco_obj), encoding='utf-8'
    )
    if split_name in ('val', 'test_dev'):
        (out_dir / f'ignored_regions_{split_name}.json').write_text(
            json.dumps(ignored_by_img), encoding='utf-8'
        )

    total_valid = len(annotations)
    return {
        'split': split_name,
        'num_images': len(images),
        'num_valid_boxes': total_valid,
        'num_ignored_regions': sum(len(v['ignored_regions']) for v in ignored_by_img.values()),
        'score0_in_cat_1_10': score0_in_1_10,
        'invalid_boxes_dropped': invalid_boxes,
        'clipped_boxes': clipped_boxes,
        'raw_category_counts': {str(k): int(v) for k, v in sorted(raw_cat_counts.items())},
        'valid_per_class': {
            VISDRONE_CLASSES[cid][1]: int(per_class_valid[cid]) for cid, _ in VISDRONE_CLASSES
        },
        'top5_resolutions': res_counts.most_common(5),
        'scale_native': {
            k: {'count': v, 'pct': round(100.0 * v / total_valid, 2) if total_valid else 0.0}
            for k, v in area_native.items()
        },
        'scale_at_640': {
            k: {'count': v, 'pct': round(100.0 * v / total_valid, 2) if total_valid else 0.0}
            for k, v in area_640.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--visdrone-root', default='./VisDrone2019-DET')
    parser.add_argument('--out-dir', default='./annotations/visdrone')
    args = parser.parse_args()

    root = Path(args.visdrone_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = {}
    for folder, split_name in [
        ('VisDrone2019-DET-train', 'train'),
        ('VisDrone2019-DET-val', 'val'),
        ('VisDrone2019-DET-test-dev', 'test_dev'),
    ]:
        print(f'Converting {folder} -> instances_{split_name}.json ...', flush=True)
        audit[split_name] = convert_split(root / folder, split_name, out_dir)
        s = audit[split_name]
        print(
            f"  {split_name}: {s['num_images']} imgs, {s['num_valid_boxes']} valid boxes, "
            f"{s['num_ignored_regions']} ignored regions | "
            f"@640 S/M/L = {s['scale_at_640']['small']['pct']}% / "
            f"{s['scale_at_640']['medium']['pct']}% / {s['scale_at_640']['large']['pct']}%",
            flush=True,
        )

    (out_dir / 'visdrone_audit.json').write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(f'Saved audit to {out_dir / "visdrone_audit.json"}')


if __name__ == '__main__':
    main()
