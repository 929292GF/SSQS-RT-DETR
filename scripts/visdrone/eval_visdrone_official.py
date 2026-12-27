"""Official VisDrone2019-DET Ignore-Aware Evaluator for ssqs_rtdetr_v2 checkpoints.

Implements the official VisDrone-DET toolkit protocol (VisDrone2018-DET-toolkit:
evalDET.m + dropObjectsInIgr.m + calcAccuracy.m):
  1. Class-agnostic ignored regions (raw category 0) drop any detection whose
     IoA = inter(det, igr) / area(det) >= 0.50 (so predictions inside ignored
     regions are not penalized as false positives), and exclude any GT box with
     inter(gt, igr) / area(gt) >= 0.50.
  2. Official VisDrone-DET AP/AR metrics over the 10 valid categories with
     IoU=0.50:0.05:0.95 and maxDets=500 (plus AR1, AR10, AR100, AR500) and
     per-class AP50:95 & AP50.
  3. Also reports ignore-aware @640 detector-input-space APs/APm/APl and
     non-ignore-aware maxDets=100 COCO metrics for transparent comparison.
  4. Optional --record-query-stats and --eval-query-mode for fixed-checkpoint probes.
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = Path('./RT-DETR/rtdetrv2_pytorch')
sys.path.insert(0, str(REPO_ROOT))

from src.core import YAMLConfig


def box_ioa_xywh(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Compute Intersection over Area(boxes): inter(b, r) / area(b)."""
    if len(boxes) == 0 or len(regions) == 0:
        return np.zeros((len(boxes), len(regions)), dtype=np.float64)
    bx1 = boxes[:, 0:1]
    by1 = boxes[:, 1:2]
    bx2 = bx1 + boxes[:, 2:3]
    by2 = by1 + boxes[:, 3:4]

    rx1 = regions[None, :, 0]
    ry1 = regions[None, :, 1]
    rx2 = rx1 + regions[None, :, 2]
    ry2 = ry1 + regions[None, :, 3]

    iw = np.clip(np.minimum(bx2, rx2) - np.maximum(bx1, rx1), 0.0, None)
    ih = np.clip(np.minimum(by2, ry2) - np.maximum(by1, ry1), 0.0, None)
    inter = iw * ih
    area_b = np.clip(boxes[:, 2:3], 0.0, None) * np.clip(boxes[:, 3:4], 0.0, None)
    return np.where(area_b > 0.0, inter / area_b, 0.0)


def apply_visdrone_ignore_regions(
    gt_dict: dict,
    preds: List[dict],
    ignored_by_img: dict,
    ioa_thr: float = 0.50,
) -> Tuple[dict, List[dict], dict]:
    """Exact dropObjectsInIgr protocol: drop GT and preds with IoA >= ioa_thr to ignored regions."""
    igr_map = {}
    for k, v in ignored_by_img.items():
        regs = v.get('ignored_regions', [])
        if regs:
            igr_map[int(k)] = np.asarray(regs, dtype=np.float64)

    gt_filtered = copy.deepcopy(gt_dict)
    anns_by_img: Dict[int, List[dict]] = {}
    for ann in gt_filtered['annotations']:
        anns_by_img.setdefault(int(ann['image_id']), []).append(ann)

    kept_anns = []
    dropped_gt = 0
    for img_id, anns in anns_by_img.items():
        regs = igr_map.get(img_id)
        if regs is None or len(regs) == 0:
            kept_anns.extend(anns)
            continue
        boxes = np.asarray([a['bbox'] for a in anns], dtype=np.float64)
        max_ioa = box_ioa_xywh(boxes, regs).max(axis=1)
        for a, v in zip(anns, max_ioa):
            if v >= ioa_thr:
                dropped_gt += 1
            else:
                kept_anns.append(a)
    gt_filtered['annotations'] = kept_anns

    preds_by_img: Dict[int, List[dict]] = {}
    for p in preds:
        preds_by_img.setdefault(int(p['image_id']), []).append(p)

    kept_preds = []
    dropped_preds = 0
    for img_id, ps in preds_by_img.items():
        regs = igr_map.get(img_id)
        if regs is None or len(regs) == 0:
            kept_preds.extend(ps)
            continue
        boxes = np.asarray([p['bbox'] for p in ps], dtype=np.float64)
        max_ioa = box_ioa_xywh(boxes, regs).max(axis=1)
        for p, v in zip(ps, max_ioa):
            if v >= ioa_thr:
                dropped_preds += 1
            else:
                kept_preds.append(p)

    stats = {
        'ioa_threshold': ioa_thr,
        'total_gt_before': len(gt_dict['annotations']),
        'dropped_gt_in_ignored': int(dropped_gt),
        'kept_gt': len(kept_anns),
        'total_preds_before': len(preds),
        'dropped_preds_in_ignored': int(dropped_preds),
        'kept_preds': len(kept_preds),
    }
    return gt_filtered, kept_preds, stats


def rescale_coco_to_640(gt_dict: dict, preds: List[dict]) -> Tuple[dict, List[dict]]:
    gt_640 = copy.deepcopy(gt_dict)
    scales = {}
    for img in gt_640['images']:
        sx = 640.0 / float(img['width'])
        sy = 640.0 / float(img['height'])
        scales[img['id']] = (sx, sy)
        img['width'] = 640
        img['height'] = 640
    for ann in gt_640['annotations']:
        sx, sy = scales[ann['image_id']]
        x, y, w, h = ann['bbox']
        ann['bbox'] = [x * sx, y * sy, w * sx, h * sy]
        ann['area'] = (w * sx) * (h * sy)

    preds_640 = []
    for p in preds:
        sx, sy = scales[p['image_id']]
        x, y, w, h = p['bbox']
        q = dict(p)
        q['bbox'] = [x * sx, y * sy, w * sx, h * sy]
        preds_640.append(q)
    return gt_640, preds_640


def eval_coco_with_maxdets(gt_dict: dict, preds: List[dict], max_dets: List[int]) -> dict:
    coco_gt = COCO()
    coco_gt.dataset = copy.deepcopy(gt_dict)
    coco_gt.createIndex()
    if len(preds) == 0:
        return {
            'mAP50_95': 0.0, 'mAP50': 0.0, 'AP75': 0.0,
            'APs': 0.0, 'APm': 0.0, 'APl': 0.0,
            'AR_d0': 0.0, 'AR_d1': 0.0, 'AR_d2': 0.0,
            'per_class': {},
        }
    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, iouType='bbox')
    ev.params.maxDets = list(max_dets)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats

    # Per-class AP50:95 and AP50 at max_dets[-1]
    prec = ev.eval['precision']  # [T, R, K, A, M]
    cat_ids = ev.params.catIds
    cat_names = {c['id']: c['name'] for c in gt_dict['categories']}
    per_class = {}
    for k_idx, cid in enumerate(cat_ids):
        p_all = prec[:, :, k_idx, 0, -1]
        p_50 = prec[0, :, k_idx, 0, -1]
        ap_all = float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else 0.0
        ap_50 = float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else 0.0
        per_class[cat_names[cid]] = {
            'mAP50_95': round(ap_all, 6),
            'mAP50': round(ap_50, 6),
        }

    return {
        'max_dets': list(max_dets),
        'mAP50_95': float(s[0]),
        'mAP50': float(s[1]),
        'AP75': float(s[2]),
        'APs': float(s[3]),
        'APm': float(s[4]),
        'APl': float(s[5]),
        f'AR{max_dets[0]}': float(s[6]),
        f'AR{max_dets[1]}': float(s[7]),
        f'AR{max_dets[2]}': float(s[8]),
        'per_class': per_class,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-r', '--checkpoint', required=True)
    parser.add_argument('--img-folder', required=True)
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--ignored-file', required=True)
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--save-preds', default=None)
    parser.add_argument('--eval-query-mode', default=None, choices=['default', 'ssqs', 'quality_ssqs'])
    parser.add_argument('--record-query-stats', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    cfg = YAMLConfig(
        args.config,
        PResNet={'pretrained': False},
        val_dataloader={
            'dataset': {
                'img_folder': args.img_folder,
                'ann_file': args.ann_file,
            }
        },
    )
    device = torch.device(args.device)
    model = cfg.model.to(device)
    postprocessor = cfg.postprocessor.to(device)

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = ckpt['ema']['module'] if ('ema' in ckpt and 'module' in ckpt['ema']) else ckpt['model']
    model.load_state_dict(state, strict=True)
    model.eval()

    if args.eval_query_mode is not None:
        model.decoder.eval_query_select_method = args.eval_query_mode
    if args.record_query_stats:
        model.decoder.record_query_stats = True

    val_loader = cfg.val_dataloader
    preds = []
    query_level_counts = []

    with torch.no_grad():
        for samples, targets in val_loader:
            samples = samples.to(device)
            outputs = model(samples)
            orig_sizes = torch.stack([t['orig_size'] for t in targets], dim=0).to(device)
            results = postprocessor(outputs, orig_sizes)

            if args.record_query_stats and model.decoder.last_query_stats is not None:
                query_level_counts.append(model.decoder.last_query_stats['level_counts'].numpy())

            for target, res in zip(targets, results):
                img_id = int(target['image_id'].item())
                boxes = res['boxes'].cpu().numpy()
                scores = res['scores'].cpu().numpy()
                labels = res['labels'].cpu().numpy()
                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    preds.append({
                        'image_id': img_id,
                        'category_id': int(label),
                        'bbox': [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        'score': float(score),
                    })

    gt_dict = json.loads(Path(args.ann_file).read_text(encoding='utf-8'))
    ignored_by_img = json.loads(Path(args.ignored_file).read_text(encoding='utf-8'))

    # 1. Official VisDrone Ignore-Aware (dropObjectsInIgr IoA>=0.50, maxDets=500)
    gt_igr, preds_igr, igr_stats = apply_visdrone_ignore_regions(gt_dict, preds, ignored_by_img, ioa_thr=0.50)
    vd_official_500 = eval_coco_with_maxdets(gt_igr, preds_igr, [10, 100, 500])
    vd_official_100 = eval_coco_with_maxdets(gt_igr, preds_igr, [1, 10, 100])
    vd_official_500['AR1'] = vd_official_100['AR1']

    # 2. Ignore-aware rescaled to 640x640 input space (consistent APs@640)
    gt_igr_640, preds_igr_640 = rescale_coco_to_640(gt_igr, preds_igr)
    vd_ignore_640 = eval_coco_with_maxdets(gt_igr_640, preds_igr_640, [10, 100, 500])

    # 3. Non-ignore-aware COCO baseline (maxDets=100) for diagnostic comparison
    coco_non_igr_100 = eval_coco_with_maxdets(gt_dict, preds, [1, 10, 100])

    summary = {
        'config': args.config,
        'checkpoint': args.checkpoint,
        'ann_file': args.ann_file,
        'ignored_file': args.ignored_file,
        'eval_query_mode': args.eval_query_mode or model.decoder.query_select_method,
        'ignore_filter_stats': igr_stats,
        'visdrone_official_ignore_aware_max500': vd_official_500,
        'visdrone_ignore_aware_max100': vd_official_100,
        'visdrone_ignore_aware_640_max500': vd_ignore_640,
        'coco_non_ignore_aware_max100': coco_non_igr_100,
    }
    if query_level_counts:
        arr = np.concatenate(query_level_counts, axis=0)
        summary['query_level_counts_mean'] = arr.mean(axis=0).tolist()
        summary['query_level_counts_std'] = arr.std(axis=0).tolist()

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if args.save_preds:
        Path(args.save_preds).write_text(json.dumps(preds), encoding='utf-8')

    print(
        f"[VisDrone Official Ignore-Aware max500] "
        f"mAP50:95={vd_official_500['mAP50_95']:.4f}, "
        f"mAP50={vd_official_500['mAP50']:.4f}, "
        f"AP75={vd_official_500['AP75']:.4f}, "
        f"APs@native={vd_official_500['APs']:.4f}, "
        f"APs@640={vd_ignore_640['APs']:.4f} | "
        f"dropped_preds={igr_stats['dropped_preds_in_ignored']}/{igr_stats['total_preds_before']}"
    )


if __name__ == '__main__':
    main()
