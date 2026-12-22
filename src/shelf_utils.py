"""Helper functions for AI-CV-B1 (Counting the Shelf).

Only numpy is needed here, so every function can be unit-tested without a GPU.
Boxes are always (x1, y1, x2, y2) in pixels unless a function says "yolo",
which means normalised (centre x, centre y, width, height).
"""
import os
import random
import numpy as np

IOU_THRS = np.round(np.arange(0.5, 0.951, 0.05), 2)  # 0.50 ... 0.95 (10 values)
CATEGORIES = ["small", "occluded", "glare", "dark", "other"]

def set_seed(seed=42):
    """Seed python, numpy and (if installed) torch so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# Annotation conversion
def csv_boxes_to_yolo(boxes_xyxy, img_w, img_h):
    """Absolute pixel corners -> normalised YOLO (cx, cy, w, h).

    Boxes are clipped to the image first. Boxes that have no area after
    clipping are dropped. Returns (yolo_array, n_outside, n_invalid).
    """
    b = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    outside = (b[:, 0] < 0) | (b[:, 1] < 0) | (b[:, 2] > img_w) | (b[:, 3] > img_h)
    c = b.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(0, img_w)
    c[:, [1, 3]] = c[:, [1, 3]].clip(0, img_h)
    valid = ((c[:, 2] - c[:, 0]) >= 1) & ((c[:, 3] - c[:, 1]) >= 1)
    c = c[valid]
    cx = (c[:, 0] + c[:, 2]) / 2 / img_w
    cy = (c[:, 1] + c[:, 3]) / 2 / img_h
    w = (c[:, 2] - c[:, 0]) / img_w
    h = (c[:, 3] - c[:, 1]) / img_h
    return np.stack([cx, cy, w, h], axis=1), int(outside.sum()), int((~valid).sum())


def yolo_to_xyxy(yolo, img_w, img_h):
    """Normalised YOLO (cx, cy, w, h) -> pixel corners."""
    y = np.asarray(yolo, dtype=float).reshape(-1, 4)
    cx, cy, w, h = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
    return np.stack(
        [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h],
        axis=1,
    )


# Evaluation
def box_iou_np(a, b):
    """IoU matrix (len(a), len(b)) = overlap / union."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clip(0) * (iy2 - iy1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def match_image(pred_boxes, pred_scores, gt_boxes, iou_thrs=IOU_THRS):
    """Greedy matching of predictions to ground truth, highest score first.

    Because matching goes in descending score order, keeping only the
    predictions with score >= conf gives exactly the matching you would get
    by running at that confidence. One pass therefore serves every threshold.

    Returns (boxes_sorted, scores_sorted, tp[n_pred, n_thr], matched_gt[n_pred, n_thr]).
    """
    pred_boxes = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, dtype=float).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(-pred_scores, kind="stable")
    pb, ps = pred_boxes[order], pred_scores[order]
    n, m, T = len(pb), len(gt_boxes), len(iou_thrs)
    tp = np.zeros((n, T), dtype=bool)
    matched = np.full((n, T), -1, dtype=int)
    if n and m:
        iou = box_iou_np(pb, gt_boxes)
        best = iou.max(axis=1)
        for t, thr in enumerate(iou_thrs):
            taken = np.zeros(m, dtype=bool)
            for i in np.where(best >= thr)[0]:
                cand = np.where(taken, -1.0, iou[i])
                j = int(cand.argmax())
                if cand[j] >= thr:
                    taken[j] = True
                    tp[i, t] = True
                    matched[i, t] = j
    return pb, ps, tp, matched


def average_precision(scores, tp, n_gt):
    """All-point interpolated average precision for one IoU threshold."""
    scores = np.asarray(scores, dtype=float)
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    t = np.asarray(tp, dtype=float)[order]
    ctp = np.cumsum(t)
    cfp = np.cumsum(1 - t)
    rec = ctp / n_gt
    prec = ctp / (ctp + cfp)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def _stack(records):
    T = len(IOU_THRS)
    if not records:
        return np.zeros(0), np.zeros((0, T), dtype=bool), 0
    scores = np.concatenate([r["scores"] for r in records])
    tp = np.concatenate([np.asarray(r["tp"]).reshape(-1, T) for r in records], axis=0)
    return scores, tp, int(sum(r["n_gt"] for r in records))


def detection_summary(records):
    """mAP@0.5 and mAP@0.5:0.95 (one class, so mAP equals AP)."""
    scores, tp, n_gt = _stack(records)
    aps = [average_precision(scores, tp[:, t], n_gt) for t in range(len(IOU_THRS))]
    return {"mAP50": aps[0], "mAP50_95": float(np.mean(aps)), "ap_per_iou": aps}


def pr_curve(records, t=0):
    """Precision and recall arrays at IoU index t (0 = IoU 0.5)."""
    scores, tp, n_gt = _stack(records)
    order = np.argsort(-scores, kind="stable")
    x = tp[order, t].astype(float)
    ctp, cfp = np.cumsum(x), np.cumsum(1 - x)
    return ctp / np.maximum(ctp + cfp, 1), ctp / max(n_gt, 1)


def metrics_at_conf(records, conf):
    """Pooled precision / recall / F1 at IoU 0.5 plus count metrics at one confidence."""
    tp_sum = n_pred = n_gt = 0
    errs = []
    for r in records:
        keep = r["scores"] >= conf
        k = int(keep.sum())
        n_pred += k
        tp_sum += int(r["tp"][keep, 0].sum()) if k else 0
        n_gt += r["n_gt"]
        errs.append(k - r["n_gt"])
    errs = np.asarray(errs, dtype=float)
    precision = tp_sum / n_pred if n_pred else 0.0
    recall = tp_sum / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mean_true = n_gt / max(len(records), 1)
    mae = float(np.abs(errs).mean()) if len(errs) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "count_MAE": mae,
        "bias": float(errs.mean()) if len(errs) else 0.0,
        "mean_true": mean_true,
        "counting_acc": 100.0 * (1 - mae / mean_true) if mean_true else 0.0,
    }


def best_conf_on_val(records, grid):
    """Confidence with the lowest count MAE on the validation records."""
    maes = [metrics_at_conf(records, c)["count_MAE"] for c in grid]
    return float(grid[int(np.argmin(maes))])


def gt_hit_mask(record, conf):
    """Boolean mask over ground-truth boxes: True if found at IoU 0.5 by a prediction >= conf."""
    hit = np.zeros(record["n_gt"], dtype=bool)
    keep = record["scores"] >= conf
    idx = record["matched"][keep, 0]
    hit[idx[idx >= 0]] = True
    return hit


def small_item_recall(records, small_flags, conf):
    """Recall restricted to ground-truth boxes flagged as small."""
    total = hit_total = 0
    for r, flags in zip(records, small_flags):
        hit = gt_hit_mask(r, conf)
        total += int(flags.sum())
        hit_total += int((hit & flags).sum())
    return hit_total / total if total else 0.0


# Tiling
def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    s = list(range(0, length - tile + 1, stride))
    if s[-1] + tile < length:
        s.append(length - tile)
    return s


def make_tiles(width, height, tile=640, overlap=0.25):
    """List of (x0, y0, x1, y1) tiles that cover the whole image."""
    stride = max(int(tile * (1 - overlap)), 1)
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in tile_starts(height, tile, stride)
        for x in tile_starts(width, tile, stride)
    ]


def clip_boxes_to_tile(boxes, tile, min_keep=0.5, min_side=2.0):
    """Clip boxes to a tile. Keep boxes with >= min_keep of their area inside.

    Returns (boxes in tile coordinates, indices of kept boxes).
    """
    x0, y0, x1, y1 = tile
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    c = b.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(x0, x1)
    c[:, [1, 3]] = c[:, [1, 3]].clip(y0, y1)
    cw, ch = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
    keep = (cw * ch >= min_keep * np.maximum(area, 1e-9)) & (cw >= min_side) & (ch >= min_side)
    local = c[keep] - np.array([x0, y0, x0, y0])
    return local, np.where(keep)[0]


# Near-duplicate check
def dhash_bits(gray_8x9):
    """64-bit difference hash of an 8x9 grey image, returned as 8 uint8 bytes."""
    g = np.asarray(gray_8x9, dtype=float)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits)


def hamming_matrix(a, b):
    """Pairwise Hamming distance between two stacks of dhash byte arrays."""
    a, b = np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)
    return np.unpackbits(a[:, None, :] ^ b[None, :, :], axis=2).sum(axis=2)


# Error categories
def categorize_gt(boxes, idx, image_bgr, net_scale, small_px=16, occ_iou=0.3,
                  dark_thr=60, glare_thr=240, glare_frac=0.25):
    """Give every listed ground-truth box exactly one category.

    Priority: small > occluded > glare > dark > other, so shares add to 100%.
    small    : box narrower than small_px pixels at the 640 network input
    occluded : IoU with a neighbouring box above occ_iou
    glare    : more than glare_frac of its pixels brighter than glare_thr
    dark     : mean brightness below dark_thr
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    idx = np.asarray(idx, dtype=int)
    if len(idx) == 0:
        return []
    gray = image_bgr.mean(axis=2)
    iou = box_iou_np(boxes[idx], boxes)
    iou[np.arange(len(idx)), idx] = 0
    out = []
    for k, i in enumerate(idx):
        x1, y1, x2, y2 = boxes[i]
        patch = gray[max(int(y1), 0):int(np.ceil(y2)), max(int(x1), 0):int(np.ceil(x2))]
        if (x2 - x1) * net_scale < small_px:
            out.append("small")
        elif iou[k].max() > occ_iou:
            out.append("occluded")
        elif patch.size and (patch > glare_thr).mean() > glare_frac:
            out.append("glare")
        elif patch.size and patch.mean() < dark_thr:
            out.append("dark")
        else:
            out.append("other")
    return out


def density_bucket(count, edges=(0, 100, 150, 200, 10 ** 9)):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= count < hi:
            return f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+"
    return "n/a"
