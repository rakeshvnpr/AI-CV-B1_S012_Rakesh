import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import shelf_utils as su 


def _records(preds, gts):
    out = []
    for (b, s), g in zip(preds, gts):
        pb, ps, tp, mt = su.match_image(b, s, g)
        out.append(dict(boxes=pb, scores=ps, tp=tp, matched=mt, n_gt=len(g)))
    return out


def test_csv_to_yolo_is_normalised_and_round_trips():
    yolo, n_out, n_inv = su.csv_boxes_to_yolo([[100, 200, 300, 400]], 1000, 500)
    assert np.allclose(yolo, [[0.2, 0.6, 0.2, 0.4]])
    assert (n_out, n_inv) == (0, 0)
    assert np.allclose(su.yolo_to_xyxy(yolo, 1000, 500), [[100, 200, 300, 400]])


def test_outside_boxes_are_clipped_and_empty_boxes_dropped():
    boxes = [[-10, 0, 50, 50], [10, 10, 10.2, 10.2], [90, 90, 120, 120]]
    yolo, n_out, n_inv = su.csv_boxes_to_yolo(boxes, 100, 100)
    assert n_out == 2 and n_inv == 1 and len(yolo) == 2
    assert yolo.min() >= 0 and yolo.max() <= 1


def test_perfect_detection_gives_map_one_and_zero_count_error():
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float)
    recs = _records([(gt, np.array([0.9, 0.8]))], [gt])
    s = su.detection_summary(recs)
    assert abs(s["mAP50"] - 1) < 1e-9 and abs(s["mAP50_95"] - 1) < 1e-9
    m = su.metrics_at_conf(recs, 0.5)
    assert m["count_MAE"] == 0 and m["precision"] == 1 and m["recall"] == 1


def test_count_mae_precision_recall_and_f1():
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float)
    pred = np.array([[0, 0, 10, 10], [100, 100, 120, 120], [200, 200, 220, 220]], float)
    recs = _records([(pred, np.array([0.9, 0.8, 0.7]))], [gt])
    m = su.metrics_at_conf(recs, 0.5)
    assert abs(m["precision"] - 1 / 3) < 1e-9 and abs(m["recall"] - 0.5) < 1e-9
    assert abs(m["f1"] - 2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"])) < 1e-9
    assert m["count_MAE"] == 1 and m["bias"] == 1


def test_confidence_filter_matches_rerunning_at_that_confidence():
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float)
    pred = np.array([[0, 0, 10, 10], [21, 21, 40, 40]], float)
    recs = _records([(pred, np.array([0.9, 0.3]))], [gt])
    assert su.metrics_at_conf(recs, 0.5)["recall"] == 0.5
    assert su.metrics_at_conf(recs, 0.2)["recall"] == 1.0


def test_best_conf_on_val_picks_lowest_count_error():
    gt = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(4)], float)
    pred = np.concatenate([gt, np.array([[500, 500, 510, 510]] * 3, float)])
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.2, 0.2, 0.2])
    recs = _records([(pred, scores)], [gt])
    assert su.best_conf_on_val(recs, [0.1, 0.5]) == 0.5


def test_tiles_cover_every_pixel():
    for w, h in [(1280, 960), (700, 500), (640, 640), (1280, 1280), (300, 200)]:
        mask = np.zeros((h, w), bool)
        for x0, y0, x1, y1 in su.make_tiles(w, h, 640, 0.25):
            assert x1 - x0 <= 640 and y1 - y0 <= 640
            mask[y0:y1, x0:x1] = True
        assert mask.all()


def test_clip_boxes_to_tile_keeps_mostly_inside_boxes_only():
    boxes = [[10, 10, 50, 50], [630, 10, 700, 50], [900, 900, 950, 950]]
    local, keep = su.clip_boxes_to_tile(boxes, (0, 0, 640, 640))
    assert list(keep) == [0] and np.allclose(local, [[10, 10, 50, 50]])


def test_dhash_hamming_distance():
    rng = np.random.RandomState(0)
    a = rng.rand(8, 9)
    h1, h2 = su.dhash_bits(a), su.dhash_bits(a[:, ::-1])
    d = su.hamming_matrix(h1[None], np.stack([h1, h2]))
    assert d[0, 0] == 0 and d[0, 1] > 0


def test_categorize_gt_priority():
    img = np.full((200, 200, 3), 120.0)
    img[100:140, 100:140] = 30  # dark patch
    boxes = np.array([[0, 0, 10, 10], [100, 100, 140, 140], [20, 20, 60, 60]], float)
    cats = su.categorize_gt(boxes, [0, 1, 2], img, net_scale=0.5)
    assert cats == ["small", "dark", "other"]


def test_seed_is_reproducible():
    su.set_seed(42)
    a = np.random.rand(3)
    su.set_seed(42)
    assert np.allclose(a, np.random.rand(3))


def test_density_bucket():
    assert su.density_bucket(50) == "0-99" and su.density_bucket(250) == "200+"
