# Counting the Shelf (AI-CV-B1)
Rakesh (S012). Level: **Advanced**. Folder: `AI-CV-B1_S012_Rakesh`. Seed: 42 (python, numpy, torch, Ultralytics, DataLoader workers).

## How to run
Open `notebooks/shelf_detection.ipynb` in Kaggle with a T4 GPU and Internet on, edit `STUDENT_CODE` in the first code cell, then Run All (about 1.5 to 2 hours; `QUICK_RUN = True` gives a short smoke test).
The notebook downloads SKU-110K, writes `src/` and `tests/`, runs the unit tests, trains every model, evaluates, and writes every file below.

## Where to find each deliverable
| Deliverable | Level | Location |
|---|---|---|
| Training and evaluation notebook | Core | notebooks/shelf_detection.ipynb |
| Source code and unit tests | Core | src/shelf_utils.py, tests/test_shelf_utils.py (log: outputs/pytest_log.txt) |
| Metrics report, tiling, Faster R-CNN, segmentation note | Core / Advanced | report.pdf |
| Annotation check (5 images) | Core | outputs/annotation_check.png |
| Data quality log, subset list | Core | outputs/data_quality_log.csv, outputs/subset_manifest.csv |
| Six test demo images with counts | Core | outputs/demo.png |
| Experiment table with speed (images/s) | Standard | outputs/experiment_table.csv |
| Confidence table | Standard | outputs/confidence_table.csv, outputs/conf_sweep.png |
| Error gallery and category table | Standard | outputs/errors_*.png, outputs/worst_cases.png, outputs/error_categories.csv |
| Faster R-CNN comparison | Advanced | experiment_table.csv (row faster_rcnn_r50), report.pdf |
| Tiling and small-item recall | Advanced | outputs/tiling_table.csv |
| Segmentation note | Advanced | report.pdf |
| Proof of metrics | Core | outputs/pr_curve.png, count_scatter.png, map_crosscheck.csv, training/ |

## Results (test split, 120 images)
| model                   | conf_chosen_on_val   | test_mAP50   | test_mAP50_95   | test_precision   | test_recall   |   test_count_MAE | img_per_s   |
|:------------------------|:---------------------|:-------------|:----------------|:-----------------|:--------------|-----------------:|:------------|
| yolov8n_640             | 0.3                  | 0.866        | 0.502           | 0.828            | 0.815         |           18.05  | 106.307     |
| yolov8n_960             | 0.35                 | 0.9          | 0.546           | 0.877            | 0.831         |           18.042 | 64.329      |
| yolov8s_640             | 0.35                 | 0.888        | 0.537           | 0.857            | 0.837         |           16.892 | 68.411      |
| yolov8n_640_tile_infer  | 0.45                 | 0.766        | 0.414           | 0.751            | 0.753         |           26.9   | 25.034      |
| yolov8n_640_tiletrained | 0.5                  | 0.861        | 0.504           | 0.823            | 0.81          |           22.617 | 24.619      |
| faster_rcnn_r50         | 0.45                 | 0.875        | 0.503           | 0.855            | 0.846         |           11.3   | 9.215       |
| naive_mean_count        | -                    | -            | -               | -                | -             |           23.22  | -           |

## Recommendation
Use yolov8n_960 at confidence 0.35 (chosen on validation by the business metric, count MAE, and speed). On the held-out test set it gives mAP@0.5 0.900, mAP@0.5:0.95 0.546, precision 0.877, recall 0.831 and count MAE 18.0 against 23.2 for the naive baseline, at 64.3 images/s on a Tesla T4. The average test image holds 141 products, so the count error is about 13%. Use it to assist auditors, with human checks on dense, small-item or poorly lit shelves; it is not accurate enough to replace manual audits.
