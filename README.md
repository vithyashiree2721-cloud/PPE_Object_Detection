# Construction Site PPE Detection

Object detection for construction site safety. The system finds workers, their protective
equipment (hardhat, mask, safety vest), missing equipment, cones, machinery and vehicles in
images, camera photos and short videos, and shows the results in a Streamlit dashboard.

IMJ41203 Artificial Intelligence, Assignment 2.

**Live dashboard:** https://ppeobjectdetection-aiassignment.streamlit.app/

## Files

| File | Purpose |
|---|---|
| `data.yaml` | Dataset paths and the 10 class names |
| `01_train_yolo.py` | Trains YOLOv8n, YOLOv8s and YOLO11s with identical settings |
| `02_test_yolo.py` | Evaluates the three models on the validation or test split |
| `03_dashboard.py` | Streamlit dashboard for images, camera photos and short videos, with detection time and image, CSV and PDF downloads |
| `04_check_splits.py` | Checks whether the same source photo appears in more than one split |
| `best.pt` | Trained weights of the selected model (YOLOv8s, 21.5 MB) |
| `models/` | Trained weights of the other two models: `yolov8n_ppe.pt` and `yolo11s_ppe.pt` |
| `results/` | Validation and test results, results by class, and training history and curves for all three models |
| `requirements.txt` | Python packages |
| `packages.txt` | Linux packages needed by Streamlit Community Cloud |

## Dataset

[Construction Site Safety Image Dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)
on Kaggle, exported from
[Roboflow Universe](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
under CC BY 4.0. It has 2,801 labelled images at 640x640: 2,605 train, 114 validation and 82 test.

The dataset is not stored in this repository. To download it:

```python
import kagglehub
print(kagglehub.dataset_download("snehilsanyal/construction-site-safety-image-dataset-roboflow"))
```

The labels are in YOLO format: one text file for each image, with one line for each box
(`class x_center y_center width height`, all scaled to between 0 and 1).

Then set `path` in `data.yaml` to the `css-data` folder inside the printed location.

## Run it

```text
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

python 04_check_splits.py --root css-data   # use your own path to css-data
python 01_train_yolo.py               # needs a GPU, about 1.7 hours on a Tesla T4
python 02_test_yolo.py --split val    # used to choose the model
python 02_test_yolo.py --split test   # final result
streamlit run 03_dashboard.py         # uses best.pt
```

To run only the dashboard, skip the check, training and testing steps.

`02_test_yolo.py` uses the weights in `runs/` if you trained the models yourself. Otherwise it
uses `best.pt` and the files in `models/`.

## Results

Training: COCO-pretrained weights, 50 epochs, image size 640, batch 16, seed 0, Tesla T4.

Validation split (114 images), used for model selection:

| Model | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | 0.893 | 0.713 | 0.793 | 0.786 | 0.476 |
| **YOLOv8s** | 0.905 | **0.790** | **0.844** | **0.838** | 0.548 |
| YOLO11s | **0.923** | 0.760 | 0.834 | 0.831 | **0.550** |

Test split (82 images), final result:

| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | Size | Inference (T4) |
|---|---|---|---|---|---|---|---|
| YOLOv8n | 0.860 | 0.657 | 0.745 | 0.730 | 0.429 | 6.2 MB | 6.3 ms |
| **YOLOv8s** | **0.921** | 0.733 | **0.816** | **0.792** | **0.501** | 21.5 MB | 9.7 ms |
| YOLO11s | 0.907 | **0.735** | 0.812 | 0.788 | 0.495 | 18.3 MB | 9.5 ms |

YOLOv8s was selected because it had the highest validation recall overall and on all three
missing-equipment classes. YOLO11s is a very close second.

F1 is calculated from mean precision and recall. Validation inference took 2.3, 6.5 and 6.2 ms.

![Training curves of the three models](results/training_curves.png)

## Limitations

- Test recall for `NO-Hardhat` is 0.568, so about 4 in 10 missing hardhats are not detected.
- The dashboard reports detected objects. It does not match equipment to individual workers.
- Uploaded video is processed every third frame. The camera
  input takes single photos. Neither is a live video feed.

## Versions

Training used Python 3.13.18, ultralytics 8.4.244 and torch 2.14.1 (CUDA 13.0).
Test evaluation used ultralytics 8.4.246. The dashboard was developed on Python 3.12.10.

## Acknowledgements

Dataset by Roboflow Universe Projects, shared on Kaggle by Snehil Sanyal (CC BY 4.0).
Models by [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
