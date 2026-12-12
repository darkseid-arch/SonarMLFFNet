# MLFFNet

PyTorch code accompanying **MLFFNet: Multilevel Feature Fusion Network for Object Detection in Sonar Images**.

Zhen Wang, Jianxin Guo, Leya Zeng, Chuanlei Zhang and Buhong Wang. *IEEE Transactions on Geoscience and Remote Sensing*, volume 60, article 5119119, pp. 1-19, 2022. [Paper DOI](https://doi.org/10.1109/TGRS.2022.3214748).

The detector includes **MS-Conv**, **ML-FEM**, **ML-FFM**, **N-CAM**, **MS-FPN** and **FA**, followed by classification, box regression and NMS. The package provides true multiscale RoI max pooling, geometry-aware proposal association, focal classification and decoded-box GIoU losses, COCO data loading, GPU training, epoch checkpoint resume, evaluation and original-size box export.

The supplied article describes a Keras implementation. This release is a PyTorch implementation prepared from the article; unspecified parameters and diagram/equation ambiguities are documented in [IMPLEMENTATION.md](docs/IMPLEMENTATION.md). Historical source, original split lists, full datasets and trained weights are not bundled. No paper scores, FPS or GPU memory measurements are claimed.

## Real sonar imagery demo

Open [demo.html](demo.html) locally after downloading. It embeds real publication imagery: the clean QD original-image panel from **Figure 15(a)** and the DL example from **Figure 10**, whose existing red publication boxes remain visible. Those red boxes are part of the source image, not predictions from this code or reconstructed raw annotations.

The model-output panel is empty until a matching actual detections.json is imported. The offline viewer supports example selection, your input/output, confidence filtering and comparison export. It runs no model and computes no benchmark score. See [DEMO.md](DEMO.md) and [image provenance](assets/real_imagery/README.md).

![Real sonar publication examples](assets/demo_preview.png)

## Install on the training machine

Use Python 3.11. The reviewed adapter API is pinned to **torch 2.6.0 / torchvision 0.21.0**, with **pycocotools 2.0.8** for official COCO bbox metrics. Install the CUDA-matched torch/torchvision pair together. An example from the [official version instructions](https://pytorch.org/get-started/previous-versions/) is:

~~~bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-gpu.txt
python gpu.py doctor
~~~

Choose a wheel supported by your GPU and driver; CUDA 12.6 is an example, not a hardware compatibility guarantee. Torchvision's compiled RoI-pool and NMS operators are required. No custom CUDA extension or automatic pretrained-weight download is used. Installation and model execution were not performed during preparation. See [GPU.md](GPU.md).

## Prepare authorized data

The article reports:

| Dataset | Foreground classes | Training / test |
|---|---:|---:|
| DL-Dataset | 8 | 4492 / 1123 |
| QD-Dataset | 1 | 2548 / 637 |

Preserve official train/test membership and image coordinates. The figure excerpts are not training data. Configure exact category names, image roots and COCO annotation paths. Empty images have no annotations and are retained as negatives.

~~~text
data/dl/
  images/             Authorized images; COCO file_name is relative to this root
  train_all.json      Original training membership
  test_all.json       Original test membership
~~~

If your annotations are Pascal VOC XML:

~~~bash
python prepare_data.py voc --images /data/DL/train/images --xml /data/DL/train/xml --config gpu_config.json --output data/dl/train_all.json
python prepare_data.py voc --images /data/DL/test/images --xml /data/DL/test/xml --config gpu_config.json --output data/dl/test_all.json
~~~

These conversion commands do not move images. Edit each split's images root in the configuration to its actual folder, or arrange both splits under a common root with correct relative file_name paths. VOC defaults to 1-based inclusive input boxes, converted to 0-based continuous xyxy. Use --zero-based only for a release already using that convention.

For the optional convenient holdout protocol:

~~~bash
python prepare_data.py holdout --train data/dl/train_all.json --test data/dl/test_all.json --output data/dl --val-fraction .1
~~~

This reserves validation **only from original training scene groups** and preserves test membership. Add source group_id metadata or --group-regex before splitting patches/video frames. The loader rejects image-path and group overlap. The holdout changes the effective training count; it is separate from the full-count profiles. [Dataset instructions](docs/DATASETS.md).

## GPU training

The default profile uses batch 2/workers 0, 100 epochs and a validation holdout. It starts from random weights unless a matching checkpoint is explicitly supplied:

~~~bash
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
~~~

Default architecture widths are unchanged by the small batch setting. GPU memory use is unmeasured. --dry-run prints the command without importing PyTorch, probing CUDA or reading data.

The article describes three stages. The optional entries support them explicitly:

~~~bash
# 1. Custom ImageFolder classification pretraining (no downloaded weights).
python pretrain.py --config configs/dl_full.json --train /data/ImageNet/train --output artifacts/dl_pretrain --device cuda:0

# 2. Freeze the feature extractor/pyramid and train the proposal and RoI heads.
python run.py train --config configs/dl_heads.json --backbone-weights artifacts/dl_pretrain/last.pt --device cuda:0

# 3. Reset the optimizer/schedule and fine-tune all detector parameters.
python run.py train --config configs/dl_full.json --initialize-from artifacts/dl_heads/best.pt --device cuda:0
~~~

Stage 2 uses the separate training holdout and a chosen 10-epoch duration because the article does not specify its duration or freezing policy. --initialize-from loads model weights for a new phase; --resume restores the same phase, optimizer, scheduler, precision/scaler, epoch and RNG state. --backbone-weights accepts only the matching custom pretraining checkpoint, not arbitrary ResNet/YOLO weights.

Full-count DL/QD profiles use batch 32, Adam, lr 1e-4, weight decay 0.005 and x0.1 decay every 3000 **epochs**. The article calls a full training traversal an "iteration" and gives 10000 iterations; those profiles follow that literal epoch interpretation. This very long schedule is not silently converted into 10000 mini-batch updates. The convenient 100-epoch profile and 30-epoch decay are separate choices. See [training and implementation notes](docs/IMPLEMENTATION.md).

With holdout selection, best.pt maximizes validation **COCO AP@[.50:.95]**. Full-count profiles use no validation selection; evaluate last.pt at the predetermined final epoch. The test split is never used to choose a checkpoint. Checkpoints include strict architecture/class-order/data/split/schedule checks and Python/NumPy/PyTorch/CUDA/DataLoader RNG state. Resume is at epoch boundaries; distributed and mid-batch resume are not implemented.

## Evaluate and predict

~~~bash
python gpu.py validate
python run.py evaluate --checkpoint artifacts/dl_full/last.pt --annotations data/dl/test_all.json --images /data/DL/images --output artifacts/dl_test.json --device cuda:0
python gpu.py predict
python run.py predict --checkpoint artifacts/gpu/best.pt --image /data/sonar.png --output artifacts/prediction --device cuda:0
~~~

Evaluation uses official pycocotools COCO bbox AP/AR, per-class AP, AP50 precision-recall curves, and a separate class-aware P/R/F1 at confidence 0.5 and IoU 0.5. Every image, including negative images, enters evaluation. AP is calculated from retained low-score predictions, not from the display's confidence filter. Undefined COCO strata remain -1; a class absent from GT has null per-class AP.

Prediction returns boxes in the original image dimensions after detector resizing/restoration. It exports input.png (actual preprocessed input), detections.json and an overlay.png displayed at confidence 0.5. External JSON labels are **0..K-1 foreground IDs**; internal torchvision labels are **1..K**, with zero reserved for background. No dense segmentation mask is produced.

~~~bash
python tools/embed_prediction.py --image artifacts/prediction/input.png --detections artifacts/prediction/detections.json --output artifacts/prediction/demo.html
~~~

## Layout and validation

~~~text
mlffnet/      Feature modules, two-stage detector, data, losses, metrics and inference
configs/      DL/QD full-count, head-transfer and validation-holdout profiles
docs/         Article mapping, training choices and dataset protocol
assets/       Real sonar publication examples and provenance
tools/        Static checks, opt-in target-machine checks and viewer export
gpu.py        doctor / train / validate / predict
run.py        Native detection entries
pretrain.py   Custom feature classification pretraining
demo.html     Standalone real-imagery viewer
~~~

Source checks and artifact hashes are supplied. No model import, forward/backward, DataLoader iteration, CUDA probe, training or inference was run locally, in accordance with the owner's instruction. Numerical correctness, installation compatibility, convergence and benchmark reproduction require target-machine validation. See [VALIDATION.md](VALIDATION.md) and [tools/check_runtime.py](tools/check_runtime.py).

Code: [MIT](LICENSE), subject to the retained [torchvision adapter license](third_party/torchvision_LICENSE). Publication imagery is excluded from the code license; see [THIRD_PARTY.md](THIRD_PARTY.md).
