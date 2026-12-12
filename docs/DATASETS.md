# Dataset protocol and annotation format

The article describes DL-Dataset (5615 images: 4492 train / 1123 test) and QD-Dataset (3185 images: 2548 train / 637 test). DL has cube, sphere, cylinder, human body, tires, circle cage, square cage and metal bucket. QD has one foreground category and multiple object instances per image.

The code does not include raw datasets, recovered original split lists or trained checkpoints. The paper's public repository address is https://github.com/darkseid-arch/SonarMLFFNet; a public request returned HTTP 404 during preparation on 2026-12-12, so historical files and download availability were not established. Obtain the authorized release from its owner. Do not recreate an "official" split from image counts or publication examples.

Use standard COCO detection JSON:

~~~json
{
  "images": [{"id": 101, "file_name": "scene01/frame001.png", "width": 640, "height": 480, "group_id": "scene01"}],
  "categories": [{"id": 7, "name": "object"}],
  "annotations": [{"id": 1, "image_id": 101, "category_id": 7, "bbox": [30, 40, 70, 60], "area": 4200, "iscrowd": 0}]
}
~~~

COCO bbox is zero-based [x,y,width,height] in original image pixels. Internal tensors use continuous [x1,y1,x2,y2], with x2/y2 as the outer edge. IDs and category names must be unique; category names must match the configured list. The loader checks all paths, dimensions, labels, finite/nondegenerate/in-bounds boxes, duplicated paths and references. Decoded dimensions are checked when the image is loaded.

Images must be 8-bit RGB or grayscale, with grayscale replicated to RGB. Other sensor value ranges/modes require an explicit documented conversion. There is no automatic clipping of 16-bit measurements or arbitrary min-max normalization.

Empty images remain in the image list with zero annotations. Missing VOC XML is not assumed negative; the converter needs --allow-unannotated-negatives for such a release. VOC difficult, COCO crowd and ignore flags are rejected rather than treated as fully supervised background; supporting them needs a separate annotation/evaluation policy.

Every image should carry a stable group_id or scene_id for its original acquisition, scene, video sequence or parent image before patching. Without either, the filename stem is used. Set real groups before splitting; filename fallback cannot detect different filenames from the same scene. Train/val/test paths and groups must be disjoint. Existing official splits are never silently changed to resolve leakage.

prepare_data.py holdout uses only training groups for validation, seed 42 and a chosen 10% group fraction. Unequal group sizes mean the image fraction need not equal 10%. Official test membership is retained. Configure independent split image roots where needed; generated holdout files keep the original training filenames.

DL preprocessing applies per-channel equalization; QD applies chosen Gaussian radius 1.0 then equalization. Linear interpolation occurs in the detector's bilinear transform. Exact Gaussian kernel, interpolation scale, scaling distribution, channel-change rule and inversion convention are unspecified in the article. Profiles choose shorter-side jitter 448/512/576, max side 768, horizontal flip probability 0.5 and QD channel permutation probability 0.5. Disable duplicate preprocessing on an already enhanced release. Transforms preserve box alignment.

Evaluation uses original-coordinate GT and restored boxes, class-aware one-to-one matching and official COCO AP/AR. Display confidence and fixed P/R/F1 thresholds do not truncate AP input beyond the reported detector score floor/NMS/detection cap. Classes without GT are excluded by standard COCO aggregation and receive null per-class AP.
