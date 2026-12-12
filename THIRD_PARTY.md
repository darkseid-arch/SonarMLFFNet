# Attribution and separate rights

Companion code/documentation is covered by MIT except retained third-party material.

The detector adapter follows torchvision 0.21 proposal/RoI integration control flow. Its BSD-3-Clause notice is retained in [third_party/torchvision_LICENSE](third_party/torchvision_LICENSE). Inspected sources:

- [RegionProposalNetwork](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/detection/rpn.py)
- [RoIHeads](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/detection/roi_heads.py)
- [GeneralizedRCNN](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/detection/generalized_rcnn.py)

PyTorch, torchvision, NumPy, Pillow and pycocotools are external dependencies under their own licenses; their distributions are not vendored. The [official pycocotools package](https://pypi.org/project/pycocotools/2.0.8/) supplies COCO evaluation.

Imagery: Wang, Guo, Zeng, Zhang and Wang, "MLFFNet: Multilevel Feature Fusion Network for Object Detection in Sonar Images," IEEE TGRS 60, 5119119 (2022), [DOI 10.1109/TGRS.2022.3214748](https://doi.org/10.1109/TGRS.2022.3214748). Figure 15(a)/10 excerpts appear in real_imagery, preview, payload and HTML. Their IEEE/article and original-data rights remain separate, excluded from code MIT. The article permits personal use but states republication/redistribution requires permission. Provenance does not grant a new open-data license.

Raw datasets, full paper PDF, trained weights, API credentials and external runtimes are not included.
