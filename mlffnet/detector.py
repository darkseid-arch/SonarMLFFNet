"""Two-stage detector using torchvision 0.21 proposal/matching/NMS primitives.

Adapter control flow is based on torchvision's BSD-3-Clause RPN/RoIHeads.
See THIRD_PARTY.md and third_party/torchvision_LICENSE.
"""
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import TwoMLPHead, FastRCNNPredictor
from torchvision.models.detection.generalized_rcnn import GeneralizedRCNN
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import RegionProposalNetwork, RPNHead, concat_box_prediction_layers
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import roi_pool
from .losses import binary_focal, multiclass_focal, giou_sum
from .modules import FeatureBackbone, FeatureAssociation


@dataclass
class ModelConfig:
    num_classes: int = 8  # Foreground classes; internal zero is background.
    widths: tuple = (64, 128, 256, 384, 512)
    pyramid_channels: int = 128
    ms_kernels: tuple = (3, 5, 7, 9)
    ncam_kernel: int = 3
    roi_dimension: int = 512
    relation_heads: int = 8
    relation_key_dimension: int = 64
    pool_size: int = 7
    min_size: int = 512
    max_size: int = 768
    train_sizes: tuple = (448, 512, 576)
    anchor_sizes: tuple = (32, 64, 128, 256, 256)
    anchor_ratios: tuple = (.5, 1., 2.)
    rpn_pre_nms: int = 2000
    rpn_train_proposals: int = 512
    rpn_test_proposals: int = 256
    rpn_batch_size: int = 256
    roi_batch_size: int = 128
    detections_per_image: int = 100
    score_threshold: float = .001
    nms_threshold: float = .5
    focal_alpha: float = .25
    focal_gamma: float = 2.
    localization_weight: float = 1.

    def validate(self):
        if not self.ms_kernels or len(set(self.ms_kernels)) != len(self.ms_kernels) or any(k < 1 or k % 2 != 1 for k in self.ms_kernels) or tuple(sorted(self.ms_kernels)) != tuple(self.ms_kernels):
            raise ValueError("MS-Conv kernels must be increasing positive odd integers")
        if self.num_classes < 1 or len(self.widths) != 5 or any(w < 16 or w % (2 * len(self.ms_kernels)) for w in self.widths):
            raise ValueError("Use positive foreground classes and five compatible stage widths")
        if self.pyramid_channels < 8 or self.roi_dimension < 8 or self.relation_heads < 1 or self.roi_dimension % self.relation_heads:
            raise ValueError("Invalid feature widths/relation heads")
        if len(self.anchor_sizes) != 5 or min(self.anchor_sizes) <= 0 or not self.anchor_ratios or min(self.anchor_ratios) <= 0:
            raise ValueError("Five anchor levels and positive aspect ratios are required")
        if self.min_size < 64 or self.max_size < self.min_size or not self.train_sizes or min(self.train_sizes) < 64 or max(self.train_sizes) > self.max_size:
            raise ValueError("Invalid image transform sizes")
        if min(self.rpn_pre_nms, self.rpn_train_proposals, self.rpn_test_proposals, self.rpn_batch_size,
               self.roi_batch_size, self.detections_per_image, self.pool_size, self.relation_key_dimension) < 1:
            raise ValueError("Proposal, pooling and head counts must be positive")
        if not 0 < self.focal_alpha < 1 or self.focal_gamma < 0 or self.localization_weight < 0:
            raise ValueError("Invalid cascade loss settings")
        if not 0 <= self.score_threshold <= 1 or not 0 < self.nms_threshold <= 1:
            raise ValueError("Invalid detection thresholds")


class MultiscaleRoIPool(nn.Module):
    """True quantized max RoI pooling (not RoIAlign), C2-C6 at strides 4..64."""
    def __init__(self, output_size=7):
        super().__init__()
        self.output_size = output_size

    def forward(self, features, boxes, image_shapes):
        del image_shapes  # Boxes already use transformed-image coordinates.
        first = next(iter(features.values()))
        count = sum(len(box) for box in boxes)
        output = first.float().new_zeros((count, first.shape[1], self.output_size, self.output_size))
        if not count:
            return output
        rois = torch.cat([torch.cat((box.new_full((len(box), 1), i), box), 1) for i, box in enumerate(boxes)])
        sizes = (rois[:, 3:] - rois[:, 1:3]).clamp_min(1e-6)
        levels = (4 + torch.log2(sizes.prod(1).sqrt() / 224 + 1e-8)).floor().clamp(2, 6).long() - 2
        with torch.autocast(device_type=first.device.type, enabled=False):
            for level, feature in enumerate(features.values()):
                indices = torch.where(levels == level)[0]
                if indices.numel():
                    pooled = roi_pool(feature.float(), rois[indices].float(), self.output_size,
                                      spatial_scale=1. / (4 * 2**level))
                    output = output.index_copy(0, indices, pooled)
        return output


class PaperRPN(RegionProposalNetwork):
    def __init__(self, config, anchor_generator):
        super().__init__(anchor_generator, RPNHead(config.pyramid_channels, 3), .7, .3,
                         config.rpn_batch_size, .5,
                         {"training": config.rpn_pre_nms, "testing": config.rpn_pre_nms},
                         {"training": config.rpn_train_proposals, "testing": config.rpn_test_proposals},
                         .7, score_thresh=0.)
        self.config = config

    def forward(self, images, features, targets=None):
        maps = list(features.values())
        objectness, delta = self.head(maps)
        anchors = self.anchor_generator(images, maps)
        counts = [x.shape[1] * x.shape[2] * x.shape[3] for x in objectness]
        objectness, delta = concat_box_prediction_layers(objectness, delta)
        # Matching, coordinates, losses and NMS stay FP32 under AMP.
        with torch.autocast(device_type=delta.device.type, enabled=False):
            objectness, delta = objectness.float(), delta.float()
            proposals = self.box_coder.decode(delta.detach(), anchors).reshape(len(anchors), -1, 4)
            boxes, _ = self.filter_proposals(proposals, objectness, images.image_sizes, counts)
            losses = {}
            if self.training:
                if targets is None:
                    raise ValueError("Training requires targets")
                labels, matched = self.assign_targets_to_anchors(anchors, targets)
                positives, negatives = self.fg_bg_sampler(labels)
                pos = torch.where(torch.cat(positives))[0]
                selected = torch.where(torch.cat(positives) | torch.cat(negatives))[0]
                normalizer = max(1, pos.numel())
                cls = binary_focal(objectness.flatten()[selected], torch.cat(labels)[selected],
                                   self.config.focal_alpha, self.config.focal_gamma) / normalizer
                all_anchors = torch.cat(anchors).float()
                decoded = self.box_coder.decode_single(delta[pos], all_anchors[pos])
                regression = giou_sum(decoded, torch.cat(matched)[pos]) / normalizer
                losses = {"loss_objectness": cls,
                          "loss_rpn_box_reg": self.config.localization_weight * regression}
        return boxes, losses


class PaperRoIHeads(RoIHeads):
    def __init__(self, config):
        super().__init__(MultiscaleRoIPool(config.pool_size),
                         TwoMLPHead(config.pyramid_channels * config.pool_size**2, config.roi_dimension),
                         FastRCNNPredictor(config.roi_dimension, config.num_classes + 1),
                         .5, .5, config.roi_batch_size, .25, (10., 10., 5., 5.),
                         config.score_threshold, config.nms_threshold, config.detections_per_image)
        self.config = config
        self.association = FeatureAssociation(config.roi_dimension, config.relation_heads, config.relation_key_dimension)

    def forward(self, features, proposals, image_shapes, targets=None):
        if self.training:
            proposals, _, labels, regression_targets = self.select_training_samples(proposals, targets)
        features = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        chunks = features.split([len(boxes) for boxes in proposals])
        features = torch.cat([self.association(chunk, box) for chunk, box in zip(chunks, proposals)])
        class_logits, regression = self.box_predictor(features)
        with torch.autocast(device_type=class_logits.device.type, enabled=False):
            class_logits, regression = class_logits.float(), regression.float()
            if not self.training:
                boxes, scores, labels = self.postprocess_detections(class_logits, regression, proposals, image_shapes)
                return [{"boxes": b, "scores": s, "labels": l} for b, s, l in zip(boxes, scores, labels)], {}
            labels = torch.cat(labels)
            positive = torch.where(labels > 0)[0]
            normalizer = max(1, positive.numel())
            classification = multiclass_focal(class_logits, labels, self.config.focal_alpha,
                                              self.config.focal_gamma) / normalizer
            coordinates = torch.cat(proposals).float()
            decoded_target = self.box_coder.decode_single(torch.cat(regression_targets)[positive], coordinates[positive])
            offsets = regression.reshape(-1, self.config.num_classes + 1, 4)[positive, labels[positive]]
            decoded = self.box_coder.decode_single(offsets, coordinates[positive])
            regression_loss = giou_sum(decoded, decoded_target) / normalizer
            return [], {"loss_classifier": classification,
                        "loss_box_reg": self.config.localization_weight * regression_loss}


class MLFFNet(GeneralizedRCNN):
    def __init__(self, config=None):
        config = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        config.validate()
        anchors = AnchorGenerator(tuple((size,) for size in config.anchor_sizes),
                                  (tuple(config.anchor_ratios),) * 5)
        # Three anchor ratios are part of this adapter's head configuration.
        if len(config.anchor_ratios) != 3:
            raise ValueError("This RPN head requires the paper's three aspect ratios")
        transform = GeneralizedRCNNTransform(tuple(config.train_sizes), config.max_size,
                                             [0., 0., 0.], [1., 1., 1.], size_divisible=64)
        super().__init__(FeatureBackbone(config), PaperRPN(config, anchors), PaperRoIHeads(config), transform)
        self.config = config
        self.freeze_backbone = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images, targets=None):
        # Inference has a deterministic configured shorter side; training may jitter.
        if not self.training:
            self.transform.min_size = (self.config.min_size,)
        else:
            self.transform.min_size = tuple(self.config.train_sizes)
        return super().forward(images, targets)
