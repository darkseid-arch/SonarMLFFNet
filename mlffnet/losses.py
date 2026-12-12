"""Stable positive-count-normalized focal classification and decoded-box GIoU."""
import torch
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss


def binary_focal(logits, target, alpha=.25, gamma=2.):
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    probability = logits.float().sigmoid()
    pt = torch.where(target > .5, probability, 1 - probability)
    balance = torch.where(target > .5, alpha, 1 - alpha)
    return (balance * (1 - pt).pow(gamma) * loss).sum()


def multiclass_focal(logits, target, alpha=.25, gamma=2.):
    if target.numel() == 0:
        return logits.float().sum() * 0
    log_pt = F.log_softmax(logits.float(), -1).gather(1, target[:, None]).squeeze(1)
    balance = torch.where(target > 0, alpha, 1 - alpha)
    return (-balance * (1 - log_pt.exp()).pow(gamma) * log_pt).sum()


def giou_sum(predicted, target):
    if predicted.numel() == 0:
        return predicted.float().sum() * 0
    return generalized_box_iou_loss(predicted.float(), target.float(), reduction="sum", eps=1e-7)
