"""MS-Conv, ML-FEM, ML-FFM, N-CAM and the bidirectional MS-FPN."""
from collections import OrderedDict
import math
import torch
from torch import nn
from torch.nn import functional as F


def align(x, reference):
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class Conv(nn.Sequential):
    def __init__(self, source, target, kernel=3, stride=1, dilation=1, groups=1):
        norm_groups = max(g for g in range(1, min(8, target // 2) + 1) if target % g == 0)
        super().__init__(
            nn.Conv2d(source, target, kernel, stride, kernel // 2 * dilation,
                      dilation=dilation, groups=groups, bias=False),
            nn.GroupNorm(norm_groups, target),
            nn.SiLU(inplace=False),
        )


class MultiscaleConvolution(nn.Module):
    """Figure 4: multiscale/product/sigmoid path plus a projected shortcut."""
    def __init__(self, channels, kernels=(3, 5, 7, 9)):
        super().__init__()
        hidden = channels // 2
        if hidden % len(kernels):
            raise ValueError("Stage width must be divisible by twice the branch count")
        branch = hidden // len(kernels)
        self.project = Conv(channels, hidden, 1)
        self.branches = nn.ModuleList()
        # Approximate Eq. 1's kernel-area ratios by legal channel-group divisors.
        for kernel in kernels:
            divisors = [g for g in range(1, min(hidden, branch) + 1)
                        if hidden % g == 0 and branch % g == 0]
            groups = min(divisors, key=lambda g: (abs(g - kernel**2 / kernels[0]**2), g))
            self.branches.append(Conv(hidden, branch, kernel, groups=groups))
        self.expand = Conv(hidden, channels, 1)
        self.other = nn.Sequential(Conv(channels, hidden, 1), Conv(hidden, channels))
        self.skip = Conv(channels, channels, 1)

    def forward(self, x):
        reduced = self.project(x)
        multi = self.expand(torch.cat([branch(reduced) for branch in self.branches], dim=1))
        return self.skip(x) + torch.sigmoid(multi * self.other(x))


class MultilevelFeatureExtraction(nn.Module):
    """Equations 4-6: rates 1,3,5,7 and broadcast global average pooling."""
    def __init__(self, channels, target):
        super().__init__()
        self.branches = nn.ModuleList([Conv(channels, target, dilation=r) for r in (1, 3, 5, 7)])
        self.global_project = nn.Conv2d(channels, target, 1)
        self.fuse = Conv(target * 5, target, 1)

    def forward(self, x):
        context = self.global_project(x.mean((-2, -1), keepdim=True))
        branches = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat(branches + [context.expand_as(branches[0])], dim=1))


class NeighborhoodChannelAttention(nn.Module):
    """Equations 13-16: 1-D local channel interaction, without a dense CxC matrix."""
    def __init__(self, kernel=3):
        super().__init__()
        if kernel < 1 or kernel % 2 != 1:
            raise ValueError("N-CAM kernel must be a positive odd integer")
        self.interaction = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        descriptor = x.mean((-2, -1)).unsqueeze(1)
        gate = self.interaction(descriptor).sigmoid().squeeze(1)[:, :, None, None]
        return x * gate


class MultilevelFeatureFusion(nn.Module):
    """Equations 7-12: three cross masks plus a global/low/high residual path."""
    def __init__(self, channels):
        super().__init__()
        self.low, self.high = Conv(channels, channels, 1), Conv(channels, channels, 1)
        self.global_mask = nn.Conv2d(channels, channels, 1)
        self.low_mask, self.high_mask = nn.Conv2d(channels, channels, 1), nn.Conv2d(channels, channels, 1)
        self.masked = nn.Sequential(Conv(3 * channels, channels, 1), Conv(channels, channels))
        self.direct = nn.Sequential(Conv(3 * channels, channels, 1), Conv(channels, channels))

    def forward(self, low, high, context):
        high = align(high, low)
        context = context.mean((-2, -1), keepdim=True).expand_as(low)
        low_value, high_value = self.low(low), self.high(high)
        mg = low_value * self.global_mask(context).sigmoid()
        ml = high_value * self.low_mask(low).sigmoid()
        mh = low_value * self.high_mask(high).sigmoid()
        return self.masked(torch.cat((mg, ml, mh), 1)) + self.direct(torch.cat((context, low, high), 1))


class MultiscaleFeaturePyramid(nn.Module):
    """Figure 8: top-down lateral sums followed by bottom-up sums."""
    def __init__(self, channels, levels=5):
        super().__init__()
        self.lateral = nn.ModuleList([Conv(channels, channels, 1) for _ in range(levels)])
        self.top = nn.ModuleList([Conv(channels, channels) for _ in range(levels)])
        self.down = nn.ModuleList([Conv(channels, channels, stride=2) for _ in range(levels - 1)])
        self.bottom = nn.ModuleList([Conv(channels, channels) for _ in range(levels)])

    def forward(self, features):
        top = [None] * len(features)
        for i in range(len(features) - 1, -1, -1):
            x = self.lateral[i](features[i])
            if i < len(features) - 1:
                x = x + align(top[i + 1], x)
            top[i] = self.top[i](x)
        result = [self.bottom[0](top[0])]
        for i in range(1, len(features)):
            result.append(self.bottom[i](top[i] + align(self.down[i - 1](result[-1]), top[i])))
        return result


class FeatureBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.out_channels = config.pyramid_channels
        self.stem = Conv(3, 32, stride=2)
        self.stages = nn.ModuleList()
        previous = 32
        for width in config.widths:
            self.stages.append(nn.Sequential(Conv(previous, width, stride=2),
                                            MultiscaleConvolution(width, config.ms_kernels)))
            previous = width
        self.extract = nn.ModuleList([MultilevelFeatureExtraction(w, self.out_channels) for w in config.widths])
        self.attend = nn.ModuleList([NeighborhoodChannelAttention(config.ncam_kernel) for _ in config.widths])
        self.fuse = nn.ModuleList([MultilevelFeatureFusion(self.out_channels) for _ in range(4)])
        self.pyramid = MultiscaleFeaturePyramid(self.out_channels)

    def forward(self, x):
        levels = []
        for stage, extract in zip(self.stages, self.extract):
            x = stage(x)
            levels.append(extract(x))
        refined = [None] * 5
        refined[4] = self.attend[4](levels[4])
        for i in range(3, -1, -1):
            refined[i] = self.attend[i](self.fuse[i](levels[i], refined[i + 1], levels[i + 1]))
        return OrderedDict((str(i), feature) for i, feature in enumerate(self.pyramid(refined)))


def relative_geometry(boxes):
    """Rows n=query, columns m=key; widths in denominators belong to key m."""
    boxes = boxes.float()
    wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1e-6)
    center = (boxes[:, 2:] + boxes[:, :2]) * 0.5
    distance = (center[:, None, :] - center[None, :, :]).abs() / wh[None, :, :]
    ratio = wh[:, None, :] / wh[None, :, :]
    # Both translations use abs: Eq. 21 omits it for y, which can be negative.
    return torch.cat((distance, ratio), -1).clamp_min(1e-6).log10()


class FeatureAssociation(nn.Module):
    """Equations 17-22; independent relation groups, confined to each image."""
    def __init__(self, dimension=512, heads=8, key_dimension=64):
        super().__init__()
        if dimension % heads:
            raise ValueError("FA feature dimension must be divisible by relation heads")
        self.heads, self.key_dimension = heads, key_dimension
        self.query = nn.Linear(dimension, heads * key_dimension, bias=False)
        self.key = nn.Linear(dimension, heads * key_dimension, bias=False)
        self.value = nn.Linear(dimension, dimension, bias=False)
        self.geometry = nn.Linear(64, heads)
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(8).float() / 8))

    def forward(self, features, boxes):
        n, dimension = features.shape
        if n == 0:
            return features
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = features.float()
            geometry = relative_geometry(boxes)
            phase = geometry[..., None] * self.frequencies
            embedding = torch.cat((phase.sin(), phase.cos()), -1).flatten(2)
            geometric_weight = F.relu(F.linear(embedding, self.geometry.weight.float(), self.geometry.bias.float()))
            q = F.linear(x, self.query.weight.float()).reshape(n, self.heads, self.key_dimension)
            k = F.linear(x, self.key.weight.float()).reshape(n, self.heads, self.key_dimension)
            appearance = torch.einsum("nhd,mhd->hnm", q, k) / math.sqrt(self.key_dimension)
            weights = (appearance + geometric_weight.permute(2, 0, 1).clamp_min(1e-6).log()).softmax(-1)
            value = F.linear(x, self.value.weight.float()).reshape(n, self.heads, dimension // self.heads)
            relation = torch.einsum("hnm,mhd->nhd", weights, value).reshape(n, dimension)
            return x + relation
