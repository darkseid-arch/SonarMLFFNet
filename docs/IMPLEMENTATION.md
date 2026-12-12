# Article mapping and implementation choices

Reference: Wang, Guo, Zeng, Zhang and Wang, IEEE TGRS 60, 5119119 (2022), DOI 10.1109/TGRS.2022.3214748. Method: Section III, Figures 2-9, Eqs. 1-29. Data/training: Section IV-A/C.

This PyTorch companion was prepared from the article, which describes Keras/CUDA. A public request to its stated SonarMLFFNet GitHub address returned HTTP 404 on 2026-12-12, so historical source was not recovered. Historical code identity, identical optimization and reproduced scores are not established.

| Module | Source | Mapping |
|---|---|---|
| MS-Conv | mlffnet/modules.py | Grouped kernels, product/sigmoid path, shortcut; Figs. 3/4 |
| ML-FEM | modules.py | Dilation 1/3/5/7 and broadcast GAP; Eqs. 4-6 |
| ML-FFM | modules.py | Cross masks and direct residual; Eqs. 7-12 |
| N-CAM | modules.py | GAP, local Conv1d and channel multiplication; Eqs. 13-16 |
| MS-FPN | modules.py | Top-down and bottom-up addition; Figure 8 |
| FA | modules.py, detector.py | Per-image appearance/geometry relations; Eqs. 17-22 |
| Objective | losses.py, detector.py | Positive-normalized focal and decoded GIoU; Eqs. 23-29 |
| Scaffold | detector.py | Torchvision matching, sampling, box coding, true RoI pooling and NMS |

## Feature extractor and dimensions

The article has no complete layer/channel table or exact stem/downsampling/normalization specification. The code uses a stride-2 3x3 RGB stem (32 channels), then five stride-2 stages with widths **64/128/256/384/512**. C2-C6 strides are **4/8/16/32/64**. Each stage has MS-Conv and ML-FEM projection to **128** common channels. ML-FFM runs deep-to-shallow; N-CAM calibrates all levels; MS-FPN produces five bidirectionally fused levels.

GroupNorm (at most eight groups, at least two channels/group), SiLU, same padding, learned 1x1 projections and bilinear alignment are choices. There is no stock ResNet/YOLO backbone. Initialization uses PyTorch module defaults because an article-specific initialization for this detector was not supplied.

MS-Conv uses **3/5/7/9** parallel kernels and equal branch widths, then projects back to stage width. Eq. 1's ideal group ratios are kernel-area ratios, which need not divide channel counts; the code chooses the closest legal divisor of branch input/output channels. Kernel set, channel split and rounding are choices. Figure 4 shows sigmoid of a product added to a 1x1 shortcut, whereas CSP prose describes fusion more loosely. The code follows the diagram: projected_skip + sigmoid(multiscale_path * other_conv_path). It does not claim guaranteed equal FLOPs to standard convolution or dynamically learned kernel sizes.

ML-FEM concatenates four 3x3 atrous outputs (1/3/5/7) and broadcast projected GAP, then uses 1x1 to recover common channels. Exact projection widths/restoration are unstated choices.

ML-FFM uses the finer input, aligned higher fused input and next-level ML-FEM output for GAP context. Three branches are low x global mask, high x low mask, low x high mask. Masks use 1x1/sigmoid. The concatenated masked path is transformed, a separate global/low/high concatenation is transformed, and outputs add. Eqs. 11-12 overload concatenation/convolution notation; Figure 6/prose resolve the two paths.

N-CAM uses shared Conv1d kernel **3**, rather than a dense CxC matrix. The article gives local interaction but no fixed k or adaptive-k rule; three is a choice.

## MS-FPN and detection

Figure 8 has five C2-C6 levels but text gives four anchor scales **32/64/128/256**. The code assigns **32/64/128/256/256** sides fine-to-coarse, repeating the largest rather than adding an unstated 512 scale. Ratios are **0.5/1/2 (height/width)** per level. Assignment and repeated scale resolve missing mapping, not a uniquely stated design.

Top-down uses 1x1 laterals, resized higher features and 3x3 transforms. Bottom-up adds stride-2 lower features and applies 3x3 transforms. No unstated BiFPN scalar fusion weights are added.

Torchvision 0.21 proposal primitives use positive/negative IoUs 0.7/0.3, 256 sampled anchors/image, positive fraction 0.5, pre-NMS cap 2000/level, proposal NMS 0.7, post-NMS caps 512 train / 256 test. These are completion choices.

The article states **RoI pooling**. MultiscaleRoIPool calls quantized max roi_pool, not RoIAlign. Assignment is floor(4 + log2(sqrt(area)/224)), clamped to C2-C6; pool size 7x7. Padding to multiples of 64 makes feature strides explicit. Two fully connected layers produce **512** features. RoI IoU=0.5, 128 samples/image, positive fraction 0.25; GT proposals are added for training. These details are unspecified.

Final softmax has K foreground classes plus background; regression is class-specific. Postprocessing removes background, score floor **0.001**, class-wise NMS **0.5**, cap **100** detections/image, original-size restoration. No rotated boxes, masks or distributed training are included.

## Proposal association

Appearance scores are WK/WQ dot products divided by sqrt(dk), with **eight** independent groups, **64** key dimensions/group and concatenated value outputs totaling 512. Proposals from different images never mix.

For query n, key m, geometry is:

~~~text
[log10(abs(xm-xn)/wm), log10(abs(ym-yn)/hm), log10(wn/wm), log10(hn/hm)]
~~~

Eq. 21 omits abs for y, making some translations undefined; code uses abs in both directions. Distances/ratios clamp at 1e-6 for coincident centers.

The gammaG transform is unspecified. Code uses **64 sine/cosine dimensions** (eight frequencies for each of four coordinates, sine and cosine), learned per-group WG and ReLU. Weights normalize by softmax(appearance + log(max(geometry_weight,1e-6))), equivalent to multiplicative weights when positive. Epsilon provides finite fallback for zero geometry weights. Stabilization, frequencies and relation count are choices. Concatenated relation adds to the input as Eq. 22, in FP32 under AMP.

## Objective

RoI classification is softmax focal: foreground alpha=**0.25**, background alpha=**0.75**, gamma=**2**, localization coefficient=**1**. Numeric values are unspecified. Eq. 26 drops gamma in one expanded term; the code consistently follows Eqs. 24/25.

Classification sums sampled positives/negatives, regression sums positive GIoU, each divided by max(positive_count,1) as Eq. 23. Classification remains active on negative-only batches, localization is differentiable zero. GIoU uses decoded continuous xyxy boxes, not encoded offsets.

No separate RPN objective is specified. Code applies binary focal and decoded GIoU there too, with matching numeric settings, rather than silently retaining scaffold CE/Smooth-L1. RPN and RoI losses sum with equal stage weights. Sampling, zero-positive handling and stage weights are choices.

## Three stages and schedule ambiguity

Article settings: Adam "momentum" 0.9, batch 32, weight decay 0.005; stage 1 lr 0.001 with x0.1 decay every 1000 iterations; final lr 0.0001 with x0.1 decay every 3000. It calls a full training traversal an iteration and specifies 10000. Full-count profiles follow **10000 epochs** literally, not 10000 mini-batch updates. This unusually long schedule may underflow to effectively zero LR, particularly in pretraining; it is retained as a documented literal protocol, not a measured optimum. Report any shorter chosen protocol explicitly.

Chosen Adam details: betas (0.9,0.999), default epsilon, coupled L2 decay, gradient clipping 1, seed 42. Convenient profiles use 100 epochs and decay every 30. Stage 2 duration/freezing is unspecified; its profile chooses 10 epochs, freezes all feature/pyramid parameters, and trains RPN/RoI/FA at 0.0001. Stage 3 unfreezes all parameters with fresh optimizer/schedule. Resume restores the same phase only.

pretrain.py supplies owner-provided ImageFolder classification, chosen 224 RandomResizedCrop/flip, GAP of five pyramid levels concatenated to a temporary classifier. This trains the custom extractor/pyramid, but classifier/pyramid pretraining is not fully specified in the article. The classifier is discarded for detection. No ImageNet data, weights or completed-pretraining claim is included. Explicit random initialization is a separate experimental condition.

DL uses per-channel equalization. QD adds Gaussian radius 1.0; resize is bilinear, shorter sides 448/512/576 for training, 512 for evaluation, max side 768. Horizontal flip 0.5 and QD channel permutation 0.5 are choices. Inversion wording is interpreted as horizontal geometry flip, not intensity inversion. Record preprocessing and effective counts.

## Selection, metrics and limits

Full-count profiles use all official training membership and fixed final last.pt; holdout profiles reserve only training groups and maximize validation COCO AP@[.50:.95]. Actual group metadata/split files are owner inputs, never invented. Training never evaluates test for selection.

Official pycocotools 2.0.8 computes bbox AP/AR (IoU .50:.05:.95, 101 recall points, maxDets 1/10/100). Per-class AP, AP50 PR and extra confidence=0.5/IoU=0.5 class-aware greedy P/R/F1 are separate. Empty images are included; undefined strata are retained; no FPS is claimed.

Source/artifact checks are static. Numerical correctness, installation, CUDA memory, convergence, resume equivalence and article scores remain unmeasured. No local model import/execution or CUDA probe was performed.
