# Validation status

The owner's instruction is **not to run models locally**. No model package or torch/torchvision was imported during source preparation. No DataLoader was iterated; no forward/backward, training, inference, CUDA probe or device check was run.

Checks performed are standard-library AST/config/interface/link/hash inspection, Node JavaScript syntax parsing, CLI help and GPU launcher --dry-run. PDF processing and preview creation are document/image operations.

tools/check_source.py checks syntax and local imports, config/model fields, profile protocols, class/anchor/head invariants, launcher targets, Markdown links, English text and exact imagery payload hashes/dimensions. The detector follows inspected torchvision **0.21.0** APIs, pinned to **torch 2.6.0**. API inspection is not an installation/runtime test.

Viewer JavaScript is syntax checked; crops and preview are visually inspected. Live browser controls, confidence/export interaction and an actual imported-output exercise were not tested here. VIEWER_CHECKS.json records this limit.

The target-machine command below is supplied but **not executed here**:

~~~bash
python tools/check_runtime.py --device cuda:0
~~~

It checks a compact detector on odd sizes with positive/negative images, finite losses/gradients through feature modules/RPN/FA/head, extreme-logit focal stability, geometry translation/scale invariance, empty association, original-size box bounds, weights-only checkpoint round-trip, COCO perfect/empty predictions and group leakage rejection. It does not replace real-data training or benchmarking.

Installation compatibility, numerical correctness, GPU memory, speed, convergence, exact resume equivalence and article-score reproduction remain unmeasured. No fabricated predictions or experimental results are included.
