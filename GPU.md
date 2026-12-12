# GPU training and validation

Reference environment: Python 3.11, torch 2.6.0, torchvision 0.21.0, pycocotools 2.0.8, NumPy and Pillow. This pair was chosen for the inspected detection adapter API; it is not asserted to be the latest release. Installation was not tested locally.

Install matching CUDA wheels following the [official version instructions](https://pytorch.org/get-started/previous-versions/), then run python -m pip install -r requirements-gpu.txt. CUDA 12.6 wheels are one listed option. Your GPU architecture and driver must support the chosen build. Changing torch/torchvision versions together requires rechecking the RPN/RoIHeads adapter and running the supplied target-machine checks; requirements retain the reviewed pair.

The CUDA launcher refuses silent CPU fallback. Torchvision must have matching compiled RoI-pool and NMS operators. An error such as "operator torchvision::nms does not exist" usually requires reinstalling a matching torch/torchvision pair from the same wheel channel. The [pycocotools 2.0.8 release](https://pypi.org/project/pycocotools/2.0.8/) includes CPython 3.11 Windows x64 and Linux wheels.

~~~bash
python gpu.py doctor
python gpu.py doctor --probe
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
python gpu.py validate
python gpu.py predict
~~~

doctor reads device properties; --probe explicitly runs a small CUDA forward/backward diagnostic. Neither was run during preparation. --dry-run imports no model or PyTorch and probes no device.

Default training is FP32. Explicit FP16 uses GradScaler; BF16 requires supported hardware. Box matching/decoding, RoI pooling, association softmax, NMS and losses use FP32 where needed under autocast. Mixed-precision behavior remains unmeasured.

The convenient profile uses batch 2/workers 0 at unchanged architecture widths. Reduce batch size first if memory is insufficient; changing resize limits, widths, proposal limits or FA settings changes the computation protocol and should be recorded. Proposal association has quadratic cost in the number of proposals **within each image**. Evaluation uses at most 256 pre-head proposals by default and 100 final detections. No measured 11-GB fit or inference FPS is promised.

Epoch checkpoints restore weights, Adam, StepLR, precision/scaler, epoch, best AP, split rows and RNG state. Keep class order, architecture, preprocessing, data membership, batch/worker settings, phase and schedule unchanged for resume. For a different phase use --initialize-from, creating a fresh optimizer/schedule. Reproducible resume across different devices, dependency versions or nondeterministic CUDA kernels is not guaranteed.

Before a full run on the target machine:

~~~bash
python tools/check_runtime.py --device cuda:0
~~~

This opt-in compact numerical check was not executed locally. Full-data training, checkpoint-resume equivalence and benchmark evaluation remain separate work.
