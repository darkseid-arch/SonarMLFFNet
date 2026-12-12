# Real sonar imagery demo

Open demo.html directly. All example PNG bytes are embedded; no server or internet is needed. Alternatively, python demo.py --serve serves only on 127.0.0.1:8765 until interrupted.

Two real publication excerpts are included:

- QD-Dataset original-image panel, Figure 15(a), PDF page 13: no detection boxes were added.
- DL-Dataset example, Figure 10, PDF page 9: red boxes already belong to the publication image. They are not outputs of this implementation and were not converted into annotation JSON.

Source crops and SHA-256 records are in [provenance.json](assets/real_imagery/provenance.json). See [rights and attribution](assets/real_imagery/README.md). The full PDF and raw datasets are not bundled.

The output panel initially says "No model output loaded." Run actual prediction on your training machine:

~~~bash
python run.py predict --checkpoint artifacts/gpu/best.pt --image assets/real_imagery/qd_original_01.png --output artifacts/demo_prediction --device cuda:0
~~~

Load exported **input.png**, then its **detections.json**. The input export includes the checkpoint's configured preprocessing, so it can differ from the raw source photograph. Width/height, coordinates, confidence and external class IDs must match. Empty arrays show zero detections. A malformed JSON does not replace a previously valid result.

For a standalone viewer with your actual result:

~~~bash
python tools/embed_prediction.py --image artifacts/demo_prediction/input.png --detections artifacts/demo_prediction/detections.json --output artifacts/demo_prediction/demo.html
# Or combine prediction and embedding:
python demo.py --checkpoint artifacts/gpu/best.pt --output artifacts/another_demo --device cuda:0
~~~

The viewer supports PNG/JPEG inputs up to 4096 pixels per side, a 32-MB file limit, confidence filtering and comparison PNG export. Confidence affects display only. It neither runs inference nor computes AP/F1. It does not infer dataset category names or recover red-box coordinates.

Default assets contain no new model output. Live browser interaction and an actual imported-prediction exercise were not performed; JavaScript syntax, embedded images and the preview were checked separately. See [VALIDATION.md](VALIDATION.md).
