# Configuration profiles

| File | Dataset | Protocol | Checkpoint |
|---|---|---|---|
| ../gpu_config.json | DL | Convenient 100-epoch holdout, batch 2 | Best validation COCO AP |
| dl_holdout.json / qd_holdout.json | DL / QD | Dataset-specific convenient holdout | Best validation COCO AP |
| dl_full.json / qd_full.json | DL / QD | All official training images, batch 32, literal 10000 epochs | Fixed final last.pt |
| dl_heads.json / qd_heads.json | DL / QD | Chosen 10-epoch head-transfer phase | Best validation COCO AP |

Paths resolve relative to the JSON. Split entries contain independent annotations and images paths, so original train/test folders can be used without moving files. Holdout files retain training filenames; edit the val image root accordingly.

Foreground class names/order are explicit. DL names are normalized spellings of the eight article categories. QD's single name object is a placeholder, not a recovered official category string. Match your authorized annotation release exactly before training; mismatches fail. COCO category IDs need not be consecutive; the adapter maps them to internal 1..K in configured name order.

DL applies histogram equalization; QD adds chosen Gaussian radius 1.0. Disable these for already processed images rather than applying them twice. Resizing, augmentation, widths, group rounding, normalization and head settings are documented choices. [Implementation details](../docs/IMPLEMENTATION.md).

Full-count schedules follow the article's definition of one full training traversal per "iteration" and are separate from the shorter practical profile. No schedule has been executed here.
