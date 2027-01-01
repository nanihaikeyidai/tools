# NailMuse automatic try-on (v2)

## How it works
One-click mode runs the included lightweight U-Net nail segmentation ONNX model locally via ONNX Runtime Web (WASM, single thread). The image never leaves the browser. Connected instances are filtered, converted to nail polygons and a dominant direction, then the existing product texture mapping is applied. If the model does not return 3–5 plausible nail regions, the manual editor opens instead. The manual editor can also be chosen before upload. Initial model/runtime downloads are cached by the browser (model ~0.7 MB, runtime ~11.2 MB).

## Model and limitations
- Original training by NailMuse developer; 192 x 192 RGB input, NCHW float32 / 255, one output logit per pixel.
- Dataset: [vpapenko/nails-segmentation-dataset](https://github.com/vpapenko/nails-segmentation-dataset) (CC0-1.0). 52 paired hand images/masks, 41 train, 11 held out for model selection by file-name acquisition groups. No user hand photo or bundled demo image was used for training.
- U-Net 16/24/40/64 filters, augmentation: rotation, horizontal flip, scale, shift, brightness; BCE + Dice loss.
- Validation mean mask IoU 0.541 at logit 0, 0.578 at deployed high threshold 2.2. This is a small experimental validation set, not a production or independent population-wide accuracy claim.
- Live local Chrome (390x844): actual uploaded bundled demo photo detected 5 nails; 4 additional held-out images yielded 4, 5, 5 and 4 nail instances. The rotated and mirrored original both returned 5. Blank negative produced no automatic try-on and opened manual editor. Style switching, compare, and manual adjustment verified. Cold/warm observed inference + rendering 0.29–0.72 seconds on local PC including localhost loading; mobile/network speed not established.
- Dark, occluded, unusual poses, long nails and lighting can yield misses or inaccurate contours. Manual correction remains available. This is texture mapping over segmentation, not a cloud generative image-editing API.

## Third party runtime
ONNX Runtime Web 1.20.1 (MIT), pinned vendor files and notices in `vendor/`. No private photographs, source images of the validation dataset, credentials, or training cache are included in the repository.
