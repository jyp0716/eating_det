# Third-party notices

## MediaPipe Hands

`webdemo/hands/` contains the browser runtime and model assets from `@mediapipe/hands` version `0.4.1675469240`:

- Source: <https://www.npmjs.com/package/@mediapipe/hands>
- Upstream: <https://github.com/google-ai-edge/mediapipe>
- License: Apache License 2.0

The files are kept locally so the demo can run without a CDN. `hands.js`, the WASM runtime, `hands_solution_packed_assets.data`, `hands.binarypb`, `hand_landmark_full.tflite` and `hand_landmark_lite.tflite` are redistributed unmodified from the npm package. The local copy is used for hand landmark detection only.

## SigLIP2

Model weights are downloaded from Hugging Face by the user and are not included in this repository:

- `google/siglip2-base-patch16-384`
- `google/siglip2-so400m-patch14-384`

Refer to the model cards and the SigLIP2 paper for license and citation details.

## Ego4D

The training and evaluation data comes from Ego4D. The dataset is not included in this repository; download and use are governed by the Ego4D license and terms.

## RKNN Toolkit2

RKNN model conversion uses RKNN-Toolkit2 and the RKNN Runtime from Rockchip. The conversion scripts in `scripts/` expect the toolkit to be installed separately (`rknn.api`), and the board service loads `librknnrt.so` from the board environment. Rockchip's SDK is not vendored here.
