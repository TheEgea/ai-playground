# Third-party notices

The [LICENSE](LICENSE) of this project (PolyForm Noncommercial 1.0.0) covers its own code. It does
**not** cover the items below, which keep their own terms.

## MediaPipe Tasks Vision 0.10.35

By Google, Apache License 2.0. Used by *Air writing*, in `air-writing/vendor/mediapipe/`
(`vision_bundle.mjs` and `wasm/`). Its [LICENSE](air-writing/vendor/mediapipe/LICENSE) and
[NOTICE](air-writing/vendor/mediapipe/NOTICE) are kept next to it.

## Hand landmarker model

`air-writing/vendor/mediapipe/hand_landmarker.task`, by Google, Apache License 2.0. Unchanged copy of
<https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task>.

## Quick, Draw! dataset

By Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
<https://github.com/googlecreativelab/quickdraw-dataset>. Used by *Guess my drawing*, **transformed**:
the drawings were re-rendered as 48x48 images to train the network, and samples of them, converted to
this project's format, are included in `guess-my-drawing/model/examples.json`,
`guess-my-drawing/tests/` and the page itself. No endorsement by Google is implied.

## Model weights trained on MNIST

MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. Keras distributes it under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The network weights trained on it,
embedded in `draw-a-digit/index.html` and `air-writing/model.js`, are **outside this project's
license**.
