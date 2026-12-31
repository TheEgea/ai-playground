# Guess my drawing

Doodle a cat, a house or a bicycle and watch a small convolutional network guess what it is while you draw. A six-word challenge against the clock, plus free drawing. English and Spanish, light and dark, mouse or finger.

One self-contained `index.html`: the weights are embedded, the forward pass is plain JavaScript in a Web Worker, and nothing is requested from the network.

## Results

50 classes, 451,026 parameters, trained on 600,000 drawings. Measured on 25,000 test drawings the network never saw:

| | top-1 | top-3 |
|---|---|---|
| float32 | 95.74 % | 99.06 % |
| int8 (what the page runs) | 95.72 % | 99.06 % |
| int8, only the first 75 % of the points | 89.0 % | 97.5 % |
| int8, only the first 50 % | 69.9 % | 88.1 % |
| int8, only the first 25 % | 32.8 % | 57.0 % |

These are drawings the Quick, Draw! game recognised (the training filter), so they are cleaner than average: expect less with your own.

The browser check finds the JavaScript forward pass giving the same answer as Python on 500 of 500 drawings (largest difference in an output score: 0.002).

## Data and attribution

Trained on the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example drawings in `model/` and `tests/` come from it. This demo is not affiliated with Google. The dataset itself is not in this repository.

## Rebuild

```
pip install torch numpy
python train/train.py all --root work       # download, prepare, train, export (GPU recommended)
# copy work/out/weights.json and examples.json to model/, reference.json and heldout.json to tests/
python tools/build.py                       # writes index.html from src/ and model/
```

About 25 minutes of training on a desktop GPU.

## Checks

```
pip install websocket-client
python tests/browser_test.py
```

Headless Chrome: JavaScript against Python, drawings replayed with mouse and touch events, a full game, both languages and themes, no network requests. Touch is Chrome's emulation; it has not been tried on a physical phone.
