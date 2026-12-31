# AI playground

Small neural network demos in one place: https://theegea.github.io/ai-playground/

| Demo | What it does | Folder |
|---|---|---|
| [Unseen Tracks](https://theegea.github.io/ai-playground/race-cars/) | Tiny networks learn to drive by evolution, then take on circuits they have never seen. Draw your own. | [`race-cars/`](race-cars/) |
| [Neural net from scratch](https://theegea.github.io/ai-playground/neural-net-from-scratch/) | Forward pass, backpropagation and gradient descent in plain NumPy, with a notebook of challenges (in Spanish). | [`neural-net-from-scratch/`](neural-net-from-scratch/) |
| [Draw a digit](https://theegea.github.io/ai-playground/draw-a-digit/) | Write a number, watch every layer of the network decide what it is, then try to fool it. | [`draw-a-digit/`](draw-a-digit/) |
| [Predators and prey](https://theegea.github.io/ai-playground/predators-and-prey/) | Two species with their own brains evolve to hunt and to get away, live. | [`predators-and-prey/`](predators-and-prey/) |
| [Learning to walk](https://theegea.github.io/ai-playground/learning-to-walk/) | 2D creatures start by falling over and evolve their way to walking. | [`learning-to-walk/`](learning-to-walk/) |
| [Guess my drawing](https://theegea.github.io/ai-playground/guess-my-drawing/) | Doodle against the clock while a network trained on Quick, Draw! guesses what it is. | [`guess-my-drawing/`](guess-my-drawing/) |
| [Train your own](https://theegea.github.io/ai-playground/train-your-own/) | Invent a few symbols, draw them, and watch a network written from scratch learn them. | [`train-your-own/`](train-your-own/) |
| [Air writing](https://theegea.github.io/ai-playground/air-writing/) | Pinch your fingers, write a digit in the air in front of the webcam and a network reads it. | [`air-writing/`](air-writing/) |

Each folder has its own README with details, results and attributions.

## Updating

The demo folders are copies. Each demo is developed in a folder of the same name next to this
repository; `sync.py` copies them in, adds the link back to the front page, checks that no personal
paths, emails or keys slipped in, and rewrites `index.html` and this README.

```bash
python3 sync.py
python3 -m http.server   # then open http://localhost:8000
```

## License

Required Notice: Copyright 2026 Eloi Egea (https://github.com/TheEgea)

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE): free to use, change and share
for noncommercial purposes. Third-party software, models and data, and the model weights trained on
MNIST, are not covered by it and keep their own terms: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
