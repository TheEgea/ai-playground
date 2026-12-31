# Predators & Prey: neuroevolution live

Two species, every individual with its own tiny neural network, evolving in your browser. Predators learn to hunt, prey learn to get away. Nobody programs either behaviour.

Open `index.html`. It is one self-contained file: no build, no server, no network requests.

A three-step tour appears on the first visit (the **?** button replays it).

## What you can do

- Start from random brains, or load pre-trained ones.
- Run at 1x, 4x, 16x or Turbo (as fast as the device allows).
- Tap an individual to see its vision sectors and its network firing.
- Paint obstacles with mouse or finger. They block movement and sight.
- Change mutation, speeds, sight range and population limits.
- English and Spanish, dark and light theme.

## How it works

- **Network:** 26 inputs, 10 `tanh` neurons, 2 `tanh` outputs (turn, thrust). The forward pass is written by hand, the same `tanh(W·x + b)` you would write in NumPy.
- **Inputs:** 8 vision sectors for the other species, 8 for its own, 8 for obstacles, own speed and energy.
- **Evolution:** no generations and no gradients. A predator with enough energy splits; one that runs out starves. A prey that survives long enough has a child. Children get a mutated copy of the brain. If a species is about to die out, mutated copies of its best ancestors are added.
- **Simulation:** runs in a Web Worker; the page only draws.

## Do they really improve?

Catch rates in the live world are misleading, because both sides change at once. So the skill charts come from a fixed exam with no births or deaths:

- **Hunting:** catches per predator per simulated minute against untrained prey.
- **Escape:** average seconds a prey survives against a hand-written chaser.

Measured on 14 independent runs of 45 simulated minutes each (raw numbers in `tools/results.json`):

| Simulated minutes | 0 | 2 | 5 | 15 | 30 | 45 |
|---|---|---|---|---|---|---|
| Hunting (catches/min, mean of runs) | 11.5 | 18.0 | 20.4 | 21.8 | 25.2 | 24.7 |
| Escape (seconds survived, mean of runs) | 8.4 | 9.5 | 10.7 | 13.7 | 14.2 | 15.2 |

The pre-trained champions, scored on exam seeds that were not used to pick them:

| Catches per predator per minute | untrained prey | trained prey |
|---|---|---|
| **untrained predators** | 11.5 | 1.7 |
| **trained predators** | 37.2 | 13.2 |

So both sides improve: trained predators catch about three times more than untrained ones, and trained prey are caught far less, even by trained predators.

## Retraining the pre-trained brains

    pip install websocket-client
    python tools/train.py --runs 14 --minutes 45

It needs Chrome or Chromium. It runs the simulation code taken from `index.html` in parallel Web Workers on the CPU, picks the champions on one set of exam seeds, scores them on another, writes them into `index.html` and saves the numbers to `tools/results.json`.

## Limits

- The exam is noisy. Look at trends.
- Starting from zero takes patience. All 14 runs beat the untrained baseline on both exams by 45 simulated minutes, but a single run can stay flat for a long while (one in-browser check showed almost no escape progress after 17 simulated minutes).
- Improvement is not monotonic: coevolution can forget old tricks, and some runs do much better than others.
- The pre-trained champions are the best of several runs, so they are better than a typical run of the same length.
- Brains were trained without obstacles.
