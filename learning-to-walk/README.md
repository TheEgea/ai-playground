# Learning to Walk

2D creatures that start by falling over and evolve their way to walking, live in your browser.
One self-contained `index.html`: no dependencies, no network requests. Open it and watch.

## Features

- Four bodies (biped walker, ostrich, dog, six legs) plus a parametric body designer
- Evolution runs in a Web Worker; the whole herd is replayed with the leader highlighted
- Speeds 1×, 2×, 5× and Turbo, distance-per-generation chart, live footfall diagram
- Terrain: flat, uphill, downhill, stairs, bumps, with adjustable difficulty, switchable mid-training
- Start from random brains or from a pre-trained one
- English / Spanish, light / dark, works on phones

## How it works

**Physics.** A small position-based simulator written from scratch: point masses, rigid bones,
torque-limited joint motors (internal forces only, so momentum is conserved) and ground contact
with Coulomb friction. 60 Hz, 10 substeps.

**Brain.** One linear layer with a `tanh` output. Inputs: a rhythm clock, torso lean and spin,
speed, height, ground ahead, foot contacts and joint angles. Left and right legs share weights,
half a cycle apart. The clock frequency is evolved too.

**Evolution.** A diagonal-Gaussian search with elite recombination. Each creature gets 12 s.

**Anti-cheating.** Credited distance is capped by real footsteps (foot lifted, then planted further
ahead), sliding feet are penalised, falling ends the trial and joint targets are rate-limited so
vibration does not pay.

## Honest limits

- It is a toy physics model in 2D: legs pass through each other, and gaits can look odd.
- Pre-trained brains were evolved offline with the same JavaScript (headless Chrome, CPU), on flat
  and gently bumpy ground. They were not trained for hills or stairs: on flat ground all four walk for 60 s or more, but several fall on slopes or steps until they adapt.
- Simulation is chaotic: a different browser engine may round maths differently, so a pre-trained
  walk can differ slightly from the one that was trained.
