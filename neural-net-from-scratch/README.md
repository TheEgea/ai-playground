# Neural Network from Scratch

![Training loss, decision boundary and loss landscape](docs/img/network.png)

A minimal implementation of a neural network trained from scratch using only NumPy. This project demonstrates the fundamental mechanics of deep learning: forward propagation, backpropagation, and gradient descent, without relying on high-level ML libraries like PyTorch or TensorFlow.

## Features

- **Pure NumPy Implementation**: All mathematical operations (forward/backward passes) are implemented using NumPy.
- **Custom Dataset**: Generates a 2D "moons" dataset for non-linear classification.
- **Numerical Gradient Check**: Includes a verification step to ensure analytic gradients match numerical approximations.
- **Advanced Visualizations**:
    - **Loss Curve**: Monitors training progress.
    - **Decision Boundary**: Visualizes how the network separates the classes.
    - **Loss Landscape (PCA Projection)**: A 3D visualization of the loss surface. Since the weight space is high-dimensional, we use Principal Component Analysis (PCA) to project the weight trajectory onto the two most significant directions, providing a meaningful 2D/3D view of the optimization path.

## Mathematical Background

### 1. Forward Pass
Two hidden layers of 16 units with $\tanh$, and one output logit $z$, with $\hat{y} = \sigma(z)$:
$$a^{(l)} = \tanh(W^{(l)}a^{(l-1)} + b^{(l)})$$

### 2. Loss Function (Binary Cross-Entropy)
$$L = -\frac{1}{m} \sum_{i=1}^{m} [y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)})]$$

### 3. Backpropagation
We compute the gradients of the loss with respect to each parameter using the chain rule:
$$\frac{\partial L}{\partial W^{(l)}} = \frac{\partial L}{\partial a^{(l)}} \cdot \frac{\partial a^{(l)}}{\partial z^{(l)}} \cdot \frac{\partial z^{(l)}}{\partial W^{(l)}}$$

### 4. PCA Projection for Landscape
To visualize the loss landscape in a high-dimensional weight space:
1. Collect the weight vector of every training step.
2. Compute the two principal directions of that trajectory with an SVD.
3. Evaluate the loss on the plane through the final weights spanned by those directions.
4. Draw the projection of each step on that surface. It is a projection: the title shows how much of the path variance the plane keeps.

## Installation

Ensure you have Python 3.x installed. It is recommended to use a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the training and visualization script:

```bash
python main.py
```

To save the resulting plots to a file:

```bash
python main.py --save results.png
```

## Technologies Used

- **Python**: Core programming language.
- **NumPy**: Numerical computing and matrix operations.
- **Matplotlib**: Data visualization and 3D plotting.

## Training challenges notebook (in Spanish)

[`retos.ipynb`](retos.ipynb) is written **in Spanish** and comes **blank**, for you to solve. It has five challenges: the forward pass, the loss, backpropagation, the training loop and a network shape that separates two spirals. Each one is checked automatically, and the last cell renders a film of the network learning.

```bash
jupyter lab retos.ipynb
```

**⚠️ Spoiler warning:** [`soluciones.py`](soluciones.py) has the answers to all five challenges, and `main.py` is a complete solution of the same network. Try the notebook before opening them.

Tests (they run the notebook blank and with the solutions filled in, and check that typical mistakes are caught):

```bash
python tests/test_retos.py
```
