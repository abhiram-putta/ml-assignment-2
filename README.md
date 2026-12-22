# Neural Networks From Scratch, and How Depth and Width Affect Them

Assignment 2 for BITS F464 (Machine Learning), BITS Pilani.
By Tarun Teja Uppuluri and Abhiram Putta.

The project has two halves. The first builds a small neural network using only NumPy, including backpropagation. The second uses scikit-learn to explore how depth, width and activation function change what a network can learn. Both use generated 2-D datasets that a straight line can't separate, so the decision boundaries can be plotted and compared.

## Part 1: A network from scratch

`part1_mlp_scratch.py` implements a network with one hidden layer, trained with full-batch gradient descent on binary cross-entropy loss with L2 regularisation. The gradients are checked against numerical estimates, with a largest relative error of about 3 × 10⁻¹⁰.

It is trained on the Two-Moons dataset with different numbers of hidden neurons:

| Hidden neurons | Leaky ReLU test accuracy | tanh test accuracy |
|---|---|---|
| 1 | 88% | 88% |
| 2 | 88% | 88% |
| 8 | 89% | 94% |
| 32 | 94% | 95% |

With one hidden neuron the network can only draw a straight boundary. With eight, leaky ReLU produces an angular boundary made of straight pieces, while tanh produces a smooth curve that follows the moons more closely.

![Part 1 decision boundaries during training](part1_boundaries.png)

## Part 2: Depth, width and activation

`part2_sklearn_exploration.py` trains scikit-learn's `MLPClassifier` on the harder Two-Spirals dataset.

**Same 36 neurons, arranged differently (test accuracy):**

| Layers | Logistic | ReLU |
|---|---|---|
| 1 × 36 | 83.3% | 97.5% |
| 2 × 18 | **97.5%** | **99.2%** |
| 3 × 12 | 75.8% | 97.5% |
| 6 × 6 | 66.7% | 98.3% |

Two layers worked best for both activations. Going deeper with the same number of neurons makes each layer narrower and training harder. Logistic networks suffer most, which is consistent with vanishing gradients, while ReLU stays above 97% throughout.

**Two layers, increasing width (test accuracy):**

| Neurons per layer | Logistic | ReLU |
|---|---|---|
| 2 | 64.2% | 60.8% |
| 4 | 58.3% | 79.2% |
| 16 | 75.0% | **99.2%** |
| 64 | **98.3%** | 98.3% |

ReLU solves the problem with 16 neurons per layer, while logistic needs 64. The test set has 120 points and each network was trained with a single random seed, so differences of a point or two aren't meaningful.

![Decision boundaries by depth and activation](part2_depth_vs_width.png)

The script also plots the loss curves of the six-layer networks (`part2_loss_curves.png`) and how the boundary develops over training (`part2_boundary_evolution.png`).

## Running it

```
pip install numpy scikit-learn matplotlib
python3 part1_mlp_scratch.py
python3 part2_sklearn_exploration.py
```

Run both from this folder. Neither takes arguments, and together they take about a minute on a laptop. They print the numbers behind the tables above and save the plots. The results were produced with Python 3.13.5, NumPy 2.1.3 and scikit-learn 1.6.1.

## Files

- `common.py`: generators for the two datasets, supplied with the assignment
- `part1_mlp_scratch.py`: the from-scratch network
- `part2_sklearn_exploration.py`: the scikit-learn experiments
- `report.pdf`: results tables and short analysis
