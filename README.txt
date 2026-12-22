BITS F464: Machine Learning - Assignment 2
Tarun Teja Uppuluri
Abhiram Putta

Environment
-----------
Python       3.13.5 (Anaconda, Clang 14.0.6)
numpy        2.1.3
scikit-learn 1.6.1
matplotlib   (used for plots only)

Files
-----
common.py                      Dataset generators (copied exactly from the assignment)
part1_mlp_scratch.py           Part 1: from-scratch MLP on Two-Moons (numpy only)
part2_sklearn_exploration.py   Part 2: MLPClassifier experiments on Two-Spirals

Reproducing all results
-----------------------
Keep all three .py files in the same folder and run from that folder:

    python3 part1_mlp_scratch.py
        - prints the gradient-check errors for leaky_relu and tanh
        - prints all rows of Table 2
        - saves part1_boundaries.png

    python3 part2_sklearn_exploration.py
        - prints all rows of Table 3 and Table 4
        - saves part2_depth_vs_width.png, part2_loss_curves.png,
          part2_boundary_evolution.png

Neither script takes arguments. Total run time is about one minute on a laptop CPU.
