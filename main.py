"""Demonstrate gradient checking and training on a simple synthetic dataset."""
import numpy as np

from linear_regression import (
    linear_regression_loss,
    linear_regression_gradient,
    train_linear_regression,
)
from numerical_gradient import verify_gradient


def main():
    X = np.array([1., 2., 3., 4.])
    y = np.array([3., 5., 7., 9.])

    checked = verify_gradient(
        lambda params: linear_regression_loss(params, X, y),
        lambda params: linear_regression_gradient(params, X, y),
        [0., 0.],
    )
    model = train_linear_regression(X, y)

    print("Linear Regression from Scratch")
    print(f"Gradient check: {'passed' if checked['verified'] else 'failed'}")
    print(f"Weight: {model['weight']:.6f}")
    print(f"Bias: {model['bias']:.6f}")
    print(f"Initial MSE: {model['initial_loss']:.6f}")
    print(f"Final MSE: {model['final_loss']:.3e}")
    print(f"Iterations: {model['n_iterations']}")


if __name__ == "__main__":
    main()
