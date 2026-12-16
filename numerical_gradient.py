import numpy as np
import math
def calculate_derivative(func, x, h=1e-5, method="central"):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive")
    if method == "forward":
        result = (func(x + h) - func(x)) / h
    elif method == "backward":
        result = (func(x) - func(x - h)) / h
    elif method == "central":
        result = (func(x + h) - func(x - h)) / (2 * h)
    else:
        raise ValueError("unknown method")
    return result

def verify_derivative(func, derivative_func, x, h=1e-5, tolerance=1e-6):
    f_analytical = derivative_func(x)
    f_numerical = calculate_derivative(func, x, h)
    error = abs(f_analytical - f_numerical)
    verified = error <= tolerance
    return {"x": x,"analytical_derivative": f_analytical,"numerical_derivative": f_numerical,"absolute_error": error,"verified": verified}

def calculate_partial_derivative(func, point, index, h=1e-5):
    point = np.asarray(point, dtype=float)
    if not 0 <= index < point.size:
        raise ValueError("index out of range")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive")
    point_plus = point.copy()
    point_minus = point.copy()
    point_plus[index] += h
    point_minus[index] -= h
    result = (func(point_plus) - func(point_minus)) / (2 * h)
    return result

def calculate_gradient(func, point, h=1e-5):
    gradient = []
    point = np.asarray(point, dtype=float)
    for index in range(point.size):
        partial = calculate_partial_derivative(func, point, index, h)
        gradient.append(partial)
    gradient = np.asarray(gradient, dtype=float)
    gradient_norm = np.linalg.norm(gradient)
    negative_gradient = -gradient
    return {"gradient": gradient,"gradient_norm": gradient_norm,"negative_gradient": negative_gradient}

def verify_gradient(func, gradient_func, point, h=1e-5, tolerance=1e-6):
    point = np.asarray(point)
    analytical_gradient = gradient_func(point)
    numerical_gradient = calculate_gradient(func, point, h)
    numerical_gradient = numerical_gradient["gradient"]
    difference = abs(numerical_gradient - analytical_gradient)
    absolute_error = np.linalg.norm(difference)
    analytical_gradient_norm = np.linalg.norm(analytical_gradient)
    numerical_gradient_norm = np.linalg.norm(numerical_gradient)
    sum_gradient = analytical_gradient_norm + numerical_gradient_norm
    if sum_gradient == 0:
        relative_error = 0
    else:
        relative_error = abs(absolute_error / sum_gradient)
    verified = relative_error <= tolerance
    return {"analytical_gradient": analytical_gradient,"numerical_gradient": numerical_gradient,"absolute_error": absolute_error,"relative_error": relative_error,"verified": verified}
