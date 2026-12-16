"""Run next to numerical_gradient.py: python3 -m unittest test_numerical_gradient -v"""
import math
import unittest
import numpy as np
from numpy.testing import assert_allclose
from numerical_gradient import (
    calculate_derivative, verify_derivative, calculate_partial_derivative,
    calculate_gradient, verify_gradient,
)

def quadratic(p):
    return p[0]**2 + 3*p[1]**2

def quadratic_gradient(p):
    return np.array([2*p[0], 6*p[1]])


class TestDerivative(unittest.TestCase):
    def test_forward(self):
        self.assertAlmostEqual(calculate_derivative(lambda x:x*x, 3, h=.001, method="forward"), 6.001, places=8)

    def test_backward(self):
        self.assertAlmostEqual(calculate_derivative(lambda x:x*x, 3, h=.001, method="backward"), 5.999, places=8)

    def test_central(self):
        self.assertAlmostEqual(calculate_derivative(lambda x:x*x, 3), 6, places=7)

    def test_constant(self):
        self.assertEqual(calculate_derivative(lambda x:4, 2), 0)

    def test_trigonometric(self):
        self.assertAlmostEqual(calculate_derivative(math.sin, .7), math.cos(.7), places=7)

    def test_exponential(self):
        self.assertAlmostEqual(calculate_derivative(math.exp, 1), math.e, places=7)

    def test_chain_rule(self):
        self.assertAlmostEqual(calculate_derivative(lambda x:(3*x+2)**2, 2), 48, places=6)

    def test_invalid_h(self):
        for h in (0, -1, np.nan, np.inf):
            with self.subTest(h=h), self.assertRaises(ValueError):
                calculate_derivative(lambda x:x, 1, h)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            calculate_derivative(lambda x:x, 1, method="other")


class TestDerivativeVerification(unittest.TestCase):
    def test_correct(self):
        r=verify_derivative(lambda x:x**3, lambda x:3*x*x, 2)
        self.assertTrue(r["verified"])
        self.assertAlmostEqual(r["analytical_derivative"], 12)
        self.assertAlmostEqual(r["numerical_derivative"], 12, places=7)
        self.assertLess(r["absolute_error"], 1e-6)

    def test_incorrect(self):
        self.assertFalse(verify_derivative(lambda x:x*x, lambda x:x, 3)["verified"])

    def test_custom_tolerance(self):
        r=verify_derivative(lambda x:x*x, lambda x:2*x+.01, 3, tolerance=.02)
        self.assertTrue(r["verified"])


class TestPartialDerivative(unittest.TestCase):
    def test_first_coordinate(self):
        self.assertAlmostEqual(calculate_partial_derivative(quadratic, [2,3], 0), 4, places=7)

    def test_second_coordinate(self):
        self.assertAlmostEqual(calculate_partial_derivative(quadratic, [2,3], 1), 18, places=7)

    def test_cross_term(self):
        self.assertAlmostEqual(calculate_partial_derivative(lambda p:p[0]*p[1], [2,3], 0), 3, places=7)

    def test_input_unchanged(self):
        point=np.array([2.,3.])
        calculate_partial_derivative(quadratic, point, 1)
        assert_allclose(point, [2,3])

    def test_invalid_index(self):
        for i in (-1,2):
            with self.subTest(i=i), self.assertRaises(ValueError):
                calculate_partial_derivative(quadratic, [2,3], i)

    def test_invalid_h(self):
        for h in (0,-1,np.inf,np.nan):
            with self.subTest(h=h), self.assertRaises(ValueError):
                calculate_partial_derivative(quadratic, [2,3], 1, h)


class TestGradient(unittest.TestCase):
    def test_vector(self):
        assert_allclose(calculate_gradient(quadratic,[2,3])["gradient"], [4,18], atol=1e-8)

    def test_norm(self):
        self.assertAlmostEqual(calculate_gradient(quadratic,[2,3])["gradient_norm"], np.sqrt(340), places=7)

    def test_negative_gradient(self):
        assert_allclose(calculate_gradient(quadratic,[2,3])["negative_gradient"], [-4,-18], atol=1e-8)

    def test_three_dimensions(self):
        assert_allclose(calculate_gradient(lambda p:np.sum(p**2), [1,2,3])["gradient"], [2,4,6], atol=1e-8)

    def test_zero_gradient(self):
        assert_allclose(calculate_gradient(quadratic,[0,0])["gradient"], [0,0], atol=1e-10)

    def test_input_unchanged(self):
        p=np.array([2.,3.])
        calculate_gradient(quadratic,p)
        assert_allclose(p,[2,3])


class TestGradientVerification(unittest.TestCase):
    def test_correct(self):
        r=verify_gradient(quadratic,quadratic_gradient,[2,3])
        self.assertTrue(r["verified"])
        self.assertLess(r["relative_error"],1e-6)
        assert_allclose(r["analytical_gradient"],[4,18])

    def test_wrong_gradient(self):
        r=verify_gradient(quadratic,lambda p:np.array([2,6]),[2,3])
        self.assertFalse(r["verified"])
        self.assertGreater(r["absolute_error"],0)

    def test_zero_denominator(self):
        r=verify_gradient(quadratic,quadratic_gradient,[0,0])
        self.assertEqual(r["relative_error"],0)
        self.assertTrue(r["verified"])

    def test_relative_error_formula(self):
        r=verify_gradient(quadratic,lambda p:np.array([8.,36.]),[2,3])
        self.assertAlmostEqual(r["relative_error"],1/3,places=7)


if __name__=="__main__":
    unittest.main()
