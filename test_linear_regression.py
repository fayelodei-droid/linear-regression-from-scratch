"""Run: python3 -m unittest test_linear_regression -v
Place beside linear_regression.py and numerical_gradient.py from the math lesson.
"""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from linear_regression import (
    gradient_descent_1d, gradient_descent, linear_regression_loss,
    linear_regression_gradient, train_linear_regression,
)
from numerical_gradient import verify_gradient

def f(x): return (x-3)**2
def df(x): return 2*(x-3)
def f_vector(p): return (p[0]-3)**2+(p[1]+2)**2
def df_vector(p): return np.array([2*(p[0]-3),2*(p[1]+2)])


class TestScalarOptimizer(unittest.TestCase):
    def test_first_iteration(self):
        r=gradient_descent_1d(f,df,8,.1,1)
        assert_allclose(r["x_history"],[8,7])
        assert_allclose(r["loss_history"],[25,16])

    def test_three_iterations(self):
        r=gradient_descent_1d(f,df,8,.1,3)
        assert_allclose(r["x_history"],[8,7,6.2,5.56])
        self.assertEqual(r["n_iterations"],3)

    def test_convergence(self):
        r=gradient_descent_1d(f,df,8)
        self.assertAlmostEqual(r["x_optimal"],3,places=7)
        self.assertLess(r["final_loss"],1e-14)

    def test_zero_iterations(self):
        r=gradient_descent_1d(f,df,8,n_iterations=0)
        self.assertEqual(r["x_optimal"],8)
        self.assertEqual(r["loss_history"],[25])


class TestVectorOptimizer(unittest.TestCase):
    def test_first_iteration(self):
        r=gradient_descent(f_vector,df_vector,[8,5],.1,1)
        assert_allclose(r["optimal_point"],[7,3.6])
        assert_allclose(r["point_history"],[[8,5],[7,3.6]])
        assert_allclose(r["loss_history"],[74,47.36])

    def test_convergence(self):
        r=gradient_descent(f_vector,df_vector,[8,5])
        assert_allclose(r["optimal_point"],[3,-2],atol=1e-8)
        self.assertLess(r["final_loss"],1e-14)

    def test_gradient_three_dimensions(self):
        r=gradient_descent(lambda p:np.sum(p**2),lambda p:2*p,[1,2,3])
        assert_allclose(r["optimal_point"],[0,0,0],atol=1e-8)

    def test_history_length(self):
        r=gradient_descent(f_vector,df_vector,[8,5],n_iterations=5)
        self.assertEqual(len(r["point_history"]),6)
        self.assertEqual(len(r["loss_history"]),6)

    def test_history_independent(self):
        r=gradient_descent(f_vector,df_vector,[8,5],n_iterations=3)
        assert_allclose(r["point_history"][0],[8,5])
        self.assertFalse(np.shares_memory(r["point_history"][0],r["point_history"][1]))

    def test_no_input_mutation(self):
        p=np.array([8.,5.])
        gradient_descent(f_vector,df_vector,p)
        assert_allclose(p,[8,5])

    def test_monotonic_loss(self):
        r=gradient_descent(f_vector,df_vector,[8,5])
        self.assertTrue(np.all(np.diff(r["loss_history"])<=1e-12))


class TestRegressionMath(unittest.TestCase):
    def setUp(self):
        self.X=np.array([1.,2.,3.,4.])
        self.y=np.array([3.,5.,7.,9.])

    def test_initial_loss(self):
        self.assertAlmostEqual(linear_regression_loss([0,0],self.X,self.y),41)

    def test_perfect_loss(self):
        self.assertEqual(linear_regression_loss([2,1],self.X,self.y),0)

    def test_initial_gradient(self):
        assert_allclose(linear_regression_gradient([0,0],self.X,self.y),[-35,-12])

    def test_perfect_gradient(self):
        assert_allclose(linear_regression_gradient([2,1],self.X,self.y),[0,0])

    def test_gradient_check(self):
        for p in ([0.,0.],[.7,2.],[-1.,4.]):
            with self.subTest(params=p):
                r=verify_gradient(lambda a:linear_regression_loss(a,self.X,self.y),
                                  lambda a:linear_regression_gradient(a,self.X,self.y),p)
                self.assertTrue(r["verified"])
                self.assertLess(r["relative_error"],1e-6)


class TestTraining(unittest.TestCase):
    def test_training_parameters(self):
        r=train_linear_regression([1,2,3,4],[3,5,7,9])
        assert_allclose([r["weight"],r["bias"]],[2,1],atol=.005)
        self.assertAlmostEqual(r["initial_loss"],41)
        self.assertLess(r["final_loss"],1e-5)

    def test_history(self):
        r=train_linear_regression([1,2,3,4],[3,5,7,9],n_iterations=8)
        self.assertEqual(r["n_iterations"],8)
        self.assertEqual(len(r["parameter_history"]),9)
        self.assertEqual(len(r["loss_history"]),9)
        self.assertAlmostEqual(r["final_loss"],r["loss_history"][-1])
        assert_allclose(r["parameter_history"][-1],[r["weight"],r["bias"]])

    def test_custom_learning_rate(self):
        r=train_linear_regression([1,2,3,4],[3,5,7,9],learning_rate=.01,n_iterations=1)
        assert_allclose([r["weight"],r["bias"]],[.35,.12])

    def test_negative_slope(self):
        X=np.array([-2.,-1.,0.,1.,2.])
        y=-3*X+4
        r=train_linear_regression(X,y)
        assert_allclose([r["weight"],r["bias"]],[-3,4],atol=1e-6)

    def test_noisy_data_matches_least_squares(self):
        X=np.array([-2.,-1.,0.,1.,2.])
        y=np.array([5.,1.,2.,-1.,-2.])
        expected=np.linalg.lstsq(np.column_stack([X,np.ones(X.size)]),y,rcond=None)[0]
        r=train_linear_regression(X,y)
        assert_allclose([r["weight"],r["bias"]],expected,atol=1e-6)

    def test_training_does_not_mutate_inputs(self):
        X=np.array([1.,2.,3.,4.])
        y=2*X+1
        train_linear_regression(X,y,n_iterations=10)
        assert_allclose(X,[1,2,3,4])
        assert_allclose(y,[3,5,7,9])


if __name__=="__main__":
    unittest.main()
