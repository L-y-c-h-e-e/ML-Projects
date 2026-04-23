import numpy as np 
from interfaces import LossFunction, LossFunctionClosedFormMixin, LinearRegressionInterface, AbstractOptimizer
from descents import AnalyticSolutionOptimizer
from typing import Dict, Type, Optional, Callable
from abc import abstractmethod, ABC
from scipy.sparse.linalg import svds



class MSELoss(LossFunction, LossFunctionClosedFormMixin):

    def __init__(self, analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):

        if analytic_solution_func is None:
            self.analytic_solution_func = self._plain_analytic_solution
        else:
            self.analytic_solution_func = analytic_solution_func

        

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        l = X.shape[0]
        e = X @ w - y
        return float((e @ e) / l)

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        l = X.shape[0]
        e = X @ w - y
        return (2.0 / l) * (X.T @ e)

    def analytic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.analytic_solution_func(X, y)
        
    
    @classmethod
    def _plain_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.linalg.inv(X.T @ X) @ (X.T @ y)

    
    @classmethod
    def _svd_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        l, d = X.shape
        k = min(l, d) - 1
        if k <= 0:
            return np.zeros(d)

        U, s, Vt = svds(X, k=k)

        inv_s = np.where(s > 1e-12, 1 / s, 0)
        return Vt.T @ (inv_s * (U.T @ y))


class L2Regularization(LossFunction):
    def __init__(self, core_loss: LossFunction, mu_rate: float = 1.0,
                 analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):
        self.core_loss = core_loss
        self.mu_rate = mu_rate


    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        core_part = self.core_loss.loss(X, y, w)

        w_bias = w.copy() # bias не регуляризируем
        w_bias[-1] = 0.0

        penalty_part = self.mu_rate / 2 * float(w_bias @ w_bias)
        return float(core_part + penalty_part)
    

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        core_part = self.core_loss.gradient(X, y, w)

        w_bias = w.copy() # bias не регуляризируем
        w_bias[-1] = 0.0

        penalty_part = self.mu_rate * w_bias
        return core_part + penalty_part



class CustomLinearRegression(LinearRegressionInterface):
    def __init__(
        self,
        optimizer: AbstractOptimizer,
        # l2_coef: float = 0.0,
        loss_function: LossFunction = MSELoss()
    ):
        self.optimizer = optimizer
        self.optimizer.set_model(self)

        # self.l2_coef = l2_coef
        self.loss_function = loss_function
        self.loss_history = []
        self.w = None
        self.X_train = None
        self.y_train = None
        

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w


    def compute_gradients(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> np.ndarray:
        X = self.X_train if X_batch is None else X_batch
        y = self.y_train if y_batch is None else y_batch

        return self.loss_function.gradient(X, y, self.w)


    def compute_loss(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> float:
        X = self.X_train if X_batch is None else X_batch
        y = self.y_train if y_batch is None else y_batch

        return float(self.loss_function.loss(X, y, self.w))


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X_train, self.y_train = X, y

        if self.w is None:
            self.w = np.zeros(X.shape[1], dtype=float)

        self.loss_history = []
        self.optimizer.optimize()

