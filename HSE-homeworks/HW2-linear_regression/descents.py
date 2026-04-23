import numpy as np
from abc import ABC, abstractmethod
from interfaces import LearningRateSchedule, AbstractOptimizer, LinearRegressionInterface


# ===== Learning Rate Schedules =====
class ConstantLR(LearningRateSchedule):
    def __init__(self, lr: float):
        self.lr = lr

    def get_lr(self, iteration: int) -> float:
        return self.lr


class TimeDecayLR(LearningRateSchedule):
    def __init__(self, lambda_: float = 1.0):
        self.s0 = 1
        self.p = 0.5
        self.lambda_ = lambda_

    def get_lr(self, iteration: int) -> float:
        return self.lambda_ * (self.s0 / (self.s0 + iteration)) ** self.p


# ===== Base Optimizer =====
class BaseDescent(AbstractOptimizer, ABC):
    def __init__(self, 
                 lr_schedule: LearningRateSchedule = TimeDecayLR(), 
                 tolerance: float = 1e-6,
                 max_iter: int = 1000
                ):
        self.lr_schedule = lr_schedule
        self.tolerance = tolerance
        self.max_iter = max_iter

        self.iteration = 0
        self.model: LinearRegressionInterface = None

    @abstractmethod
    def _update_weights(self) -> np.ndarray:
        pass

    def _step(self) -> np.ndarray:
        delta = self._update_weights()
        self.iteration += 1
        return delta

    def optimize(self) -> None:
        self.iteration = 0

        loss_history = [self.model.compute_loss()]

        for _ in range(self.max_iter):
            delta = self._step()

            loss_history.append(self.model.compute_loss())

            if (np.isnan(delta).any()) or (delta @ delta < self.tolerance):
                break
        self.model.loss_history = loss_history


# ===== Specific Optimizers =====
class VanillaGradientDescent(BaseDescent):
    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train

        gradient = self.model.compute_gradients(X_train, y_train)
        lr = self.lr_schedule.get_lr(self.iteration)
        w = self.model.w.copy()
        
        self.model.w -= lr * gradient

        return self.model.w - w


class StochasticGradientDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        X = self.model.X_train
        y = self.model.y_train
        X_np = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        y_np = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)

        l = X_np.shape[0]
        batch = np.random.randint(0, l, size=self.batch_size)
        X_batch = X_np[batch]
        y_batch = y_np[batch]

        gradient = self.model.compute_gradients(X_batch, y_batch)
        lr = self.lr_schedule.get_lr(self.iteration)
        w = self.model.w.copy()
        
        self.model.w -= lr * gradient

        return self.model.w - w



class SAGDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_memory = None
        self.grad_sum = None
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        X = self.model.X_train
        y = self.model.y_train
        X_np = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        y_np = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)

        l = X_np.shape[0]
        d = self.model.w.shape[0]

        if self.grad_memory is None:
            self.grad_memory = np.zeros((l, d))
            self.grad_sum = np.zeros(d)
        
        batch = np.random.randint(0, l, size=self.batch_size)
        
        for j in batch:
            g_old = self.grad_memory[j].copy()
            g_new = self.model.compute_gradients(X_np[j:j+1], y_np[j:j+1])

            self.grad_memory[j] = g_new
            self.grad_sum += (g_new - g_old)

        avg_grad = self.grad_sum / l
        lr = self.lr_schedule.get_lr(self.iteration)
        w = self.model.w.copy()

        self.model.w -= lr * avg_grad

        return self.model.w - w


class MomentumDescent(BaseDescent):
    def __init__(self,  *args, beta=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.h = None

    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train

        if self.h is None:
            self.h = np.zeros_like(self.model.w)

        gradient = self.model.compute_gradients(X_train, y_train)
        lr = self.lr_schedule.get_lr(self.iteration)

        self.h = self.beta * self.h + lr * gradient
        w = self.model.w.copy()

        self.model.w -= self.h

        return self.model.w - w


class Adam(BaseDescent):
    def __init__(self, *args, beta1=0.9, beta2=0.999, eps=1e-8, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def _update_weights(self) -> np.ndarray:
        gradient = self.model.compute_gradients()
        lr = self.lr_schedule.get_lr(self.iteration)

        if self.m is None or self.v is None:
            self.m = np.zeros_like(self.model.w)
            self.v = np.zeros_like(self.model.w)

        self.m = self.beta1 * self.m + (1.0 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (gradient ** 2)

        t = self.iteration + 1
        m_hat = self.m / (1.0 - self.beta1 ** t)
        v_hat = self.v / (1.0 - self.beta2 ** t)

        delta = -lr * m_hat / (np.sqrt(v_hat) + self.eps)
        self.model.w += delta

        return delta


# ===== Non-iterative Algorithms ====
class AnalyticSolutionOptimizer(AbstractOptimizer):
    def __init__(self):
        self.model = None
    

    def optimize(self) -> None:
        loss_fn = self.model.loss_function
        self.model.w = loss_fn.analytic_solution(self.model.X_train, self.model.y_train)
