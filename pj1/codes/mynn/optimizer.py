from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)

    def step(self):
        # 正确的 SGD + 权重衰减
        for layer in self.model.layers:
            if layer.optimizable:
                for key in layer.params.keys():
                    # 标准 SGD 更新
                    layer.params[key] -= self.init_lr * layer.grads[key]

                    # L2 权重衰减（正确写法）
                    if layer.weight_decay:
                        layer.params[key] *= (1.0 - self.init_lr * layer.weight_decay_lambda)


class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu=0.9):
        super().__init__(init_lr, model)
        self.mu = mu
        self.velocity = {}
        for layer in self.model.layers:
            if layer.optimizable:
                for key in layer.params.keys():
                    self.velocity[(id(layer), key)] = np.zeros_like(layer.params[key])

    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                for key in layer.params.keys():
                    v = self.velocity[(id(layer), key)]
                    v = self.mu * v + self.init_lr * layer.grads[key]
                    self.velocity[(id(layer), key)] = v
                    layer.params[key] -= v

                    if layer.weight_decay:
                        layer.params[key] *= (1.0 - self.init_lr * layer.weight_decay_lambda)