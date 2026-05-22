from abc import abstractmethod
import numpy as np


class scheduler():
    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.step_count = 0

    @abstractmethod
    def step():
        pass


class StepLR(scheduler):
    def __init__(self, optimizer, step_size=30, gamma=0.1) -> None:
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma

    def step(self) -> None:
        self.step_count += 1
        if self.step_count >= self.step_size:
            self.optimizer.init_lr *= self.gamma
            self.step_count = 0


class MultiStepLR(scheduler):
    def __init__(self, optimizer, milestones, gamma=0.1):
        super().__init__(optimizer)
        # 保存学习率衰减的轮次列表
        self.milestones = sorted(milestones)
        self.gamma = gamma
        # 记录当前使用到第几个里程碑
        self.milestone_idx = 0

    def step(self):
        self.step_count += 1
        # 判断是否到达衰减轮次
        if self.milestone_idx < len(self.milestones) and self.step_count == self.milestones[self.milestone_idx]:
            self.optimizer.init_lr *= self.gamma
            self.milestone_idx += 1


class ExponentialLR(scheduler):
    def __init__(self, optimizer, gamma=0.95):
        super().__init__(optimizer)
        self.gamma = gamma

    def step(self):
        # 每一步学习率乘以gamma，指数下降
        self.optimizer.init_lr *= self.gamma