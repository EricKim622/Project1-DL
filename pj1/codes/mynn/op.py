from abc import abstractmethod
import numpy as np


class Layer():
    def __init__(self) -> None:
        self.optimizable = True

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def backward(self):
        pass


class Linear(Layer):
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False,
                 weight_decay_lambda=1e-8) -> None:
        super().__init__()
        # HE 初始化 —— 稳定不爆炸
        scale = np.sqrt(2. / in_dim)
        self.W = np.random.normal(0, scale, size=(in_dim, out_dim))
        self.b = np.zeros((1, out_dim))

        self.grads = {'W': None, 'b': None}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return X @ self.W + self.b

    def backward(self, grad: np.ndarray):
        batch_size = self.input.shape[0]
        self.grads['W'] = self.input.T @ grad / batch_size
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True) / batch_size

        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W

        return grad @ self.W.T

    def clear_grad(self):
        self.grads = {'W': None, 'b': None}


class conv2D(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal,
                 weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        scale = np.sqrt(2. / (in_channels * kernel_size * kernel_size))
        self.W = np.random.normal(0, scale, size=(out_channels, in_channels, kernel_size, kernel_size))
        self.b = np.zeros((1, out_channels, 1, 1))

        self.grads = {'W': None, 'b': None}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input = X
        B, C, H, W = X.shape
        OC, IC, K, _ = self.W.shape
        S = self.stride
        P = self.padding

        out_h = (H + 2 * P - K) // S + 1
        out_w = (W + 2 * P - K) // S + 1

        x_pad = np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)), mode='constant')
        out = np.zeros((B, OC, out_h, out_w), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                h_start = i * S
                h_end = h_start + K
                w_start = j * S
                w_end = w_start + K

                slice_x = x_pad[:, :, h_start:h_end, w_start:w_end]
                out[:, :, i, j] = np.tensordot(slice_x, self.W, axes=([1, 2, 3], [1, 2, 3])) + self.b.squeeze()

        return out

    def backward(self, grads):
        X = self.input
        B, C, H, W = X.shape
        OC, IC, K, _ = self.W.shape
        S = self.stride
        P = self.padding
        _, _, out_h, out_w = grads.shape

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dX_pad = np.zeros((B, C, H + 2 * P, W + 2 * P), dtype=np.float32)
        x_pad = np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)), mode='constant')

        for i in range(out_h):
            for j in range(out_w):
                h_start = i * S
                h_end = h_start + K
                w_start = j * S
                w_end = w_start + K

                g = grads[:, :, i, j].reshape(B, OC, 1, 1)
                slice_x = x_pad[:, :, h_start:h_end, w_start:w_end]

                dW += np.einsum('boc,bcij->ocij', g, slice_x)
                db += np.sum(g, axis=0, keepdims=True)
                dX_pad[:, :, h_start:h_end, w_start:w_end] += np.einsum('boc,ocij->bcij', g, self.W)

        self.grads['W'] = dW / B
        self.grads['b'] = db / B

        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W

        if P > 0:
            dX = dX_pad[:, :, P:-P, P:-P]
        else:
            dX = dX_pad

        return dX

    def clear_grad(self):
        self.grads = {'W': None, 'b': None}


class ReLU(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return np.maximum(X, 0)

    def backward(self, grads):
        return grads * (self.input > 0)


class MultiCrossEntropyLoss(Layer):
    def __init__(self, model=None, max_classes=10) -> None:
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.grads = None
        self.prob = None

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)

    def forward(self, predicts, labels):
        B = predicts.shape[0]

        if self.has_softmax:
            self.prob = softmax(predicts)
        else:
            self.prob = predicts

        log_prob = np.log(self.prob + 1e-10)
        loss = -np.sum(log_prob[np.arange(B), labels]) / B

        self.grads = self.prob.copy()
        self.grads[np.arange(B), labels] -= 1
        self.grads /= B

        return loss

    def backward(self):
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self


class L2Regularization(Layer):
    def __init__(self, model, lambd=1e-4):
        self.model = model
        self.lambd = lambd
        self.optimizable = False

    def forward(self):
        reg_loss = 0.0
        for layer in self.model.layers:
            if hasattr(layer, 'W'):
                reg_loss += 0.5 * self.lambd * np.sum(np.square(layer.W))
        return reg_loss


def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition