
import numpy as np


class MLP:
    """
    Flexible Multi-Layer Perceptron trained with mini-batch SGD + Backprop.

    Architecture
    ────────────
    Input layer  →  Hidden layer(s)  →  Output layer (Softmax)
                    ReLU or Sigmoid

    Loss function : Cross-entropy
    Optimiser     : Mini-batch Stochastic Gradient Descent
    """

    def __init__(self, layer_sizes: list, activation: str = 'relu',
                 lr: float = 0.01):
        """
        Args:
            layer_sizes : e.g. [784, 128, 64, 10]
            activation  : 'relu' or 'sigmoid' (applied to hidden layers)
            lr          : learning rate
        """
        assert len(layer_sizes) >= 2, "Need at least input + output sizes."
        self.layer_sizes     = layer_sizes
        self.activation_name = activation
        self.lr              = lr
        self._init_weights()

    # ════════════════════════════════════════════════════════════════
    #  Weight initialisation
    # ════════════════════════════════════════════════════════════════

    def _init_weights(self):
        """
        He initialisation for ReLU; Xavier/Glorot for Sigmoid.
        Biases start at zero.
        """
        self.W: list = []
        self.b: list = []
        for i in range(len(self.layer_sizes) - 1):
            fan_in  = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            scale = (np.sqrt(2.0 / fan_in) if self.activation_name == 'relu'
                     else np.sqrt(1.0 / fan_in))
            self.W.append(np.random.randn(fan_out, fan_in) * scale)
            self.b.append(np.zeros((fan_out, 1)))

    # ════════════════════════════════════════════════════════════════
    #  Activation functions
    # ════════════════════════════════════════════════════════════════

    def _act(self, z: np.ndarray) -> np.ndarray:
        if self.activation_name == 'relu':
            return np.maximum(0.0, z)
        # sigmoid
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

    def _act_prime(self, z: np.ndarray) -> np.ndarray:
        """Derivative of hidden-layer activation w.r.t. pre-activation z."""
        if self.activation_name == 'relu':
            return (z > 0).astype(np.float64)
        s = self._act(z)
        return s * (1.0 - s)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        """Numerically stable column-wise softmax. z: (C, m)"""
        z_s  = z - np.max(z, axis=0, keepdims=True)
        e    = np.exp(z_s)
        return e / (np.sum(e, axis=0, keepdims=True) + 1e-12)

    # ════════════════════════════════════════════════════════════════
    #  Forward pass
    # ════════════════════════════════════════════════════════════════

    def _forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass.

        X : (n_features, batch_size)

        Caches pre-activations (z) and post-activations (a) for backprop.
        Returns output probabilities (n_classes, batch_size).
        """
        a = X
        self._cache_a: list = [a]   # a[0] = input
        self._cache_z: list = []    # z[i] = pre-activation of layer i+1

        n = len(self.W)
        for i in range(n - 1):                     # hidden layers
            z = self.W[i] @ a + self.b[i]
            self._cache_z.append(z)
            a = self._act(z)
            self._cache_a.append(a)

        z = self.W[-1] @ a + self.b[-1]           # output layer (pre-softmax)
        self._cache_z.append(z)
        a = self._softmax(z)
        self._cache_a.append(a)

        return a                                   # (C, m)

    # ════════════════════════════════════════════════════════════════
    #  Backward pass (Backpropagation)
    # ════════════════════════════════════════════════════════════════

    def _backward(self, y_onehot: np.ndarray):
        """
        Backpropagation.

        y_onehot : (n_classes, batch_size)  one-hot encoded targets

        Returns dW, db – lists of gradients matching self.W, self.b.

        Derivation
        ──────────
        Output layer  : δ_L   = ŷ − y          (softmax + cross-entropy)
        Hidden layer  : δ_l   = (Wₗ₊₁ᵀ δₗ₊₁) ⊙ σ'(zₗ)
        Weight grad   : dWₗ   = δₗ aₗ₋₁ᵀ / m
        Bias grad     : dbₗ   = mean(δₗ, axis=1)
        """
        m  = y_onehot.shape[1]
        n  = len(self.W)
        dW = [None] * n
        db = [None] * n

        # Output-layer error (combined softmax + cross-entropy gradient)
        delta = self._cache_a[-1] - y_onehot      # (C, m)

        for i in range(n - 1, -1, -1):
            dW[i] = (delta @ self._cache_a[i].T) / m
            db[i] = np.sum(delta, axis=1, keepdims=True) / m

            if i > 0:
                # Propagate error to layer below
                delta = (self.W[i].T @ delta) * self._act_prime(self._cache_z[i - 1])

        return dW, db

    # ════════════════════════════════════════════════════════════════
    #  Parameter update (SGD)
    # ════════════════════════════════════════════════════════════════

    def _update(self, dW: list, db: list):
        for i in range(len(self.W)):
            self.W[i] -= self.lr * dW[i]
            self.b[i] -= self.lr * db[i]

    # ════════════════════════════════════════════════════════════════
    #  Public training API
    # ════════════════════════════════════════════════════════════════

    def train_batch(self, X_batch: np.ndarray, y_batch: np.ndarray) -> float:
        """
        Forward + Backward + Update on one mini-batch.

        X_batch : (n_features, m)
        y_batch : (m,)  integer class labels

        Returns cross-entropy loss (scalar).
        """
        m        = len(y_batch)
        n_cls    = self.layer_sizes[-1]
        y_oh     = np.zeros((n_cls, m))
        y_oh[y_batch, np.arange(m)] = 1.0

        out  = self._forward(X_batch)
        loss = -np.mean(np.sum(y_oh * np.log(np.clip(out, 1e-10, 1.0)), axis=0))

        dW, db = self._backward(y_oh)
        self._update(dW, db)

        return float(loss)

    def train_epoch(self, X: np.ndarray, y: np.ndarray,
                    batch_size: int = 64) -> float:
        """
        One full epoch of mini-batch SGD over the training set.

        X : (n_samples, n_features)
        y : (n_samples,)

        Returns mean cross-entropy loss over the epoch.
        """
        n       = len(X)
        idx     = np.random.permutation(n)
        total   = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            batch_idx   = idx[start: start + batch_size]
            loss        = self.train_batch(X[batch_idx].T, y[batch_idx])
            total      += loss
            n_batches  += 1

        return total / n_batches

    # ════════════════════════════════════════════════════════════════
    #  Inference
    # ════════════════════════════════════════════════════════════════

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (n, 784) → predicted class labels (n,)"""
        return np.argmax(self._forward(X.T), axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """X: (n, 784) → class probabilities (n, 10)"""
        return self._forward(X.T).T

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    def cross_entropy_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        m   = len(y)
        out = self._forward(X.T)
        yoh = np.zeros((self.layer_sizes[-1], m))
        yoh[y, np.arange(m)] = 1.0
        return float(-np.mean(np.sum(yoh * np.log(np.clip(out, 1e-10, 1.0)), axis=0)))

    # ════════════════════════════════════════════════════════════════
    #  Utility
    # ════════════════════════════════════════════════════════════════

    def reset(self):
        """Re-initialise weights (allows re-training from scratch)."""
        self._init_weights()

    def summary(self) -> str:
        lines = ["MLP Architecture"]
        lines.append(f"  Activation : {self.activation_name}")
        lines.append(f"  LR         : {self.lr}")
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            lines.append(f"  Layer {i+1:2d}  :  W={w.shape}  b={b.shape}")
        total = sum(w.size + b.size for w, b in zip(self.W, self.b))
        lines.append(f"  Total parameters: {total:,}")
        return "\n".join(lines)
