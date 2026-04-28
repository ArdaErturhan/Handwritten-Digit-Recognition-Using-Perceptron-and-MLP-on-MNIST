

import numpy as np


# ═══════════════════════════════════════════════════════════════════════
#  Multi-class Perceptron  (for MNIST digit recognition)
# ═══════════════════════════════════════════════════════════════════════

class MulticlassPerceptron:
   

    def __init__(self, n_features: int = 784, n_classes: int = 10,
                 lr: float = 0.01):
        self.n_features = n_features
        self.n_classes  = n_classes
        self.lr         = lr
        self.W = np.zeros((n_classes, n_features), dtype=np.float64)
        self.b = np.zeros(n_classes, dtype=np.float64)

    # ── Inference ──────────────────────────────────────────────────────

    def _scores(self, X):
        """Raw scores. X: (n, d) → (n, C)"""
        return X @ self.W.T + self.b          # linear activation

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (n, 784) → predicted labels (n,)"""
        return np.argmax(self._scores(X), axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    # ── Training ───────────────────────────────────────────────────────

    def train_epoch(self, X: np.ndarray, y: np.ndarray) -> float:
     
        indices = np.random.permutation(len(X))
        errors  = 0

        for i in indices:
            xi     = X[i]                         # (784,)
            yi     = int(y[i])
            scores = self.W @ xi + self.b         # (C,)
            pred   = int(np.argmax(scores))

            if pred != yi:
                self.W[yi]   += self.lr * xi      # reward true class
                self.b[yi]   += self.lr
                self.W[pred] -= self.lr * xi      # penalise predicted class
                self.b[pred] -= self.lr
                errors       += 1

        return errors / len(X)

    # ── Utility ────────────────────────────────────────────────────────

    def reset(self):
        self.W = np.zeros((self.n_classes, self.n_features), dtype=np.float64)
        self.b = np.zeros(self.n_classes, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════════
#  Binary Perceptron  (for logic-gate demonstration)
# ═══════════════════════════════════════════════════════════════════════

class BinaryPerceptron:
   

    def __init__(self, lr: float = 0.1, max_iter: int = 1000):
        self.lr       = lr
        self.max_iter = max_iter
        self.w        = None
        self.b        = 0.0
        self.converged = False
        self.n_iter    = 0

    # ── Step activation ────────────────────────────────────────────────

    @staticmethod
    def _step(z: float) -> int:
        return 1 if z >= 0 else 0

    # ── Training ───────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train using the perceptron learning rule.

        X: (n_samples, 2)  – binary inputs
        y: (n_samples,)    – binary targets {0, 1}
        """
        n, d      = X.shape
        self.w    = np.zeros(d, dtype=np.float64)
        self.b    = 0.0
        self.converged = False

        for iteration in range(self.max_iter):
            errors = 0
            for xi, yi in zip(X, y):
                pred = self._step(float(np.dot(self.w, xi)) + self.b)
                diff = int(yi) - pred
                if diff != 0:
                    self.w   += self.lr * diff * xi
                    self.b   += self.lr * diff
                    errors   += 1
            self.n_iter = iteration + 1
            if errors == 0:
                self.converged = True
                break

    # ── Inference ──────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = X @ self.w + self.b
        return (scores >= 0).astype(int)

    def decision_score(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b
