"""
logic_gates.py
--------------
Bonus: demonstrates the Binary Perceptron on logic gates.

AND, OR, NAND converge (linearly separable).
XOR does NOT converge – illustrating the perceptron's fundamental limit.
Decision boundaries are plotted in 2-D input space.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from perceptron import BinaryPerceptron

# ── Gate definitions ──────────────────────────────────────────────────

GATES: dict = {
    "AND":  {"X": np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float),
             "y": np.array([0, 0, 0, 1])},
    "OR":   {"X": np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float),
             "y": np.array([0, 1, 1, 1])},
    "NAND": {"X": np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float),
             "y": np.array([1, 1, 1, 0])},
    "XOR":  {"X": np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float),
             "y": np.array([0, 1, 1, 0])},
}

TRUTH_TABLES: dict = {
    "AND":  [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)],
    "OR":   [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)],
    "NAND": [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)],
    "XOR":  [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)],
}


def train_gate(gate_name: str, lr: float = 0.1,
               max_iter: int = 1000) -> tuple:
    """
    Train a BinaryPerceptron on the given logic gate.

    Returns:
        perceptron  : trained BinaryPerceptron instance
        accuracy    : fraction of correctly classified samples
        predictions : predicted labels for the 4 input combos
    """
    gate = GATES[gate_name]
    X, y = gate["X"], gate["y"]
    p = BinaryPerceptron(lr=lr, max_iter=max_iter)
    p.fit(X, y)
    preds = p.predict(X)
    acc   = float(np.mean(preds == y))
    return p, acc, preds


def plot_decision_boundary(ax, perceptron: BinaryPerceptron,
                           gate_name: str, preds: np.ndarray):
    """
    Plot the learned decision boundary and the 4 data points.

    Red/blue background regions show the perceptron's classification
    regions.  ✓/✗ markers show whether each sample is correct.
    """
    gate  = GATES[gate_name]
    X, y  = gate["X"], gate["y"]

    # Build a fine mesh to colour the background
    res  = 300
    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, res),
                          np.linspace(-0.5, 1.5, res))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz   = perceptron.predict(grid).reshape(xx.shape)

    bg_cmap = ListedColormap(["#ffb3b3", "#b3ccff"])
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5],
                cmap=bg_cmap, alpha=0.45)

    # Scatter the 4 data points
    pt_colors  = ["#cc0000" if yi == 0 else "#003399" for yi in y]
    pt_markers = ["o" if yi == 0 else "s" for yi in y]
    for xi, yi_c, yi_m in zip(X, pt_colors, pt_markers):
        ax.scatter(xi[0], xi[1], c=yi_c, marker=yi_m,
                   s=180, edgecolors="black", zorder=5, linewidths=1.5)

    # Annotate each point with input, output and ✓/✗
    for xi, yi_true, yi_pred in zip(X, y, preds):
        ok      = "✓" if yi_true == yi_pred else "✗"
        color   = "#006600" if yi_true == yi_pred else "#cc0000"
        label   = f"({int(xi[0])},{int(xi[1])})→{yi_true} {ok}"
        offx    = 0.08 if xi[0] == 0 else -0.08
        offy    = 0.1
        ha      = "left" if xi[0] == 0 else "right"
        ax.annotate(label, xy=(xi[0], xi[1]),
                    xytext=(xi[0] + offx, xi[1] + offy),
                    fontsize=8, color=color, ha=ha,
                    fontweight="bold")

    # Draw the decision boundary line (w·x + b = 0) if weights are valid
    w = perceptron.w
    b = perceptron.b
    if abs(w[1]) > 1e-9:
        x_line = np.linspace(-0.5, 1.5, 200)
        y_line = -(w[0] * x_line + b) / w[1]
        ax.plot(x_line, y_line, "k--", linewidth=1.5, label="Decision boundary")

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Input A", fontsize=9)
    ax.set_ylabel("Input B", fontsize=9)

    title = f"{gate_name} Gate"
    if gate_name == "XOR":
        title += "  ⚠ NOT linearly separable"
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal")


def gate_report(gate_name: str, perceptron: BinaryPerceptron,
                preds: np.ndarray) -> str:
    """Return a formatted truth-table string for the gate."""
    gate  = GATES[gate_name]
    y     = gate["y"]
    lines = [f"{'A':>3} {'B':>3} {'Expected':>10} {'Got':>5} {'OK':>4}"]
    lines.append("-" * 30)
    for (a, b, exp), got in zip(TRUTH_TABLES[gate_name], preds):
        ok = "✓" if exp == got else "✗"
        lines.append(f"{a:>3} {b:>3} {exp:>10} {got:>5} {ok:>4}")
    acc = float(np.mean(preds == y))
    lines.append(f"\nAccuracy : {acc:.2f}  |  Converged : {perceptron.converged}"
                 f"  |  Iterations : {perceptron.n_iter}")
    if gate_name == "XOR":
        lines.append("XOR requires a non-linear classifier (e.g. MLP).")
    return "\n".join(lines)
