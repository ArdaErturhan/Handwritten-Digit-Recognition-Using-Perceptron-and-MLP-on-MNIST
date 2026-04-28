# Handwritten Digit Recognition — Perceptron & MLP on MNIST

**Student:** Arda Erturhan (220504001)  
**Instructor:** Prof. Dr. Sırma YAVUZ

---

## Overview

A desktop application that recognises handwritten digits (0–9) using two neural network
models implemented **entirely from scratch** — no ML frameworks (scikit-learn, TensorFlow,
PyTorch, etc.) are used anywhere.

| Model | Approach |
|---|---|
| **Single-Layer Perceptron** | Linear classifier, step activation, perceptron learning rule |
| **Multi-Layer Perceptron (MLP)** | Backpropagation, ReLU/Sigmoid, Softmax, cross-entropy, mini-batch SGD |

---

## Project Structure

```
digit_recognition/
├── main.py          ← entry point  (run this)
├── perceptron.py    ← MulticlassPerceptron + BinaryPerceptron
├── mlp.py           ← MLP with backpropagation
├── data_loader.py   ← MNIST CSV loading & normalisation
├── logic_gates.py   ← Bonus: AND / OR / NAND / XOR demo
└── gui.py           ← Tkinter desktop GUI (4 tabs)
```

---

## Setup

### 1. Install dependencies

```bash
pip install numpy pandas matplotlib
# tkinter ships with Python (on Ubuntu: sudo apt install python3-tk)
```

### 2. Download the MNIST dataset

Go to: <https://www.kaggle.com/datasets/oddrationale/mnist-in-csv>  
Download **mnist_train.csv** (60 000 samples) and **mnist_test.csv** (10 000 samples).

### 3. Run

```bash
cd digit_recognition
python main.py
```

---

## GUI Tabs

### 🎓 Training
- Select **Perceptron** or **MLP**
- Set hyperparameters: learning rate, epochs, batch size (MLP), hidden layer sizes, activation
- Browse and load your CSV files (limit samples for quick experiments)
- Click **Train Model** — live loss/accuracy plots update each epoch
- Click **Stop** to interrupt at any time

### ✏️ Test / Draw
- Draw a digit on the black canvas with your mouse
- Click **Predict** to see the model's answer
- MLP shows a full probability bar chart; Perceptron shows the argmax class

### 📊 Confusion Matrix
- Generate a 10×10 confusion matrix for the test or train split
- Overall accuracy is shown in the title

### ⚡ Logic Gates (Bonus)
- Train a BinaryPerceptron on AND, OR, NAND, or XOR
- Decision boundary is plotted in 2-D input space
- XOR demo shows why it cannot converge (not linearly separable)

---

## Implementation Notes

### Libraries used and why
| Library | Used for |
|---|---|
| **NumPy** | Matrix/vector operations only (dot products, element-wise math) |
| **Pandas** | Reading CSV files only |
| **Matplotlib** | Plotting (loss curves, confusion matrix, decision boundaries) |
| **Tkinter** | Desktop GUI |

### Perceptron learning rule (multi-class)
```
For each sample x with true label y:
  pred = argmax(W · x + b)
  if pred ≠ y:
      W[y]    += lr * x      # strengthen correct class
      W[pred] -= lr * x      # penalise wrong class
      b[y]    += lr
      b[pred] -= lr
```

### MLP Backpropagation
```
Forward:  z_l = W_l · a_{l-1} + b_l
          a_l = activation(z_l)       [ReLU or Sigmoid]
          a_L = softmax(z_L)          [output layer]

Loss:     L = -mean( Σ_c  y_c · log(a_L_c) )   [cross-entropy]

Backward: δ_L   = a_L - y                        [combined softmax+CE gradient]
          δ_l   = (W_{l+1}ᵀ δ_{l+1}) ⊙ act'(z_l)
          dW_l  = δ_l · a_{l-1}ᵀ / m
          db_l  = sum(δ_l, axis=1) / m

Update:   W_l  -= lr * dW_l
          b_l  -= lr * db_l
```

### Weight initialisation
- **ReLU** → He:     `scale = √(2 / fan_in)`
- **Sigmoid** → Xavier: `scale = √(1 / fan_in)`

---

## Expected Accuracy (rough guide)

| Model | Train samples | Epochs | Approx. Test Accuracy |
|---|---|---|---|
| Perceptron | 10 000 | 20 | ~80–85 % |
| MLP [784→128→64→10] ReLU | 10 000 | 20 | ~93–96 % |
| MLP [784→128→64→10] ReLU | 60 000 | 30 | ~97–98 % |
