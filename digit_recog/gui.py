"""
gui.py
------
Desktop GUI for Handwritten Digit Recognition (MNIST).

Built with Tkinter + Matplotlib (embedded via FigureCanvasTkAgg).
Uses threading for non-blocking training with a Queue for GUI updates.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import queue
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from data_loader import load_mnist_csv
from perceptron  import MulticlassPerceptron
from mlp         import MLP
from logic_gates import train_gate, plot_decision_boundary, gate_report, GATES


# ═══════════════════════════════════════════════════════════════════════
#  Application
# ═══════════════════════════════════════════════════════════════════════

class DigitRecognitionApp(tk.Tk):

    CANVAS_PX  = 280   # drawing canvas size  (28 × 10)
    GRID_SIZE  = 28    # MNIST image size

    def __init__(self):
        super().__init__()
        self.title("Handwritten Digit Recognition — Perceptron & MLP on MNIST")
        self.geometry("1260x780")
        self.resizable(True, True)
        self.configure(bg="#f4f4f4")

        # ── App state ──────────────────────────────────────────────
        self.model       = None
        self.model_type  = tk.StringVar(value="MLP")
        self.X_train     = None
        self.y_train     = None
        self.X_test      = None
        self.y_test      = None
        self.training    = False
        self.stop_flag   = threading.Event()
        self.queue       = queue.Queue()

        # Training history
        self.train_losses : list = []
        self.train_accs   : list = []
        self.val_accs     : list = []

        # Drawing canvas pixel grid (28×28), float32 [0,1]
        self.canvas_img = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=np.float32)

        self._build_ui()

    # ══════════════════════════════════════════════════════════════
    #  UI construction
    # ══════════════════════════════════════════════════════════════

    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook.Tab", padding=[14, 7],
                        font=("Helvetica", 10, "bold"))
        style.configure("Header.TLabel", font=("Helvetica", 10, "bold"))
        style.configure("Big.TLabel",    font=("Helvetica", 80, "bold"),
                        foreground="#1a73e8")
        style.configure("Pred.TLabel",   font=("Helvetica", 14),
                        foreground="#333")
        style.configure("TButton",       padding=5)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)
        self.notebook = nb

        self.tab_train    = ttk.Frame(nb)
        self.tab_test     = ttk.Frame(nb)
        self.tab_conf_mat = ttk.Frame(nb)
        self.tab_gates    = ttk.Frame(nb)

        nb.add(self.tab_train,    text="🎓  Training")
        nb.add(self.tab_test,     text="✏️  Test / Draw")
        nb.add(self.tab_conf_mat, text="📊  Confusion Matrix")
        nb.add(self.tab_gates,    text="⚡  Logic Gates")

        self._build_training_tab()
        self._build_test_tab()
        self._build_confusion_tab()
        self._build_gates_tab()

    # ══════════════════════════════════════════════════════════════
    #  TAB 1 – Training
    # ══════════════════════════════════════════════════════════════

    def _build_training_tab(self):
        tab = self.tab_train

        # ── Left control panel ────────────────────────────────────
        left = ttk.LabelFrame(tab, text=" Configuration ", padding=10)
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)

        # Model selection
        ttk.Label(left, text="Model", style="Header.TLabel").pack(anchor="w")
        for m in ("Perceptron", "MLP"):
            ttk.Radiobutton(left, text=m, variable=self.model_type,
                            value=m, command=self._on_model_change).pack(anchor="w", padx=8)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)

        # Common hyperparameters
        ttk.Label(left, text="Hyperparameters", style="Header.TLabel").pack(anchor="w")
        self._entry(left, "Learning Rate:", "lr_var", "0.01")
        self._entry(left, "Epochs:",        "epochs_var", "30")

        # MLP-only frame
        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(left, text="MLP Settings", style="Header.TLabel").pack(anchor="w")
        self.mlp_frame = ttk.Frame(left)
        self.mlp_frame.pack(fill="x")
        self._entry(self.mlp_frame, "Batch Size:",              "batch_var",  "64")
        self._entry(self.mlp_frame, "Hidden Layers (e.g. 128,64):", "hidden_var", "128,64")
        ttk.Label(self.mlp_frame, text="Activation:").pack(anchor="w", pady=(4, 0))
        self.act_var = tk.StringVar(value="relu")
        for a in ("relu", "sigmoid"):
            ttk.Radiobutton(self.mlp_frame, text=a.capitalize(),
                            variable=self.act_var, value=a).pack(anchor="w", padx=8)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)

        # Dataset
        ttk.Label(left, text="Dataset", style="Header.TLabel").pack(anchor="w")
        self._file_row(left, "Train CSV:", "train_path_var")
        self._file_row(left, "Test CSV:",  "test_path_var")
        self._entry(left, "Max Train (0 = all):", "max_train_var", "10000")
        self._entry(left, "Max Test  (0 = all):", "max_test_var",  "2000")

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)

        # Action buttons
        self.load_btn  = ttk.Button(left, text="📂  Load Dataset",   command=self._load_dataset)
        self.train_btn = ttk.Button(left, text="▶   Train Model",    command=self._start_training, state="disabled")
        self.stop_btn  = ttk.Button(left, text="⏹   Stop",           command=self._stop_training,  state="disabled")
        self.reset_btn = ttk.Button(left, text="↺   Reset Weights",  command=self._reset_model)
        for b in (self.load_btn, self.train_btn, self.stop_btn, self.reset_btn):
            b.pack(fill="x", pady=2)

        # ── Right panel: status + plots + log ────────────────────
        right = ttk.Frame(tab)
        right.pack(side="right", fill="both", expand=True, padx=(4, 8), pady=8)

        self.status_var = tk.StringVar(value="Ready.  Load a dataset to start.")
        ttk.Label(right, textvariable=self.status_var,
                  foreground="#444").pack(anchor="w", pady=(0, 2))
        self.progress = ttk.Progressbar(right, mode="determinate")
        self.progress.pack(fill="x", pady=(0, 6))

        # Matplotlib: loss + accuracy
        self.train_fig = Figure(figsize=(8, 3.8), dpi=92, facecolor="#fafafa")
        self.ax_loss   = self.train_fig.add_subplot(121)
        self.ax_acc    = self.train_fig.add_subplot(122)
        self._reset_plots()

        self.train_canvas = FigureCanvasTkAgg(self.train_fig, master=right)
        self.train_canvas.get_tk_widget().pack(fill="both", expand=True)

        ttk.Label(right, text="Training Log:", font=("Helvetica", 9, "bold")).pack(anchor="w")
        self.log_box = scrolledtext.ScrolledText(right, height=6,
                                                 font=("Courier", 8),
                                                 state="disabled")
        self.log_box.pack(fill="x")

    # ── helpers ──────────────────────────────────────────────────

    def _entry(self, parent, label, attr, default):
        ttk.Label(parent, text=label).pack(anchor="w", pady=(4, 0))
        var = tk.StringVar(value=default)
        setattr(self, attr, var)
        ttk.Entry(parent, textvariable=var, width=26).pack(anchor="w")

    def _file_row(self, parent, label, attr):
        ttk.Label(parent, text=label).pack(anchor="w", pady=(4, 0))
        var = tk.StringVar()
        setattr(self, attr, var)
        row = ttk.Frame(parent)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=var, width=20).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="…", width=3,
                   command=lambda v=var: self._browse(v)).pack(side="right")

    def _browse(self, var):
        path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            var.set(path)

    def _on_model_change(self):
        if self.model_type.get() == "Perceptron":
            self.mlp_frame.pack_forget()
        else:
            self.mlp_frame.pack(fill="x")

    # ── Dataset loading ───────────────────────────────────────────

    def _load_dataset(self):
        train_path = self.train_path_var.get().strip()
        if not train_path:
            messagebox.showwarning("Warning", "Please select a Training CSV.")
            return
        test_path  = self.test_path_var.get().strip() or None
        max_train  = int(self.max_train_var.get() or 0) or None
        max_test   = int(self.max_test_var.get()  or 0) or None
        try:
            self.status_var.set("Loading dataset …")
            self.update()
            self.X_train, self.y_train, self.X_test, self.y_test = load_mnist_csv(
                train_path, test_path, max_train, max_test)
            n_tr = len(self.X_train)
            n_te = len(self.X_test) if self.X_test is not None else 0
            msg  = f"Dataset loaded — train: {n_tr:,}  test: {n_te:,}  features: {self.X_train.shape[1]}"
            self.status_var.set(msg)
            self._log(msg)
            self.train_btn.configure(state="normal")
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))
            self.status_var.set("Error loading dataset.")

    # ── Training ─────────────────────────────────────────────────

    def _start_training(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Load a dataset first.")
            return
        try:
            lr     = float(self.lr_var.get())
            epochs = int(self.epochs_var.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid learning rate or epoch count.")
            return

        n_feat = self.X_train.shape[1]
        mtype  = self.model_type.get()
        batch  = None

        if mtype == "Perceptron":
            self.model = MulticlassPerceptron(n_features=n_feat, n_classes=10, lr=lr)
            cfg = f"Perceptron | lr={lr} | epochs={epochs}"
        else:
            try:
                batch   = int(self.batch_var.get())
                hidden  = [int(h) for h in self.hidden_var.get().split(",") if h.strip()]
                sizes   = [n_feat] + hidden + [10]
                act     = self.act_var.get()
            except ValueError:
                messagebox.showerror("Error", "Invalid MLP settings.")
                return
            self.model = MLP(layer_sizes=sizes, activation=act, lr=lr)
            cfg = (f"MLP {sizes} | act={act} | lr={lr} | "
                   f"batch={batch} | epochs={epochs}")
            self._log(self.model.summary())

        self.train_losses.clear()
        self.train_accs.clear()
        self.val_accs.clear()
        self._reset_plots()

        self.train_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.training = True
        self.stop_flag.clear()
        self.progress.configure(maximum=epochs, value=0)
        self._log(f"\n{'='*60}\nStarting training: {cfg}\n{'='*60}")

        t = threading.Thread(target=self._train_thread,
                             args=(epochs, batch), daemon=True)
        t.start()
        self.after(150, self._poll_queue)

    def _train_thread(self, epochs, batch_size):
        try:
            for epoch in range(1, epochs + 1):
                if self.stop_flag.is_set():
                    self.queue.put({"type": "stopped"})
                    return

                if isinstance(self.model, MulticlassPerceptron):
                    err = self.model.train_epoch(self.X_train, self.y_train)
                    tloss = float(err)
                    tacc  = 1.0 - float(err)
                else:
                    tloss = self.model.train_epoch(self.X_train, self.y_train, batch_size)
                    tacc  = self.model.accuracy(self.X_train, self.y_train)

                vacc = (self.model.accuracy(self.X_test, self.y_test)
                        if (self.X_test is not None and self.y_test is not None)
                        else None)

                self.queue.put({"type": "progress", "epoch": epoch,
                                "total": epochs, "loss": tloss,
                                "tacc": tacc, "vacc": vacc})

            self.queue.put({"type": "done"})
        except Exception as exc:
            self.queue.put({"type": "error", "msg": str(exc)})

    def _poll_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                t   = msg["type"]
                if t == "progress":
                    ep = msg["epoch"]; tot = msg["total"]
                    tl = msg["loss"]; ta = msg["tacc"]; va = msg["vacc"]
                    self.train_losses.append(tl)
                    self.train_accs.append(ta)
                    if va is not None:
                        self.val_accs.append(va)
                    self.progress["value"] = ep
                    s = f"Epoch {ep}/{tot}  Loss={tl:.4f}  Train={ta:.4f}"
                    if va is not None:
                        s += f"  Val={va:.4f}"
                    self.status_var.set(s)
                    self._log(s)
                    self._update_plots()

                elif t in ("done", "stopped", "error"):
                    self.training = False
                    self.train_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    if t == "done":
                        self.status_var.set("✅  Training complete.")
                        self._log("Training complete.")
                    elif t == "stopped":
                        self.status_var.set("⏹  Stopped by user.")
                        self._log("Training stopped.")
                    else:
                        self.status_var.set(f"❌  Error: {msg['msg']}")
                        messagebox.showerror("Training Error", msg["msg"])
                    return
        except queue.Empty:
            pass

        if self.training:
            self.after(150, self._poll_queue)

    def _stop_training(self):
        self.stop_flag.set()

    def _reset_model(self):
        if self.model is not None:
            self.model.reset()
        self.train_losses.clear(); self.train_accs.clear(); self.val_accs.clear()
        self._reset_plots()
        self.status_var.set("Model weights reset.")
        self._log("Model reset.")

    # ── Plots ─────────────────────────────────────────────────────

    def _reset_plots(self):
        for ax, title, ylabel in [
            (self.ax_loss, "Training Loss",     "Loss / Error Rate"),
            (self.ax_acc,  "Training Accuracy", "Accuracy"),
        ]:
            ax.clear()
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.grid(True, alpha=0.3)
        self.ax_acc.set_ylim(0, 1.02)
        self.train_fig.tight_layout(pad=2.0)
        if hasattr(self, "train_canvas"):
            self.train_canvas.draw()

    def _update_plots(self):
        ep = range(1, len(self.train_losses) + 1)
        self.ax_loss.clear()
        self.ax_loss.plot(ep, self.train_losses, "b-", linewidth=1.5, label="Train Loss")
        self.ax_loss.set_title("Training Loss", fontsize=10)
        self.ax_loss.set_xlabel("Epoch", fontsize=8)
        self.ax_loss.set_ylabel("Loss / Error Rate", fontsize=8)
        self.ax_loss.legend(fontsize=8); self.ax_loss.grid(True, alpha=0.3)

        self.ax_acc.clear()
        self.ax_acc.plot(ep, self.train_accs, "g-", linewidth=1.5, label="Train Acc")
        if self.val_accs:
            ve = range(1, len(self.val_accs) + 1)
            self.ax_acc.plot(ve, self.val_accs, "r--", linewidth=1.5, label="Val Acc")
        self.ax_acc.set_ylim(0, 1.02)
        self.ax_acc.set_title("Accuracy", fontsize=10)
        self.ax_acc.set_xlabel("Epoch", fontsize=8)
        self.ax_acc.set_ylabel("Accuracy", fontsize=8)
        self.ax_acc.legend(fontsize=8); self.ax_acc.grid(True, alpha=0.3)

        self.train_fig.tight_layout(pad=2.0)
        self.train_canvas.draw()

    # ── Log ───────────────────────────────────────────────────────

    def _log(self, msg: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ══════════════════════════════════════════════════════════════
    #  TAB 2 – Test / Draw
    # ══════════════════════════════════════════════════════════════

    def _build_test_tab(self):
        tab = self.tab_test

        # ── Left: drawing canvas ──────────────────────────────────
        left = ttk.LabelFrame(tab, text=" Draw a Digit (0–9) ", padding=10)
        left.pack(side="left", fill="y", padx=8, pady=8)

        self.draw_canvas = tk.Canvas(left,
                                     width=self.CANVAS_PX, height=self.CANVAS_PX,
                                     bg="black", cursor="crosshair",
                                     relief="sunken", bd=2)
        self.draw_canvas.pack(pady=4)
        self.draw_canvas.bind("<B1-Motion>",      self._on_draw)
        self.draw_canvas.bind("<ButtonRelease-1>", lambda e: None)

        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=6)
        ttk.Button(btns, text="🔍  Predict",
                   command=self._predict_drawn).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(btns, text="🗑  Clear",
                   command=self._clear_canvas).pack(side="right", expand=True, fill="x", padx=2)

        ttk.Label(left, text="Brush radius (grid cells):").pack(anchor="w")
        self.brush_var = tk.IntVar(value=2)
        ttk.Scale(left, from_=1, to=5,
                  variable=self.brush_var, orient="horizontal").pack(fill="x")

        # ── Right: result panel ───────────────────────────────────
        right = ttk.LabelFrame(tab, text=" Prediction Result ", padding=10)
        right.pack(side="right", fill="both", expand=True, padx=8, pady=8)

        self.pred_digit  = ttk.Label(right, text="?", style="Big.TLabel")
        self.pred_digit.pack(pady=(20, 0))

        self.pred_info = ttk.Label(right, text="Confidence: —", style="Pred.TLabel")
        self.pred_info.pack()

        self.pred_fig = Figure(figsize=(5.5, 2.8), dpi=92, facecolor="#fafafa")
        self.pred_ax  = self.pred_fig.add_subplot(111)
        self.pred_ax.set_title("Class Probabilities  (MLP only)", fontsize=9)
        self.pred_ax.set_xticks(range(10))
        self.pred_ax.set_ylim(0, 1)

        self.pred_canvas_plot = FigureCanvasTkAgg(self.pred_fig, master=right)
        self.pred_canvas_plot.get_tk_widget().pack(fill="both", expand=True, pady=8)

        ttk.Label(right,
                  text="Tip: draw a large, centred digit for best results.",
                  foreground="gray").pack()

    # ── Drawing ───────────────────────────────────────────────────

    def _on_draw(self, event):
        cx, cy = event.x, event.y
        r      = self.brush_var.get()          # grid-cell radius
        r_px   = r * 10                        # canvas pixel radius
        self.draw_canvas.create_oval(cx - r_px, cy - r_px,
                                     cx + r_px, cy + r_px,
                                     fill="white", outline="")
        # Update pixel grid
        gx = min(max(cx // 10, 0), 27)
        gy = min(max(cy // 10, 0), 27)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < 28 and 0 <= ny < 28:
                    self.canvas_img[ny, nx] = 1.0

    def _clear_canvas(self):
        self.draw_canvas.delete("all")
        self.canvas_img[:] = 0.0
        self.pred_digit.configure(text="?")
        self.pred_info.configure(text="Confidence: —")
        self.pred_ax.clear()
        self.pred_ax.set_title("Class Probabilities  (MLP only)", fontsize=9)
        self.pred_ax.set_xticks(range(10))
        self.pred_ax.set_ylim(0, 1)
        self.pred_canvas_plot.draw()

    def _preprocess_canvas(self, img):
        """
        MNIST tarzı on isleme:
        1. Kirp  2. 20x20 boyutlandir  3. 28x28 ortala
        Yumuşatma kasıtlı olarak çok hafif tutuldu —
        agresif smoothing ince rakamlari (1, 7) bozuyor.
        """
        if img.max() < 0.1:
            return img.flatten().reshape(1, -1)

        # 1. Bounding box
        rows = np.any(img > 0.05, axis=1)
        cols = np.any(img > 0.05, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        pad = 1
        rmin = max(0, rmin - pad); rmax = min(27, rmax + pad)
        cmin = max(0, cmin - pad); cmax = min(27, cmax + pad)
        cropped = img[rmin:rmax+1, cmin:cmax+1].copy()

        # 2. En-boy oranini koruyarak 20x20 icerisine sigdir
        h, w = cropped.shape
        target = 20
        scale = target / max(h, w)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        resized = np.zeros((nh, nw), dtype=np.float32)
        for i in range(nh):
            for j in range(nw):
                si = min(int(i / scale), h - 1)
                sj = min(int(j / scale), w - 1)
                resized[i, j] = cropped[si, sj]

        # 3. 28x28 ortasina yerlestir
        result = np.zeros((28, 28), dtype=np.float32)
        or_ = (28 - nh) // 2
        oc_ = (28 - nw) // 2
        result[or_:or_+nh, oc_:oc_+nw] = resized

        # 4. Cok hafif 3x3 ortalama (sadece bos piksel bosluklarini doldurur)
        smoothed = result.copy()
        for i in range(1, 27):
            for j in range(1, 27):
                if result[i, j] == 0 and result[i-1:i+2, j-1:j+2].max() > 0.5:
                    smoothed[i, j] = result[i-1:i+2, j-1:j+2].mean() * 0.4

        return np.clip(smoothed, 0, 1).flatten().reshape(1, -1)

    def _predict_drawn(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Train (or load) a model first.")
            return
        x = self._preprocess_canvas(self.canvas_img)

        if isinstance(self.model, MulticlassPerceptron):
            pred = int(self.model.predict(x)[0])
            self.pred_digit.configure(text=str(pred))
            self.pred_info.configure(text="(Perceptron — no probabilities)")
            self.pred_ax.clear()
            self.pred_ax.set_title("Class Probabilities  (MLP only)", fontsize=9)
            self.pred_canvas_plot.draw()
        else:
            proba = self.model.predict_proba(x)[0]   # (10,)
            pred  = int(np.argmax(proba))
            conf  = proba[pred] * 100.0
            self.pred_digit.configure(text=str(pred))
            self.pred_info.configure(text=f"Confidence: {conf:.1f}%")

            colors = ["#1a73e8" if i == pred else "#bbbbbb" for i in range(10)]
            self.pred_ax.clear()
            self.pred_ax.bar(range(10), proba, color=colors)
            self.pred_ax.set_title("Class Probabilities", fontsize=9)
            self.pred_ax.set_xlabel("Digit", fontsize=8)
            self.pred_ax.set_ylabel("P", fontsize=8)
            self.pred_ax.set_xticks(range(10))
            self.pred_ax.set_ylim(0, 1)
            self.pred_fig.tight_layout()
            self.pred_canvas_plot.draw()

    # ══════════════════════════════════════════════════════════════
    #  TAB 3 – Confusion Matrix
    # ══════════════════════════════════════════════════════════════

    def _build_confusion_tab(self):
        tab = self.tab_conf_mat

        ctrl = ttk.Frame(tab)
        ctrl.pack(fill="x", padx=8, pady=8)
        ttk.Button(ctrl, text="📊  Confusion Matrix — Test Set",
                   command=lambda: self._gen_confusion(use_test=True)).pack(side="left", padx=4)
        ttk.Button(ctrl, text="📊  Confusion Matrix — Train Set",
                   command=lambda: self._gen_confusion(use_test=False)).pack(side="left", padx=4)

        self.cm_fig = Figure(figsize=(7, 6), dpi=92, facecolor="#fafafa")
        self.cm_ax  = self.cm_fig.add_subplot(111)
        self.cm_ax.set_title("Confusion Matrix — train a model first", fontsize=11)
        self.cm_canvas = FigureCanvasTkAgg(self.cm_fig, master=tab)
        self.cm_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)

    def _gen_confusion(self, use_test=True):
        if self.model is None:
            messagebox.showwarning("Warning", "Train a model first.")
            return
        if use_test:
            if self.X_test is None or self.y_test is None:
                messagebox.showwarning("Warning",
                    "No labelled test set available.\n"
                    "Load a test CSV that contains a 'label' column.")
                return
            X, y, split = self.X_test, self.y_test, "Test"
        else:
            X, y, split = self.X_train, self.y_train, "Train"

        preds = self.model.predict(X)
        cm = np.zeros((10, 10), dtype=int)
        for t, p in zip(y, preds):
            cm[t, p] += 1
        acc = np.trace(cm) / cm.sum()

        self.cm_ax.clear()
        im = self.cm_ax.imshow(cm, cmap="Blues")
        self.cm_fig.colorbar(im, ax=self.cm_ax, fraction=0.046, pad=0.04)
        self.cm_ax.set_xticks(range(10)); self.cm_ax.set_yticks(range(10))
        self.cm_ax.set_xlabel("Predicted Label", fontsize=10)
        self.cm_ax.set_ylabel("True Label",      fontsize=10)
        self.cm_ax.set_title(
            f"Confusion Matrix ({split} Set)  —  Accuracy: {acc:.4f}",
            fontsize=11)
        thresh = cm.max() * 0.55
        for i in range(10):
            for j in range(10):
                v     = cm[i, j]
                color = "white" if v > thresh else "black"
                self.cm_ax.text(j, i, str(v), ha="center", va="center",
                                fontsize=7, color=color)
        self.cm_fig.tight_layout()
        self.cm_canvas.draw()

    # ══════════════════════════════════════════════════════════════
    #  TAB 4 – Logic Gates
    # ══════════════════════════════════════════════════════════════

    def _build_gates_tab(self):
        tab = self.tab_gates

        # ── Left controls ─────────────────────────────────────────
        left = ttk.LabelFrame(tab, text=" Logic Gate Demo ", padding=10)
        left.pack(side="left", fill="y", padx=8, pady=8)

        ttk.Label(left, text="Gate", style="Header.TLabel").pack(anchor="w")
        self.gate_var = tk.StringVar(value="AND")
        for g in ("AND", "OR", "NAND", "XOR"):
            ttk.Radiobutton(left, text=g, variable=self.gate_var,
                            value=g).pack(anchor="w", padx=8)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        self._entry(left, "Learning Rate:",  "gate_lr_var",   "0.1")
        self._entry(left, "Max Iterations:", "gate_iter_var", "1000")

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=8)
        ttk.Button(left, text="▶  Train Selected Gate",
                   command=self._train_single_gate).pack(fill="x", pady=2)
        ttk.Button(left, text="▶  Train All 4 Gates",
                   command=self._train_all_gates).pack(fill="x", pady=2)

        self.gate_result = scrolledtext.ScrolledText(
            left, height=14, width=28,
            font=("Courier", 8), state="disabled")
        self.gate_result.pack(pady=8, fill="x")

        # ── Right: plot ───────────────────────────────────────────
        right = ttk.Frame(tab)
        right.pack(side="right", fill="both", expand=True, padx=8, pady=8)
        self.gate_fig = Figure(figsize=(7, 5.5), dpi=92, facecolor="#fafafa")
        self.gate_canvas_plt = FigureCanvasTkAgg(self.gate_fig, master=right)
        self.gate_canvas_plt.get_tk_widget().pack(fill="both", expand=True)

    def _gate_params(self):
        try:
            return float(self.gate_lr_var.get()), int(self.gate_iter_var.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid gate parameters.")
            return None, None

    def _train_single_gate(self):
        lr, max_iter = self._gate_params()
        if lr is None:
            return
        gate_name = self.gate_var.get()
        p, acc, preds = train_gate(gate_name, lr=lr, max_iter=max_iter)

        self.gate_fig.clear()
        ax = self.gate_fig.add_subplot(111)
        plot_decision_boundary(ax, p, gate_name, preds)
        self.gate_fig.tight_layout()
        self.gate_canvas_plt.draw()

        report = gate_report(gate_name, p, preds)
        self._gate_log(report)

    def _train_all_gates(self):
        lr, max_iter = self._gate_params()
        if lr is None:
            return
        self.gate_fig.clear()
        all_reports = []
        for idx, gname in enumerate(("AND", "OR", "NAND", "XOR"), 1):
            p, acc, preds = train_gate(gname, lr=lr, max_iter=max_iter)
            ax = self.gate_fig.add_subplot(2, 2, idx)
            plot_decision_boundary(ax, p, gname, preds)
            all_reports.append(gate_report(gname, p, preds))
        self.gate_fig.suptitle("Logic Gate Decision Boundaries",
                               fontsize=12, fontweight="bold")
        self.gate_fig.tight_layout()
        self.gate_canvas_plt.draw()
        self._gate_log("\n\n".join(all_reports))

    def _gate_log(self, msg: str):
        self.gate_result.configure(state="normal")
        self.gate_result.delete("1.0", "end")
        self.gate_result.insert("end", msg)
        self.gate_result.configure(state="disabled")
