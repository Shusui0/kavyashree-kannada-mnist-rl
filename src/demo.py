"""Interactive Tkinter + PIL drawing demo for Kannada digit recognition.

Loads the trained PyTorch CNN checkpoint from models/cnn_model.pt and predicts
drawn Kannada digits (0-9) in real time.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Compact 2D CNN for 28x28 grayscale Kannada digits."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def launch_demo(project_dir: Path | None = None) -> None:
    """Open the Tkinter canvas window and predict drawn Kannada digits."""
    import tkinter as tk
    from PIL import Image, ImageDraw

    root_dir = project_dir or Path(__file__).resolve().parent.parent
    ckpt_path = root_dir / "models" / "cnn_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing trained CNN checkpoint at {ckpt_path}. Run `python src/run.py` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SmallCNN(num_classes=10).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    canvas_size = 280
    image = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(image)

    window = tk.Tk()
    window.title("Kannada Digit Recognizer (CNN Demo)")
    window.resizable(False, False)

    pred_var = tk.StringVar(value="Draw a Kannada digit (0-9)")
    canvas = tk.Canvas(window, width=canvas_size, height=canvas_size, bg="black", cursor="cross")
    canvas.pack(padx=12, pady=10)

    label = tk.Label(window, textvariable=pred_var, font=("Sans", 13, "bold"))
    label.pack(pady=(0, 8))

    last_pos: list[int | None] = [None, None]

    def paint(event: tk.Event) -> None:
        r = 10
        x, y = event.x, event.y
        if last_pos[0] is not None and last_pos[1] is not None:
            canvas.create_line(last_pos[0], last_pos[1], x, y, fill="white", width=2 * r, capstyle=tk.ROUND)
            draw.line([last_pos[0], last_pos[1], x, y], fill=255, width=2 * r)
        else:
            canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
            draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        last_pos[0], last_pos[1] = x, y

    def reset_pos(_event: tk.Event) -> None:
        last_pos[0], last_pos[1] = None, None
        predict_digit()

    def predict_digit() -> None:
        small = image.resize((28, 28), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        if arr.max() < 0.05:
            pred_var.set("Draw a Kannada digit (0-9)")
            return
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            pred = int(torch.argmax(probs).item())
            conf = float(probs[pred].item()) * 100.0
        pred_var.set(f"Predicted Digit: {pred}  ({conf:.1f}% confidence)")

    def clear_canvas() -> None:
        canvas.delete("all")
        draw.rectangle([0, 0, canvas_size, canvas_size], fill=0)
        pred_var.set("Draw a Kannada digit (0-9)")

    canvas.bind("<B1-Motion>", paint)
    canvas.bind("<ButtonRelease-1>", reset_pos)

    btn_frame = tk.Frame(window)
    btn_frame.pack(pady=(0, 12))
    tk.Button(btn_frame, text="Predict", width=10, command=predict_digit).pack(side=tk.LEFT, padx=6)
    tk.Button(btn_frame, text="Clear", width=10, command=clear_canvas).pack(side=tk.LEFT, padx=6)

    window.mainloop()


if __name__ == "__main__":
    launch_demo()
