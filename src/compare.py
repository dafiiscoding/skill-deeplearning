"""compare.py — doc results/pytorch.json + results/tf.json, sinh COMPARISON.md.

Tinh them so dong code (LOC, bo comment/trong) cua 2 ban train de so sanh do dai.
Chay: python src/compare.py   (sau khi ca 2 ban da train)
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "COMPARISON.md"


def loc(path):
    n = 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and not s.startswith('"""'):
            n += 1
    return n


def main():
    pt = json.loads((RESULTS / "pytorch.json").read_text())
    tf = json.loads((RESULTS / "tf.json").read_text())
    pt["loc_train_script"] = loc(ROOT / "pytorch" / "train_pytorch.py")
    tf["loc_train_script"] = loc(ROOT / "tensorflow" / "train_tf.py")

    rows = [
        ("Framework", pt["framework"], tf["framework"]),
        ("Version", pt["version"], tf["version"]),
        ("API style", pt["api_style"], tf["api_style"]),
        ("Test accuracy", pt["test_accuracy"], tf["test_accuracy"]),
        ("Test loss (BCE)", pt["test_loss"], tf["test_loss"]),
        ("Acc sau reload", pt["acc_after_reload"], tf["acc_after_reload"]),
        ("So tham so", pt["n_params"], tf["n_params"]),
        ("Epochs", pt["epochs"], tf["epochs"]),
        ("Train time (s)", pt["train_time_sec"], tf["train_time_sec"]),
        ("LOC train script", pt["loc_train_script"], tf["loc_train_script"]),
        ("Device", pt["device"], tf["device"]),
    ]

    md = [
        "# COMPARISON — PyTorch vs TensorFlow",
        "",
        "> Cung 1 bai toan (du doan default tu 12 feature), cung dataset (`data/train|test.csv`),",
        "> cung kien truc MLP (12-32-16-1, BatchNorm+Dropout). Khac nhau o framework/API.",
        "> PyTorch chay local (Python 3.14); TensorFlow chay trong Docker (TF chua ho tro 3.14).",
        "",
        "| Tieu chi | PyTorch | TensorFlow/Keras |",
        "| --- | --- | --- |",
    ]
    md += [f"| {k} | {a} | {b} |" for k, a, b in rows]
    md += [
        "",
        "## Nhan xet (thang)",
        "- **Ket qua tuong duong**: cung kien truc + data -> accuracy sat nhau (khac biet nho do init/seed khac engine).",
        "- **PyTorch**: training loop tay (zero_grad/backward/step) -> kiem soat ro tung buoc, hop nghien cuu.",
        "- **TensorFlow/Keras**: `model.fit` + callback (EarlyStopping) -> nhanh gon, it code hon cho luong chuan.",
        "- **Port qua lai duoc**: cung mo hinh, chuyen framework chi la doi API -> chung minh hieu ban chat, khong hoc vet 1 thu vien.",
        "- **So tham so lech nhe (1025 vs 1089)**: cung kien truc; TF `count_params` tinh ca running_mean/var cua "
        "BatchNorm (non-trainable), con PyTorch `parameters()` khong dem buffer do (64 = 2x32). Khong phai khac model.",
        "",
        "_Sinh boi `src/compare.py`._",
    ]
    OUT.write_text("\n".join(md), encoding="utf-8")
    print("Wrote", OUT.name)


if __name__ == "__main__":
    main()
