# COMPARISON — PyTorch vs TensorFlow

> Cung 1 bai toan (du doan default tu 12 feature), cung dataset (`data/train|test.csv`),
> cung kien truc MLP (12-32-16-1, BatchNorm+Dropout). Khac nhau o framework/API.
> PyTorch chay local (Python 3.14); TensorFlow chay trong Docker (TF chua ho tro 3.14).

| Tieu chi | PyTorch | TensorFlow/Keras |
| --- | --- | --- |
| Framework | PyTorch | TensorFlow/Keras |
| Version | 2.12.0+cpu | 2.18.0 |
| API style | manual training loop (zero_grad/backward/step) + DataLoader | model.fit + tf.data + EarlyStopping callback |
| Test accuracy | 0.8625 | 0.8604 |
| Test loss (BCE) | 0.3142 | 0.3148 |
| Acc sau reload | 0.8625 | 0.8604 |
| So tham so | 1025 | 1089 |
| Epochs | 15 | 15 |
| Train time (s) | 30.7 | 33.0 |
| LOC train script | 80 | 62 |
| Device | cpu | cpu |

## Nhan xet (thang)
- **Ket qua tuong duong**: cung kien truc + data -> accuracy sat nhau (khac biet nho do init/seed khac engine).
- **PyTorch**: training loop tay (zero_grad/backward/step) -> kiem soat ro tung buoc, hop nghien cuu.
- **TensorFlow/Keras**: `model.fit` + callback (EarlyStopping) -> nhanh gon, it code hon cho luong chuan.
- **Port qua lai duoc**: cung mo hinh, chuyen framework chi la doi API -> chung minh hieu ban chat, khong hoc vet 1 thu vien.
- **So tham so lech nhe (1025 vs 1089)**: cung kien truc; TF `count_params` tinh ca running_mean/var cua BatchNorm (non-trainable), con PyTorch `parameters()` khong dem buffer do (64 = 2x32). Khong phai khac model.

_Sinh boi `src/compare.py`._