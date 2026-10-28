
import platform
import sys
import torch
import torchvision

print("Python:", sys.version.split()[0])
print("OS:", platform.system())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Device:", device)

x = torch.randn(10, 10, device=device, requires_grad=True)
loss = (x ** 2).mean()
loss.backward()

print("Backward:", "PASS" if x.grad is not None else "FAIL")

