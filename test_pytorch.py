import torch
import numpy as np

print("PyTorch version:", torch.__version__)
print("NumPy version:", np.__version__)

print("CUDA available:", torch.cuda.is_available())

x = torch.rand(3, 3)

print("\nTest tensor:")
print(x)

print("\nMatrix multiplication:")
print(torch.matmul(x, x))