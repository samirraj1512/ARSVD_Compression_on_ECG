import torch

from src.model import Candidate1CNN


model = Candidate1CNN()

x = torch.randn(4, 12, 1000)

output = model(x)

print("Output shape:", output.shape)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("Parameters:", parameters)
print("Model size:", parameters * 4 / (1024 ** 2), "MB")