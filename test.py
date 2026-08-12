import torch

ckpt = torch.load("model/best_efficientnetb4.pth", map_location="cpu")

print("Checkpoint Keys:")
print(ckpt.keys())

print("\nModel Name:")
print(ckpt["model_name"])

print("\nFirst 20 weights:")
state_dict = ckpt["model_state_dict"]

for i, k in enumerate(state_dict.keys()):
    print(k)
    if i == 19:
        break