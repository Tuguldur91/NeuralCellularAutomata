from nca import create_seed
import torch

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

state = create_seed(device=device)

print("Shape:", state.shape)
print("Center cell:", state[0, :, 24, 24])
print("Corner cell:", state[0, :, 0, 0])
print("Device:", state.device)
