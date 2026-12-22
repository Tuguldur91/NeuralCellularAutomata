"""  
nca.py


"""



import torch
import torch.nn as nn
import torch.nn.functional as F

def create_seed(
    batch_size = 1,
    channels = 16,
    height = 48,
    width = 48,
    device = "cpu"
):
    state = torch.zeros(
        batch_size,
        channels,
        height,
        width,
        device=device
    )
    
    state[:, 3:, height // 2, width // 2] = 1.0
    
    return state