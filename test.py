import re
import torch
from torch import nn
from pathlib import Path

x= torch.zeros(3,4,100)
head=nn.Linear(x.shape[-1],3)
head(x)
tens = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
print(Path(__file__).with_name("ads_parsbert_head0.pt"))
      