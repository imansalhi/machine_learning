import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from torch import nn

from train_data import train

load_dotenv()

api_key = os.getenv("API_KEY")

x = torch.zeros(3, 4, 100)
head = nn.Linear(x.shape[-1], 3)
head(x)
tens = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
print(Path(__file__).with_name("ads_parsbert_head0.pt"))
print(train)


labels = sorted({label for _, label in train})

print(labels)
