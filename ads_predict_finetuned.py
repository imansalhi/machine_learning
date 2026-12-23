from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

checkpoint_path = Path(__file__).with_name("ads_parsbert_finetuned.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

labels = checkpoint["labels"]
model_name = checkpoint["model_name"]
head_state_dict = checkpoint["head_state_dict"]
last_block_state_dict = checkpoint["last_block_state_dict"]

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.encoder.layer[-1].load_state_dict(last_block_state_dict)
model.eval()
head = torch.nn.Linear(model.config.hidden_size, len(labels))
head.load_state_dict(checkpoint["head_state_dict"])
head.eval()


@torch.no_grad()
def predict_category(text):
    inputs = tokenizer([text], truncation=True, return_tensors="pt")
    features = model(**inputs).last_hidden_state[:, 0, :]
    predict_id = head(features).argmax(dim=1).item()
    return labels[predict_id]
