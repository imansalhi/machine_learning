from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

checkpoint_path = Path(__file__).with_name("ads_parsbert_head.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

labels = checkpoint["labels"]
model_name = checkpoint["model_name"]

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

head = torch.nn.Linear(model.config.hidden_size, len(labels))
head.load_state_dict(checkpoint["head_state_dict"])
head.eval()


@torch.no_grad()
def predict_category(text: str) -> str:
    inputs = tokenizer([text], truncation=True, return_tensors="pt")
    features = model(**inputs).last_hidden_state[:, 0, :]
    predicted_id = head(features).argmax(dim=1).item()
    return labels[predicted_id]

@torch.no_grad()
def predict_category_scores(text):
    inputs = tokenizer([text], truncation=True, return_tensors="pt")
    features = model(**inputs).last_hidden_state[:, 0, :]
    scores = head(features).squeeze(0)
    return zip(labels, scores.tolist())


if __name__ == "__main__":
    print(predict_category("کاور سامسونگ S23"))
