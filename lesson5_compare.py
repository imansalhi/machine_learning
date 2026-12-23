from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from train_data import train

model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()


def encode_texts(texts):
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)

    return outputs.last_hidden_state[:, 0, :]


labels = sorted({label for _, label in train})
label_to_id = {label: i for i, label in enumerate(labels)}

X_train = encode_texts([text for text, _ in train])
y_train = torch.tensor(
    [label_to_id[label] for _, label in train],
    dtype=torch.long,
)

torch.manual_seed(42)
head = torch.nn.Linear(X_train.shape[1], len(labels))
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(head.parameters(), lr=0.01)

# آموزش: فقط با آگهی‌های train
for epoch in range(300):
    optimizer.zero_grad()
    logits = head(X_train)
    loss = criterion(logits, y_train)
    loss.backward()
    optimizer.step()

    print(f"epoch {epoch + 1:02d} | train loss: {loss.item():.4f}")

checkpoint_path = Path(__file__).with_name("ads_parsbert_head.pt")

torch.save(
    {
        "head_state_dict": head.state_dict(),
        "labels": labels,
        "model_name": model_name,
    },
    checkpoint_path,
)

print(f"ذخیره شد: {checkpoint_path}")


# ارزیابی: بیرون حلقه، با آگهی‌هایی که head با آن‌ها آموزش ندیده
head.eval()


@torch.no_grad()
def predict_category(text: str) -> str:
    features = encode_texts([text])
    scores = head(features)
    predicted_id = scores.argmax(dim=1).item()
    return labels[predicted_id]
