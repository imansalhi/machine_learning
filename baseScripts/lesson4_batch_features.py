import torch
from transformers import AutoModel, AutoTokenizer

model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def encode_texts(texts):
    inputs=tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs=model(**inputs)

    return outputs.last_hidden_state[:, 0, :]

texts = ["قاب آیفون ۱۳ نو", "پژو ۲۰۶ مدل ۹۸"]
features = encode_texts(texts)
labels = ["موبایل", "لوازم جانبی موبایل", "خودرو", "نامشخص"]
head = torch.nn.Linear(features.shape[-1],len(labels))
logits=head(features)



target = torch.tensor(
    [labels.index("لوازم جانبی موبایل"), labels.index("خودرو")],
    dtype=torch.long,
)

criterion=torch.nn.CrossEntropyLoss()
loss = criterion(logits,target)

optimizer= torch.optim.SGD(head.parameters(),lr=0.01)

optimizer.zero_grad()
loss.backward()
optimizer.step()

with torch.no_grad():
    new_logits=head(features)
    new_loss=criterion(new_logits,target)
      
print("loss before:", loss.item())
print("loss after:", new_loss.item())
print("predicted:", new_logits.argmax(dim=1).tolist())
print("target:", target.tolist())
print("<<<<<<<<@@@@@>>>>>>>>>")

test_examples = [
    ("گلس سامسونگ A54", "لوازم جانبی موبایل"),
    ("پراید مدل ۹۵ کم‌کارکرد", "خودرو"),
]

test_texts=[txt for txt ,_ in test_examples]
test_features=encode_texts(test_texts)
head.eval()

with torch.no_grad():
    test_logits=head(test_features)
    test_predictions=test_logits.argmax(dim=1).tolist()

for (text, actual_label), predicted_id in zip(test_examples, test_predictions):
    print(f"{text} | پیش‌بینی: {labels[predicted_id]} | درست: {actual_label}")