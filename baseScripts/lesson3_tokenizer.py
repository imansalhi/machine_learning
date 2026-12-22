import torch
from transformers import AutoModel, AutoTokenizer


# ۱. بارگذاری توکنایزر و مدل پایهٔ ParsBERT
model_name = "HooshvareLab/bert-fa-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

# ۲. تبدیل آگهی به ورودی مدل
text = "قاب آیفون ۱۳ نو"
inputs = tokenizer(text, return_tensors="pt")

# برای ParsBERT گراف گرادیان نمی‌سازیم.
with torch.no_grad():
    outputs = model(**inputs)

features = outputs.last_hidden_state[:, 0, :]  # بردار [CLS] هر آگهی

# ۳. ساخت دسته‌بند و گرفتن امتیازهای اولیه
labels = ["موبایل", "لوازم جانبی موبایل", "خودرو", "نامشخص"]
head = torch.nn.Linear(features.shape[-1], len(labels))
logits = head(features)

print("features.shape:", tuple(features.shape))
print("logits.shape:", tuple(logits.shape))
print("scores before training:")

for label, score in zip(labels, logits[0].detach().tolist()):
    print(f"  {label}: {score:+.3f}")

# ۴. یک قدم آموزش، فقط برای head
target = torch.tensor(
    [labels.index("لوازم جانبی موبایل")],
    dtype=torch.long,
)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(head.parameters(), lr=0.01)

optimizer.zero_grad()
loss = criterion(logits, target)  # logits خام؛ بدون softmax
print("loss before:", loss.item())

loss.backward()
print("head has gradient:", head.weight.grad is not None)

optimizer.step()

# ۵. محاسبهٔ دوبارهٔ loss با همان بردار و head به‌روزشده
with torch.no_grad():
    new_logits = head(features)
    new_loss = criterion(new_logits, target)

print("loss after:", new_loss.item())
