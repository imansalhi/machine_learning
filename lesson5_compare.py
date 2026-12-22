import torch
from transformers import AutoModel, AutoTokenizer
from pathlib import Path


model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()

# train = [
#     ("قاب آیفون ۱۳ نو", "لوازم جانبی موبایل"),
#     ("پژو ۲۰۶ مدل ۹۸", "خودرو"),
# ]

# test = [
#     ("گلس سامسونگ A54", "لوازم جانبی موبایل"),
#     ("پراید مدل ۹۵ کم‌کارکرد", "خودرو"),
# ]

# این مثال‌ها فقط برای یادگیری‌اند، نه سنجش کیفیت واقعی محصول.
train = [
    ("آیفون ۱۳ تمیز ۱۲۸ گیگ", "موبایل"),
    ("گوشی سامسونگ A54", "موبایل"),
    ("فروش گوشی آیفون سالم", "موبایل"),
    ("موبایل شیائومی نو", "موبایل"),
    ("گوشی آیفون با جعبه و شارژر", "موبایل"),
    ("فروش سامسونگ به همراه شارژر", "موبایل"),
    ("قاب آیفون ۱۳ نو", "لوازم جانبی موبایل"),
    ("شارژر سامسونگ اصل دارای", "لوازم جانبی موبایل"),
    ("گلس گوشی شیائومی", "لوازم جانبی موبایل"),
    ("کاور گوشی سامسونگ", "لوازم جانبی موبایل"),
    ("فروش کاور آیفون", "لوازم جانبی موبایل"),
    ("هندزفری برای موبایل", "لوازم جانبی موبایل"),
    ("فروش پراید مدل ۹۸", "خودرو"),
    ("پژو ۲۰۶ کم کارکرد", "خودرو"),
    ("ماشین رانا مدل ۱۴۰۰", "خودرو"),
    ("فروش رانا سالم ضمانت نامه یک ساله ", "خودرو"),
    ("خودرو پژو تمیز ضمانت  بدون رنگ", "خودرو"),
    ("پراید با بیمه", "خودرو"),
    (" دوچرخه کودک سالم با ضمانت", "نامشخص"),
    ("میز چوبی دست دوم", "نامشخص"),
    ("کتاب داستان نو", "نامشخص"),
    ("صندلی اداری", "نامشخص"),
    ("گوشی پیکسل ۷ سالم، قاب هم همراهشه", "موبایل"),
    ("فقط قاب پیکسل ۷، بدون گوشی", "لوازم جانبی موبایل"),
    ("فروش گوشی گلکسی A55 سالم، ۲۵۶ گیگ", "موبایل"),
    ("قاب ژله‌ای مخصوص گلکسی A55", "لوازم جانبی موبایل"),
    (
    "گوشی شیائومی نوت ۱۲ رو می‌فروشم، قاب هم داره",
    "موبایل",
),
(
    "قاب گوشی شیائومی نوت ۱۲ رو می‌فروشم، خود گوشی فروشی نیست",
    "لوازم جانبی موبایل",
),
(
    "فروش یخچال ساید بای ساید",
    "نامشخص"
),
("فروش کتاب داستان نو", "نامشخص"),
("فروش میز کم کارکرد", "نامشخص"),
("فروش یخچال دوو و سامسونگ کم کارکرد", "نامشخص"),
("پراید سفید با بیمه", "خودرو"),
("آریسان کم کار کرد تک برگ", "خودرو"),
("تیبا صفر کیلومتر بدون رنگ", "خودرو"),
("آریسان سند دار اماده انتقال", "خودرو"),

]

# این سه آگهی را هنگام آموزش به مدل نمی‌دهیم.
test = [
    ("گوشی آیفون به همراه شارژر", "موبایل"),
    ("کاور سامسونگ S23", "لوازم جانبی موبایل"),
    ("فروش رانا مدل ۱۴۰۰", "خودرو"),
]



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


correct = 0
for text, actual_label in test:
    predicted_label = predict_category(text)
    correct += int(predicted_label == actual_label)
    print(f"{text} | پیش‌بینی: {predicted_label} | درست: {actual_label}")

print(f"نتیجهٔ تست: {correct} از {len(test)} درست")

