import torch
from transformers import AutoModel, AutoTokenizer
from pathlib import Path


model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.requires_grad_(False)
last_block = model.encoder.layer[-1]
last_block.requires_grad_(True)
model.eval()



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



def encode_texts(inputs):
    outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :]


labels = sorted({label for _, label in train})
label_to_id = {label: i for i, label in enumerate(labels)}

train_inputs = tokenizer(
    [text for text,_ in train],
    padding=True,
    truncation=True,
    return_tensors="pt",
    )



y_train = torch.tensor(
    [label_to_id[label] for _, label in train],
    dtype=torch.long,
)

torch.manual_seed(42)
head = torch.nn.Linear(model.config.hidden_size, len(labels))
criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW([
     {"params": last_block.parameters(), "lr": 2e-5},
     {"params": head.parameters(), "lr": 1e-3},
])

for epoch in range(10):
    optimizer.zero_grad()
    features = encode_texts(train_inputs)
    logits = head(features)
    loss = criterion(logits, y_train)
    loss.backward()

    if epoch == 0:
        assert any(p.grad is not None for p in last_block.parameters()), \
            "گرادیان به بلوک آخر ParsBERT نرسید"

    optimizer.step()
    print(f"epoch {epoch + 1:02d} | train loss: {loss.item():.4f}")

checkpoint_path = Path(__file__).with_name("ads_parsbert_finetuned.pt")

torch.save(
    {
        "head_state_dict": head.state_dict(),
        "last_block_state_dict": last_block.state_dict(),
        "labels": labels,
        "model_name": model_name,
    },
    checkpoint_path,
)

print(f"ذخیره شد: {checkpoint_path}")


model.eval()
head.eval()

@torch.no_grad()
def predict_category(text: str) -> str:
    inputs = tokenizer([text], truncation=True, return_tensors="pt")
    features = encode_texts(inputs)
    scores = head(features)
    predicted_id = scores.argmax(dim=1).item()
    return labels[predicted_id]

