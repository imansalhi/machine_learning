import re
import torch
from torch import nn

torch.manual_seed(42)

# این مثال‌ها فقط برای یادگیری‌اند، نه سنجش کیفیت واقعی محصول.
train = [
    ("آیفون ۱۳ تمیز ۱۲۸ گیگ", "موبایل"),
    ("گوشی سامسونگ A54", "موبایل"),
    ("فروش گوشی آیفون سالم", "موبایل"),
    ("موبایل شیائومی نو", "موبایل"),
    ("گوشی آیفون با جعبه و شارژر", "موبایل"),
    ("فروش سامسونگ به همراه شارژر", "موبایل"),
    ("قاب آیفون ۱۳ نو", "لوازم جانبی موبایل"),
    ("شارژر سامسونگ اصل", "لوازم جانبی موبایل"),
    ("گلس گوشی شیائومی", "لوازم جانبی موبایل"),
    ("کاور گوشی سامسونگ", "لوازم جانبی موبایل"),
    ("فروش کاور آیفون", "لوازم جانبی موبایل"),
    ("هندزفری برای موبایل", "لوازم جانبی موبایل"),
    ("فروش پراید مدل ۹۸", "خودرو"),
    ("پژو ۲۰۶ کم کارکرد", "خودرو"),
    ("ماشین رانا مدل ۱۴۰۰", "خودرو"),
    ("فروش رانا سالم", "خودرو"),
    ("خودرو پژو تمیز", "خودرو"),
    ("پراید با بیمه", "خودرو"),
    ("دوچرخه کودک سالم", "نامشخص"),
    ("میز چوبی دست دوم", "نامشخص"),
    ("کتاب داستان نو", "نامشخص"),
    ("صندلی اداری", "نامشخص"),
]

# این سه آگهی را هنگام آموزش به مدل نمی‌دهیم.
# test = [
#     ("گوشی آیفون به همراه شارژر", "موبایل"),
#     ("کاور سامسونگ S23", "لوازم جانبی موبایل"),
#     ("فروش رانا مدل ۱۴۰۰", "خودرو"),
# ]

test = [
    ("آیفون ۱۲ با خط‌وخش، بدون شارژر", "موبایل"),
    ("خود گوشی گلکسی A55 رو می‌فروشم، قاب هم داره", "موبایل"),
    ("فقط جعبه خالی آیفون ۱۳، بدون گوشی", "لوازم جانبی موبایل"),
    ("محافظ صفحه مناسب گلکسی A55", "لوازم جانبی موبایل"),
    ("تیبا سفید، تک‌برگ، آماده انتقال", "خودرو"),
    ("سمند مدل ۹۶، تعویض با پراید", "خودرو"),
    ("یخچال سامسونگ سالم با ضمانت", "نامشخص"),
    ("میز تحریر تاشو، کم‌کارکرد", "نامشخص"),
]

labels = ["موبایل", "لوازم جانبی موبایل", "خودرو", "نامشخص"]
label_to_id = {label: i for i, label in enumerate(labels)}


def words(text):
    # تبدیل متن به کلمه؛ فعلاً یک روش ساده برای آزمایش
    return re.findall(r"[\w]+", text.lower())


# واژگان را فقط از دادهٔ آموزش می‌سازیم.
vocab = sorted({word for text, _ in train for word in words(text)})
word_to_id = {word: i for i, word in enumerate(vocab)}


def vectorize(text):
    vector = torch.zeros(len(vocab))
    for word in words(text):
        if word in word_to_id:
            vector[word_to_id[word]] = 1.0
    return vector


x_train = torch.stack([vectorize(text) for text, _ in train])
y_train = torch.tensor([label_to_id[label] for _, label in train])
print(x_train)
# به ازای هر دسته یک امتیاز تولید می‌کند.
model = nn.Linear(len(vocab), len(labels))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

for epoch in range(201):
    model.train()
    scores = model(x_train)
    loss = loss_fn(scores, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"epoch={epoch:3d}  train_loss={loss.item():.4f}")

print("\nآگهی‌های جدید:")
model.eval()

@torch.no_grad()
def predict_category(text: str) -> str:
    scores = model(vectorize(text).unsqueeze(0))
    predicted_id = scores.argmax(dim=1).item()
    return labels[predicted_id]

print("\nآگهی‌های جدید:")
for text, actual in test:
    predicted = predict_category(text)
    print(f"واقعی: {actual} | پیشنهادی: {predicted} | {text}")