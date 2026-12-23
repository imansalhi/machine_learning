from ads_predict import predict_category as predict_baseline
from ads_predict_finetuned import predict_category as predict_finetuned


test=[
    ("آیفون ۱۲ با خط‌وخش، بدون شارژر", "موبایل"),
    ("خود گوشی گلکسی A55 رو می‌فروشم، قاب هم داره", "موبایل"),
    ("فقط جعبه خالی آیفون ۱۳، بدون گوشی", "لوازم جانبی موبایل"),
    ("محافظ صفحه مناسب گلکسی A55", "لوازم جانبی موبایل"),
    ("تیبا سفید، تک‌برگ، آماده انتقال", "خودرو"),
    ("سمند مدل ۹۶، تعویض با پراید", "خودرو"),
    ("یخچال سامسونگ سالم با ضمانت", "نامشخص"),
    ("میز تحریر تاشو، کم‌کارکرد", "نامشخص"),
    ("کفش تیبا سایز ۴۲، نو و جعبه‌دار", "نامشخص"),
]

baseline_correct = 0
finetuned_correct = 0

for text, expected in test:
    baseline = predict_baseline(text)
    finetuned = predict_finetuned(text)

    baseline_correct += int(baseline == expected)
    finetuned_correct += int(finetuned == expected)

    print(f"{text} | Expected: {expected} | Baseline: {baseline} | Fine-tuned: {finetuned}")


print(f"\n lesson5: {baseline_correct}/{len(test)}")
print(f"finetuned: {finetuned_correct}/{len(test)}")


