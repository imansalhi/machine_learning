from ads_predict import predict_category,predict_category_scores

test=[
    ("آیفون ۱۲ با خط‌وخش، بدون شارژر", "موبایل"),
    ("خود گوشی گلکسی A55 رو می‌فروشم، قاب هم داره", "موبایل"),
    ("فقط جعبه خالی آیفون ۱۳، بدون گوشی", "لوازم جانبی موبایل"),
    ("محافظ صفحه مناسب گلکسی A55", "لوازم جانبی موبایل"),
    ("تیبا سفید، تک‌برگ، آماده انتقال", "خودرو"),
    ("سمند مدل ۹۶، تعویض با پراید", "خودرو"),
    ("یخچال سامسونگ سالم با ضمانت", "نامشخص"),
    ("میز تحریر تاشو، کم‌کارکرد", "نامشخص"),
]

correct = 0

for text , actual in test:
    predicted= predict_category(text)
    is_correct = predicted==actual
    correct +=int(is_correct)
    mark = "✓" if is_correct else "✗"
    print(f"{mark} {text} predicted: {predicted} | true answer is: {actual}")

print(f"\n result: {correct} from {len(test)}")

scores= predict_category_scores("یخچال سامسونگ سالم با ضمانت")
scorelist = [{label:t} for t,label in scores]
print(f"scores:\n {scorelist}")

scores= predict_category_scores("تیبا سفید، تک‌برگ، آماده انتقال")
scorelist = [{label:t} for t,label in scores]
print(f"scores:\n {scorelist}")
