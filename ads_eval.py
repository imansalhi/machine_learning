from ads_predict import predict_category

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



print("A:", predict_category("خود گوشی گلکسی A55 رو می‌فروشم، قاب هم داره"))
print("B:", predict_category("گوشی گلکسی A55 رو می‌فروشم، قاب هم داره"))
print("C:", predict_category("گوشی گلکسی A55 رو می‌فروشم"))
print("D:", predict_category("گوشی گلکسی A55"))
print("E:", predict_category("گوشی پیکسل ۷"))
print("F:", predict_category("گوشی پیکسل ۷ رو می‌فروشم"))





