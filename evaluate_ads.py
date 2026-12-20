CATEGORIES = {
    "موبایل": ["گوشی", "آیفون", "سامسونگ", "شیائومی"],
    "لوازم جانبی موبایل": ["قاب", "شارژر", "گلس", "هندزفری"],
    "خودرو": ["ماشین", "خودرو", "پراید", "پژو"],
}


def predict_category(text):
    accessory_keywords = CATEGORIES["لوازم جانبی موبایل"]
    if any(keyword in text for keyword in accessory_keywords):
        return "لوازم جانبی موبایل"

    scores = {
        category: sum(keyword in text for keyword in keywords)
        for category, keywords in CATEGORIES.items()
    }
    best_category = max(scores, key=scores.get)
    return best_category if scores[best_category] > 0 else "نامشخص"



# دادهٔ کوچک آموزشی برای فهم فرایند ارزیابی؛ هنوز دیتاست واقعی نیست.
examples = [
    ("آیفون ۱۳ تمیز، ۱۲۸ گیگ", "موبایل"),
    ("قاب آیفون ۱۳ نو", "لوازم جانبی موبایل"),
    ("شارژر سامسونگ اصل", "لوازم جانبی موبایل"),
    ("فروش پراید مدل ۹۸", "خودرو"),
    ("دوچرخه کودک سالم", "نامشخص"),
    ("گلس گوشی شیائومی", "لوازم جانبی موبایل"),
    ("گوشی سامسونگ A54", "موبایل"),
    ("پژو ۲۰۶ کم‌کارکرد", "خودرو"),
    ("گوشی آیفون به همراه شارژر", "موبایل"),
    ("کاور سامسونگ S23", "لوازم جانبی موبایل"),
    ("فروش رانا مدل ۱۴۰۰", "خودرو"),
]

correct = 0

for text, actual in examples:
    predicted = predict_category(text)
    is_correct = predicted == actual
    correct += is_correct
    status = "درست" if is_correct else "اشتباه"
    print(f"{status} | واقعی: {actual} | پیشنهادی: {predicted} | {text}")

print(f"\nنتیجه: {correct} از {len(examples)} درست")
