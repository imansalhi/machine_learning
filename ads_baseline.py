CATEGORIES = {
    "موبایل": ["گوشی", "آیفون", "سامسونگ", "شیائومی"],
    "لوازم جانبی موبایل": ["قاب", "شارژر", "گلس", "هندزفری"],
    "خودرو": ["ماشین", "خودرو", "پراید", "پژو"],
}


def predict_category(text):
    scores = {
        category: sum(keyword in text for keyword in keywords)
        for category, keywords in CATEGORIES.items()
    }
    best_category = max(scores, key=scores.get)
    return best_category if scores[best_category] > 0 else "نامشخص"


ads = [
    "آیفون ۱۳ تمیز، ۱۲۸ گیگ",
    "قاب آیفون ۱۳ نو",
    "شارژر سامسونگ اصل",
    "فروش پراید مدل ۹۸",
    "دوچرخه کودک سالم",
]

for ad in ads:
    print(f"{ad}  ->  {predict_category(ad)}")
