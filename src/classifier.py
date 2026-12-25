from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TRAINING_DATA = [
    ("My payment failed but money was deducted", "Billing"),
    ("Charged twice on my credit card for the same order", "Billing"),
    ("UPI transaction failed and amount not reversed", "Billing"),
    ("Invoice shows wrong billing amount this month", "Billing"),
    ("I want a refund for my order", "Refund"),
    ("Please cancel my subscription and return my money", "Refund"),
    ("When will my approved refund reach my bank account", "Refund"),
    ("Return policy for unused service", "Refund"),
    ("I cannot login to my account, password reset not working", "Account"),
    ("My account is locked after wrong password attempts", "Account"),
    ("Lost my phone and cannot access 2FA code", "Account"),
    ("Not receiving OTP or verification email", "Account"),
    ("The app keeps crashing whenever I open settings", "Technical"),
    ("Getting error code ERR-502 on dashboard", "Technical"),
    ("Website is very slow and freezing on checkout", "Technical"),
    ("Bug in mobile app after the latest update", "Technical"),
]

HIGH_PRIORITY_KEYWORDS = [
    "deducted", "twice", "locked", "err-5", "2fa", "hacked", "urgent", "crash"
]


def train_classifier():
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    texts = [t for t, _ in TRAINING_DATA]
    labels = [label for _, label in TRAINING_DATA]
    model.fit(texts, labels)
    return model


def predict_ticket(text: str, model=None):
    model = model or train_classifier()
    category = model.predict([text])[0]
    confidence = float(max(model.predict_proba([text])[0]))
    lower = text.lower()
    if any(k in lower for k in HIGH_PRIORITY_KEYWORDS):
        priority = "HIGH"
    elif category in ("Billing", "Account"):
        priority = "MEDIUM"
    else:
        priority = "LOW"
    return {
        "category": category,
        "confidence": round(confidence, 3),
        "priority": priority,
    }
