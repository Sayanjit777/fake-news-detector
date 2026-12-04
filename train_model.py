import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from utils import clean_text

matplotlib.use("Agg")

# 1. Load data (put Fake.csv and True.csv inside the data/ folder)
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")
fake["label"] = 1  # 1 = fake
real["label"] = 0  # 0 = real

df = pd.concat([fake, real], ignore_index=True)
df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
df = df.drop_duplicates(subset="content").reset_index(drop=True)
print(f"Total articles after removing duplicates: {len(df)}")

# 2. Clean text
print("Cleaning text (this can take a minute)...")
df["content"] = df["content"].apply(clean_text)
df = df[df["content"].str.len() > 0]

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, min_df=5, max_features=50000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train and compare models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Passive Aggressive": PassiveAggressiveClassifier(max_iter=50, random_state=42),
    "Naive Bayes": MultinomialNB(),
}

results = {}
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    results[name] = (acc, f1)
    print(f"\n===== {name} =====")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=["Real", "Fake"]))

print("\nSummary")
for name, (acc, f1) in results.items():
    print(f"{name:22s} accuracy={acc:.4f}  f1={f1:.4f}")

# 6. Save Logistic Regression for the app (it gives probabilities
#    and word weights, which we use for the "why" explanation)
final_model = models["Logistic Regression"]
joblib.dump(final_model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# 7. Confusion matrix image (use it in your report/PPT)
ConfusionMatrixDisplay.from_estimator(
    final_model, X_test_vec, y_test, display_labels=["Real", "Fake"], cmap="Blues"
)
plt.title("Confusion Matrix - Logistic Regression")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("\nSaved model.pkl, vectorizer.pkl and confusion_matrix.png")
