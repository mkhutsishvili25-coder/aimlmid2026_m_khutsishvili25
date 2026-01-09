import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

DATA_PATH = "data/m_khutsishvili25_21534.csv"


def save_confusion_matrix_plot(cm, labels, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix Heatmap")
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    # write numbers inside the cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

def save_feature_importance_plot(coefs_series, out_path, top_n=10):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    top = coefs_series.head(top_n)

    plt.figure(figsize=(8, 5))
    plt.bar(top.index.astype(str), top.values)
    plt.title(f"Top {top_n} Logistic Regression Coefficients (by |value|)")
    plt.xlabel("Feature")
    plt.ylabel("Coefficient Value")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()





SPAM_KEYWORDS = {
    "free", "winner", "win", "prize", "cash", "urgent", "offer", "limited",
    "click", "buy", "discount", "deal", "money", "claim", "bonus", "gift",
    "guarantee", "promo", "congratulations", "act", "now"
}

def extract_email_features(email_text: str) -> dict:
    """
    Extracts the SAME features used in the CSV:
    - words: total word count
    - links: number of URLs
    - capital_words: number of fully-uppercase words (e.g., "FREE", "URGENT")
    - spam_word_count: number of words matching a spam-keyword list
    """

    # Word tokens
    tokens = re.findall(r"\b\w+\b", email_text)
    words = len(tokens)

    # Links (http/https or www)
    links = len(re.findall(r"(https?://\S+|www\.\S+)", email_text, flags=re.IGNORECASE))

    # Fully uppercase words (length>1, contains at least one letter)
    capital_words = 0
    for t in tokens:
        if len(t) > 1 and any(ch.isalpha() for ch in t) and t.isupper():
            capital_words += 1

    # Spam keyword count (case-insensitive)
    spam_word_count = sum(1 for t in tokens if t.lower() in SPAM_KEYWORDS)

    return {
        "links": links,
        "spam_word_count": spam_word_count,
        "capital_words": capital_words,
        "words": words
    }



def main():
    # 1) Load data
    df = pd.read_csv(DATA_PATH)

    # 2) Separate features (X) and label (y)
    # Assumption: last column is the class label (spam/legitimate or 0/1)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # 3) Split 70% train / 30% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # 4) Train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 5) Validate on test data
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    print("=== Evaluation on 30% Test Set ===")
    print("Confusion Matrix:")
    print(cm)
    print(f"Accuracy: {acc:.4f}")

    # 6) Print coefficients (feature weights)
    coefs = pd.Series(model.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
    print("\nTop coefficients (by absolute value):")
    print(coefs.head(10))
    # 7) Save required visualizations (Requirement #7)
    # Use these class labels if your y values are strings: "legitimate" and "spam"
    labels = ["legitimate", "spam"]

    save_confusion_matrix_plot(cm, labels, "outputs/confusion_matrix_heatmap.png")
    save_feature_importance_plot(coefs, "outputs/feature_importance.png", top_n=10)

    print("\nSaved plots to:")
    print(" - outputs/confusion_matrix_heatmap.png")
    print(" - outputs/feature_importance.png")

    # 8) Classify a NEW email text entered by the user (Requirement #4)
    print("\n=== Classify a new email ===")
    print("Paste the email text. Press ENTER on an empty line to finish:\n")

    lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)

    email_text = "\n".join(lines)

    feats = extract_email_features(email_text)
    print("\nExtracted features from input email:")
    print(feats)

    # Ensure feature order matches training columns
    input_df = pd.DataFrame([feats])[X.columns]

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]  # [P(class0), P(class1)]

    print("\nModel prediction:", prediction)
    print("Prediction probabilities:", proba)



if __name__ == "__main__":
    main()
