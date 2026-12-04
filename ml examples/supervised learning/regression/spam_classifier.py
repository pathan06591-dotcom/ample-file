import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load data from the Excel file
df = pd.read_excel("spam_emails.xlsx", sheet_name="Data")
print("Rows loaded:", len(df))
print(df["Label"].value_counts())

X = df["Email_Text"]                       # input: email text
y = df["Label"].map({"ham": 0, "spam": 1})  # output: 0 = not spam, 1 = spam

# 2. Split into training (75%) and testing (25%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Convert text to numbers (TF-IDF gives each word a weight)
vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Create and train the model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# 5. Evaluate on emails the model has not seen
predictions = model.predict(X_test_vec)
print(f"\nAccuracy: {accuracy_score(y_test, predictions):.4f}")
print("\nClassification report:")
print(classification_report(y_test, predictions, target_names=["Not spam", "Spam"]))

# 6. Show the words that push an email towards spam / not spam
words = np.array(vectorizer.get_feature_names_out())
order = np.argsort(model.coef_[0])
print("Top spam words:    ", list(words[order[-8:][::-1]]))
print("Top not-spam words:", list(words[order[:8]]))

# 7. Confusion matrix graph
cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Spam Classifier - Confusion Matrix")
plt.xticks([0, 1], ["Not spam", "Spam"])
plt.yticks([0, 1], ["Not spam", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
plt.savefig("spam_confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.show()

# 8. Predict new emails
new_emails = [
    "Congratulations! You won a free gift card, click here to claim now!",
    "Hi, can we move tomorrow's meeting to 4 PM? Thanks.",
    "Urgent: verify your bank account to receive your prize money",
    "Please send me the project report by Friday.",
]
new_vec = vectorizer.transform(new_emails)
new_pred = model.predict(new_vec)
new_prob = model.predict_proba(new_vec)[:, 1]

print("\nPredictions for new emails:")
for email, pred, prob in zip(new_emails, new_pred, new_prob):
    label = "SPAM" if pred == 1 else "NOT SPAM"
    print(f"[{label}] (spam probability {prob:.2f}) -> {email}")
