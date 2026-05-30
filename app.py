import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset

data = pd.read_csv("dataset/sentiment_dataset.csv")

# Features and labels

X = data["text"]
y = data["sentiment"]

# Convert text to numerical features

vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train-test split

X_train, X_test, y_train, y_test = train_test_split(
X_vectorized,
y,
test_size=0.2,
random_state=42
)

# Train model

model = LogisticRegression()
model.fit(X_train, y_train)

# Predict

y_pred = model.predict(X_test)

# Accuracy

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel saved successfully!")

# Test sentence

sample = ["I really love this product"]
sample_vector = vectorizer.transform(sample)
prediction = model.predict(sample_vector)

print("\nPrediction:", prediction[0])