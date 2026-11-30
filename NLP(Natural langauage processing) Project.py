from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample text
reviews = [
    "I love this movie",
    "This movie is good",
    "Amazing movie",
    "I hate this movie",
    "Very bad movie",
    "Worst movie"
]

# Labels
labels = [
    "Positive",
    "Positive",
    "Positive",
    "Negative",
    "Negative",
    "Negative"
]

# Convert text into numbers
cv = CountVectorizer()
x = cv.fit_transform(reviews)

# Train model
model = MultinomialNB()
model.fit(x, labels)

# Test new sentence
text = ["This movie is amazing"]

test = cv.transform(text)

# Prediction
result = model.predict(test)

print("Review:", text[0])
print("Sentiment:", result[0])