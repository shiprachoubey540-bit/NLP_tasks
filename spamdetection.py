import pandas as pd
import matplotlib.pyplot as plt
import sklearn as skl
import numpy as np
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
nltk.download('stopwords')
stemmer = PorterStemmer()
stopwords = set(stopwords.words('english'))

#load dataset
df = pd.read_csv(r'C:\Users\Shipra\OneDrive\Desktop\spamemail\spam.csv', encoding='latin-1'  )[['v1', 'v2'  ]]
df.columns = ['label', 'message']

#data preprocessing
df['label'] = df['label'].map({'ham': 0, 'spam': 1})


#Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text) ## remove punctuation
    tokens = text.split()
    tokens = [word for word in tokens if word not in stopwords]   # remove stopwords and stem words
    tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(tokens)
df['cleaned_message'] = df['message'].apply(preprocess_text)
print(df.head())


# training machine learning model
vectorizer=TfidfVectorizer(max_features=3000)
X=vectorizer.fit_transform(df['cleaned_message'])
Y=df['label']


X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

#logistics regression
from sklearn.linear_model import LogisticRegression
model=LogisticRegression()
model.fit(X_train,Y_train)


#model evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

Y_pred=model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, Y_pred))
print("Classification Report:")
print(classification_report(Y_test, Y_pred))
print("Confusion Matrix:")
print(confusion_matrix(Y_test, Y_pred))


def predict_spam(message):
    cleaned_message = preprocess_text(message)
    vectorized_message = vectorizer.transform([cleaned_message])
    prediction = model.predict(vectorized_message)
    return 'Spam' if prediction[0] == 1 else 'Not spam'
# Example usage
new_message = "Congratulations! You've won a free ticket to the Bahamas. Click here to claim your prize."
result = predict_spam(new_message)
print(f"The message is classified as: {result}")