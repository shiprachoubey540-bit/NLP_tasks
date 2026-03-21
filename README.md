# Spam Email Detection using NLP & Logistic Regression


## Project Overview

This project builds a **Spam Email/SMS Classifier** using **Natural Language Processing (NLP)** and **Machine Learning**.

The model analyzes text messages and classifies them as:

* **Not Spam (Ham)**
* **Spam**

---

## Objective

To develop a machine learning model that can automatically detect spam messages using text preprocessing and feature extraction techniques.

---

## Dataset
Dataset url: https://www.kaggle.com/datasets/shantanudhakadd/email-spam-detection-dataset-classification
* Dataset: Spam SMS Dataset
* Columns:

  * `label` → spam or ham
  * `message` → actual text message

---

## Data Preprocessing

### Label Encoding

```python
ham → 0  
spam → 1
```

---

### Text Cleaning Steps

* Convert text to lowercase
* Remove punctuation using regex
* Tokenize text (split into words)
* Remove stopwords using NLTK
* Apply stemming using Porter Stemmer

---

## Text Preprocessing Function

```python
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stopwords]
    tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(tokens)
```

---

## Feature Extraction

Used **TF-IDF Vectorization**:

```python
TfidfVectorizer(max_features=3000)
```

### Why TF-IDF?

* Converts text into numerical features
* Gives importance to important words
* Reduces impact of common words

---

## Train-Test Split

```python
train_test_split(X, Y, test_size=0.2, random_state=42)
```

* Training Data: 80%
* Testing Data: 20%

---

##  Model Used

### Logistic Regression

```python
model = LogisticRegression()
model.fit(X_train, Y_train)
```

Simple and effective for text classification
Works well with TF-IDF features

---

##  Model Evaluation

```python
accuracy_score(Y_test, Y_pred)
classification_report(Y_test, Y_pred)
confusion_matrix(Y_test, Y_pred)
```

### Metrics:

* Accuracy
* Precision
* Recall
* F1-score

---

## Results

* High accuracy achieved (typically ~95–98%)
* Model performs well in distinguishing spam from ham

---

## Prediction Function

```python
def predict_spam(message):
    cleaned_message = preprocess_text(message)
    vectorized_message = vectorizer.transform([cleaned_message])
    prediction = model.predict(vectorized_message)
    return 'Spam' if prediction[0] == 1 else 'Not spam'
```

##  Example

```python
"Congratulations! You've won a free ticket..."
```
 Output: **Spam**

---

## Key Insights

* Text preprocessing significantly improves accuracy
* TF-IDF effectively captures important words
* Logistic Regression is efficient for NLP classification

---

## Future Improvements

* Use advanced models (Naive Bayes, SVM, LSTM)
* Add bigrams/trigrams
* Deploy as a web app
* Use deep learning (RNN/Transformers)

---

## How to Run

1. Install dependencies:

```bash
pip install pandas numpy sklearn nltk matplotlib
```

2. Download NLTK stopwords:

```python
nltk.download('stopwords')
```

3. Run the script

---

