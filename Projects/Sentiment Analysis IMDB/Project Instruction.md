# Movie Reviews Sentiment Analysis – Beginner Project

## Project Objective and Description

Sentiment analysis is the task of automatically classifying the **polarity** of a given text (e.g. positive or negative). In this project, we will build a **binary sentiment classifier** for movie reviews. The goal is to create a **command-line application** that can take a movie review as input and predict whether the sentiment of the review is positive or negative. This project is beginner-friendly and will demonstrate the end-to-end process of **text classification** using basic Python libraries. We will cover data loading, text preprocessing, feature extraction (Bag-of-Words model), training a Logistic Regression classifier, evaluating the model, and even saving the model for future use. By the end, you’ll have a working sentiment analysis program and a solid understanding of the workflow for machine learning on text data.

**Why Sentiment Analysis?** Sentiment analysis on movie reviews is a classic natural language processing problem. It has practical applications (for example, classifying customer feedback or movie criticism as positive or negative) and is a great way to learn about text processing. Movie reviews are also **highly polarized**, which makes them ideal for learning binary classification techniques.

## Dataset

We will use the popular **IMDb movie reviews dataset** for this project. This dataset contains 50,000 movie reviews from IMDb, labeled as either positive or negative. It’s a realistic, large dataset for sentiment analysis and is commonly used in academic research and tutorials. The dataset is balanced, with 25,000 positive and 25,000 negative reviews, which simplifies training (each class is equally represented).

* **Source**: You can obtain the dataset from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) or the [Stanford AI Lab website](http://ai.stanford.edu/~amaas/data/sentiment/). On Kaggle it’s often titled “IMDB Dataset of 50K Movie Reviews”. Download the dataset file (usually a CSV or TSV file).
* **Format**: The dataset file typically has two columns: one for the review text and one for the sentiment label. For example, each row has a **“Review”** (the movie review text) and a **“Sentiment”** indicating Positive or Negative. Ensure you have this file ready (e.g., `IMDB_Dataset.csv`).

After downloading, place the data file in your project directory. We will use **pandas** to load this data.

## Required Libraries and Setup

Make sure you have Python installed (Python 3.7+ recommended). We will use the following libraries:

* **pandas** – for data loading and manipulation.
* **NLTK** (Natural Language Toolkit) – for text preprocessing (tokenization, stopword removal, etc.).
* **scikit-learn** – for machine learning tools (feature extraction with CountVectorizer/TF-IDF, splitting data, training Logistic Regression, evaluating metrics).
* **matplotlib** – for plotting (we’ll use it optionally to visualize results like the confusion matrix).
* **joblib** – for saving/loading the trained model (optional).

You can install these via pip if not already installed:

```bash
pip install pandas nltk scikit-learn matplotlib joblib
```

**NLTK Data**: The first time you use NLTK, you may need to download the necessary datasets (such as the stopwords list and word tokenizer). In a Python shell or notebook, run:

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

This will download the English stopwords, the Punkt tokenizer, and the WordNet data (for lemmatization).

With the environment set up, we’re ready to begin.

## Step 1: Load and Inspect the Dataset

The first step is to load the movie reviews dataset and understand its structure. We’ll use pandas to read the CSV file into a DataFrame and do some initial inspection.

```python
import pandas as pd

# Load the dataset (update the filename to your path if needed)
df = pd.read_csv("IMDB_Dataset.csv")  # or "IMDB Dataset.csv" depending on the file name
print(df.shape)
print(df.columns)
print(df.head(5))
```

When you run this, you should see the shape of the DataFrame, the column names, and the first 5 rows of data. For example, you might get output like:

```
(50000, 2)
Index(['review', 'sentiment'], dtype='object')
                                             review  sentiment
0  One of the other reviewers has mentioned that ...  positive
1  A wonderful little production. <br /><br />The...  positive
2  I thought this was a wonderful way to spend ti...  positive
3  Basically there's a family where a little boy ...  negative
4  Petter Mattei's "Love in the Time of Money" is...  positive
```

* The dataset has 50,000 rows and 2 columns. The columns are typically named *review* (the text of the movie review) and *sentiment* (the label).
* Each **review** is a string (text of the movie review), and each **sentiment** is either "positive" or "negative".

Let’s also check how many positive vs negative reviews we have, to confirm the class balance:

```python
print(df['sentiment'].value_counts())
```

Expected output:

```
negative    25000
positive    25000
Name: sentiment, dtype: int64
```

This confirms the dataset is balanced – 25k positive and 25k negative reviews.

**Insight**: It’s good to see some example reviews. Notice that the text may contain HTML tags like `<br />` and various punctuation. We will need to clean those in the preprocessing step.

## Step 2: Clean and Preprocess the Text

Raw text from the reviews often contains **noise** that can confuse our model. In this step, we will clean the review text by removing unnecessary characters and words, preparing it for tokenization and feature extraction.

Key preprocessing tasks include:

* **Lowercasing** – Convert all text to lowercase, so that "Good" and "good" are treated the same.
* **Removing HTML tags** – The reviews may contain `<br />` or other HTML markup. We can remove these using a regex or an HTML parser.
* **Removing punctuation and special characters** – e.g. `!?().,"` etc., which don’t convey sentiment by themselves. We can use Python’s `string.punctuation` or regex to strip these out.
* **Removing stopwords** – Stopwords are common words (like "the", "is", "and") that often don’t carry significant meaning. Removing them can help the model focus on useful words. NLTK provides a list of English stopwords.
* **Removing numbers** (optional) – Unless numbers are important for sentiment in this context (probably not), we can remove or leave them; they likely don’t help much.
* **Handling negation** (optional advanced) – Sometimes “not good” vs “good” is important, but for simplicity we won’t do special handling beyond removing stopwords (note that if we remove the word "not" as a stopword, we might lose some sentiment signal, so one could consider keeping negation words. For this beginner project, we’ll keep "not" by not removing it from stopwords).

Let’s create a cleaning function to apply to each review:

```python
import re
import string
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
# You might consider removing 'not' from stop_words to keep negations, e.g.:
# stop_words.discard('not')

def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)  # replace HTML tags with space
    # Remove URLs (if any)
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)
    # Remove punctuation and numbers
    text = text.translate(str.maketrans('', '', string.punctuation + string.digits))
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]
    # Join words back into one string
    cleaned_text = ' '.join(words)
    return cleaned_text
```

This function applies a series of transformations:

* Use regex to remove anything between `<` and `>` (HTML tags).
* Remove URLs.
* Use `str.translate` to remove punctuation and digits (we pass an empty translation table with all punctuation and digits mapped to `None`).
* Collapse multiple spaces into one.
* Split into words and filter out stopwords using NLTK’s English stopword list.
* Join the words back into a cleaned string.

Now, apply this function to the review column:

```python
df['review_clean'] = df['review'].apply(clean_text)
print(df['review_clean'].head(3))
```

Example output might look like:

```
0    one reviewers mentioned watching oz episode hooked right exactly happened br br...
1    wonderful little production filming technique unassuming oldtime bbc fashion giv...
2    thought wonderful way spend time hot summer weekend sitting house fans turned th...
Name: review_clean, dtype: object
```

Each review is now a lowercase string with no punctuation, no HTML tags, and no stopwords. Notice that words like "the", "and", "of" etc., are removed. This reduces the noise in the data. We have significantly cleaned the text, though you might still see some misspellings or concatenated words – that’s okay.

**Hint:** You could further improve cleaning by lemmatizing or stemming words (next step) and handling negations. For example, the word *“unassuming”* in review 1 might benefit from splitting “un” and “assuming” or recognizing it as a form of *assume*. These fall under stemming/lemmatization which we do next.

## Step 3: Tokenization and Stemming/Lemmatization

Now that we have cleaned strings, we need to break each review into **tokens** (individual words) for processing. Tokenization is the process of splitting text into smaller units (words, in our case). We also may want to reduce words to their root form using **stemming** or **lemmatization** to normalize different forms of the same word.

* **Tokenization**: We can use NLTK’s `word_tokenize` to split a sentence into words. For example, *“I loved the movie”* -> \[“I”, “loved”, “the”, “movie”]. (We already split and removed stopwords in our `clean_text` by using `split()`, but we can also explicitly use `nltk.word_tokenize` for more complex cases).
* **Stemming**: Stemming reduces a word to its stem (crudely chopping off suffixes). For example, “wonderful”, “wonderfully”, “wondered” -> “wonder”. We will use **PorterStemmer** from NLTK as a simple stemmer.
* **Lemmatization**: Lemmatization is a more advanced process that uses vocabulary and morphology analysis to remove inflection and return the base or dictionary form of a word (called a “lemma”). For example, “better” -> “good”, “mice” -> “mouse”. We can use NLTK’s WordNetLemmatizer for this. Lemmatization is generally more accurate than stemming (it considers context and part of speech) but requires a lookup table and is a bit slower.

For simplicity, we will apply **stemming** to our tokenized words. (Feel free to try lemmatization as an extension – you would initialize `WordNetLemmatizer` and call `lemmatizer.lemmatize(word)` on each token, after possibly specifying the part of speech.)

Let’s augment our cleaning function to do stemming after removing stopwords:

```python
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation + string.digits))
    text = re.sub(r'\s+', ' ', text).strip()
    # Tokenize text
    words = word_tokenize(text)
    # Remove stopwords
    words = [w for w in words if w not in stop_words]
    # Stemming
    words = [stemmer.stem(w) for w in words]
    return ' '.join(words)
```

Now we use this `preprocess_text` on our reviews (you can choose to replace the earlier clean\_text function with this more comprehensive one):

```python
df['review_clean'] = df['review'].apply(preprocess_text)
print(df['review_clean'].head(5))
```

Example (partial) output after stemming:

```
0    one review mention watch oz episod hook right exactli happen br br oz first...
1    wonder littl product film techniqu unassum oldtim bbc fashion give comfort fa...
2    thought wonder way spend time hot summer weekend sit hous fan turn music pla...
3    basic there famili littl boy jake thing begin happen jake reflex act...
4    petter mattei love time money visual stun film watch mr mattei offer us vivid...
```

You can see that words have been stemmed: e.g., "mentioned" -> "mention", "episodes" -> "episod", "watching" -> "watch", "families" -> "famili". Some stems are not real words (e.g., "exactli" for "exactly"), which is expected with stemming. Stemming is okay for our purposes because the model will still treat "exactli" and "exactly" as the same token now.

**Note:** If you prefer lemmatization, you could do:

```python
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
# ... after tokenization and stopword removal:
words = [lemmatizer.lemmatize(w) for w in words]
```

Lemmatization uses context and can yield proper words, but you might need to specify `pos='v'` (verb) or other parts of speech for better accuracy. It’s a bit more involved, so stemming is sufficient for this beginner project.

At this point, our text data is preprocessed and ready for feature extraction.

## Step 4: Feature Extraction (Bag of Words / TF-IDF)

Machines cannot directly understand text, so we need to convert the textual data into **numeric features**. The simplest approach is the **Bag-of-Words (BoW)** model: we create a vocabulary of all words in the training set, and represent each review by counts of each word in that vocabulary. Essentially, each review becomes a vector of word frequencies.

For example, if our vocabulary is `["movie", "great", "bad"]` and a review is "great movie movie", its BoW representation would be `[2, 1, 0]` (2 occurrences of "movie", 1 of "great", 0 of "bad").

We will use scikit-learn’s `CountVectorizer` for Bag-of-Words. `CountVectorizer` converts a collection of text documents into a matrix of token counts. It will also handle tokenization by default, but since we already cleaned and tokenized our text (and joined back to strings), we can feed it the cleaned strings.

**Term Frequency-Inverse Document Frequency (TF-IDF)** is an extension of BoW that down-weights common words and up-weights rare, informative words. Scikit-learn provides `TfidfVectorizer`, which works similarly to CountVectorizer but yields TF-IDF features instead of raw counts. You can easily switch to TF-IDF if desired. We’ll demonstrate using CountVectorizer (BoW) for simplicity.

Let’s vectorize our reviews:

```python
from sklearn.feature_extraction.text import CountVectorizer

# Initialize CountVectorizer
vectorizer = CountVectorizer(max_features=10000)  # you can adjust max_features to limit vocabulary size
# Fit on the cleaned review text and transform it to feature matrix
X = vectorizer.fit_transform(df['review_clean'])
print(X.shape)
```

We set `max_features=10000` to limit the vocabulary to the top 10k words by frequency – this helps keep the feature space manageable (the full vocab could be 50k+). `X` will be a sparse matrix of shape `(n_samples, n_features)`. For 50k reviews and (up to) 10k features, you should see shape `(50000, 10000)`.

It’s a sparse matrix because most reviews won’t contain most of the words. You can check the number of features (unique words in vocab) via:

```python
print(len(vectorizer.get_feature_names_out()))
# Or see a few example feature names
print(vectorizer.get_feature_names_out()[:20])
```

This might output `10000` (or fewer if you set a lower max\_features). The first 20 feature names could be things like:

```
['able' 'about' 'abov' 'absolut' 'accept' 'accid' 'across' 'act' 'action' ...]
```

These are stemmed words in alphabetical order (since we stemmed our text before vectorizing, the vocab consists of stems).

**Alternative – TF-IDF**: If you wanted to use TF-IDF features instead, you would do:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf_vec = TfidfVectorizer(max_features=10000)
X = tfidf_vec.fit_transform(df['review_clean'])
```

The rest of the process (training, etc.) remains the same, just `X` contains TF-IDF weighted features instead of raw counts. TF-IDF can sometimes improve performance by reducing the impact of extremely common words.

At this stage, `X` is our feature matrix and our labels are in `df['sentiment']`. However, before training a model, we should split the data into a **training set** and a **test set**.

## Step 5: Train/Test Split

It’s important to evaluate our model on data it hasn’t seen during training. We will split the dataset into a training set (to train the model) and a test set (to evaluate performance). A typical split is 80% training and 20% testing, but you can also do 70/30 or 90/10. We’ll use scikit-learn’s `train_test_split` utility to do this.

```python
from sklearn.model_selection import train_test_split

y = df['sentiment']  # labels
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print(X_train.shape, X_test.shape)
```

We pass `stratify=y` to ensure the split keeps the same proportion of positive/negative in train and test. The output shape might be:

```
(40000, 10000) (10000, 10000)
```

Meaning 40k reviews for training and 10k for testing (since we chose 20% test). Now we have:

* `X_train` (features for training reviews),
* `X_test` (features for testing reviews),
* `y_train` (labels for training reviews),
* `y_test` (labels for testing reviews).

**Important**: We used `CountVectorizer.fit_transform` on the entire dataset above for simplicity. A better practice is to fit the vectorizer on the training data only, and then transform the test data, to avoid any information leakage. For example:

```python
vectorizer = CountVectorizer(max_features=10000)
X_train = vectorizer.fit_transform(df['review_clean'][:40000])
X_test = vectorizer.transform(df['review_clean'][40000:])
```

But since we’ve already vectorized the full data and then split the matrix, we essentially did the same (because `train_test_split` split the rows of X and y consistently). Just remember: in real projects, do not fit on the entire data before splitting. Here, no label information was used in vectorization, so we’re safe.

Now we are ready to train our model using the training set.

## Step 6: Train a Logistic Regression Classifier

For binary classification, **Logistic Regression** is a powerful and interpretable algorithm. Despite the name "regression", it’s a classification technique for predicting discrete classes. It models the probability that an input belongs to the positive class and finds a linear decision boundary. We will use scikit-learn’s implementation of LogisticRegression.

Why logistic regression? It’s fast, often effective for text classification, and outputs calibrated probabilities. It also handles high-dimensional sparse data (like our BoW features) well by using regularization by default.

Let’s train the classifier on our training set:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=200)  # increase max_iter if convergence warning occurs
model.fit(X_train, y_train)
```

We set `max_iter=200` to give the solver more iterations to converge (the default 100 may issue a warning for large data). You can ignore any minor convergence warnings or increase `max_iter` further if needed. By default, LogisticRegression uses an L2 regularization which helps prevent overfitting.

This training step may take a short while (a few seconds to a minute) since we have 40k samples and 10k features. Once completed, we have a trained model!

There isn’t much immediate output from `model.fit` (unless there’s a warning). We can, however, check the training accuracy quickly (though test accuracy is what really matters):

```python
train_accuracy = model.score(X_train, y_train)
print(f"Training Accuracy: {train_accuracy:.3f}")
```

This will likely report a training accuracy somewhere around \~0.95 or higher (since the model can fit quite well on a large dataset). High training accuracy is good, but we need to see how it generalizes to unseen data.

## Step 7: Evaluate Model Performance

Now the moment of truth: evaluate the model on the **test set** (the 10k reviews the model has never seen). We will predict sentiments for `X_test` and compare them to the true labels `y_test`. We will compute:

* **Accuracy** – the fraction of reviews correctly classified.
* **Confusion Matrix** – a 2x2 matrix showing counts of true positives, true negatives, false positives, and false negatives.
* **Classification Report** – which includes precision, recall, and F1-score for each class.

Let’s do that using scikit-learn’s metrics:

```python
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(X_test)

# Calculate accuracy
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.3f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=["positive","negative"])
print("Confusion Matrix:")
print(cm)

# Classification report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["positive","negative"]))
```

Example output might be:

```
Test Accuracy: 0.860
Confusion Matrix:
[[4301  699]
 [ 691 4309]]
Classification Report:
              precision    recall  f1-score   support
    positive       0.86      0.86      0.86      5000
    negative       0.86      0.86      0.86      5000
    accuracy                           0.86     10000
   macro avg       0.86      0.86      0.86     10000
weighted avg       0.86      0.86      0.86     10000
```

This indicates about **86% accuracy** on the test set, which is a good result for a simple model. (Your exact numbers may vary slightly due to randomness in train/test split or differences in preprocessing.) The confusion matrix here (formatted as \[\[TP, FP],\[FN, TN]] if we treat "positive" as the first class) shows, for example, \~4301 true positives (positive reviews correctly classified as positive) and 4309 true negatives, with \~699+691 misclassifications.

**Interpreting the metrics**:

* **Accuracy**: \~0.86 means 86% of the reviews were correctly classified.
* **Precision** for "positive": 0.86 means when the model predicts positive, it’s correct 86% of the time.
* **Recall** for "positive": 0.86 means the model caught 86% of all actual positive reviews (and missed 14% of them, which it predicted as negative falsely).
* The same applies to "negative" class (and in this balanced case, they’re symmetric).
* **F1-score** is 0.86 for both – which is the harmonic mean of precision and recall.
* The confusion matrix shows the breakdown: out of 5000 positive reviews, \~4301 were correctly identified (true positives) and \~699 were mistaken as negative (false negatives). Out of 5000 negative reviews, \~4309 were correctly identified (true negatives) and \~691 were mistaken as positive (false positives).

A visual confusion matrix helps to see these errors. In the example matrix above, the top-left is true positives, bottom-right is true negatives (bright color indicating large numbers), while off-diagonals are errors (darker indicates fewer errors). The goal is to have large numbers on the diagonal and small numbers off-diagonal.

Overall, our model performs well for a first pass. There is room for improvement (e.g., using more features, trying different models or hyperparameters, using TF-IDF, handling negations better, etc.), but \~85-90% accuracy is a reasonable achievement for this task with basic methods.

## Step 8 (Optional): Save and Load the Model

After training a good model, you might want to **save it to disk** so you can reuse it without retraining (especially if training took a long time). We can use the `joblib` library (or Python’s pickle) to serialize the model. Scikit-learn models are picklable, and `joblib.dump` is a convenient way to save them.

Let’s save our trained pipeline (which in our case includes the vectorizer and the model). It’s important to save the **vectorizer** along with the model, since any new data must be transformed with the same vocabulary and preprocessing.

```python
import joblib

# Save the vectorizer and model as a tuple
joblib.dump((vectorizer, model), "sentiment_model.joblib")
print("Model saved!")
```

This will create a file `sentiment_model.joblib` in your working directory.

Later, if you want to load this model and use it:

```python
vectorizer, model = joblib.load("sentiment_model.joblib")
# Now you can directly use `vectorizer` and `model` to transform new data and predict.
```

By saving the vectorizer and model together, we ensure our preprocessing step (Bag-of-Words mapping) is consistent.

**Security note:** Only load models from trusted sources. The joblib/pickle format can execute arbitrary code on load. In our case, loading our own saved model is fine.

## Step 9 (Optional): Build a CLI Interface for Predictions

With a saved model, you can create a simple **Command-Line Interface (CLI)** to interactively predict sentiments for new reviews. This could be a small Python script that loads the model and then enters a loop reading user input.

Here’s a simple example of how you might implement a CLI prediction:

```python
# Load the saved model (if not already in memory)
vectorizer, model = joblib.load("sentiment_model.joblib")

# CLI loop
import sys
print("Type a movie review and press enter (or type 'quit' to exit):")
for line in sys.stdin:
    review_text = line.strip()
    if review_text.lower() == 'quit':
        break
    # Preprocess the input review using the same steps as training
    review_clean = preprocess_text(review_text)
    # Vectorize the review
    X_new = vectorizer.transform([review_clean])
    # Predict sentiment
    pred = model.predict(X_new)[0]
    print(f"Predicted Sentiment: {pred}\n")
    print("Enter another review, or type 'quit' to exit:")
```

Now you can run this script, type a review (for example: *"I really loved the movie, it was fantastic!"*), and it should output “Predicted Sentiment: positive” (or “negative” for a negative review input). This turns your model into an interactive tool. Make sure the input text undergoes the **same preprocessing** as the training data – we used `preprocess_text` for that.

Try a few example reviews to test it:

```
> The film was a boring, dreadful waste of time.
Predicted Sentiment: negative

> An absolute masterpiece! The acting and story were phenomenal.
Predicted Sentiment: positive
```

This simple loop allows you to simulate the model in production on new data.

## Step 10 (Optional): Extensions – Web App or GUI

Congratulations on building the CLI sentiment analysis application! If you’re feeling adventurous, here are some extensions you can consider:

* **Web App with Flask**: You can create a small web application where users can submit a movie review through a form and the app displays the predicted sentiment. Flask is a lightweight web framework for Python that makes this relatively easy. You would load the trained model (as we did above) in the Flask app, and create a route to handle form submissions. (For an official Flask tutorial, see the [Flask documentation](https://flask.palletsprojects.com/en/latest/)). This would allow anyone to access your sentiment model via a browser.

* **Desktop GUI with Tkinter**: Python’s built-in Tkinter library can create a simple graphical user interface. You could design a window with a text box for the review and a button to predict sentiment, then display the result in a label. This is more for personal use, but it’s a fun way to package your model with a simple interface. (Tkinter comes with Python; you can read its [documentation on effbot](http://effbot.org/tkinterbook/) or other resources to learn basics.)

* **Experiment with Other Models**: As an ML extension, you can try other algorithms like a Support Vector Machine (`sklearn.svm.SVC`) or a Naive Bayes classifier (`sklearn.naive_bayes.MultinomialNB`). These are also popular for text classification. You’d use the same training and evaluation process to see if they perform better or worse than Logistic Regression.

* **Hyperparameter Tuning**: You can use grid search or randomized search (`sklearn.model_selection.GridSearchCV`) to find optimal parameters, like the `C` (regularization strength) in LogisticRegression, or try using more features, n-grams (e.g., `CountVectorizer(ngram_range=(1,2))` to include word pairs), etc., to boost performance.

* **Using Word Embeddings or Deep Learning**: This goes beyond the scope of a beginner project, but modern sentiment analysis often uses word embeddings (like Word2Vec or GloVe) or transformer models (BERT). These require more complex coding and libraries (TensorFlow/PyTorch), but you could explore them once you’re comfortable with the basics you learned here.

## Conclusion

You have now completed a sentiment analysis project from start to finish! To recap, we:

1. Loaded a real-world dataset of movie reviews.
2. Cleaned and preprocessed the text (lowercasing, removing noise like HTML and stopwords).
3. Tokenized the text and normalized words via stemming.
4. Converted text to numerical features using a Bag-of-Words model with `CountVectorizer`.
5. Split data into training and test sets.
6. Trained a Logistic Regression classifier to predict sentiment.
7. Evaluated the model using accuracy, confusion matrix, and a classification report, achieving around 85-90% accuracy.
8. (Optional) Saved the model with joblib for future use.
9. (Optional) Built a simple CLI interface to get predictions on the fly.
10. (Optional) Discussed how to further extend the project (web app, GUI, trying other algorithms).

Throughout this project, we used only basic and widely-used libraries. Feel free to check out the official documentation for those libraries for further details:

* pandas DataFrame and [read\_csv documentation](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.read_csv.html) for more on loading data.
* NLTK’s documentation on tokenization and stopwords (see NLTK book or API reference) for more text processing techniques.
* scikit-learn’s documentation for [`CountVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html) and [`TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) to understand all parameters (you can tweak things like `min_df`, `max_df`, `ngram_range` to improve your model).
* scikit-learn docs for [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) to see available hyperparameters (like different solvers or regularization options).
* Metrics: documentation for [`confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) and [`classification_report`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html) to better understand these evaluation tools.

