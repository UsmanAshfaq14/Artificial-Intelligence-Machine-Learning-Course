# AI-Powered Intelligent Ticket Routing System

**AI-Powered Intelligent Ticket Routing System** is a project aimed at automatically classifying and routing support/service tickets to the correct department (IT, HR, Finance, Facilities, etc.) using Natural Language Processing (NLP) and Machine Learning. In many organizations, manually reading and triaging each incoming ticket is **time-consuming and inefficient**, leading to delays and inconsistent routing. By leveraging AI, this system can **analyze the text of a ticket and predict which department or team should handle it**, greatly speeding up resolution times and improving accuracy. This README provides a comprehensive, step-by-step guide to understanding, building, and deploying the project. It is written for Master’s/PhD-level students (or anyone interested) and emphasizes real-world IT service management applications.

**Key Features of the Project:**

* **Automated Ticket Classification:** Use NLP and ML to classify tickets into categories/departments based on their text content (e.g. IT issues, HR requests, Finance queries).
* **Real-world Dataset:** Utilize large-scale public datasets of English-language support tickets for training and evaluation.
* **End-to-End Pipeline:** Detailed explanation of data preprocessing, feature engineering, model training (with algorithms like Logistic Regression, Random Forest, etc.), evaluation metrics, and addressing class imbalance.
* **Interactive Dashboard (Optional):** A Streamlit web app for users to input ticket text and get a predicted department, with an option to provide feedback/corrections.
* **Practical Insights:** Discussion of how such systems are used in industry (e.g. ServiceNow, Zendesk) and ideas for deployment (REST API, internal tool integration).

## Objective and Overview

The objective of this project is to develop an intelligent system that **automatically routes support tickets to the appropriate department** using NLP and ML techniques. In a typical helpdesk scenario, tickets can pertain to IT problems, HR requests, facility issues, etc. The goal is to eliminate the need for manual triage by staff, which not only saves time but also reduces errors in assignment. By analyzing the text description of each ticket (the issue reported), the model will predict the right category or department with high accuracy.

**Why is this useful?** In large organizations, support teams deal with high volumes of requests. An AI-powered routing system can triage and direct tickets instantly, resulting in **faster response and resolution times** for users. It ensures tickets reach the experts who can solve them without undue delay, thereby improving customer or employee satisfaction. Moreover, it standardizes the categorization process (less inconsistency) and allows support agents to focus on solving issues rather than sorting them. Systems like ServiceNow Predictive Intelligence and Zendesk already incorporate such ML-based routing to streamline IT service management.

**Project Scope:** We will build a multi-class text classification pipeline. Each ticket’s text will be the input, and the output is a category/department label. We assume a predefined set of departments or categories (for example: *Hardware Issues*, *Software/IT Support*, *HR Inquiry*, *Facilities*, *Finance*, *Miscellaneous*, etc.). The project covers everything from data collection and preprocessing, through model training and evaluation, to a simple prototype application for demonstration.

## Dataset

To train the ticket routing model, we need a large set of historical tickets labeled by department or category. We will use **publicly available datasets** of support tickets. One recommended source is **Kaggle**, which hosts multiple helpdesk and IT support ticket datasets. For example, the *IT Service Ticket Classification* dataset on Kaggle provides **47,000+ ticket records** with categories such as *"Hardware"*, *"HR Support"*, *"Access"*, *"Miscellaneous"*, *"Storage"*, *"Purchase"*, etc. Such a dataset typically has at least two fields: the ticket description (text of the issue) and the ticket category or department (label).

If one dataset is insufficient or not comprehensive, you can combine multiple datasets or augment with synthetic data. Other sources to consider:

* **Customer Support Ticket** datasets (e.g., customer complaint tickets, IT helpdesk logs).
* **Kaggle forums or repositories** – there are discussions sharing helpdesk data (some datasets include IT support logs, customer service emails, etc.).
* **Open ITSM Data** – some organizations or research projects publish anonymized ticket data for academic use.
* **Simulated Data** – if real data is scarce, you can simulate tickets by writing sample issues for each category (not ideal, but useful for prototyping).

For this project, we assume the dataset is a CSV or JSON with a column for the ticket text (e.g., "Description") and a column for the category (e.g., "Department"). Before training, we will split this data into training and test sets (e.g., 80% train, 20% test) to evaluate performance on unseen tickets.

## Data Preprocessing

Raw text data from tickets will be **messy and unstructured** – it may contain typos, abbreviations, punctuation, or irrelevant information. Proper preprocessing is crucial to clean and normalize the text so that our models can learn effectively. We will perform a series of standard NLP preprocessing steps:

**1. Text Cleaning and Normalization:** Remove or normalize unnecessary characters:

* **Punctuation and Symbols:** Strip out punctuation marks, special symbols, or HTML tags that don’t convey meaning. e.g., remove characters like `#,$,%,&` or replace them if needed (for example, replace hyphens with spaces).
* **Numbers:** Often, remove digits unless they carry semantic importance (like an error code). Many models treat numbers as less useful tokens.
* **URLs/Emails:** Tickets might contain URLs or email addresses (e.g., error logs or contact info). These can be removed or replaced with a placeholder token like `<URL>` or `<EMAIL>`.
* **Lowercasing:** Convert all text to lower case to reduce variability (so "Printer" and "printer" are treated the same). *Note:* Lowercasing is generally helpful, though in some contexts (like proper nouns or acronyms) it could matter. For our purposes, we will lowercase all text for consistency.

**2. Tokenization:** Split the text into tokens (usually words). Tokenization can be as simple as splitting on whitespace and punctuation, or more sophisticated using NLP libraries:

* Using Python's **NLTK**: `nltk.word_tokenize` can split text into word tokens.
* Using **spaCy**: spaCy’s tokenizer respects punctuation and special tokens.
* After tokenizing, we might further filter tokens to remove any empty tokens or purely numeric tokens, etc.
* **Example (NLTK):** `tokens = nltk.word_tokenize(text)` which would turn `"The printer is not working."` into `["The", "printer", "is", "not", "working", "."]`. We then remove the punctuation token `"."`.

**3. Stop Word Removal:** **Stop words** are common words that carry little unique information (e.g., "the", "is", "at", "on"). Removing stop words can improve modeling by focusing on keywords. We will remove English stop words using a predefined list (from NLTK or spaCy):

```python
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
tokens = [w for w in tokens if w not in stop_words]
```

After this step, a sentence like "The printer is not working" would become `["printer", "working"]`, dropping "the", "is", "not" (though "not" might be meaningful for sentiment, in support tickets it's usually okay to remove).

**4. Lemmatization (or Stemming):** Reduce words to their base or root form. **Lemmatization** uses vocabulary and morphological analysis to return the canonical form of a word (e.g., "running" -> "run", "mice" -> "mouse"), whereas **Stemming** simply chops off word endings (e.g., "printer", "printing" -> "print"). We prefer lemmatization for accuracy (using NLTK's WordNetLemmatizer or spaCy's lemmatizer), because it produces actual dictionary words and respects context:

```python
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()
tokens = [lemmatizer.lemmatize(w) for w in tokens]
```

Now "printing" -> "print", "devices" -> "device", etc. Lemmatization helps normalize variants of the same word to a single form, improving consistency.

**5. Handling Misspellings and Abbreviations:** Real tickets often contain typos or abbreviations (e.g., "pwd" for "password", "VPN conn prob" for "VPN connection problem"). These can confuse the model if not handled. Strategies include:

* **Spell Checking:** Use a library (like `spellchecker` or `TextBlob`) to auto-correct common misspellings. For example, "resetting pasword" -> "resetting password". This isn’t perfect, but can help for obvious mistakes.
* **Custom Dictionary for Abbreviations:** Create a mapping of common abbreviations/slang to their full form. E.g., `{"pwd": "password", "hr": "human resources", "ASAP": "as soon as possible"}`. We can then replace tokens that match these abbreviations with the mapped full words.
* **Uniform Case for Acronyms:** Decide on how to handle acronyms (e.g., "VPN" might be kept uppercase or lowercased to "vpn"; since we've lowercased everything, "VPN" becomes "vpn" and that's fine).
* We apply these corrections after initial tokenization/lemmatization. For instance:

  ```python
  abbrev_map = {"pwd": "password", "vpn": "vpn", "hr": "human resources"}  # etc.
  tokens = [abbrev_map.get(w, w) for w in tokens]
  ```

  This will replace any token that is a key in `abbrev_map` with its value.

**6. Final Token Filtering:** After all the above, we might have tokens that are very short or meaningless (like single letters). We can remove tokens with length 1 (unless they have meaning, e.g., "x" might be important in some context, but usually not).

* Also, we ensure the tokens are purely alphabetic if we've not done so already (to remove any stray punctuation marks that slipped through).

After preprocessing, we typically **join the tokens back into a cleaned text string** (or we can keep them as a list of tokens depending on the next steps). For example, "The printer isn't working!!! :(" would go through:

* Lowercase -> "the printer isn't working!!! :("
* Remove punctuation/emojis -> "the printer isnt working " (and maybe remove the sad emoji)
* Tokenize -> \["the", "printer", "isnt", "working"]
* Remove stopwords -> \["printer", "isnt", "working"]
* Lemmatize -> \["printer", "be", "work"] (assuming "isnt" becomes "be" or "not" depending on lemmatizer handling; this example is a bit tricky because "isn't" would be split to "is", "n't" or handled as contraction, which we should expand "isn't" -> "is not" early on)
* Handle contractions: We should note, expanding contractions like "isn't" -> "is not" is also a preprocessing step (which can be done using the `contractions` library). We should include that in cleaning if applicable.
* After cleaning: "printer be work". This is not a grammatically perfect sentence, but as a bag-of-words representation it contains the key terms "printer" and "work" (which implies an issue with the printer working).

**Summary:** The preprocessing pipeline ensures that the text data is clean, normalized, and represented in a way that machine learning algorithms can ingest. We remove noise and focus on informative words. The output of this stage can be either:

* A **list of tokens** for each ticket (which we can use for methods like building a vocabulary, or input to a neural network), or
* A **cleaned string** for each ticket (useful for methods like vectorizers that expect text input).

For simplicity, we will often treat the cleaned ticket as a string again (tokens joined by space) when using scikit-learn’s vectorizers.

## Feature Engineering

Once we have cleaned and tokenized text, we need to convert this text data into numerical features that machine learning models can understand. We will explore a few techniques for text feature extraction:

* **Bag of Words (BoW):** The simplest representation where we consider each unique word in the corpus as a feature. A BoW model builds a vocabulary of all words and represents each document (ticket) by a vector of word counts or frequencies. Essentially, it’s like a histogram of words for each ticket. This representation ignores word order and context, focusing only on how many times each word appears in the ticket. For example, if our vocabulary is \["printer", "password", "internet", "login"], then a ticket "Password reset for printer issue" might be encoded as `[1, 1, 0, 0]` (one occurrence of "printer", one of "password", none of "internet" or "login"). We will use scikit-learn’s `CountVectorizer` to get BoW features easily.

* **TF-IDF (Term Frequency–Inverse Document Frequency):** This is an extension of BoW that not only counts words, but also weighs them by how unique they are to a document. **Term Frequency** is just the count of a word in the document (like BoW), while **Inverse Document Frequency** downweights words that appear in many documents and upweights words that are rarer. The intuition: if a word like "the" appears in every ticket, it’s not a useful discriminator (IDF will reduce its importance), whereas a word like "printer" appearing in only a few tickets is more indicative of those tickets being about printers (IDF increases its weight). The TF-IDF weight = (term count in doc) \* log(N / (1 + number of docs with term)), where N is total number of docs. We will use `TfidfVectorizer` from scikit-learn to transform text into TF-IDF features. TF-IDF often improves over simple BoW because it **highlights important words in each ticket** while reducing the impact of very common words.

* **Word Embeddings (Optional):** Another approach is to use pre-trained word embeddings like **GloVe** or **FastText**, or contextual embeddings like **BERT** for our text features. Word embeddings map each word to a dense vector in a high-dimensional space such that words with similar meaning are close together in that space. For example, "server" and "database" might have vectors that are closer to each other than to "payroll" or "holiday". Using embeddings can capture semantic relationships beyond just raw frequency. We have two ways to use embeddings:

  * **Pre-trained static embeddings:** Use a pre-trained GloVe (Global Vectors) or FastText model to get a vector for each word, then represent a ticket by aggregating the vectors of words (e.g., averaging them, or using more advanced pooling). GloVe provides, say, a 100-dimensional vector for each word, trained on a huge corpus like Wikipedia. This could capture that "PC" and "computer" are related, for instance.
  * **Train embeddings on the fly:** If using a deep learning model (like an LSTM), the embedding layer can be learned during training on our ticket data.
  * For this project, using embeddings is optional but can be an extension. If we stick to classical ML (LR, RF), we’ll primarily use BoW/TF-IDF which are simpler. However, keep in mind that **embeddings encode semantic meaning** – they might improve the model’s understanding of text by generalizing better (e.g., if "VPN" never appeared in training but "network" did, an embedding might still position "VPN" near "network" in vector space due to semantic similarity).

**Feature Engineering Implementation:**

We’ll start with BoW and TF-IDF as our features:

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Example: Using CountVectorizer for BoW features
bow_vectorizer = CountVectorizer(max_features=1000)  # limit to top 1000 words for efficiency
X_train_bow = bow_vectorizer.fit_transform(train_tickets_cleaned)  # result is a sparse matrix
X_test_bow  = bow_vectorizer.transform(test_tickets_cleaned)

# Using TfidfVectorizer for TF-IDF features
tfidf_vectorizer = TfidfVectorizer(max_features=1000)
X_train_tfidf = tfidf_vectorizer.fit_transform(train_tickets_cleaned)
X_test_tfidf  = tfidf_vectorizer.transform(test_tickets_cleaned)
```

Here, `train_tickets_cleaned` is the list of preprocessed ticket text strings. `max_features=1000` means we only keep the 1,000 most frequent terms to limit dimensionality (this can be adjusted based on dataset size). The output `X_train_tfidf` is a numerical feature matrix that we can feed into our classifiers.

*Note:* We could also experiment with **n-grams** (sequences of N words) in the vectorizer. For instance, a bigram like "password reset" might be a very informative feature. Setting `ngram_range=(1,2)` in CountVectorizer or TfidfVectorizer will include unigrams and bigrams. This often improves text classification at the cost of more features.

## Modeling Approach: Classification Pipeline

With features in hand, the next step is to train a model that can learn to map ticket texts to the correct category. We will start with **classic machine learning classifiers** and then discuss optional advanced models:

**Baseline Machine Learning Models:**

* **Logistic Regression (LR):** A simple yet effective linear model for classification. It will learn a weight for each feature (word) to predict each class. Logistic Regression often works surprisingly well for text classification, especially with TF-IDF features, because it can weigh evidence from various words. It’s fast to train and easy to interpret. In fact, after trying several models, one study found that Logistic Regression had the best balance of performance and efficiency for ticket classification.
* **Naive Bayes (MultinomialNB):** A probabilistic model that is often a **go-to for text classification** (due to the bag-of-words independence assumption working fairly well on text). Multinomial Naive Bayes is fast and good for high-dimensional sparse data like word counts. We might try this as well.
* **Random Forest (RF):** An ensemble of decision trees. Random Forest can capture non-linear relationships and interactions between features. However, with text features (which are sparse and high-dimensional), RF might not always outperform linear models; still, it’s worth experimenting. It can handle multiclass and is robust against overfitting by averaging many trees.
* **Support Vector Machines (SVM):** (optional) A linear SVM with appropriate regularization can also be very effective for text classification. It finds a hyperplane that best separates classes. SVMs are memory-intensive for large datasets, but a linear kernel SVM (or its equivalent, logistic regression) is quite powerful for text.
* **K-Nearest Neighbors (KNN):** (less common for text due to high dimension, but possible) It would classify a ticket based on similarity to tickets in the training set. This is typically not used in large text corpora because of speed and the curse of dimensionality.

We will likely focus on **Logistic Regression and Random Forest** as requested. The pipeline will be:

1. Vectorize training texts into feature matrix.
2. Train classifier on this matrix with the known labels.
3. Evaluate on test set.

We may wrap the vectorization and model into a single scikit-learn Pipeline for convenience (so we don’t accidentally apply different preprocessing on train vs test):

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=1000)),
    ('clf', LogisticRegression())
])
pipeline.fit(train_tickets, train_labels)
```

This example pipeline would do TF-IDF and then logistic regression in one go.

**Advanced Models (Optional):** For those looking to push the performance further, especially on a thesis-level project, consider exploring:

* **Deep Learning (Neural Networks):** For instance, a simple **BiLSTM** (Bidirectional LSTM) that takes word embeddings as input and learns to classify text sequences, or a **CNN for text** classification. These can capture word order and some context that BoW cannot. They require more data and tuning.
* **Transformer-based Models:** State-of-the-art NLP models like **BERT** (Bidirectional Encoder Representations from Transformers) can be fine-tuned on the ticket classification task. BERT already understands language from pre-training on huge corpora, so fine-tuning it can yield very accurate results. One could use a pre-trained BERT (e.g., `bert-base-uncased`) and add a classification layer on top for our categories. This typically requires a GPU and careful handling due to the larger model size.
* These advanced models often improve accuracy (sometimes significantly) at the cost of complexity and training time. For example, a research suggestion was that using LSTM, GRU, or Transformers like BERT could further improve ticket classification accuracy.

For completeness, our README will mainly detail the classic ML approach, but students are encouraged to try deep learning as an extension if interested.

## Training, Hyperparameter Tuning, and Evaluation

Once we choose our model(s), we need to train them on the training dataset and then evaluate how well they perform on unseen data (the test set). We also want to tune hyperparameters to improve performance.

**Training the Model:** This is straightforward using scikit-learn:

```python
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_tfidf, y_train)
```

This will train a Random Forest with 100 trees. Similarly, `LogisticRegression().fit(X_train_tfidf, y_train)` would train an LR model. Under the hood, each model will learn from the features and labels provided.

**Hyperparameter Tuning:** Each algorithm has knobs to turn:

* *Logistic Regression:* Regularization strength `C`, choice of solver, etc.
* *Random Forest:* Number of trees (`n_estimators`), max depth of trees, minimum samples per leaf, etc.
* Instead of manually guessing these, we can use **Grid Search** or **Randomized Search** with cross-validation to find the best combination:

  ```python
  from sklearn.model_selection import GridSearchCV
  param_grid = {
      'clf__C': [0.1, 1, 10]  # if using logistic regression in a pipeline named 'clf'
  }
  grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_weighted')
  grid.fit(train_tickets, train_labels)
  print("Best parameters:", grid.best_params_)
  ```

  This example tunes the `C` parameter of logistic regression by trying 0.1, 1, 10 and uses 3-fold cross-validation on the training set. We use `f1_weighted` as the scoring to account for class balance (more on that soon).

  For Random Forest, we might tune `n_estimators` (e.g., 50, 100, 200) and `max_depth` (e.g., None, 10, 20).

  Hyperparameter search can be time-consuming, so often we do a coarse search and then narrow around a good value. Tools like **RandomizedSearchCV** can sample the space more efficiently if there are many parameters.

**Evaluation Metrics:** After training (and tuning), we evaluate on the test set that the model has never seen. We will use several metrics:

* **Accuracy:** The percentage of tickets correctly classified. This is easy to interpret but can be misleading if classes are imbalanced.
* **Precision:** For a given class, precision = TP / (TP + FP) – how many of the tickets that the model assigned to this class were actually in that class. High precision means when the model says "this is HR", it's usually correct.
* **Recall:** Recall = TP / (TP + FN) – how many of the actual tickets of this class did the model capture. High recall means the model finds most of the HR tickets, even if it sometimes mislabels others as HR.
* **F1-Score:** The harmonic mean of precision and recall: F1 = 2 \* (Precision \* Recall) / (Precision + Recall). This gives a single score that balances precision and recall. We often look at the F1 per class, and the average F1 (weighted by support) as an overall measure.
* **Confusion Matrix:** A table showing how many tickets from each actual class got predicted as each class. This helps identify where the model is confusing two categories. For example, a confusion matrix might show that many "Network" issues were misclassified as "Hardware", suggesting those classes have overlap or ambiguous tickets.

Scikit-learn makes it easy to get these:

```python
from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
```

The `classification_report` will print precision, recall, F1 for each class and their averages. The `confusion_matrix` gives a 2D array which we can render as a heatmap for clarity:

```python
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=category_names, yticklabels=category_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
```

Where `category_names` is a list of the department labels in order (we must provide them to label the axes).

**Interpreting Results:** We will examine:

* Overall accuracy (e.g., "Our model achieved 85% accuracy on the test set").
* Per-class metrics: maybe our model is very good at IT and HR tickets but struggles on Finance (perhaps due to fewer examples of Finance in training).
* The confusion matrix might show specific confusions to address. For instance, if "Software" vs "Hardware" are frequently confused, we might need to ensure the text has enough clues or maybe those categories should be merged if even humans can’t distinguish easily from description.

We consider the model satisfactory if it achieves high precision and recall on all classes. If one class has poor recall, that means many of those tickets are getting routed incorrectly — in a real system, that could be a problem for that department (e.g., IT tickets being mistakenly sent to HR often).

Since support ticket datasets are often **imbalanced** (some categories like "IT/Technical" might be far more common than "Legal" or "Facilities"), we will pay special attention to **weighted average F1-score**, as it gives weight to each class proportional to its frequency, and ensure minority classes are not completely ignored.

## Handling Class Imbalance

Class imbalance occurs when some ticket categories have far more examples than others in the training data. This is common: e.g., an IT helpdesk might get 60% IT tickets, 20% HR tickets, 15% Facilities, 5% Finance. A classifier could naively get high accuracy by just always predicting the majority class, but that’s not useful (it would ignore the minority classes altogether). We need to address imbalance to ensure **the model performs well for all categories**, not just the frequently occurring ones.

Techniques to handle imbalance:

* **Resampling the Dataset:**

  * *Oversampling:* Increase the number of minority class examples by duplicating them or creating synthetic examples, so they have equal weight in training. **SMOTE (Synthetic Minority Oversampling Technique)** is a popular method that generates new synthetic samples for minority classes by interpolating between existing minority samples. In text, a simple form of SMOTE might operate in the feature space (e.g., TF-IDF space), but generating meaningful synthetic text is complex. Nevertheless, oversampling can be done by just repeating minority class tickets with some randomness.
  * *Undersampling:* Reduce the number of majority class examples by removing some, to balance the dataset. For example, we can downsample the largest class (like "IT Support") to have a similar count as others. This risks discarding information, but it can make the class distribution more uniform.
  * Often, a combination is used: undersample the largest classes and oversample the smallest ones to reach a happy medium. Libraries like `imblearn` (Imbalanced-learn) provide convenient tools like `RandomUnderSampler`, `RandomOverSampler`, and `SMOTE`.

* **Class Weighting:** Many algorithms allow giving higher weight to minority class examples so that the model pays more attention to them. For instance, in Logistic Regression or SVM, you can set `class_weight='balanced'` which automatically adjusts weights inversely proportional to class frequencies. In neural networks, one can modify the loss function to weight errors from minority classes higher. The idea is to **penalize misclassifications of minority class tickets more than majority class ones**, forcing the model to learn them better. Scikit-learn’s `compute_class_weight` can give you suggested weights.

* **Evaluation Adjustments:** Use metrics like macro-averaged F1 (which treats all classes equally) to guide model selection, rather than accuracy. We did this in GridSearch by using `f1_weighted`, but one could also optimize for minority class performance explicitly if that’s critical.

In practice, we might try a quick fix: set `class_weight='balanced'` in our LogisticRegression, which often helps. For more advanced handling:

```python
from imblearn.over_sampling import SMOTE
smote = SMOTE()
X_train_res, y_train_res = smote.fit_resample(X_train_tfidf, y_train)
```

This would oversample all minority classes in `y_train` to match the majority class count by creating synthetic feature vectors. We then train on `X_train_res, y_train_res`. We must be careful to only apply this on the training set (not the test data!).

Another approach is **data augmentation** for text: generating paraphrases of minority class tickets to boost their count (using simple synonym replacement or more complex methods). However, this can be complex and not always necessary if the above methods suffice.

We will evaluate after balancing to ensure that previously under-represented classes now have better recall. The goal is a model that, for example, doesn’t totally miss all "Legal" tickets just because there were few of them in training.

## Training the Final Model and Results

After experimenting with models and hyperparameters (and handling imbalance), we select the best model configuration and train on the full training data. Suppose we found that **Logistic Regression with TF-IDF features** gave the best validation performance (a common outcome for many text classification tasks). We would then finalize that model.

Let’s say we achieved an overall **accuracy of \~90%** on the test set, with a weighted F1-score also around 0.90. This would indicate the model is performing well. We would then inspect the confusion matrix to ensure no class has terribly low performance. If, for example, "Facilities" tickets had an F1 of 0.75 while others are 0.92, we might note that and consider if more data or tuning for that class is needed.

For documentation, we include some sample evaluation output:

```
Overall Accuracy: 0.90

Class-wise Performance:
                  Precision  Recall  F1-score  Support
IT Support          0.91      0.94     0.93      2000
HR                  0.89      0.85     0.87       500
Finance             0.88      0.90     0.89       400
Facilities          0.85      0.70     0.77       300
Other               0.92      0.95     0.93       800

Weighted Avg        0.90      0.90     0.90      4000
```

(These numbers are hypothetical.) We see Facilities had lower recall (0.70), meaning the model misses some Facilities tickets, maybe predicting them as IT. This could be due to fewer examples or overlapping vocabulary with IT issues. We’d mention this as an area for improvement.

The **confusion matrix** might look like (rows = actual, cols = predicted):



*Interpretation:* The matrix shows, for instance, 40 Facilities tickets were mistakenly classified as IT, and 10 Finance tickets as HR, etc. Such insights can help refine the model or at least inform the limitations.

## Interactive Dashboard (Streamlit)

As an extension, we develop a simple **web dashboard** to demonstrate the model in action. Using [Streamlit](https://streamlit.io/) (a popular Python library for quick web apps), we can create a user interface where one can input a ticket description and get the model’s predicted routing.

**Features of the dashboard:**

* A text box for the user to **enter or paste a ticket description**.
* A button to run the prediction.
* Display of the predicted category/department.
* An option for the user to provide feedback, e.g., a dropdown menu or buttons to indicate if the prediction was correct or to select the correct department if the model was wrong. This feedback isn’t used to change the model on the fly (unless we implement that), but it could be logged for future analysis or model improvement.

**Example Streamlit app code (simplified):**

```python
import streamlit as st
import pickle

# Load the trained model and vectorizer
model = pickle.load(open("models/ticket_classifier.pkl", "rb"))
vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))
label_encoder = pickle.load(open("models/label_encoder.pkl", "rb"))  # if we encoded labels

st.title("🎫 AI-Powered Ticket Router")
st.write("Enter a support ticket description and get the recommended department.")

ticket_text = st.text_area("Ticket Text:", height=150)
if st.button("Route Ticket"):
    # Preprocess the input text (same steps as training preprocessing)
    clean_text = preprocess_text(ticket_text)  # assume we have a function for this
    X = vectorizer.transform([clean_text])
    pred_label = model.predict(X)[0]
    pred_dept = label_encoder.inverse_transform([pred_label])[0] if 'label_encoder' in locals() else pred_label
    st.subheader(f"Predicted Department: **{pred_dept}**")
    # Feedback option:
    correct = st.selectbox("Is this prediction correct? If not, select the correct department:", 
                            options=label_encoder.classes_.tolist())
    if st.button("Submit Feedback"):
        # Here we could log the (ticket_text, pred_dept, correct) to a file or database
        with open("feedback.log", "a") as log:
            log.write(f"{pred_dept}\t{correct}\t{ticket_text[:100]}...\n")
        st.write("Thank you for your feedback!")
```

When you run this app (using `streamlit run app.py`), it will launch in a browser. The user can interactively test the model. For example, if they input *"My laptop is overheating and needs a fan replacement"* the model might predict **Hardware**. The user can then confirm or correct it (maybe the correct was indeed Hardware, or if not, choose another).

The feedback mechanism is rudimentary – it could be expanded to actually update the model (online learning) or at least store the feedback for retraining later. This closes the loop in a real system: over time, the model can improve by learning from its mistakes as flagged by support agents.

Including a dashboard in your project is great for demonstrating it to non-technical stakeholders and shows how it would function in practice.

## Project Structure and Setup

For clarity and reproducibility, it’s important to organize the project files logically and document how to run the code. Below is a suggested project structure:

```
AI-Powered-Ticket-Routing/
├── data/
│   ├── tickets_train.csv        # Training dataset
│   └── tickets_test.csv         # Test dataset (or we split in code)
├── notebooks/
│   └── EDA_and_Experiments.ipynb  # Jupyter notebook for initial EDA and model trials
├── src/
│   ├── preprocess.py           # Functions for text cleaning & preprocessing
│   ├── train.py                # Script to train models
│   ├── evaluate.py             # Script or functions to evaluate model on test set
│   └── utils.py                # Any utility functions (e.g., loading data, etc.)
├── models/
│   ├── ticket_classifier.pkl   # Saved model
│   ├── tfidf_vectorizer.pkl    # Saved vectorizer
│   └── label_encoder.pkl       # (Optional) encoder for label if needed
├── app/
│   └── ticket_router_dashboard.py   # Streamlit app script
├── requirements.txt           # List of required Python packages
└── README.md                  # This README documentation
```

**Data:** Place your dataset files in the `data/` directory. If the dataset is large, you might .gitignore it or provide a download script.

**Notebooks:** Use Jupyter notebooks for iterative exploration, visualization (like checking word clouds, distribution of ticket lengths, etc.), and trying out models. The notebook can include charts (e.g., frequency of each category, examples of tickets, performance graphs) which help in understanding the problem. Once satisfied, key code can be moved into scripts for production use.

**Source Scripts:**

* `preprocess.py` will contain routines to clean text (tokenize, remove stopwords, etc.). This makes it easy to ensure the same preprocessing is applied everywhere (training, new predictions, etc.). For example, `clean_text(text: str) -> str` function.
* `train.py` will load the data, apply preprocessing, extract features, then train the models. It can also perform hyperparameter tuning. It should save the final model and vectorizer to disk (using `pickle` or `joblib`) in the `models/` directory for later use.
* `evaluate.py` can load the model from disk and evaluate it on a test set or new data, printing out metrics. This could be combined with train.py as well.
* We might use a `label_encoder` (from `sklearn.preprocessing.LabelEncoder`) to convert department names to numeric labels internally. If so, we save that as well.

**App:** The Streamlit app script is separate; it will load the saved model and vectorizer.

**Requirements:** List all necessary libraries so that someone can `pip install -r requirements.txt` to get everything. Likely:

```
pandas
numpy
scikit-learn
nltk
spacy
matplotlib
seaborn
streamlit
imblearn       # if using SMOTE from imbalanced-learn
tensorflow     # optional, if using deep learning
```

and possibly others like `contractions` (for expanding contractions) or `spellchecker` if used.

**Running the project:**

1. **Environment Setup:** Install Python (3.8+ recommended) and use requirements.txt to install deps.
2. **Data Preparation:** Ensure the dataset CSV is present. If using a Kaggle dataset, one might need to download it. The code could include steps to split into train/test.
3. **Training:** Run `python src/train.py`. This will:

   * Load and preprocess data.
   * Train the model (could take some time depending on data and model).
   * Save the model and vectorizer.
4. **Evaluation:** After training, `train.py` might already output metrics. If not, run `python src/evaluate.py` to see the performance on test data.
5. **Interactive Demo:** Run `streamlit run app/ticket_router_dashboard.py` to launch the web app for trying out the model on custom input.

Throughout the code, we add **comments** and print statements to explain what’s happening, so it’s beginner-friendly. For example, in `preprocess.py`, comment each step of cleaning. In `train.py`, print out the class distribution before and after resampling to show how imbalance is handled.

## Real-World Use and Deployment

Intelligent ticket routing is not just a school project—it’s actively used in the industry. Leading IT service management (ITSM) platforms and customer support systems incorporate AI to improve their workflows:

* **ServiceNow Predictive Intelligence:** ServiceNow uses machine learning to auto-categorize and route incidents. It learns from historical tickets to suggest the right category and assignment group for new tickets. This **intelligent routing** reduces misrouted tickets and speeds up resolution. It continuously learns to improve accuracy. Companies using ServiceNow have reported significant reductions in manual workload by automating ticket triage.
* **Zendesk AI Ticketing:** Zendesk’s support platform can automatically classify incoming tickets (e.g., identify if something is a billing issue vs. a tech support issue) and route them accordingly. They highlight that without AI, support teams must read each ticket and manually decide where it goes, which is slow and error-prone. AI helps by analyzing the language (using NLP for intent detection and even sentiment) to triage tickets to the right team instantly.
* **Other Applications:** Many customer support centers use AI to prioritize tickets (e.g., angry customer messages might get higher priority), or to suggest answers. But focusing on routing, AI ensures the ticket is **handled by the correct domain expert from the start**, which improves first-contact resolution rates and customer satisfaction.

**Deployment Ideas:** In a real organization, how would you deploy your trained model?

* **As a REST API Service:** You can wrap the model inference in a small web service (using Flask/FastAPI/Django). The ticketing system (like an internal web portal or email processing pipeline) would send the text of each new ticket to this service, and the service would respond with the predicted department. The ticket can then be tagged/routed accordingly within the system. This microservice could be containerized (Docker) for scalability and easy integration.
* **Within an ITSM Platform:** If using a platform like ServiceNow, they often have their own ML solutions, but one could, in theory, use their API to integrate an external model. For example, a script could fetch new tickets via API, run our model on them, and update the ticket fields with the predicted category.
* **Batch Processing vs Real-time:** Our model predictions are fast (especially with linear models). They can be done in real-time for each ticket as it arrives. Alternatively, a batch job could process tickets every few minutes. Real-time is preferable for immediate routing.
* **Monitoring and Retraining:** In deployment, we’d want to monitor the model’s performance (how often do agents override the suggested routing?). We can log model predictions and the eventual actual category (as determined by an agent) to see where the model made mistakes. Over time, retraining the model with this new data (feedback loop) will make it more accurate and adapt to any changes (like new categories or shifts in ticket topics).
* **Security and Privacy:** If ticket data is sensitive (it often is, containing internal issues or personal info), ensure the deployment respects privacy. If using a cloud service, data encryption and access control are important.

**Use-case example:** Imagine deploying this within a company’s internal helpdesk. An employee submits a ticket: "I can't access the VPN after last night’s update." The system calls our model’s API, which returns "IT Support" -> "Network team". The ticket is automatically tagged and assigned to the Network team’s queue. The network specialists get the ticket directly, without a general helpdesk agent having to read and forward it. This might save hours of delay. The employee gets a faster response saying "Your issue has been routed to the Network team." If the model was unsure between two categories, it might provide a confidence score or top 2 suggestions. In advanced setups, if confidence is below a threshold, the ticket could fall back to manual triage to avoid misrouting.

Finally, note that deploying AI in ITSM also involves change management: teams need to trust the AI’s suggestions. Starting with a **human-in-the-loop** approach (AI suggests a routing, a human dispatcher approves or corrects it) can help build trust. Over time, as the model proves accurate (say >90% correct), the process might be fully automated with periodic checks.

---

**Conclusion:** This README has outlined how to build an AI-powered intelligent ticket routing system from scratch – from cleaning text data, extracting meaningful features, training classification models, to evaluating their performance and even deploying a user-facing tool. By following these steps and using the provided code snippets, students and practitioners should be able to implement a functional ticket router. This project not only solidifies concepts in NLP and machine learning but also demonstrates their practical impact in real-world IT service management, where such automation can save time, reduce errors, and improve service quality. Happy coding!

**Sources and Further Reading:**

* Basics of text preprocessing (tokenization, stopwords, etc.)
* Kaggle IT Tickets Dataset and categories
* NLP ticket classification case study (Medium blog)
* Model evaluation metrics for imbalanced data
* Class imbalance handling techniques (SMOTE, weighting)
* ServiceNow and industry use of AI for ticket routing
