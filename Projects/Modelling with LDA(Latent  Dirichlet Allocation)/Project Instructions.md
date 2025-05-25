# Topic Modeling with LDA

## Project Objective and Description

This project will guide you through building a **topic modeling** application using **Latent Dirichlet Allocation (LDA)** in Python. Topic modeling is an **unsupervised learning** technique that automatically discovers hidden themes (topics) in a large collection of documents. In LDA, each document is modeled as a mixture of topics, and each topic is a mixture of keywords that frequently occur together. By the end of this tutorial, you will be able to:

* Load and explore a large text corpus (e.g., a collection of news articles or forum posts).
* **Preprocess text data** (cleaning, tokenization, lemmatization, stopword removal).
* Convert text into numerical representations (Bag-of-Words and TF-IDF).
* Train an LDA model using **Gensim** to uncover latent topics.
* Extract and interpret the top keywords for each topic.
* Determine the dominant topic in each document.
* Evaluate the model using coherence scores and experiment with the number of topics.
* Save your trained model and data for future use.
* *(Optional)* Visualize topics interactively using **pyLDAvis** in a Jupyter notebook.
* *(Optional)* Build a simple **Streamlit** dashboard to input new text and display predicted topics.

This guide assumes basic familiarity with Python. We will build a simple terminal-based application (running in a notebook or script) – and then discuss how to enhance it with interactive visualizations. **Let's get started!**

## Dataset

For this project, we'll use the **20 Newsgroups** dataset as an example. The 20 Newsgroups dataset comprises around **18,000 newsgroup posts on 20 different topics**. It is a popular real-world text dataset often used for NLP experiments. Each document is a post from an online discussion forum (newsgroup), and the topics range from sports to politics to technology.

**Download Links:** You can obtain the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Twenty+Newsgroups) or from [Kaggle](https://www.kaggle.com/datasets/crawford/20-newsgroups). The UCI repository provides the dataset as a compressed archive (approximately 18 MB). For convenience, you may also use scikit-learn's built-in fetch function to download the 20 Newsgroups data in one line of code (requires internet connection).

**Loading the dataset:** Below is an example of how to load the 20 Newsgroups dataset using scikit-learn. This will fetch the data, remove email headers/footers (for cleaner content), and provide a list of document texts.

```python
# Option 1: Using scikit-learn to fetch the 20 Newsgroups dataset
from sklearn.datasets import fetch_20newsgroups

newsgroups = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
texts = newsgroups.data  # this is a list of document strings
print(f"Loaded {len(texts)} documents from 20 Newsgroups.")

# Print a sample document (truncated for display)
print("\nSample document:\n", texts[0][:500], "...")
```

Running the above will load the dataset and show you the number of documents. In our case, it should load approximately 18,000 documents (the entire dataset) and print the first 500 characters of the first document as a preview. You can see that each document is a chunk of text (in this dataset, forum message text).

*If you prefer to use a different corpus (for example, a collection of news articles or another text dataset), you can skip the fetch step and load your data using pandas (e.g., `pd.read_csv` for a CSV file) or by reading text files from disk.* Ensure you have a **large corpus** of text for LDA to produce meaningful topics.

## Required Libraries and Setup

Make sure your Python environment has the following libraries installed:

* **pandas** – for data handling (loading datasets, manipulating text).
* **NumPy** – for numerical computations (often installed with pandas).
* **NLTK** – Natural Language Toolkit, for text processing (we will use it for stopword list, etc.).
* **spaCy** – Industrial-strength NLP library (we will use it for tokenization and lemmatization).
* **Gensim** – Library for topic modeling, will be used to train the LDA model.
* **pyLDAvis** – (Optional) for interactive topic visualization in notebooks.
* **Streamlit** – (Optional) for building a simple web dashboard for the model.

You can install these via pip:

```bash
pip install pandas numpy nltk spacy gensim pyLDAvis streamlit
```

*Note:* spaCy requires an English language model. After installing spaCy, download the small English model by running:

```bash
python -m spacy download en_core_web_sm
```

This will download and install the model so that `spacy.load("en_core_web_sm")` works. If you skip this, spaCy will throw an error that it "can't find model 'en\_core\_web\_sm'". Also, for NLTK, you may need to download the stopwords corpus if it's not already present. We'll show how to do that in the code (it's a one-time download).

**Importing Libraries:** Once installed, import the necessary packages in your Python script or notebook:

```python
import re
import pandas as pd
import numpy as np

# NLTK for stopwords
import nltk
from nltk.corpus import stopwords

# spaCy for text preprocessing
import spacy

# Gensim for LDA
import gensim
import gensim.corpora as corpora
from gensim.models import CoherenceModel

# pyLDAvis for visualization (optional)
import pyLDAvis
import pyLDAvis.gensim  # for Gensim's LDA model

# Streamlit for dashboard (optional)
# import streamlit as st  # (when building the dashboard)
```

If you are in an interactive environment (like Jupyter), you might also want to enable inline plotting for any charts (if using matplotlib) with `%matplotlib inline`. In our case, pyLDAvis will render in notebook if `pyLDAvis.enable_notebook()` is called.

## Step 1: Load and Explore the Dataset

First, load your dataset into memory (as done above for 20 Newsgroups). If you used the `fetch_20newsgroups` code, you already have a list `texts` containing all documents. If you loaded data from a file, ensure you have a Python list or pandas Series of text documents.

Let's do some basic **exploration** of the data:

* **Size of the corpus:** How many documents do we have?
* **Sample content:** What does a typical document look like?
* **(Optional)** If your dataset has categories (20 Newsgroups has 20 known categories), you might look at the distribution of categories, but for unsupervised LDA, we don't use those labels in training.

Example exploration code:

```python
# Assuming texts is a list of document strings
print(f"Total documents: {len(texts)}")

# Inspect a random document
idx = 42  # any index to peek, e.g., 42nd document
print(f"\nDocument {idx} content preview:\n{texts[idx][:300]}...")
```

This will show the number of documents and a preview of one document. At this point, you might notice the raw text may contain a lot of **noise** – punctuation, numbers, emails/URLs (in the case of newsgroup data), etc. We need to clean this text before modeling.

**Common Issues & Tips:** If you see strange characters or a lot of metadata (like headers or markup), consider cleaning those or using options (like the `remove=('headers','footers','quotes')` we used for 20 Newsgroups) to focus only on actual content. A quick glance at a few documents can guide your cleaning steps.

## Step 2: Clean and Preprocess the Text

Text preprocessing is a crucial step before building the topic model. We will perform the following sub-steps:

* **Lowercasing:** Convert all text to lowercase to treat "The" and "the" the same.
* **Removing noise:** Remove punctuation, numbers, or any non-alphabet characters (since they don't contribute to topics meaningfully).
* **Tokenization:** Split documents into individual words (tokens).
* **Removing stopwords:** Remove common words like "the", "and", "is", etc., that don't carry thematic meaning.
* **Lemmatization:** Reduce words to their base form (e.g., "running" -> "run", "mice" -> "mouse") to group similar words.
* *(Optional)* **Filtering tokens:** Sometimes, we keep only words of certain part-of-speech (e.g., nouns, adjectives, verbs, etc.) to focus on meaningful words, but this is optional for a beginner implementation.

We'll use **spaCy** for tokenization and lemmatization, and NLTK for its English stopword list. Let's set up our stopwords and spaCy model:

```python
# Download NLTK stopwords if not already downloaded
nltk.download('stopwords')  # one-time download:contentReference[oaicite:6]{index=6}
stop_words = set(stopwords.words('english'))

# Load spaCy English model for tokenization and lemmatization
nlp = spacy.load("en_core_web_sm")  # make sure the model is downloaded as described above
```

Now, we'll create a function to preprocess a single document string, and then apply it to all documents. Our preprocessing will:

1. Use regex to remove non-letter characters.
2. Use spaCy to tokenize and lemmatize.
3. Filter out stopwords and very short tokens.

```python
def preprocess_text(doc):
    # 1. Remove punctuation and non-alphabetic characters
    doc = re.sub(r'[^a-zA-Z]', ' ', doc)
    doc = doc.lower()
    # 2. Use spaCy to tokenize and lemmatize
    spacy_doc = nlp(doc)
    tokens = []
    for token in spacy_doc:
        # keep alphabetical tokens, not stopwords, and with length > 2
        if token.is_alpha and not token.is_stop and len(token.lemma_) > 2:
            tokens.append(token.lemma_.lower())
    return tokens

# Apply preprocessing to the entire corpus (this might take a minute or two for a large corpus)
processed_texts = [preprocess_text(text) for text in texts]

# Let's inspect the result of preprocessing on one document
print(processed_texts[0][:20])  # print first 20 tokens of the first document
```

After this step, `processed_texts` is a list of lists: each inner list contains the cleaned tokens (lemmas) of the corresponding document. For example, if the first document originally contained the sentence "Cats are running everywhere!", the processed tokens might look like `["cat", "run", "everywhere"]` (stopword "are" removed, "Cats" -> "cat", "running" -> "run").

**Common issues and fixes:**

* *spaCy not installed or model missing:* If you get an error on `spacy.load`, ensure you installed spaCy and ran the model download command. The model name must match (for spaCy v3, use `"en_core_web_sm"`).
* *NLTK stopwords not found:* If NLTK complains it can't find stopwords, make sure `nltk.download('stopwords')` was run (it downloads to your NLTK data directory).
* *Performance:* Preprocessing with spaCy on a large corpus can be slow. To speed up, consider disabling unnecessary spaCy pipeline components (parser, NER) when loading the model, e.g., `spacy.load("en_core_web_sm", disable=["parser", "ner"])` to only do tokenization/lemmatization. You can also process documents in batches using spaCy's `nlp.pipe` for efficiency. However, for beginners, a simple loop as above is fine – just be patient on larger datasets.

## Step 3: Convert Documents to Bag-of-Words and TF-IDF

With cleaned tokens for each document, we need to convert the text into a numerical format that LDA can work with. Two common representations are:

* **Bag-of-Words (BoW):** This represents each document as a frequency count of each word (essentially a histogram of words). We will use Gensim's `Dictionary` to assign an ID to each unique word, and then convert each document into a list of `(word_id, frequency)` pairs.
* **TF-IDF (Term Frequency-Inverse Document Frequency):** This is an enhanced representation that down-weights words that appear in many documents (common words) and up-weights words that are more unique to a document. We will compute TF-IDF mainly to explore it, though LDA typically is performed on raw counts (BoW).

Let's create the dictionary and corpus in BoW format:

```python
# Create a dictionary representation of the texts
id2word = corpora.Dictionary(processed_texts)
print(f"Total unique tokens in dictionary: {len(id2word)}")

# Convert each document into the bag-of-words format (list of (token_id, token_count))
corpus_bow = [id2word.doc2bow(tokens) for tokens in processed_texts]

# Example: print the BoW representation of the first document
print("BoW for first document:", corpus_bow[0][:10])
# (token_id, count) pairs
# To see the actual words, you can convert id back to word using id2word:
print("Example tokens in first doc:",
      [(id2word[id], freq) for id, freq in corpus_bow[0][:10]])
```

The `Dictionary` assigns a unique integer ID to each word in the corpus. The `corpus_bow` is a list of lists; each inner list is the BoW for a document. For example, `[(0, 2), (5, 1), ...]` means word with ID 0 appears twice, word ID 5 appears once, etc. You can use `id2word[token_id]` to get the actual word for any given id to interpret these results.

Now, let's also create a TF-IDF representation of the corpus (optional but insightful):

```python
from gensim.models import TfidfModel

# Create a TF-IDF model from the BoW corpus and transform the corpus
tfidf_model = TfidfModel(corpus_bow, id2word=id2word)
corpus_tfidf = tfidf_model[corpus_bow]  # generate the TF-IDF vectors for each document

# Print TF-IDF weights for the first document (first 10 entries)
for token_id, tfidf_value in corpus_tfidf[0][:10]:
    print(f"{id2word[token_id]}: {tfidf_value:.4f}")
```

The above will output words with their TF-IDF weights for the first document. High weights indicate words that are important in that document but not too common in others. While TF-IDF is useful for many tasks, for LDA we will proceed with the BoW corpus (`corpus_bow`) as input, because LDA is a probabilistic model that traditionally uses raw term frequencies.

**Note:** You can experiment with using TF-IDF as input to LDA as well (some practitioners do), but it's generally recommended to start with simple BoW for LDA.

## Step 4: Train the LDA Topic Model using Gensim

Now comes the core part: using Gensim to train an LDA model on our corpus. We need to decide on the number of topics `num_topics` to start with. If you have no idea, a common approach is to guess a number (say 10 topics) and then adjust based on results or domain knowledge. You can refine this later using evaluation (coherence scores) which we will cover.

We'll use `gensim.models.LdaModel` to train the model. Key parameters to consider:

* `corpus`: The corpus in BoW format.
* `id2word`: The dictionary mapping of id to word.
* `num_topics`: Number of topics to find.
* `passes`: How many passes over the corpus (higher passes means more training iterations; start with 10 or so for a small trial).
* `chunksize`: Number of documents to use in each training chunk (tweak for performance).
* `random_state`: Seed for reproducibility.
* `update_every`: How often to update the model (1 for iterative, 0 for batch learning).
* `alpha` and `beta` (sometimes called `eta` in Gensim): Hyperparameters for topic distribution per document and word distribution per topic, respectively. We can set `alpha='auto'` and/or `eta='auto'` to let Gensim infer them or use defaults.

Let's train an LDA model with, say, 10 topics as a starting point:

```python
num_topics = 10

lda_model = gensim.models.LdaModel(corpus=corpus_bow,
                                   id2word=id2word,
                                   num_topics=num_topics, 
                                   random_state=42,
                                   chunksize=100,
                                   passes=10,
                                   alpha='auto',   # let model adjust alpha
                                   per_word_topics=True)
```

This may take some time depending on the size of the corpus and number of passes. After training, `lda_model` contains the topics (word distributions) and can be used to infer topics for new texts.

A brief explanation of some parameters we used above:

* **passes=10:** The corpus will be iterated 10 times. More passes can lead to better convergence but takes longer.
* **chunksize=100:** LDA will process 100 documents at a time before updating the model. Larger chunksize can speed up training but might use more memory.
* **alpha='auto':** This tells Gensim to learn an asymmetric alpha prior, which allows some documents to be more concentrated on certain topics. (Alpha is the per-document topic distribution prior.)
* **per\_word\_topics=True:** This stores additional information for later use (topics per word, which we won't deep dive now, but it enables some analysis of word-topic importance if needed).

## Step 5: Extract and Interpret Topics

Once the model is trained, let's see what topics it learned. Each topic is a distribution over words, but we can list the top words that have the highest probability in each topic to get a sense of what the topic is about.

Gensim provides `lda_model.print_topics()` and `lda_model.show_topics()`. We can use `print_topics(num_topics)` to get the top terms. Let's print out the top 10 words for each topic:

```python
topics = lda_model.print_topics(num_topics=num_topics, num_words=10)
for topic_num, topic_words in topics:
    print(f"Topic {topic_num}: {topic_words}")
```

This will output something like:

```
Topic 0: 0.024*"ban" + 0.017*"order" + 0.015*"refugee" + 0.015*"law" + 0.013*"trump" + ...
Topic 1: 0.020*"student" + 0.020*"work" + 0.019*"great" + 0.017*"learn" + 0.017*"school" + ...
... and so on for all topics ...
```

*(The above is just an example to illustrate the format)*. The numbers are the probabilities (or weights) of each word in the topic. For instance, in Topic 0 above, *"ban"* is the most strongly weighted word (0.024), followed by *"order"*, *"refugee"*, etc.

Now, **interpreting topics** is somewhat subjective but based on the keywords you can guess the theme. For example, if a topic's top words are `["game", "team", "win", "season", "player", ...]`, that topic is likely about sports. If another topic's top words are `["government", "law", "election", "president", ...]`, it might be about politics. In our example snippet above, Topic 0 contains words like "ban", "refugee", "law", "trump" which suggest it might be about *politics/immigration policy*, whereas Topic 1 has "student", "school", "learn" which suggests an *education or learning* theme.

Take some time to examine each topic and write down what you **think** the topic is about based on the keywords. This step is important for understanding and labeling your topics, especially if you plan to use them in an application (like labeling new documents).

**Tip:** If the topics seem incoherent (random words) or you see the same common words in many topics, you might need to improve preprocessing (remove more frequent terms, etc.) or adjust the number of topics. We will address evaluating topic quality in the next step.

## Step 6: Assign Dominant Topic to Each Document

After extracting topics, a common task is to determine which topic is the **dominant topic** for each document in your corpus. That is, for each document, which topic contributes the most to it?

Since LDA assumes each document is a mix of topics, we can get the topic distribution for any document using `lda_model.get_document_topics(bow_doc)` which returns a list of `(topic_id, probability)` for that document. The dominant topic is simply the one with highest probability.

Let's assign a dominant topic to each document and store the results:

```python
doc_topics = []  # to store the dominant topic for each doc
for i, bow in enumerate(corpus_bow):
    topic_probs = lda_model.get_document_topics(bow)
    # Sort topics by probability
    topic_probs = sorted(topic_probs, key=lambda x: x[1], reverse=True)
    dominant_topic = topic_probs[0][0]  # topic with highest prob
    dominant_prob = topic_probs[0][1]
    doc_topics.append(dominant_topic)
    # Print for first few documents
    if i < 3:
        print(f"Document {i}: Dominant Topic = {dominant_topic} (Prob={dominant_prob:.2f})")
```

This will output the dominant topic for the first 3 documents as a sanity check. We now have a list `doc_topics` where `doc_topics[i]` is the most likely topic for document `i`. You could analyze how documents are distributed among topics (e.g., count how many documents were assigned to each topic as dominant).

**Note:** A document might have a mix of topics (e.g., 60% topic 2, 30% topic 5, 10% topic 1). We lose that nuance by just taking the top one. But for a simple application or labeling, the dominant topic gives a quick characterization of the document. For more detailed analysis, you could keep the full distribution or consider documents that are split between topics.

## Step 7: Evaluate Topic Model (Coherence Score and Tuning Topics)

How do we know if our LDA model is any good? Two common metrics to evaluate topic models are **perplexity** and **coherence**:

* **Perplexity:** A measure of how well the model predicts a sample (lower perplexity is better). Gensim can compute this via `lda_model.log_perplexity(corpus)`. However, perplexity alone might not correlate with human interpretation.
* **Coherence:** Measures the semantic similarity of words in topics. One popular coherence measure (C\_v) uses a sliding window and cosine similarity with word frequency and is more aligned with human judgment. Higher coherence means more interpretable topics.

We'll use Gensim's `CoherenceModel` to compute the coherence score for our model. We need to provide the model, the texts (as list of tokens), the dictionary, and specify the coherence type (use 'c\_v' for the common coherence measure):

```python
# Evaluate model performance
# Compute Perplexity
perplexity = lda_model.log_perplexity(corpus_bow)
print(f"Model Perplexity: {perplexity:.2f}")

# Compute Coherence Score
coherence_model = CoherenceModel(model=lda_model, texts=processed_texts, dictionary=id2word, coherence='c_v')
coherence_score = coherence_model.get_coherence()
print(f"Coherence Score: {coherence_score:.3f}")
```

This will output something like:

```
Model Perplexity: -8.34
Coherence Score: 0.436
```

*(Your values will vary depending on your data and parameters.)* Generally, **lower perplexity** and **higher coherence** are desirable. Coherence above 0.5 is often decent, but what's "good" depends on the task. The absolute number is less important than comparative: it's useful to compare coherence scores for different numbers of topics.

### Choosing the Number of Topics

One way to find an optimal number of topics is to train multiple LDA models with different `num_topics` and compute their coherence scores. For example, you might try topics in range 5 to 15 and see which gives the highest coherence. Typically, coherence increases and then may drop after a point if too many topics are chosen.

According to an approach for tuning topic count:

* Train a series of LDA models with varying numbers of topics (k).
* Compute coherence for each k and pick the model with the highest coherence value.
* Also, qualitatively inspect topics to ensure they are not too overlapping. If you see very similar top words in multiple topics, you might have too many topics.
* Conversely, if topics are too broad or mix unrelated concepts, more topics might help.

Keep in mind that if `k` (num\_topics) is too large, you will get many very narrow topics or repeated ones. If `k` is too small, each topic might be a mix of unrelated themes.

For our beginner project, you can start with a reasonable guess (like 10 or 20) and then adjust if needed. If you have time, run a small loop to test several values and observe the coherence scores:

```python
# Optional: find optimal number of topics by testing different values
for k in [5, 10, 15, 20]:
    lda_k = gensim.models.LdaModel(corpus=corpus_bow, id2word=id2word, num_topics=k, passes=5, random_state=42)
    coherence_k = CoherenceModel(model=lda_k, texts=processed_texts, dictionary=id2word, coherence='c_v').get_coherence()
    print(f"Num Topics = {k}, Coherence = {coherence_k:.4f}")
```

This quick test trains models with fewer passes just to get an idea (for actual best results, more passes might be needed). Choose the `k` that gives a good coherence and meaningful topics for your final model training.

## Step 8: Saving the Model and Dictionary

After investing time in training your LDA model, you'll want to save it so you don't have to retrain every time. Gensim models can be saved to disk, as can the dictionary. This allows you to later load the model and use it to analyze new documents or further refine it.

Let's save our `lda_model` and `id2word` dictionary:

```python
# Save model and dictionary
lda_model.save("lda_topic_model.model")
id2word.save("lda_dictionary.dict")
```

This will create files `lda_topic_model.model` and `lda_dictionary.dict` on disk. Later, you can load them:

```python
# To load the saved model and dictionary in the future:
from gensim.models import LdaModel
lda_model = LdaModel.load("lda_topic_model.model")
id2word = corpora.Dictionary.load("lda_dictionary.dict")
```

Now you have a persistent model! You can also save the corpus if needed (e.g., using `gensim.corpora.MmCorpus`), but since we can always re-create the corpus from texts and dictionary, it's usually not necessary.

**Note:** If you plan to use the model in a different environment (e.g., in a Streamlit app), make sure to copy these files to that environment. The dictionary is needed to convert new incoming text to BoW using the same mapping as the training data.

## Optional: Visualize Topics with pyLDAvis

Interpreting topics from raw lists of words can be tricky. **pyLDAvis** is a popular tool to visualize LDA topics. It provides an interactive HTML interface where:

* Topics are shown as circles on a 2D plane (via multidimensional scaling). The size of the circle indicates the prevalence of the topic in the corpus.
* The distance between circles indicates how different the topics are (far apart = more different).
* On the right side, the top terms for a selected topic are listed, and you can adjust a slider to see more or less frequent terms.

To use pyLDAvis in a Jupyter notebook:

```python
import pyLDAvis.gensim

pyLDAvis.enable_notebook()  # for Jupyter notebooks
vis = pyLDAvis.gensim.prepare(lda_model, corpus_bow, id2word)
vis
```

This should display an interactive visualization within the notebook (you may need to scroll or adjust the cell height). Each bubble represents a topic; larger bubbles = more documents in that topic. Ideally, **good topics** are well-separated bubbles of decent size spread across the chart, rather than overlapping in one corner. If many topics overlap or cluster tightly, it may indicate redundant topics or too many topics chosen.

When you hover on a topic bubble, the words on the right update to show the top terms for that topic. This tool is great for **exploring topics** and seeing how they relate. For example, you might notice two topics are very close together and share terms – maybe those could actually be a single topic.

If you're not in a notebook environment, you can still use pyLDAvis by doing:

```python
pyLDAvis.save_html(vis, 'lda_vis.html')
```

This will save the visualization as an HTML file which you can open in a browser.

**Troubleshooting pyLDAvis:** If `pyLDAvis.gensim.prepare` fails, ensure you used the correct corpus and dictionary (BoW corpus, not TF-IDF). Also, certain versions might require `pyLDAvis.gensim_models` instead of `pyLDAvis.gensim` (for newer Gensim versions). If you get an import error, try:

```python
import pyLDAvis.gensim_models as gensimvis
vis = gensimvis.prepare(lda_model, corpus_bow, id2word)
```

Finally, in Jupyter, if nothing shows up, make sure you called `pyLDAvis.enable_notebook()` **before** `prepare`, and trust the notebook if needed (for security, some Jupyter environments need you to "trust" the output because it's HTML/JS).

## Optional: Build a Simple Dashboard with Streamlit

As an extension, you can create an interactive web application to showcase your topic model. Using **Streamlit**, we can create a simple interface where a user can enter text and the app will output the most likely topic(s) for that text, using our trained LDA model. This is a great way to turn your analysis into a usable tool.

**Setting up Streamlit:** Make sure you've installed Streamlit (`pip install streamlit`). Create a new Python script, say `app.py`, for the dashboard. You will load the saved LDA model and dictionary, and then set up Streamlit widgets.

Below is a basic example of what the Streamlit app could look like:

```python
# app.py
import streamlit as st
import gensim
import gensim.corpora as corpora

# Load the saved LDA model and dictionary
lda_model = gensim.models.LdaModel.load("lda_topic_model.model")
id2word = corpora.Dictionary.load("lda_dictionary.dict")

# Function to preprocess new text (should be similar to the one used during training)
import re, spacy
nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words('english'))
def preprocess_new_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    doc = nlp(text)
    tokens = [token.lemma_.lower() for token in doc 
              if token.is_alpha and not token.is_stop and len(token) > 2]
    return tokens

# Streamlit UI
st.title("LDA Topic Modeling Demo")
st.write("Enter some text and find out the most similar topic from our LDA model!")

user_input = st.text_area("Enter text here:")
if st.button("Predict Topic"):
    if user_input.strip() == "":
        st.write("Please enter some text to analyze.")
    else:
        # Preprocess the input
        tokens = preprocess_new_text(user_input)
        bow = id2word.doc2bow(tokens)
        topic_probs = lda_model.get_document_topics(bow)
        if topic_probs:
            # Get the top topic
            top_topic, top_prob = max(topic_probs, key=lambda x: x[1])
            st.write(f"**Dominant Topic:** {top_topic} (Probability {top_prob:.2f})")
            # Optionally, display the top words of that topic
            st.write("**Topic Keywords:**")
            topic_words = lda_model.show_topic(top_topic, topn=5)
            st.write(", ".join([w for w, p in topic_words]))
        else:
            st.write("No topics found (input may be too empty or all stopwords).")
```

A few notes on the above Streamlit code:

* We load the same model and dictionary we saved earlier.
* We re-use a similar preprocessing function for new text to ensure it matches training conditions (important!).
* The app provides a text area for input and a button to trigger prediction.
* We then compute the BoW vector for the input text (`id2word.doc2bow`) and get the topic distribution with `lda_model.get_document_topics`.
* We output the top topic number and its probability, and also list a few representative keywords for that topic (using `lda_model.show_topic`).

To run the app, use the command: `streamlit run app.py`. This will open a local web browser showing your app. Enter some text (maybe a paragraph or a few sentences) and click the button – it should display which topic the text is most likely related to.

**Example:** If you input a text about a sports game, the app might show "Dominant Topic: 7 (Prob 0.85)" and keywords like "team, game, season, coach, win", indicating the text is about the sports topic.

**Common issues with Streamlit:**

* Make sure to run the Streamlit app in the same directory where your model files are, or provide correct paths.
* The app will load the model fresh on each run; for large models, this can take a bit of time at startup.
* Ensure all dependencies (spaCy model, NLTK stopwords, etc.) are available in the environment where you run Streamlit. If not, you'll need to run the download commands in that environment as well.
* If the model doesn't predict well for single short texts, remember LDA was trained on longer documents. The results on very short input may be less accurate. You can still demonstrate the concept.

## Conclusion and Next Steps

Congratulations on building a complete topic modeling pipeline! We started from a raw text corpus and ended up with an LDA model that can identify latent topics and even a simple interactive app to showcase it. Through this project, you learned how to preprocess text data and handle common NLP tasks like tokenization, stopword removal, and lemmatization. You also trained an unsupervised machine learning model (LDA) and evaluated its performance using coherence scores.

**Next steps and enhancements:**

* **Refine the model:** Consider improving preprocessing (e.g., handling bigrams/trigrams – phrases like "machine\_learning" – as single tokens, or filtering by part-of-speech to remove verbs if not needed). Better preprocessing can yield clearer topics.
* **Hyperparameter tuning:** Try adjusting LDA parameters (num\_topics, passes, alpha, etc.) to see their effect on coherence and topic clarity. This is often a trial-and-error process.
* **Use a different dataset:** The same pipeline can be applied to any large collection of text. For instance, try a dataset of news articles, research paper abstracts, or customer reviews.
* **Interactive visualization:** We used pyLDAvis for a static visualization. You could integrate that into the Streamlit app using components, or use Plotly to create custom visualizations of topic-word distributions.
* **Topic labeling:** In a real application, you might want to assign human-readable labels to each topic (after inspecting the keywords). These labels can be used in the app instead of just topic numbers.
* **Further analysis:** Explore which words are most unique to each topic, find example documents heavily associated with each topic (for validation), or see how topics correlate with any known metadata (if available, e.g., maybe in 20 Newsgroups the topics might align with the original newsgroup categories).

By completing this project, you have a solid foundation in topic modeling and practical experience with popular NLP libraries. Have fun experimenting with different text corpora and uncovering the hidden themes within! Good luck, and happy coding!

**References:**

* LDA and Topic Modeling overview
* 20 Newsgroups dataset description
* Required Python libraries for topic modeling (NLTK, spaCy, Gensim, etc.)
* NLTK stopwords download example
* Gensim dictionary and corpus creation
* Explanation of LDA hyperparameters (alpha, beta, passes, etc.)
* Example of interpreting LDA topic output
* Evaluating topic models with coherence and perplexity
* Tuning the number of topics for LDA
* pyLDAvis topic visualization interpretation
