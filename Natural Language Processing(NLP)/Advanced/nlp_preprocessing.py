# A workflow:
# 1) Turn raw text into numeric features (Bag-of-Words)
# 2) Pick the top features with a simple statistical test
# 3) Measure similarity between two documents

# --- Imports ---
# CountVectorizer: builds vocabulary and counts word occurrences
from sklearn.feature_extraction.text import CountVectorizer
# SelectKBest + chi2: selects top k features most related to labels
from sklearn.feature_selection import SelectKBest, chi2
# norm: computes vector length for cosine similarity
from numpy.linalg import norm
import numpy as np
import sys
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')

# --- 1) Sample Corpus ---
# Our "documents" are just short strings of text.
# Imagine each sentence is like a mini-article.
docs = [
    "Cats are great pets",
    "Dogs are great too",
    "I love my pet cat"
]

# --- 2) Bag-of-Words Vectorization ---
# The CountVectorizer will:
#  - lowercase text
#  - split on whitespace/punctuation to find words (tokens)
#  - build a vocabulary of unique tokens across all docs
#  - count how often each token appears in each document
vectorizer = CountVectorizer()

# fit_transform:
#  - fit(): learn the vocabulary from docs
#  - transform(): convert docs to a sparse count matrix
X_counts = vectorizer.fit_transform(docs)
# X_counts is a 3×V matrix, where V = number of unique words

# Show the results
print("Vocabulary (index → word):")
for idx, word in enumerate(vectorizer.get_feature_names_out()):
    print(f"  {idx:2d}: {word}")
print("\nCount matrix (rows=docs, cols=vocab):")
print(X_counts.toarray())
# e.g. entry [0,3] is how many times the 4th vocab word appears in doc0

# --- 3) Feature Selection ---
# We’ll pretend docs[0] & docs[1] are class 0, docs[2] is class 1
y = np.array([0, 0, 1])

# SelectKBest with chi² statistic:
#  - chi2: measures dependence between each feature and the class label
#  - k=4: pick the four most "informative" words
selector = SelectKBest(score_func=chi2, k=4)

# fit_transform: fit selector on (X_counts, y) and return reduced matrix
X_selected = selector.fit_transform(X_counts, y)

# Find which vocabulary indices were kept
selected_indices = selector.get_support(indices=True)
selected_words = vectorizer.get_feature_names_out()[selected_indices]
print("\nTop 4 features by chi² test (word indices):", selected_indices)
print("Corresponding words:", selected_words)
print("Reduced feature matrix:")
print(X_selected.toarray())

# --- 4) Document Similarity (Cosine) ---
# We’ll compare doc0 vs doc2 using the selected features
v0 = X_selected.toarray()[0]  # feature vector for doc0
v2 = X_selected.toarray()[2]  # feature vector for doc2

# Cosine similarity formula:
#   cos_sim = (v0 · v2) / (||v0|| * ||v2||)
# where "·" is dot product, ||v|| is vector length (Euclidean norm)
dot = np.dot(v0, v2)
len0 = norm(v0)
len2 = norm(v2)
cos_sim = dot / (len0 * len2) if len0 and len2 else 0.0

print(f"\nCosine similarity between doc0 and doc2: {cos_sim:.2f}")
# Value between 0 (no overlap) and 1 (identical feature pattern)
