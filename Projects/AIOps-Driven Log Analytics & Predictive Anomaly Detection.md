# AIOps-Driven Log Analytics & Predictive Anomaly Detection

**AIOps-Driven Log Analytics & Predictive Anomaly Detection** is an end-to-end project that uses Artificial Intelligence for IT Operations (AIOps) to analyze system logs (from Linux servers, Kubernetes clusters, Apache web servers, etc.), detect anomalous patterns, predict future faults, and optionally assist in root cause analysis. The project is designed for Master/PhD-level students but remains beginner-friendly with detailed guidance and code snippets.

## Introduction & Objective

Logs are continuous records of events and states in software systems, used by engineers to monitor system health and debug issues. The objective of this project is to **automate log analysis using AI/ML techniques** to identify unusual behaviors (anomalies) and predict potential failures **before** they impact operations. Traditional monitoring with static thresholds can miss complex issues or generate false alarms. In contrast, an AIOps approach leverages machine learning to learn normal patterns from historical log data and flag deviations in real-time. By modeling system logs as sequences of events (similar to natural language), we can detect anomalies when the observed log sequence **deviates from learned normal patterns**. This proactive anomaly detection helps in early fault detection and can trigger alerts or remediation steps before a minor glitch escalates into a major outage. Optionally, the system can assist in summarizing root causes by highlighting the log messages or patterns most indicative of the anomaly (for example, by constructing workflow traces leading up to the anomaly).

**Key goals of the project:**

* Ingest real or simulated logs from various sources (OS logs, application logs, container orchestration logs, etc.).
* Parse and normalize the log data into a structured form (timestamp, severity level, component, message, etc.).
* Extract meaningful features from logs (e.g., event frequency vectors, log message patterns, word embeddings, time-series features).
* Apply anomaly detection algorithms:

  * *Statistical outlier detection* (e.g., Isolation Forest, Local Outlier Factor) on log-derived feature vectors.
  * *Sequence-based models* (e.g., LSTM neural networks) on sequences of log events for detecting temporal anomalies.
* Train models on historical (mostly normal) log data, evaluate their performance, and determine appropriate thresholds for raising anomaly alerts.
* Provide a mechanism to visualize results: either via console output or an interactive dashboard (Streamlit) showing anomaly timelines, error type breakdowns, and model confidence levels.
* Ensure the entire pipeline is **reproducible and extensible**: including all necessary Python libraries, a clear project structure with helper scripts, and instructions to run each component.
* (Optional) Discuss how to integrate this log anomaly detection system into a production environment (using log collectors like Fluentd and containerization with Docker for deployment).

## Datasets: Open Log Sources

To build and validate the system, you will need log data. There are several publicly available large log datasets commonly used in research on log analytics and anomaly detection:

* **BGL (Blue Gene/L)** – Logs from the Blue Gene/L supercomputer (IBM). This dataset contains \~4.7 million log lines collected over \~214 days, with labeled anomalies (anomalous events are marked). BGL is a classic benchmark for anomaly detection in HPC system logs.
* **HDFS** – Hadoop Distributed File System logs. Loghub provides multiple versions; e.g., HDFS\_v1 contains \~11 million lines over 38.7 hours with labeled anomalies. This dataset originates from a large cluster where certain sequences of log messages correspond to faults.
* **Thunderbird** – Logs from a supercomputer system (Thunderbird at Sandia National Labs), \~211 million lines over 244 days. This is a very large dataset, also used in anomaly detection research.
* **OpenStack** – Logs from OpenStack cloud infrastructure software, \~207k lines, with labeled anomaly instances (e.g., error events in the cloud control components).
* **And Others** – **Loghub** is a collection of system log datasets including **Hadoop** MapReduce logs, **Spark** logs, **Zookeeper** service logs, **Linux** system logs, **Windows Event Log**, **Apache** HTTP server logs, **OpenSSH** logs, etc. These can be downloaded for experimentation. Many are partially labeled (anomalies marked) which is useful for evaluation.

To get these datasets, refer to the Loghub repository for direct download links or use mirrors on Kaggle (for example, Kaggle hosts the BGL logs and HDFS logs). If downloading large real logs is not feasible, you can **simulate log data** for this project: e.g., write a script to generate log lines with known patterns and inject some outliers (unusual messages or error bursts) to test the pipeline.

## Project Setup and Requirements

**Prerequisites:** Ensure you have **Python 3.8+** installed. We recommend setting up a virtual environment (venv or Conda) for the project. All necessary Python libraries can be installed via pip. Key dependencies include:

* **pandas** (data manipulation),
* **numpy** (numerical computations),
* **scikit-learn** (machine learning algorithms like IsolationForest, LOF),
* **nltk** or **spaCy** (natural language processing for log message tokenization or cleaning),
* **re** (built-in regex library for parsing),
* **matplotlib** and **seaborn** (visualizations),
* **tensorflow** (for LSTM model; alternatively you could use PyTorch – here we use Keras/TensorFlow for sequence modeling),
* **streamlit** (for the optional dashboard UI).

You can install the required libraries using a requirements file or with a single pip command. For example:

```bash
pip install pandas numpy scikit-learn nltk spacy matplotlib seaborn tensorflow streamlit
```

*(If using spaCy, you may need to download an English model: `python -m spacy download en_core_web_sm`.)*

After installing, you can download or prepare your log data as described in the **Datasets** section.

## Project Structure

The repository is organized to separate data, code, models, and outputs for clarity. A suggested structure is:

```
AIOps-LogAnalytics/
├── data/
│   ├── raw_logs/              # Raw log files (e.g., .log or .txt files)
│   ├── parsed_logs.csv        # Structured log data after preprocessing (CSV or parquet)
│   └── datasets/              # (Optional) large external datasets or links
├── src/
│   ├── preprocess.py          # Script for parsing and normalizing raw logs
│   ├── feature_extraction.py  # Script for extracting features from parsed logs
│   ├── train_models.py        # Script to train anomaly detection models (IsolationForest, LSTM, etc.)
│   ├── detect_anomalies.py    # Script to use trained models to find anomalies in new logs
│   ├── utils/                 # Helper functions (e.g., for loading data, common routines)
│   └── models/                # Saved model files (e.g., .pkl for IF model, .h5 for Keras LSTM)
├── dashboard/
│   └── app.py                 # Streamlit app for interactive visualization (optional)
├── notebooks/                 # Jupyter notebooks (for exploration or prototyping, optional)
└── README.md                  # Documentation (you are reading this)
```

**Configuration:** You might include a config file (YAML/JSON) to set parameters (like log format, model hyperparameters, etc.), or simply adjust those in the scripts.

Each script in `src/` is intended to be run as needed:

* **`preprocess.py`**: reads raw log files, parses and cleans them, and outputs a structured dataset.
* **`feature_extraction.py`**: transforms parsed log data into feature vectors or sequences for modeling.
* **`train_models.py`**: trains one or more anomaly detection models using the features.
* **`detect_anomalies.py`**: applies the trained model to log data (e.g., new logs or a test split) to identify anomalies and outputs the results.
* **`dashboard/app.py`**: launches the Streamlit web application for visualization.

## Getting Started: Usage Workflow

You can reproduce the end-to-end pipeline with the following steps:

1. **Obtain Log Data**: Place your log file(s) in `data/raw_logs/` (or use a path to a sample dataset). For example, `system.log` containing Linux syslog entries or a combined log file from a cluster.
2. **Preprocess Logs**: Run the preprocessing step to parse raw logs into a structured format. For instance:

   ```bash
   python src/preprocess.py --input data/raw_logs/system.log --output data/parsed_logs.csv
   ```

   This will generate a CSV (or JSON) with columns like timestamp, level, component, message, etc., and a normalized message template.
3. **Extract Features**: Next, generate numerical features from the parsed logs. If `preprocess.py` already includes feature extraction, this step may be combined. Otherwise, run:

   ```bash
   python src/feature_extraction.py --input data/parsed_logs.csv --output data/features.csv
   ```

   which produces a feature matrix for modeling (e.g., TF-IDF vectors, counts, or sequence data for LSTM).
4. **Train Models**: Train the anomaly detection model(s) on historical log data (ideally on data mostly containing "normal" operation). For example:

   ```bash
   python src/train_models.py --features data/features.csv --model_out src/models/
   ```

   This might train an Isolation Forest and an LSTM model, saving them to files for reuse.
5. **Detect Anomalies**: Use the trained model to detect anomalies on new or test log data. For example:

   ```bash
   python src/detect_anomalies.py --features data/features_new.csv --model src/models/isolation_forest.pkl
   ```

   This script would output the anomalies found (e.g., print anomalous log lines, or save an `anomalies.csv` with timestamps and anomaly scores).
6. **View Results**: Anomalies can be reviewed in the console output or through the dashboard. To launch the Streamlit dashboard (if implemented), run:

   ```bash
   streamlit run dashboard/app.py
   ```

   Open the provided localhost URL in a browser to interactively visualize the anomaly timeline, see charts of error types, and drill down into specific anomalies.

Each step is described in detail in the following sections, with code snippets and explanations to guide you through implementation.

## Log Preprocessing

Real-world logs are semi-structured text: they typically include a timestamp, a severity level (INFO, WARNING, ERROR, etc.), the source or component, and a message. The first step is to **parse** these raw log lines into a structured form.

**Example log entry (Linux syslog):**

```
Jan 10 15:45:12 server1 sshd[12345]: Failed password for invalid user admin from 192.168.1.100 port 22
```

Here we have a timestamp (`Jan 10 15:45:12` – which implies a date and time in year 2023 or so, not fully given), a host (`server1`), a process and PID (`sshd[12345]`), and a message (`Failed password for invalid user admin from 192.168.1.100 port 22`). Logs from other systems (e.g., Kubernetes) might be JSON objects or a different text format, but the approach is similar: identify key fields and separate them.

**Parsing log lines:** We can use Python's `re` (regex) or simple string splitting for known formats. For flexible parsing, regex with named capture groups is effective. For example, for a log format like "`<timestamp> <host> <proc>[<pid>]: <message>`":

```python
import re
line = "Jan 10 15:45:12 server1 sshd[12345]: Failed password for invalid user admin from 192.168.1.100 port 22"
pattern = r'^(?P<timestamp>\w+ +\d+ +\d+:\d+:\d+) (?P<host>\S+) (?P<proc>\w+)\[(?P<pid>\d+)\]: (?P<message>.*)$'
match = re.match(pattern, line)
if match:
    ts_str = match.group("timestamp")   # e.g., "Jan 10 15:45:12"
    host = match.group("host")         # "server1"
    proc = match.group("proc")         # "sshd"
    pid = match.group("pid")           # "12345"
    message = match.group("message")   # "Failed password for invalid user admin from 192.168.1.100 port 22"
```

Each log source may require a custom regex. The above is just an example for syslog-like entries. For structured logs (JSON), you could simply parse the JSON.

**Timestamp parsing:** After extracting the timestamp string, convert it to a standard datetime. Python's `datetime` or `pandas.to_datetime` can parse many formats. In our example, the timestamp lacks year/timezone, but context might give year. We could add year manually or parse with a known format string:

```python
from datetime import datetime
# Assume year = 2025 for this example, since syslog often omits year
ts = datetime.strptime("2025 " + ts_str, "%Y %b %d %H:%M:%S")
```

Storing timestamps as Python datetime objects or ISO 8601 strings will help sort events chronologically and resample time-series if needed.

**Normalization of log messages:** Log messages often contain variable data (IP addresses, user IDs, error codes, memory addresses, etc.) that are not useful for pattern learning. We **normalize** these to placeholders so that common patterns can be recognized. Basic normalization can be done with regex substitutions:

```python
msg = message.lower()  # lowercase for consistency
# Replace numbers (e.g., port numbers, PIDs) with a generic token
msg = re.sub(r'\d+', '<NUM>', msg)
# Replace IP addresses with token
msg = re.sub(r'\d+\.\d+\.\d+\.\d+', '<IP>', msg)
# Replace hex values (e.g., memory addresses, hashes)
msg = re.sub(r'0x[0-9A-Fa-f]+', '<HEX>', msg)
# Optionally, replace user/domain names, file paths, etc., with tokens
# e.g., file paths: re.sub(r'/[^ ]+/', '/<PATH>/', msg)
normalized_message = msg
```

After normalization, our example message `"Failed password for invalid user admin from 192.168.1.100 port 22"` becomes something like `"failed password for invalid user <USER> from <IP> port <NUM>"` (if we also replaced the username "admin" with `<USER>` via another regex). This normalized message acts as a **template** for this type of log event.

**Tokenization (optional):** For some feature extraction methods (like bag-of-words), you might further split the normalized message into tokens (words). Using `nltk`:

```python
import nltk
nltk.download('punkt')
tokens = nltk.word_tokenize(normalized_message)
# e.g., ["failed", "password", "for", "invalid", "user", "<USER>", "from", "<IP>", "port", "<NUM>"]
```

Simple `.split()` by whitespace could also suffice here. We generally do not need full NLP parsing for logs, but removing very common words (stop words like "for", "the", etc.) might help focus on important tokens. This can be done with `nltk.corpus.stopwords` if needed.

**Structured output:** We accumulate parsed and normalized entries into a structured format, e.g., a list of dicts or a pandas DataFrame:

```python
import pandas as pd
logs_structured = []
# (Assume we've looped over lines and have variables: ts, host, proc, pid, message, normalized_message)
logs_structured.append({
    "timestamp": ts,
    "host": host,
    "process": proc,
    "pid": pid,
    "level": None,      # (if log level was present, e.g., "ERROR", parse it similarly)
    "message": message,
    "message_template": normalized_message
})
df = pd.DataFrame(logs_structured)
df = df.sort_values("timestamp")
df.to_csv("data/parsed_logs.csv", index=False)
```

Now we have a CSV (or DataFrame) with columns like `timestamp`, `level`, `process`, etc., and a normalized `message_template`. This is the input for the feature extraction stage.

*Note:* If logs come from different sources (say multiple files or servers), you might want to include a `source` field or merge all logs together and then sort by time. Also, extremely large log files might need streaming processing (processing line by line to avoid high memory usage, and writing out results incrementally).

## Feature Extraction

With structured and normalized logs, the next step is to convert them into numerical features suitable for machine learning models. We describe several feature extraction approaches:

### 1. Event Template Extraction and Counting

An effective way to represent logs is by their **message templates** (the normalized message forms). Each unique `message_template` represents a type of event. For example, `"failed password for invalid user <USER> from <IP> port <NUM>"` is one template; `"connection established to <IP> on port <NUM>"` could be another.

**Template dictionary:** We can enumerate unique templates from the normalized messages:

```python
templates = df["message_template"].unique()
template_to_id = {tpl: idx for idx, tpl in enumerate(templates)}
```

Now each log line can be mapped to a template ID.

**Frequency vectors (bag-of-events):** One way to characterize a period of logs is by the frequency of each event type in that period. For example, we can divide the log timeline into fixed windows (say 5 minutes each) or consider each **session** (if logs have session IDs or transaction IDs) as a unit, then count how many times each template occurs in that window/session. This yields a frequency vector of dimension = number of unique templates.

For instance, if we have 100 distinct templates overall, each time window can be represented as a 100-dimension vector `[count_tpl0, count_tpl1, ..., count_tpl99]`. An anomaly might manifest as an unusual combination of event counts (e.g., a spike in "error" events or a missing heartbeat message).

To implement this:

```python
# Example: aggregate events per hour
df["hour"] = df["timestamp"].dt.floor("H")
hour_groups = df.groupby("hour")["message_template"].apply(list)
# hour_groups is a Series: index=hour, value=list of templates in that hour
feature_vectors = []
for hour, templates_list in hour_groups.iteritems():
    counts = [0] * len(template_to_id)
    for tpl in templates_list:
        counts[ template_to_id[tpl] ] += 1
    feature_vectors.append([hour] + counts)
# feature_vectors is a list of [time, count0, count1, ..., countN]
features_df = pd.DataFrame(feature_vectors, columns=["time"] + list(template_to_id.keys()))
```

We would then use `features_df` for anomaly detection (each row is a data point for that hour). Instead of hour, you could use a sliding window or other interval depending on the use-case granularity.

**Event sequences:** Another approach (particularly for sequence modeling) is to consider the sequence of templates as the data. For example, the series of template IDs in chronological order forms a sequence `[t5, t5, t2, t9, ...]`. Rather than a fixed vector, we will feed this sequence (or subsequences of a fixed length) into a sequence model (LSTM) to learn patterns. We will discuss this in the LSTM section.

### 2. Bag-of-Words or TF-IDF on Log Messages

If treating each log line independently for anomaly detection, we can use a natural language processing approach: represent each log message (or the normalized template) as a vector of word counts. This is similar to text classification feature extraction:

* **Count Vectorizer:** maps each unique token (word) to a dimension in a vector, and the value is the count of that token in the message. This can yield very high-dimensional sparse vectors (size = vocabulary of all words in logs).
* **TF-IDF Vectorizer:** similar to count but weighs tokens by *term frequency-inverse document frequency*, which downweights very common words and upweights words that are rare in the corpus (potentially more informative for anomalies).

Using scikit-learn:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
corpus = df["message_template"].astype(str).values  # all normalized log messages
vectorizer = TfidfVectorizer(max_features=1000)  # limit to top 1000 words to keep things manageable
X = vectorizer.fit_transform(corpus)
```

Here `X` is a sparse matrix of shape (num\_logs, 1000). Each row corresponds to one log message, and each column to a token (word or placeholder) that appears in the logs. The values are TF-IDF weights. We could also use `CountVectorizer` similarly. These vectors can be used with algorithms like Isolation Forest or LOF to detect outlier log lines (messages that have an unusual combination of words).

**Note:** If logs are extremely large, consider sampling or focusing on certain types (e.g., only ERROR-level logs for content analysis). Also, TF-IDF across millions of lines can be heavy; sometimes simpler feature extraction or pre-filtering (like template extraction) is preferred in research.

### 3. Word/Semantic Embeddings

A more advanced approach is to use word embedding techniques to capture semantic meaning of log messages:

* **Word2Vec / GloVe:** You can train a Word2Vec model on the log corpus to get vector representations of each token such that similar tokens (in context) have vectors close in space. For example, `"failed"` might be close to `"error"` in embedding space.
* **Message embedding:** You could sum or average word embeddings for all words in a message to get a single vector representing the message. Or use a **Transformer** or other language model (though logs are quite different from natural language, specialized models might be needed).
* **Pre-trained embeddings:** Not very common for logs, but if logs contain common English words, you could leverage pre-trained embeddings.

For simplicity, if we want to incorporate some semantic notion, we might do:

```python
# Using gensim for Word2Vec (assuming messages tokenized)
from gensim.models import Word2Vec
tokens_list = [msg.split() for msg in df["message_template"]]  # tokenized templates
w2v = Word2Vec(sentences=tokens_list, vector_size=50, min_count=1, workers=4)
# Now get message vector by averaging word vectors:
msg_vectors = []
for tokens in tokens_list:
    vec = sum(w2v.wv[t] for t in tokens) / len(tokens)
    msg_vectors.append(vec)
X_semantic = np.vstack(msg_vectors)
```

`X_semantic` would be an array (num\_logs, 50) if vector\_size=50. These can be input to anomaly detection algorithms as well.

However, training embeddings might be overkill for our project scope. TF-IDF is often sufficient to represent log messages in high-dimensional space for anomaly detection.

### 4. Time-Series Features

Apart from content of logs, anomalies often are reflected in **temporal patterns**:

* Sudden surge or drop in the volume of certain log events.
* Change in periodicity (e.g., a heartbeat message that normally appears every minute is missing or delayed).
* Correlation changes (events that usually occur together stop occurring together).

To capture some of this, you can craft time-series features:

* **Event Rate:** number of log lines per minute (or per hour). A significant deviation in log volume could indicate an issue (e.g., error storm or system hang resulting in no logs).
* **Inter-arrival times:** calculate the time difference between consecutive occurrences of a particular event or between any log lines. Unusually long or short gaps might be anomalies.
* **Moving averages:** compute rolling statistics on event counts or metrics extracted from log messages (if any).
* **Time since last error:** a feature that resets to 0 when an error occurs and counts upward otherwise – could indicate how frequently errors are happening.

For example, we could add a feature to our earlier frequency vector for each window: the total log count in that window (which is just sum of all template counts for that window). Or a ratio of error logs to total logs in the window.

Another example: if analyzing each log line independently, you might attach as a feature the time difference from the previous log line (or previous log of same type).

For our project, incorporating time directly into the model might be complex, so a simpler method is to use the window-based approach (which inherently captures counts per time window). Sequence models will naturally see time order, though not absolute time gaps unless we include them as input.

### Summary of Chosen Approach

For the sake of clarity, we'll use the following in the implementation:

* **Isolation Forest/LOF approach:** Represent each log line by a TF-IDF vector of its message (or potentially a smaller set of features like \[level, component, some keywords flags]). This will catch *content* anomalies (a log that looks very different from others).
* **LSTM approach:** Represent the sequence of log templates (or event types) and train an LSTM to learn the normal sequence behavior. This will catch *sequence* anomalies (events occurring out of order or an unexpected event appearing).

By covering both, we demonstrate two complementary techniques.

## Anomaly Detection Techniques

Now we delve into the core: using the features to detect anomalies. We will cover two main categories of anomaly detection algorithms:

### Statistical Outlier Detection (Isolation Forest, LOF, etc.)

**Isolation Forest:** This is an algorithm that detects anomalies by randomly partitioning the data. It builds an ensemble of binary trees (randomly selecting features and split values) to isolate points. Anomalies, which are rare and different, tend to be isolated in fewer splits (shorter path in the tree) than normal points. The Isolation Forest returns an anomaly score for each point; we can set a threshold or use its built-in prediction for anomalies.

**Local Outlier Factor (LOF):** LOF is a density-based detector. It measures how isolated a point is with respect to its neighbors. Essentially, it computes the local density of points around each sample and compares it to the density around its neighbors. An anomaly will have a substantially lower density (or higher distance from neighbors) compared to the local average.

We'll also mention One-Class SVM or PCA, but focus on Isolation Forest and LOF as examples.

Using scikit-learn, assuming `X` is our feature matrix:

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# Isolation Forest training
iso_model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
iso_model.fit(X_train)  # if unsupervised, X_train could be all data or known normal subset

# Predict anomalies on X_test (could be same as train if just detecting in unsupervised fashion)
iso_preds = iso_model.predict(X_test)
# iso_preds will be 1 for normal points, -1 for anomalies
anomaly_indices = (iso_preds == -1)

# Example: print out anomalies
print("Detected anomalies (Isolation Forest):")
print(df_test.iloc[anomaly_indices])  # assuming df_test aligns with X_test
```

If we don't have a separate train/test (common in unsupervised), you might fit on the entire dataset and use `decision_function` or `score_samples` to get anomaly scores:

```python
scores = iso_model.decision_function(X)  # higher => less anomalous in sklearn's IF
threshold = np.percentile(scores, 1)  # mark top 1% as anomalies
anomalies = np.where(scores < threshold)[0]
```

The `contamination` parameter in IsolationForest helps to set an expected percentage of anomalies, so in the above `contamination=0.01` means it will internally set a threshold so that \~1% of data is flagged.

For LOF (which is unsupervised by nature and non-deterministic for new points):

```python
lof_model = LocalOutlierFactor(n_neighbors=20, contamination=0.01)
lof_preds = lof_model.fit_predict(X)  # directly fits and predicts on X
# lof_preds similar to IF: 1 for normal, -1 for anomaly
print("LOF found {} anomalies".format((lof_preds == -1).sum()))
```

LOF does not easily allow separate training and prediction on new data (it's meant for batch detection), but scikit-learn's LOF can be used on the whole dataset or in a sliding fashion.

**Choosing and tuning these models:**

* If your features are on very different scales, apply normalization (e.g., `StandardScaler`) so no one feature dominates distance calculations.
* `n_neighbors` in LOF should be set considering data size and expected neighborhood size for normal patterns.
* `contamination` in both can be adjusted if you have an idea of the anomaly rate, or leave it and manually decide threshold from scores.

These methods are **unsupervised**, meaning they don't require labeled anomalies for training. However, if a labeled validation set is available, you can choose the threshold that gives best precision/recall.

### Sequence-Based Anomaly Detection (LSTM Neural Network)

Statistical methods look at each data point (or fixed-size window) independently. In contrast, sequence-based models consider the **order** of events. An LSTM (Long Short-Term Memory) is a type of recurrent neural network adept at learning temporal patterns. We will use an LSTM to model the normal sequence of log events, and then detect when a sequence deviates abnormally.

**Approach (DeepLog-inspired):** We treat the sequence of log templates like a sentence. The LSTM is trained on sequences of events from normal operation logs, so it learns to predict what event is likely to come next given the previous events. When an event occurs that the LSTM considers highly unlikely (not one of the expected next events), we flag it as an anomaly. This captures logical errors (e.g., an "OK" message followed by an "ERROR" that never happens in normal runs).

**Preparing sequence data:** Take the list of template IDs from the parsed log (sorted by time). We will create training samples by sliding a window over this sequence:

* Choose a window length `L` (e.g., 10). The previous L events will be used to predict the next event.
* For each position i in the sequence where i+L < len(sequence), take sequence\[i : i+L] as features and sequence\[i+L] as the target (next event).
* This gives many (feature\_sequence, next\_event) pairs for training.

Example:

```
Templates sequence: [A, A, B, C, A, ...] (where A, B, C are template IDs or tokens)
Window L=3:
Training samples:
  X=[A, A, B] -> y=C
  X=[A, B, C] -> y=A
  X=[B, C, A] -> y= ... and so on.
```

We might need to map template IDs to integers (if not already numeric) and one-hot encode or use an embedding.

**Building the LSTM model:** We'll use TensorFlow Keras for simplicity:

```python
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Assume we have sequences array X_seq of shape (num_samples, L) and next_events array y_seq of shape (num_samples,)
vocab_size = len(template_to_id)  # number of unique templates (event types)
seq_length = L  # the length of sequence feeding into LSTM

model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=64, input_length=seq_length))
model.add(LSTM(128))
model.add(Dense(vocab_size, activation='softmax'))  # output layer predicts probability of each next event
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model (on normal data sequences)
model.fit(X_seq, y_seq, epochs=5, batch_size=64, validation_split=0.1)
```

This model learns to predict the next log event given the previous L events. After training, we use it for anomaly detection:

* For each new event in a live stream, look at the last L events that occurred before it. Use the model to predict the probability distribution of the next event.
* Check the probability assigned to the actual next event (the one that occurred). If that probability is very low (or the event is not in the top-k likely predictions), then this event is anomalous because the model did not expect it.
* For example, we can say if `actual_event` is not in the top 5 predictions of the model, flag it as anomaly (this is a heuristic from the DeepLog paper).

In code, after training:

```python
# Assume we have a new sequence (from streaming logs or test data) in sequence_test
sequence_test = [template_to_id[tpl] for tpl in new_log_templates]  # map to IDs
anomalies = []
for i in range(len(sequence_test) - seq_length):
    seq_input = np.array(sequence_test[i : i+seq_length])[None, :]  # shape (1, L)
    pred_probs = model.predict(seq_input)[0]  # probability distribution over next event
    actual_next = sequence_test[i+seq_length]
    top5 = pred_probs.argsort()[-5:]  # indices of top 5 probable next events
    if actual_next not in top5:
        # the actual event was not predicted confidently by the model -> anomaly
        anomalies.append((i+seq_length, actual_next))
```

We would collect anomalies as indices (with actual event) or the event data (like timestamp) for reporting.

**Alternative LSTM approach:** Instead of next-event prediction, one can train an **autoencoder LSTM** that tries to reconstruct a window of sequence or the next few events, and use reconstruction error as anomaly score. Or train a sequence-to-sequence model. These can detect anomalies by high reconstruction error. For simplicity, the next-event method is easier to implement and understand.

**Advantages of LSTM approach:**

* It captures temporal context. Some events are only abnormal in certain contexts (e.g., an "error" log might be normal if it’s followed by a recovery, but the same "error" appearing without a recovery or in a different state might indicate a real problem).
* Can potentially predict upcoming faults: If the model is extended to predict not just the next event but also whether a sequence of events is heading towards a failure, it can give early warning. In fact, LSTMs have been used in predictive maintenance to forecast equipment failures from time series. In our context, an observed unusual sequence could be a precursor to a fault, so detecting it is akin to predicting a fault before it fully manifests.

**Challenges:** LSTMs require more data and tuning. They need sequences of a fixed length and might not capture very long-term dependencies without careful architecture. Also, training can be slow if the log dataset is huge (consider training on a subset or using fewer epochs as needed).

### Model Training, Evaluation, and Thresholding

After implementing the two types of models above, let's discuss how to train and evaluate them:

**Training Data:** Ideally, we train on log data that represents normal behavior. In practice, we might not be certain what's normal vs anomalous. One approach is to use all data for training in an unsupervised way (the model will still try to separate out anomalies). Another is if a dataset has labels for anomalies, we exclude those from training and use them later for evaluation.

For Isolation Forest/LOF, training is unsupervised (just call `.fit` on feature vectors). For LSTM, we supervise it with the next-event prediction task using presumably mostly normal sequences.

**Evaluation:** If you have ground truth anomaly labels (some datasets like HDFS and BGL label certain log entries or times as anomalies), you can evaluate using metrics:

* **Precision**: how many of the detected anomalies were real anomalies.
* **Recall** (or detection rate): how many of the real anomalies were detected.
* **F1-score**: the harmonic mean of precision and recall, used for overall effectiveness.

If ground truth is unavailable (common in unsupervised tasks), evaluation is trickier. You might:

* Inspect a sample of flagged anomalies manually to see if they look meaningful.
* Set up a simulation (inject anomalies with known properties so you know the answer).
* Rely on domain expertise: e.g., if you know certain error messages should never occur, check if they are detected.

Scikit-learn can compute a classification report if you have `labels`:

```python
from sklearn.metrics import classification_report
print(classification_report(true_labels, iso_preds, target_names=["Normal", "Anomaly"]))
```

. But in unsupervised cases, typically you don't have `true_labels`; you may only have them for a test set.

**Thresholding:** Some models give a continuous **score** for anomaly:

* Isolation Forest: `decision_function(X)` gives a score (higher = more normal). We could choose a threshold on this score.
* LOF: the negative outlier factor (`lof_model.negative_outlier_factor_`) is available after fit (lower values = more outlier).
* LSTM: we can use the probability or reconstruction error as a score.

If we don't use the built-in contamination parameter, we need to set a threshold manually. Common approach:

* Set threshold to achieve a certain expected false positive rate (if you know how many alerts you can tolerate).
* Or find an “elbow” in the score distribution. Plot a histogram of anomaly scores and see where the tail starts.
* Or if labels available, choose threshold that gives best F1.

For example, with Isolation Forest without contamination:

```python
scores = iso_model.score_samples(X_test)  # actually inversely related to anomaly; lower score = more anomaly
threshold = np.percentile(scores, 5)  # mark bottom 5% as anomalies
preds = (scores < threshold).astype(int)  # 1 for anomaly, 0 for normal (or vice versa)
```

You would adjust that 5% up or down.

For LSTM, you might compute the cross-entropy loss for each predicted next event (or use the model’s loss on each sequence) as an anomaly score. Then threshold that (e.g., anything above some loss is anomaly).

**Example threshold selection:** If we know the training data had no anomalies, we can take the max score on training as a threshold, so anything that falls outside what was seen in training is flagged.

**Alerting:** Once thresholds are set, the system can generate an alert (console log, email, etc.) whenever an anomaly is detected in live operation. In a development environment, we might just log it to screen or file. In production, this could integrate with an alerting system (see Deployment section).

### Putting it Together

After training, you should have:

* An Isolation Forest model (saved as `isolation_forest.pkl` for example) that can label new log feature vectors as normal/anomaly.
* An LSTM model (saved as `lstm_model.h5`) that can predict next events. You might not deploy both; maybe choose one approach, but we demonstrate both.

You can then run `detect_anomalies.py` which will load one or both models and apply them:

* It might read a new raw log or a test set, parse & extract features similarly (consistency is key: use the same feature extraction as training).
* For each log or window, get an anomaly score or label from the model.
* Output results. For example, print anomaly events with their timestamp, or mark them in the output CSV.

## Visualization and Dashboard

Understanding anomalies is easier with visual context. We provide two ways to visualize results:

### 1. Terminal/CLI Output

The simplest output is a list of anomalies printed to the console or saved to a file. For example, after detection you might output lines like:

```
[ALERT] Anomaly detected at 2025-07-04 18:45:12 - Template="disk <NUM> I/O error" (IsolationForest score=-0.25)
[ALERT] Anomalous log sequence at 2025-07-04 18:45:15 - Unexpected event "node rebooted" after "disk error" (LSTM confidence 0.01)
```

This gives a quick textual summary. The script can also count anomalies:

```
Total anomalies detected: 5 out of 10,000 log lines.
```

For a more structured view, one can output a CSV of anomalies with columns like timestamp, anomaly\_type, message, score, etc.

### 2. Matplotlib Charts

For offline analysis (in a Jupyter notebook or saving an image), Matplotlib or Seaborn can be used:

* **Anomaly Timeline:** Plot timestamps on the x-axis and an anomaly score on y-axis, and mark points above threshold. For instance, a time series of Isolation Forest anomaly score (where higher could mean more anomalous if we invert the logic). Anomalies might show as spikes.
* **Error Type Distribution:** If anomalies have categories (e.g., by log level or component), a bar chart or pie chart could show which types of issues occurred how often.
* **Model Confidence:** For the LSTM, you could plot the predicted probability for the actual next event over time. Ideally it stays high when the model is confident, and drops sharply for anomalies. This can be visualized to see how early the model starts losing confidence before a failure.

**Example: Plot anomaly scores over time**

```python
import matplotlib.pyplot as plt

times = df_test['timestamp']
scores = iso_model.decision_function(X_test)
plt.figure(figsize=(10,4))
plt.plot(times, scores, label="IsolationForest Score")
plt.axhline(y=threshold, color='r', linestyle='--', label="Anomaly Threshold")
plt.scatter(times[scores < threshold], scores[scores < threshold], color='red', label="Anomalies")
plt.title("Anomaly Scores Over Time")
plt.xlabel("Time")
plt.ylabel("Anomaly Score")
plt.legend()
plt.show()
```

This would display a timeline where anomalies are highlighted.

### 3. Streamlit Dashboard (Optional)

Streamlit allows turning our analysis into an interactive web app easily. The `dashboard/app.py` could do the following:

* Load the results of anomaly detection (or rerun detection on the fly).
* Use Streamlit widgets to allow filtering by time range, log level, or component.
* Visualize anomalies on an interactive time series chart (possibly using Plotly for interactive plots).
* Show a table of anomaly log messages, maybe expandable to see context (the logs before/after an anomaly).
* Display counts of anomaly types, and maybe a gauge for overall anomaly rate.

For example, in `app.py`:

```python
import streamlit as st
import pandas as pd
import plotly.express as px

# Load anomaly data
anomalies = pd.read_csv("data/anomalies.csv")
anomalies['timestamp'] = pd.to_datetime(anomalies['timestamp'])

st.title("Log Anomaly Detection Dashboard")
st.subheader("Anomaly Timeline")
fig = px.scatter(anomalies, x='timestamp', y='score', color='type',
                 title="Anomalies over Time")
st.plotly_chart(fig)

st.subheader("Anomaly Details")
st.dataframe(anomalies[['timestamp','message','score','type']].sort_values('timestamp'))
```

This could produce a scatter plot of anomalies over time (colored by type) and a table of anomalies. One could add drop-downs to filter by anomaly type or date range.

Running `streamlit run dashboard/app.py` will launch this app. This is optional but adds a professional touch for demonstration, allowing users (or professors) to interactively explore the anomalies found by your system.

### Example Visualization

*(Imagine a line chart here highlighting anomaly points, or a screenshot of the Streamlit dashboard with a timeline and table.)*

The visualizations help validate that our system is working as expected. For example, one might observe that anomalies cluster at certain times (maybe correlating with a system crash) or that a particular log message template is frequently flagged – which could direct us to investigate that component.

## Deployment in Production (Optional)

In a real-world scenario, deploying an AIOps-driven log analytics system involves integrating with existing logging infrastructure and ensuring the model runs continuously:

* **Log Ingestion**: Use tools like **Fluentd** or **Filebeat** to collect logs from servers, containers, and applications. These can tail log files or listen to logging streams, then forward logs to a processing pipeline. For example, Fluentd can parse raw logs and output them in JSON to a message queue. In our case, Fluentd could send logs to a Kafka topic or directly to our anomaly detection service.
* **Streaming vs Batch**: In production, you'd likely run the anomaly detection in streaming mode. That is, each new log (or batch of logs) is processed through the model to give near-real-time alerts. Frameworks like Apache Kafka (for log streams) and Spark Streaming or Flink could be used, but for simplicity, a Python service reading from a queue and scoring logs can work.
* **Model Serving**: The trained models can be loaded into a **server application**. For example, a small **FastAPI** or Flask app that receives log events (via HTTP or RPC), transforms them (using the same preprocessing & feature extraction), and outputs anomaly scores or flags. This app could run continuously.
* **Containerization**: Dockerizing the application ensures that the same environment (Python version, libraries, model files) is used everywhere. *Docker* allows us to package the code and model into an image. This makes deployment easier and more consistent across dev/staging/production. We can create a Dockerfile that, for instance, starts from a Python base image, installs the requirements, copies the model and code, and runs the streamlit app or the API service. In production, one might have separate containers: one for the log collector (Fluentd/Logstash), one for the anomaly detection service (our model), and one for a visualization front-end (Grafana, Kibana, or custom UI).
* **Scaling and Performance**: With large log volumes, ensure the model inference is efficient. Isolation Forest predictions are fast; an LSTM model on CPU might be a bottleneck if logs are streaming in very rapidly – consider using GPU or simplifying the model if necessary. Also consider rate-limiting or sampling logs if needed.
* **Alerts and Integration**: The output of our anomaly detector can be fed into an alerting system. For example, integration with email or messaging (Slack/PagerDuty) to notify engineers of anomalies. In cloud environments, this might tie into incident management systems.
* **Continuous Learning**: In a deployed AIOps system, we may want to periodically retrain the models with new log data (especially the LSTM, as system behavior evolves or new log patterns appear). This can be done offline with new data and then the model updated in the service (ensuring to validate that new model does improve detection).

**Example Deployment Scenario:**

1. Logs from applications and systems are written to stdout or log files.
2. Fluentd is configured on each host to collect these logs, do initial parse (maybe adding timestamps, converting to JSON), and send to a Kafka topic.
3. A small Python service subscribes to the Kafka topic, processes each log through the anomaly detection pipeline (could use our `preprocess` and `detect` functions in streaming mode), and whenever an anomaly is detected, it publishes an alert (e.g., sends to an Alerts Kafka topic or calls an alert API).
4. The alerts can be consumed by an automation system to, say, create a ticket or reboot a service if the anomaly indicates a likely failure (this is the "predictive" part – e.g., if a pattern of logs is known to precede a server crash, automatically rolling restart that server).
5. The entire system is containerized: Kafka, the anomaly service, etc., and orchestrated possibly by Kubernetes for reliability.

While full integration is beyond the scope of this project, being aware of how to deploy such a system makes our work more impactful. By containerizing our trained model and using standardized log formats (like JSON), we ensure our anomaly detection can plug into larger AIOps ecosystems. For instance, you could output anomalies into Elasticsearch and visualize them in Kibana, or feed them to Grafana's alerting mechanism for unified monitoring.

## Conclusion

This project walked through building an AI-driven log analytics system from scratch: from raw logs to anomaly alerts. By following this README and the provided code snippets, students and practitioners can implement a basic AIOps log monitoring tool. The system is **self-contained** – it covers data collection, preprocessing, feature engineering, model training, and visualization, with minimal external dependencies beyond common libraries and datasets.

Through this project, one can learn how machine learning can be applied to IT operations:

* Preprocessing shows the importance of data cleaning and normalization in making sense of unstructured logs.
* Feature extraction demonstrates multiple representations of text data for algorithms to consume.
* The use of **Isolation Forest** and **LOF** highlights how statistical methods can flag outliers without any labeled examples.
* The **LSTM sequence model** showcases the power of deep learning to model complex sequences and even anticipate future events (moving closer to predicting faults before they happen).
* The visualization and potential deployment insights ensure that the project is not just an academic exercise, but a stepping stone to real-world applications where detecting anomalies early can save downtime and aid in rapid diagnosis.

Feel free to extend this project:

* Try other algorithms (e.g., autoencoders, transformers, or even clustering methods) for anomaly detection.
* Incorporate root cause analysis by storing not just the anomaly event but also a few events before it to provide context (or use knowledge bases to map error codes to known issues).
* Deploy the model on a live system and fine-tune it with feedback (true/false alerts).

With a solid foundation like this, you can contribute to the growing field of AIOps, where smarter systems help maintain complex infrastructure reliably and efficiently. Happy logging and anomaly hunting!

**References:** The approach and datasets referenced are based on established research in log analysis and AIOps. For example, the Loghub repository provides many real system logs for experimentation, and prior works like *DeepLog* have proven the effectiveness of LSTM for log anomaly detection. Tools like Fluentd are commonly used in industry for log collection. Containerization with Docker is a best practice for deploying ML models consistently across environments. These elements combined create a robust blueprint for AI-driven log analytics and predictive anomaly detection.
