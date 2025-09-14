# Multimodal Fake News Detection System Using Text and Images

## Project Overview

Fake news and misinformation have wide-reaching negative impacts on society. Detecting fake news is challenging, especially as modern fake stories often include **both text and images** to appear convincing. This student project aims to build a **multimodal fake news detection system** that takes an article's text content and its accompanying image as input, and predicts whether the news is **“Fake” or “Real.”** By combining information from text and images (similar to how humans cross-check text with photos), the system mimics real-world fact-checking. In research, **multimodal approaches (text + image)** have been shown to outperform text-only methods in fake news detection, so our project will leverage that advantage.

We will use deep learning techniques to extract textual and visual features and then **fuse** them for classification. In practice, this means using a Natural Language Processing (NLP) model to understand the article text and a Computer Vision model to interpret the image. The goal is a beginner-friendly, end-to-end implementation: from data preparation and model training to an interactive demo. The final product will be a **Streamlit web app** where you can input a news headline/text and upload an image, and the model will output a prediction of **Fake** or **Real** news. This README provides a comprehensive guide to build the system step by step, using a real dataset and modern ML libraries.

## Dataset Description – Fakeddit (Multimodal Fake News Dataset)

For this project, we will use the **Fakeddit** dataset – a large publicly available collection of social media news content that includes both text and images. Fakeddit was introduced to facilitate multimodal fake news research and contains over **1 million** examples of news drawn from Reddit posts. Each data point in Fakeddit consists of a short text (the post title or content) and an image, along with labels indicating the truthfulness of the news. The dataset provides labels at multiple granularity levels: **2-way (fake vs. true), 3-way, and 6-way** classification labels are available for each sample. In this project, we focus on the **2-way classification** setting – determining whether a given news sample is *“fake”* or *“true” (real)*.

Key characteristics of the Fakeddit dataset:

* **Content:** The text is typically the **title or headline of a post** (often just a sentence or a short paragraph), and the image is the one attached to that post. (The dataset also includes metadata and user comments, but we will not use those in our basic implementation.)
* **Size and Splits:** Fakeddit contains a total of over 1 million samples, of which about **682,000 include both text and images** (the rest have only text). The dataset is already split into training, validation, and test sets. We will use the provided splits for model training and evaluation to ensure a fair assessment.
* **Labels:** Each sample has a label for 2-way classification (`true` or `fake`). Fakeddit also provides more fine-grained labels for 3-way and 6-way classification. The fine-grained labels categorize *why* something is fake – for example, categories like *Manipulated Content*, *False Connection*, *Satire/Parody*, *Misleading Content*, *Imposter Content*, and *True* (real news). These detailed categories are informative (e.g., “Manipulated Content” means the image or content was altered, “False Connection” means the image and text are unrelated), but for simplicity, we will collapse all types of fake news into a single *Fake* class versus *Real* news. (Feel free to explore fine-grained classification as an extension!)
* **Class Balance:** Note that the dataset is **imbalanced** in its distribution of classes. Certain fake news categories (like *satire* or *imposter content*) have fewer examples, and overall there may be more fake samples than real ones (since fake news was collected from multiple subreddits). When using the binary labels, you might still find an imbalance (e.g., “fake” significantly outnumbering “real” or vice versa), so we'll need to address this during training (explained later).

**Downloading the Dataset:** The Fakeddit dataset is publicly available. Here are two convenient ways to get it:

* **Official Download:** The authors provide the dataset through their GitHub and a Google Drive link. You can download the text metadata (titles, labels, etc.) and image data separately. The official instructions are:

  * *Text and Metadata:* Download the dataset files (TSV format) from the official link (v2.0 dataset). These files contain columns like `id`, `clean_title` (the cleaned news title text), `2_way_label`, `3_way_label`, `6_way_label`, `image_url`, etc.
  * *Images:* There is a large archive of all images on Google Drive. It’s recommended to download this archive of images for efficiency. As an alternative, the TSV files have an `image_url` column; you could write a script to download images on the fly. In fact, the official repo provides an `image_downloader.py` script to automate image downloading using those URLs. Using the script requires you to first download the TSV files, then run the script with the file name as an argument (it will fetch every image in the file). Keep in mind the full dataset is large (over 600k images for multimodal samples), so ensure you have sufficient storage.
  * The data is split into `train`, `validation`, and `test` sets (e.g., you might find files like `train.tsv`, `val.tsv`, `test.tsv` in the download). Each row in these files corresponds to one post. We will use the `clean_title` column for text (this is a pre-cleaned version of the post title) and the `2_way_label` column for our binary classification labels. The image files might be named by their IDs – often the dataset maintainers saved images with names corresponding to a post or a hash. If you use the provided Google Drive images, check if they are organized in folders or all in one directory; you may need to adjust the code to point to the correct image path.

* **Kaggle:** A user-contributed Kaggle dataset for Fakeddit is available, which can simplify downloading. On Kaggle, look for **“Fakeddit Dataset”** (for example, the dataset by user `vanshikavmittal`) and you can download it directly from the Kaggle interface. Kaggle might provide a subset or the entire data packaged conveniently. If using Kaggle:

  1. Sign in to Kaggle and go to the dataset page, then use the Download button or the Kaggle CLI: `kaggle datasets download -d <dataset-name>`.
  2. Unzip the downloaded files. You should get similar contents (CSV/TSV files and possibly an images folder). Make sure to read any Kaggle description for specifics. Some Kaggle versions of Fakeddit might include a subset of images to reduce size (e.g., a few thousand instead of all images).
  3. Follow along with the same preprocessing steps below.

**Using the Dataset:** Once downloaded, organize the data in your project directory (see the Directory Structure section for an example). You should have:

* Text data files (TSVs/CSVs) for train, val, test. Ensure these are accessible by your code. The key columns for us: `clean_title` (text), and `2_way_label` (our target: likely labeled 0 for true and 1 for fake, or similar – verify the file description).
* Images: Either a folder of all images or separate folders for each split. If not already separated, you can split images into `train_images/`, `val_images/`, `test_images/` based on the lists of IDs in each split file. Alternatively, keep all images in one directory and just reference them by ID when loading. The mapping between each row and its image is usually via an `id` or the `image_url`. For example, the TSV may have a column with a unique post ID that is also the image file name (or part of it). The official usage notes say to use *only samples that have both text and image* for multimodal experiments, so you might want to filter out any rows without an image (if any) – however, if you downloaded the multimodal-only subset or used the provided splits, this should already be the case.

Now that our data is ready, let's set up the development environment and then walk through the implementation steps.

## Required Libraries and Environment Setup

To build and run this project, you will need the following libraries and tools installed:

* **Python 3.7+** (the code should be compatible with Python 3.7, 3.8, or above).
* **PyTorch** (Torch) – for building and training the neural network models. We recommend PyTorch due to its flexibility and the availability of pre-trained models in `torchvision` and `transformers`. Install the latest stable version (e.g., via `pip install torch torchvision` or using Conda). If you have a CUDA-capable GPU, install the CUDA-enabled PyTorch for faster training.
* **Hugging Face Transformers** – this library provides the pre-trained BERT/DistilBERT models and tokenizers for text. We'll use it to easily load a BERT model and its tokenizer. Install via `pip install transformers`.
* **Torchvision** – part of PyTorch, provides pre-trained CNN models (like ResNet) and image transforms. (If you installed `torch` via pip, `torchvision` might be included; if not, install with `pip install torchvision`.)
* **Pandas** – for loading and manipulating the dataset files (TSV/CSV). Install via `pip install pandas`.
* **NumPy** – for general numeric operations (usually installed alongside pandas or torch, but ensure it's available).
* **scikit-learn** – for helpful utilities like `train_test_split` (though we mostly use provided splits) and computing class weights, and metrics like accuracy. Install via `pip install scikit-learn`.
* **Pillow (PIL)** – for image loading. Often, `torchvision` will handle this (it uses PIL under the hood). Make sure you have Pillow (install via `pip install pillow`) for image file I/O.
* **Streamlit** – for building the web app dashboard to test the model. Install via `pip install streamlit`. Streamlit will allow us to create an interactive interface with just Python code.

**Environment Setup:** It’s best to use a virtual environment or Conda environment for the project to avoid version conflicts:

* If using **conda**:

  ```bash
  conda create -n fake-news-env python=3.8
  conda activate fake-news-env
  pip install torch torchvision transformers pandas scikit-learn streamlit pillow
  ```

  (Ensure you select the correct torch version for your CUDA, if applicable.)
* If using **pip + venv**:

  ```bash
  python3 -m venv fake-news-env
  source fake-news-env/bin/activate  # On Windows: fake-news-env\Scripts\activate
  pip install torch torchvision transformers pandas scikit-learn streamlit pillow
  ```

This should install all required packages. You can verify by importing them in a Python shell. Additionally, if you plan to use Jupyter notebooks for exploratory analysis or prototyping, you might install Jupyter (`pip install jupyterlab`) and ensure your environment is accessible as a kernel.

**Hardware:** For training the model, having a **GPU is highly recommended** because BERT and ResNet are quite large. Training on CPU will be extremely slow (especially with a large dataset like Fakeddit). If you don’t have a local GPU, consider using Google Colab or another cloud service which provides free GPUs. If using Colab, you can pip-install the above packages in the notebook environment and then proceed (remember to switch to GPU runtime).

With the environment ready, we can move on to implementation.

## Step-by-Step Implementation Instructions

Now we will break down the implementation into clear steps. By following these steps, a student with moderate ML/Python experience can build the system from scratch.

### 1. Data Loading and Preprocessing

**Loading Text Data:** Start by loading the Fakeddit dataset files using pandas. For example, you can load the training set with:

```python
import pandas as pd
train_df = pd.read_csv("data/train.tsv", sep="\t")
```

Make sure to use the correct separator (`'\t'` for TSV). Do the same for validation and test splits (`val_df`, `test_df`). Each dataframe row corresponds to one news sample. We will primarily use two columns:

* `clean_title` (or similarly named column): This is the preprocessed text of the news title or content. (If the dataset only has a raw title column, you might need to do some basic cleaning yourself – e.g., remove URLs or special characters – but Fakeddit’s `clean_title` should be ready to use.)
* `2_way_label`: The label indicating fake or real. Check the values: it might be represented as 0/1 or "fake"/"true". You may want to convert these to numeric (e.g., 0 for real, 1 for fake) for training.

If the dataset includes samples without images, you should filter those out for our multimodal model (the Fakeddit readme suggests using only multimodal samples for experiments). If you downloaded the dedicated multimodal subset or using Kaggle data, this might already be done. To be safe: if there’s an `image_url` or `image_path` column, drop rows where this is missing or null.

**Loading Images:** The images may be stored on disk (e.g., in an `images/` directory). Typically, the dataset might give an `id` that corresponds to an image file name. For example, if a row has `id = "abc123"` and the image files are named like `"abc123.jpg"`, you can construct the file path. In some cases, you might need to download images using URLs on the fly; however, it's best to have them downloaded beforehand for speed.

We'll use the Pillow library via PyTorch to read images. In a PyTorch Dataset class (later), we can open an image file with `Image.open(path)` and apply transformations. For now, verify that you can load one image given a known path:

```python
from PIL import Image
img = Image.open("data/images/abc123.jpg")  # example path
img.show()  # should display the image (for testing purposes)
```

**Text Preprocessing (Tokenization):** We need to tokenize the text and convert it into the format required by BERT or DistilBERT. We'll use Hugging Face's tokenizer for the model (e.g., BertTokenizer). For example:

```python
from transformers import BertTokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
```

Using the tokenizer, we will encode the text:

* BERT requires special tokens: typically it expects a `[CLS]` at the start and `[SEP]` at the end of the text. The Hugging Face tokenizer will handle this if we use `encode_plus` or `__call__` with `add_special_tokens=True`.
* We also need to pad or truncate texts to a fixed length. Although most titles are short (98% have <15 words), there are some longer posts, so choose a max length (e.g., 32 or 64 tokens). In our example, we can use 64 tokens max, which is plenty for a title. The tokenizer can pad shorter texts and truncate longer ones.
* We will obtain two things for each text:

  * `input_ids`: the token IDs for the text (with padding/truncation).
  * `attention_mask`: a mask that is 1 for real tokens and 0 for padding (this tells BERT which tokens are just padding).

For instance:

```python
encoded = tokenizer.encode_plus(
    sample_text, 
    max_length=64, 
    padding='max_length', 
    truncation=True, 
    return_tensors='pt'
)
input_ids = encoded['input_ids']      # tensor of shape (1, 64)
attention_mask = encoded['attention_mask']  # tensor of shape (1, 64)
```

We will do this for each text on-the-fly in our dataset class or preprocessing loop. (It’s not very memory-efficient to tokenize the entire dataset at once if it’s huge, so often we tokenize within the PyTorch Dataset `__getitem__`.)

> *Note:* Since we are using a pre-trained BERT tokenizer, **do not remove stopwords or punctuation** from the text. BERT was pre-trained on English text with punctuation, so it’s actually counterproductive to remove them. The `clean_title` from Fakeddit likely already lowercases and removes odd characters, which is fine. We just feed the clean text into the tokenizer. The tokenizer will handle splitting into subwords, etc. (If we were using a simpler model like an LSTM, we might do manual tokenization and possibly stopword removal, but with BERT this is not needed.)

**Image Preprocessing:** Images need to be transformed into the format expected by the CNN:

* **Resize** each image to the size the CNN model expects. For ResNet, the typical input size is 224x224 pixels. We will resize each image to 224x224. You can use `torchvision.transforms` for this. For example:

  ```python
  from torchvision import transforms
  image_transform = transforms.Compose([
      transforms.Resize((224, 224)),   # resize to 224x224
      transforms.ToTensor(),          # convert to PyTorch tensor and scale pixel values to [0,1]
      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # normalize to ImageNet means/std
  ])
  ```

  This normalization uses the mean and std of the ImageNet dataset (which ResNet was trained on). Normalizing the images in the same way helps the pre-trained model work effectively on our inputs.
* **Channels:** Ensure images are in RGB format (3 channels). If some images are grayscale or RGBA, convert them to RGB (PIL’s `Image.open` sometimes returns mode 'L' for grayscale or 'RGBA' for images with transparency – you can call `img = img.convert("RGB")` to handle those).
* **Other preprocessing:** We won't initially do augmentation (like flips or rotations) for training, but you can add that later as an enhancement. For now, just deterministic resizing and normalization.

After these steps, each image will be a PyTorch tensor of shape `[3, 224, 224]`. Each text will be encoded as two tensors: `input_ids` and `attention_mask` (each `[max_length]` long, e.g. 64). The label can be a simple scalar (0 or 1).

**Combining in a Dataset class:** It’s convenient to create a custom `Dataset` in PyTorch that yields `(input_ids, attention_mask, label, image_tensor)` for each index. For example:

```python
import torch
from torch.utils.data import Dataset

class FakedditDataset(Dataset):
    def __init__(self, dataframe, img_dir, tokenizer, max_length=64, transform=None):
        self.df = dataframe
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['clean_title'])
        label = row['2_way_label']
        
        # Tokenize text
        encoded = self.tokenizer.encode_plus(
            text, add_special_tokens=True, max_length=self.max_length,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        input_ids = encoded['input_ids'].squeeze(0)        # tensor of shape (max_length)
        attention_mask = encoded['attention_mask'].squeeze(0)  # tensor of shape (max_length)
        
        # Load image
        img_id = row['id']  # or however the image is identified
        img_path = f"{self.img_dir}/{img_id}.jpg"  # construct file path
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        
        return input_ids, attention_mask, label, image
```

You would create dataset instances for train/val/test like:

```python
train_data = FakedditDataset(train_df, img_dir="data/train_images", tokenizer=tokenizer, transform=image_transform)
val_data = FakedditDataset(val_df, img_dir="data/val_images", tokenizer=tokenizer, transform=image_transform)
```

Then use `DataLoader` to iterate in batches:

```python
from torch.utils.data import DataLoader
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16)
```

(We use a smaller batch size like 16 due to the large memory footprint of BERT+ResNet; adjust based on your GPU memory.)

That’s it for data loading and preprocessing: tokenize text, load & normalize images, and prepare DataLoader for model consumption.

### 2. Feature Extraction (Text and Image)

Now we set up the deep learning models to extract features from each modality:

**Text Feature Extraction with BERT/DistilBERT:** We will use a pretrained transformer model (BERT) to get a representation of the text. Specifically, we can use **BERT-base-uncased** (12-layer Transformer) or **DistilBERT** (a distilled 6-layer version of BERT). Using BERT allows us to leverage a powerful language understanding model that has been trained on large corpora. BERT is bidirectional and considers the context of words from both left and right, which makes its embeddings very informative. In our use-case, BERT will output an embedding vector for the entire text:

* We initialize a pretrained BERT model from Hugging Face:

  ```python
  from transformers import BertModel
  bert_model = BertModel.from_pretrained('bert-base-uncased')
  ```

  This downloads the model weights. By default, `BertModel` gives the raw transformer output (it does **not** include the final classification layer since we are using `BertModel` and not `BertForSequenceClassification`).
* When we feed input IDs and attention masks to `bert_model`, it will return a tuple: the first element is the **last hidden states** (of shape `[batch_size, seq_len, hidden_dim]`, hidden\_dim=768 for BERT-base), and the second element is the **pooled output** (which is often the embedding of the `[CLS]` token passed through a dense layer, shape `[batch_size, hidden_dim]`). We have two common choices to get a fixed-length text embedding:

  1. **Use the `[CLS]` token’s embedding from the last hidden state.** This is a common practice: the `[CLS]` token (at index 0) is meant to capture an aggregate representation of the sequence. We can take the tensor from last hidden states and do `cls_embedding = output[0][:, 0, :]` which gives shape `[batch_size, 768]`.
  2. **Use the pooled output** provided by BERT (which in BERT’s case is essentially the `[CLS]` embedding further processed by a linear + tanh). Either way is fine. To keep things simple, we can use the `[CLS]` embedding directly.
* We might choose to **fine-tune** BERT on our data (i.e., train its weights further) or freeze it. Given the size of Fakeddit, fine-tuning BERT is feasible and will likely improve accuracy. We will include BERT in our model and allow it to train jointly (with a lower learning rate).
* If using **DistilBERT**, the process is analogous:

  ```python
  from transformers import DistilBertModel, DistilBertTokenizer
  tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
  bert_model = DistilBertModel.from_pretrained('distilbert-base-uncased')
  ```

  DistilBERT’s hidden size is also 768 (it retains much of BERT's capacity). The advantage is it runs faster and is lighter – it has \~40% fewer parameters and \~60% faster inference while retaining about 97% of BERT's language understanding capability. This is a good option if you have limited compute. You would get the sequence output and take the `[CLS]` equivalent (DistilBERT doesn’t have an explicit CLS token, but the documentation says the first token \[0] of the output can serve as the sequence representation, similar to BERT's CLS).

To summarize, **for each text**, BERT/DistilBERT will give us a **feature vector of length 768**. We will extract the \[CLS] token representation from the model’s output as the text feature. If using our DataLoader approach, you might incorporate the BERT forward pass inside the model’s forward method (see next section), rather than pre-extracting all embeddings (which would require storing a lot of data).

**Image Feature Extraction with CNN (ResNet50):** For images, we'll use a **ResNet-50** model pre-trained on ImageNet. ResNet-50 is a 50-layer convolutional neural network that is a proven architecture for image feature extraction. By using a model pre-trained on ImageNet, we leverage a network that has learned a rich set of visual features (edges, textures, objects, etc.). We will fine-tune or at least partially fine-tune it on our task.

* Initialize the ResNet model:

  ```python
  import torchvision.models as models
  resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
  ```

  This gives us a ResNet50 with weights pre-trained on ImageNet. By default, `resnet50` comes with a final fully connected layer that outputs 1000 classes (the ImageNet classes). For feature extraction, we **remove or bypass the final layer**. One way is:

  ```python
  resnet_feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
  ```

  This `resnet_feature_extractor` will output a 2048-dimensional vector for each image (ResNet50’s penultimate layer is a global average pooling that results in 2048 features). Another simpler approach is to use the whole model and take its output (1000-d) as features, but that 1000-d is specific to ImageNet classes. It’s generally better to use the 2048-d features before that, which are more general. In our implementation, we will incorporate the ResNet in the model and modify it to output a feature vector.
* We may add a dropout and a linear layer afterward to map the image features to a smaller size or directly to the final classes. For example, some implementations append a fully connected layer to project the 2048 features to the desired number of classes. In a multimodal setup, we might instead project both image and text features to a common size and then combine. But to keep it simple, we can combine them directly (concatenate 2048+768 features).
* Like BERT, we can either freeze the ResNet weights at the start or allow them to fine-tune. If training from scratch on so many images, fine-tuning is feasible. If using a smaller subset or limited compute, you might freeze most of ResNet and only train the last layers to reduce training time.
* **Why ResNet50?** It’s a robust architecture that uses *skip connections* to allow training of a deep network without vanishing gradients. It has been shown to perform very well on image recognition tasks and provides a strong starting point for feature extraction. Many variations or other models (VGG16, EfficientNet, etc.) could also work, but ResNet50 is a good balance of performance and speed for a project of this scope.

In summary, **for each image**, ResNet50 will produce a **feature vector of length 2048** (if we take the output of the penultimate layer). We will use that as the image representation.

### 3. Multimodal Fusion Strategy

&#x20;*Early vs. Late Fusion:* To combine the text and image information, we need a **fusion strategy**. We will implement an **early fusion** approach, meaning we fuse features from both modalities before making the final prediction. In early fusion, the model learns joint representations of text+image by processing them together (for example, concatenating features). This allows the model to potentially learn cross-modal interactions (e.g., whether the image *semantically matches* the text or not). In contrast, a **late fusion** approach would involve building separate classifiers for text and image and then combining their outputs at the decision level. Late fusion is simpler (treat each modality independently) but it cannot directly learn the interplay between text and image features (it essentially averages or votes between two predictions). Early fusion is more suitable here since a piece of news is fake often due to a mismatch or combined effect of text and image.

Our fusion strategy:

* **Separate encoding:** First, the text and image go through their respective models (BERT and ResNet) to yield features. We thus have a 768-d text feature and a 2048-d image feature for each sample.
* **Feature concatenation:** We concatenate these vectors into a single **2816-dimensional feature vector** (768+2048). Concatenation is a straightforward way to fuse; it basically places the two feature sets side by side for the next layer to interpret.
* **Fully Connected layers:** This combined vector is then fed into one or more fully connected (dense) layers which produce the final output. For binary classification, we can use a single output neuron (with a sigmoid activation) that outputs a probability of the news being *fake* (or a two-neuron output with softmax, where one neuron corresponds to *real* and the other to *fake* – either design is fine).
* Optionally, we include a **dropout layer** on the concatenated vector (to reduce overfitting by randomly dropping some features during training) and maybe a hidden layer with a non-linear activation (ReLU) for more complex feature interaction before the final output.

So the model architecture in pseudocode:

```
TextModel = BERT (outputs 768-d vector)
ImageModel = ResNet50 (outputs 2048-d vector)
combined_features = concat(TextModel_output, ImageModel_output)  # shape 2816
x = Dropout(p=0.3)(combined_features)
x = Linear(2816 -> 256) ; ReLU (for example, a hidden layer)
x = Linear(256 -> 1)    # output layer
output = Sigmoid(x)     # probability of Fake
```

This is just one design; you can adjust layer sizes as needed.

**Implementing the Model:** We can implement a PyTorch `nn.Module` that includes both sub-networks. For example:

```python
import torch.nn as nn

class MultimodalFakeNewsClassifier(nn.Module):
    def __init__(self):
        super(MultimodalFakeNewsClassifier, self).__init__()
        # Load pre-trained models
        self.text_model = BertModel.from_pretrained('bert-base-uncased')
        self.image_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # Modify image model to get features instead of classification
        # Remove last fc layer of ResNet
        self.image_model.fc = nn.Identity()  # now ResNet50 will output the 2048-d pool features
        
        # Define our own classifier layers
        self.dropout = nn.Dropout(p=0.3)
        self.fc1 = nn.Linear(2048 + 768, 256)  # first fusion layer
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 1)          # final binary classifier output
        # Note: We'll apply sigmoid in the forward or use BCEWithLogitsLoss during training.
    
    def forward(self, input_ids, attention_mask, image):
        # Text branch
        outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        # outputs[0] is last hidden state, outputs[1] is pooled output if using BertModel
        # Let's use the [CLS] embedding from outputs[0]
        text_cls_emb = outputs.last_hidden_state[:, 0, :]  # shape (batch, 768)
        
        # Image branch
        img_features = self.image_model(image)  # shape (batch, 2048) after Identity replacement
        
        # Combine
        combined = torch.cat((text_cls_emb, img_features), dim=1)  # shape (batch, 2816)
        x = self.dropout(combined)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)  # shape (batch, 1)
        return logits
```

This combined model will output a raw **logit** for each sample. If the logit is >0, it indicates a prediction of fake (if we assume positive = fake). During training we will use `BCEWithLogitsLoss` which internally applies the sigmoid, so we don't put a sigmoid in the forward method (to keep it as logits). During inference (or in the Streamlit app), we will apply `torch.sigmoid` to get a probability.

**Training all components jointly:** In this architecture, the gradients will flow into both the BERT and ResNet parts, meaning we are fine-tuning both the language model and the vision model on our specific task. This should give the best performance because the models can adjust to the nuances of our dataset. However, training two large models at once is heavy. If you find this too slow or your GPU runs out of memory, consider:

* Freezing the BERT model parameters for the first epoch or two (only train the new layers and ResNet), then unfreeze BERT for fine-tuning.
* Or freeze some of the ResNet layers (you can set `for param in self.image_model.parameters(): param.requires_grad=False` to freeze entire model, then re-enable some layers).
* Use DistilBERT instead of full BERT to reduce memory.
* Reduce batch size.

**Alternative fusion approaches:** Aside from concatenation, some other fusion strategies can be tried:

* **Element-wise operations:** For example, one could take the element-wise **max** or **average** of the two feature vectors (provided they are same size) instead of concatenating. One implementation took the text and image feature vectors (after mapping them to the same dimension) and used an element-wise maximum for fusion. The intuition was to let the model pick the dominant modality feature for each dimension. However, this requires the features to be the same length – in their case, they had projected both to the number of classes and took max as a form of late fusion. Another approach could be element-wise multiplication (interaction).
* **Attentive fusion:** You could have the model learn weights for each modality’s contribution. For example, a learned parameter \$\alpha\$ that scales the text vector and \$(1-\alpha)\$ for the image vector when adding them.
* **Cross-modal attention:** This is advanced, but you could design a module where the text context is used to attend to image regions or vice versa, which can often improve performance when one modality references specific parts of the other (like a caption describing part of an image).

For this project, we stick to **early fusion via concatenation** because it is straightforward and effective. This combined feature vector is then used by the classifier layers to predict the label.

### 4. Model Training and Evaluation

With the dataset and model ready, the next step is to train the model on the training set and evaluate it on the validation (and later test) set.

**Training Setup:**

* **Loss Function:** For binary classification, use Binary Cross-Entropy loss. In PyTorch, `BCEWithLogitsLoss` is convenient because it combines a sigmoid layer and the BCELoss in one, expecting raw logits. If our model’s output is `logits` of shape `(batch,1)`, we can flatten it to `(batch,)` and the target labels to `(batch,)` of 0/1, and apply `loss_fn = nn.BCEWithLogitsLoss(pos_weight=...)` (we will discuss `pos_weight` for class imbalance shortly). Alternatively, if we had two output neurons and were using softmax, we would use `CrossEntropyLoss`. We’ll proceed with one output and `BCEWithLogitsLoss`.

* **Optimizer:** Use an optimizer like **Adam** or **AdamW** (AdamW is often recommended for transformers). For example:

  ```python
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
  ```

  A common strategy is to use a slightly lower LR for the pre-trained parameters and higher for the new layers. This can be done by setting different parameter groups in the optimizer. But to keep it simple, you might start with a single learning rate like 1e-4 or 2e-5. BERT often uses \~2e-5 in fine-tuning, whereas new layers could use 1e-3. You can experiment with 1e-4 to 1e-5 range.

* **Scheduler:** It's often helpful to use a learning rate scheduler. A simple one is to reduce LR on plateau of validation loss, or a linear warmup and decay for transformers. But as a beginner, you can skip scheduler or use a simple one like:

  ```python
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
  ```

  and call `scheduler.step(val_loss)` after each epoch.

* **Epochs:** Decide how many epochs to train. Fine-tuning large models on a large dataset might only need a few epochs (e.g., 3-5 epochs of full data) to get good performance. Monitor the validation loss – if it starts increasing, you might stop (early stopping).

* **Device:** Move the model and data to GPU if available:

  ```python
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  model.to(device)
  ```

  Also, when loading data in the loop, transfer the tensors to the device (`input_ids = input_ids.to(device)` etc.).

**Handling Class Imbalance:** Before training, check the proportion of fake vs real in your training set. If it’s significantly skewed, consider techniques to address it:

* *Class weighting:* One simple method is to weight the loss for each class inversely proportional to its frequency. For `BCEWithLogitsLoss`, you can supply a `pos_weight` tensor. If `pos_weight > 1`, the loss for positive (fake) examples is multiplied by that factor, which helps if fake cases are minority. You can compute `pos_weight = (# of real / # of fake)` for binary. For example, if 30% of training samples are fake and 70% real, then `pos_weight ≈ 0.7/0.3 ≈ 2.33` (meaning, make each fake sample count \~2.33 times more). In scikit-learn, you can compute class weights easily:

  ```python
  from sklearn.utils import compute_class_weight
  class_weights = compute_class_weight('balanced', classes=[0,1], y=train_df['2_way_label'])
  # class_weights will be an array like [w_real, w_fake]
  ```

  Then, for BCE, use `pos_weight=torch.tensor(class_weights[1])`. For CrossEntropy (if using two outputs), you can pass `weight=torch.tensor([w_real, w_fake])` to the loss constructor.
* *Oversampling:* Another approach is to oversample the minority class in the training dataset. This can be done by creating a new training DataLoader that uses a WeightedRandomSampler or by manually duplicating samples. Oversampling means some minority class examples will appear multiple times per epoch, which can help the model see enough of them. The downside is it could overfit those samples if not careful. Since Fakeddit is large, oversampling might not be necessary if using class weights suffices.
* *Under-sampling:* You could also under-sample the majority class (throw away some real news examples if they are too many). However, since we have plenty of data, it's usually better to keep all data and use weighting.

We will proceed by using **class weights** in the loss function (this is easier and avoids altering the dataset). This way, during training the model is *incentivized* to also get the minority class right and not just predict the majority every time.

**Training Loop:** We iterate over epochs, and for each epoch iterate over batches from `train_loader`:

```python
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids, attention_mask, labels, images = batch
        # move to device
        input_ids, attention_mask, labels, images = input_ids.to(device), attention_mask.to(device), labels.to(device), images.to(device)
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, images)
        loss = loss_fn(logits.squeeze(), labels.float())  # if using BCEWithLogitsLoss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    
    # Validation
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids, attention_mask, labels, images = batch
            input_ids, attention_mask, labels, images = input_ids.to(device), attention_mask.to(device), labels.to(device), images.to(device)
            logits = model(input_ids, attention_mask, images)
            loss = loss_fn(logits.squeeze(), labels.float())
            val_loss += loss.item()
            # Accuracy calc
            preds = (torch.sigmoid(logits) > 0.5).long().squeeze()  # threshold at 0.5
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    avg_val_loss = val_loss / len(val_loader)
    val_acc = correct / total
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Accuracy: {val_acc:.4f}")
    
    scheduler.step(avg_val_loss)  # if using a LR scheduler
    # Possibly implement early stopping:
    # if val_loss hasn't improved for X epochs, break (to prevent overfitting).
```

During training, you should observe the training loss decreasing and hopefully the validation loss decreasing as well. The **accuracy** should improve over epochs. For a well-trained model, you might expect a high accuracy on the validation set – prior works have reported >90% accuracy for binary fake/real on Fakeddit, although that often involves more complex architectures. With our simpler approach, getting 80-90% accuracy is a reasonable target (this can vary widely based on many factors, of course).

Keep an eye on GPU memory usage – BERT and ResNet together are heavy. If you encounter out-of-memory errors, try reducing batch size, or freezing models as mentioned.

**Evaluation:** After training, evaluate on the test set (which the model has never seen). This is done similarly to validation: run the model on `test_loader` and compute accuracy, and perhaps other metrics like **precision**, **recall**, **F1-score**. Scikit-learn’s `classification_report` can be useful:

```python
from sklearn.metrics import classification_report
# After getting all true labels and predicted labels for test:
print(classification_report(y_true, y_pred, target_names=["Real", "Fake"]))
```

This will show precision/recall for each class. If classes were imbalanced, F1-score is a better indicator than raw accuracy.

**Saving the Model:** Once satisfied, save the model weights:

```python
torch.save(model.state_dict(), "multimodal_fake_news_model.pth")
```

This allows you to reload the model later for inference or more training. (We’ll use this in the Streamlit app.)

### 5. Handling Class Imbalance

Class imbalance can significantly affect model training – if one class dominates, the model might learn to always predict that class. In Fakeddit’s binary setting, if, say, 70% of the training data is real news and only 30% fake, a naive model that always predicts “Real” would be 70% accurate but essentially useless. We already integrated some solutions, but let’s summarize:

* **Oversampling the minority class:** As mentioned, you can duplicate or generate more examples of the minority class to balance the dataset. In practice, you might implement this by using a `WeightedRandomSampler` in PyTorch. Each sample is given a weight inversely proportional to its class frequency, and the DataLoader uses these weights to sample. This way, in each epoch, you effectively see a balanced class distribution. Oversampling works well if you have relatively less data; with very large datasets, oversampling might make each epoch huge, so sometimes people just go for class weighting.
* **Class weights in loss:** We used `BCEWithLogitsLoss(pos_weight=...)` to weight the fake class more. If fake is the minority, this makes errors on fake examples costlier to the optimizer, pushing the model to focus on them. Class weighting is simple and often effective.
* **Evaluation considerations:** When classes are imbalanced, accuracy can be misleading. Always check precision and recall:

  * *Precision for Fake:* Of all the items the model labeled "Fake", how many were actually fake? (If precision is low, the model is flagging a lot of real news as fake – false alarms.)
  * *Recall for Fake:* Of all the truly fake items, how many did the model catch? (If recall is low, the model is missing many fakes – false negatives.)
    Depending on the application, you might prefer higher recall (catch all fake news even if some real gets flagged) or higher precision (only flag when almost sure). You can adjust the classification threshold (default 0.5) to trade off precision/recall if needed.
* **Data distribution in train vs test:** Ensure the imbalance is similar in train and test. If not, you might want to stratify splits. Fakeddit splits should be stratified by default.

Overall, for our training, we chose to apply a class weight to the loss (instead of oversampling) as it’s straightforward and effective. You can also experiment by training without any balancing to see the difference (often the minority class’s F1 will be much worse without balancing).

### 6. Final Prediction Interface

After training, we have a model that can predict fake vs real given text and image. We should package a way to use this model on new, unseen examples.

A simple approach is to write a function `predict_fake_news(text, image_path)` that:

1. Loads the trained model weights into the model architecture.
2. Preprocesses the input text (tokenize and get `input_ids`, `attention_mask`).
3. Preprocesses the input image (open image, apply the same transforms like resizing and normalization).
4. Feeds the inputs through the model to get a prediction score.
5. Interprets the score to return a human-readable label ("Fake" or "Real" with some confidence).

For example:

```python
def load_model(weights_path="multimodal_fake_news_model.pth"):
    model = MultimodalFakeNewsClassifier()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    model.to(device)
    return model

def predict(text, image_path, model):
    # Preprocess inputs
    enc = tokenizer.encode_plus(text, add_special_tokens=True, max_length=64,
                                padding='max_length', truncation=True, return_tensors='pt')
    input_ids = enc['input_ids'].to(device)
    attention_mask = enc['attention_mask'].to(device)
    img = Image.open(image_path).convert("RGB")
    img = image_transform(img).unsqueeze(0).to(device)  # unsqueeze to add batch dim
    # Model inference
    with torch.no_grad():
        logit = model(input_ids, attention_mask, img)
        prob = torch.sigmoid(logit).item()
    label = "Fake" if prob >= 0.5 else "Real"
    return label, prob
```

This function returns the predicted label and the probability (where `prob` is the model's confidence that the news is fake).

You can test this function on some examples from the test set (that you know the ground truth of) to ensure it works. For instance:

```python
model = load_model()
sample_text = "Breaking: NASA confirms ice water on the moon"
sample_img = "sample_moon_news.jpg"
label, score = predict(sample_text, sample_img, model)
print(f"Prediction: {label} (confidence {score:.2f})")
```

The `load_model` part is crucial for the Streamlit app – we will load the saved weights and then use the `predict` logic inside the app when a user submits input.

### 7. Streamlit-based Dashboard UI

With a working model, we can create a **Streamlit app** to allow interactive testing. Streamlit lets us build a simple web interface in Python. The idea is to allow a user to input text and image, run our model, and show the result, all from a friendly web page.

**Setting up Streamlit:** In your project directory, create a script e.g. `app.py`. To run it, you'll use `streamlit run app.py`. When developing, you can run this command and Streamlit will open a local web server (usually at `localhost:8501`) where you can interact with the app.

**Designing the UI:** We want two inputs:

* An image uploader (for the user to upload an image file).
* A text input (for the news headline or content).

And we want an output area to display the prediction.

Streamlit provides `st.file_uploader()` for file uploads and `st.text_area()` (or `st.text_input()`) for text input. We can also add a button to trigger the prediction, or simply run prediction whenever inputs are available.

Here’s a simple outline for `app.py`:

```python
import streamlit as st
from PIL import Image

# Load the trained model once at the start
model = load_model("multimodal_fake_news_model.pth")  # ensure to use the same device as in training or CPU

st.title("Fake News Detector – Multimodal")
st.write("Upload a news image and enter the news text, and the model will predict if it's Fake or Real.")

# File uploader for image
uploaded_image = st.file_uploader("Upload an image related to the news", type=["jpg", "png", "jpeg"])
# Text input
text_input = st.text_area("News Text (headline or content)", "")

if st.button("Detect Fake News"):
    if uploaded_image is None or text_input.strip() == "":
        st.write("Please provide both an image and the news text.")
    else:
        # Save uploaded image to a temporary location if needed, or directly use it
        image = Image.open(uploaded_image).convert("RGB")
        # Preprocess inputs
        enc = tokenizer.encode_plus(text_input, add_special_tokens=True, max_length=64,
                                    padding='max_length', truncation=True, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        img_tensor = image_transform(image).unsqueeze(0).to(device)
        # Predict
        with torch.no_grad():
            logit = model(input_ids, attention_mask, img_tensor)
            prob = torch.sigmoid(logit).item()
        label = "Fake" if prob >= 0.5 else "Real"
        st.write(f"**Prediction:** {label} news")
        st.write(f"**Confidence:** {prob*100:.1f}% chance the news is fake.")
        # Optionally display the image and text again
        st.image(image, caption="Uploaded image", use_column_width=True)
```

A few notes for the Streamlit app:

* We call `load_model` outside of the button handler so that the model loads at app start (this avoids reloading model on every button click, which would be slow).
* We use the same `tokenizer` and `image_transform` as in training, so make sure to initialize those in the app as well (you might load the tokenizer separately or import from a module where you saved it).
* The device: If you trained on GPU but are running the app on CPU (which is likely if deploying to a cloud service without GPU), make sure to map the model to CPU (either in `load_model` or via `model.to(torch.device('cpu'))`). The above code assumes you set `device` accordingly.
* We display the prediction and a confidence percentage. Since `prob` is the probability of fake, if the model says "Real", you might also want to show `(100-prob*100)% chance real` for clarity. You can format it as you like.
* We also display the image using `st.image` so the user can verify the correct image was uploaded.

Now, running `streamlit run app.py` will launch the interface. You can try an example: copy-paste a news headline and upload an image (maybe from the test set or any news) to see what the model predicts. Keep in mind the model might not generalize to completely random real-world news if they differ from the training data domain (Fakeddit is from Reddit, which might include memes or user-generated content).

**Potential Improvements for the UI:** You could allow the user to pick examples from the test set to try (if you include some example images and texts), you could add color highlighting (e.g., show "Fake" in red and "Real" in green), or even display which modality was more influential (though our model doesn’t provide that directly – for that, one could show the text attention weights or image regions if we had such mechanisms).

The Streamlit app provides a convenient way for anyone (your instructors or friends) to try the model without running code themselves – they just use the web interface.

## Performance Tips and Optional Enhancements

Our baseline system is now complete, but there are many ways to improve performance and explore advanced techniques. Here are some suggestions:

* **Fine-tuning strategies:** We treated the entire BERT and ResNet as trainable. You might get better performance by fine-tuning gradually:

  * Freeze BERT for a couple epochs, focus on training the new FC layers and ResNet (which has fewer parameters than BERT).
  * Then unfreeze BERT with a lower learning rate to fine-tune it. This can sometimes yield a boost in accuracy.
  * Alternatively, use a smaller learning rate for pre-trained parts and higher for new layers from the start (by setting optimizer param groups).
  * Monitor for overfitting: if validation loss starts increasing, consider early stopping. We used an early stopping callback in our example training loop for demonstration.
* **Use of DistilBERT vs BERT:** If you find training too slow or memory intensive, switch to DistilBERT. It runs faster and uses less memory with only a slight drop in performance. You can also experiment with other text models like RoBERTa or ALBERT if curious (just ensure you use the corresponding tokenizer and model).
* **Larger or different CNNs:** ResNet50 is not the only choice. You could try **EfficientNet** or **DenseNet** architectures which sometimes give better features. There are also vision transformers (ViT) that you could try in place of ResNet. A larger ResNet (like ResNet152) might improve image feature quality at the cost of speed.
* **Multimodal attention and advanced fusion:** Our concatenation approach treats all features equally. Perhaps not all features are equally informative. An **attention mechanism** could be applied to weight the contribution of modalities:

  * For example, learn a gating scalar for image vs text: some papers introduce a learned parameter that essentially says how much to trust the image vs text for the final decision.
  * More granularly, **cross-modal attention** can be used. One approach is to use the text as a query to attend to parts of the image. This would require an object detection or grid features from the image (e.g., using a Faster R-CNN to get regional image features and then using an attention layer that takes BERT embeddings attending to those region features). This is advanced but has been used in research to improve multimodal understanding.
  * Another idea is using a **multi-head attention** fusion: treat the concatenated features as a sequence and apply a transformer encoder layer that can learn interactions between image and text features.
* **Data augmentation:** Given we have a lot of data, augmentation might not be critical, but it could help generalization:

  * For images: you can randomize some transforms during training. For instance, random horizontal flip, random small rotations or crops, color jitter (slight changes in brightness/contrast). This can make the model robust to slight variations. Misinformation images might be edited or cropped, so robustness is good.
  * For text: augmentation is trickier, but you could attempt slight paraphrasing (like drop a non-critical word, or synonym replacement). There are libraries for text augmentation (like `nlpaug`). However, be careful not to change the meaning of the news when augmenting text – that could confuse training. This is optional and usually not done in this context.
* **Larger training sample or additional data:** Fakeddit is huge; if anything, you might not use all of it due to resource constraints. But more data generally helps. If training on a smaller subset for speed, know that using more of the data could improve the model. You could also incorporate other datasets (like purely textual fake news datasets by converting them to the same format and maybe pairing with a placeholder image).
* **Use of metadata or comments:** Fakeddit also has metadata (like upvotes or subreddit info) and comments. Our model ignores these, but you could create features from them (e.g., the length of the article, or sentiments of comments) and include them in the fusion. That becomes a tabular/data fusion problem combined with multimodal – beyond our scope, but interesting.
* **Threshold tuning:** If you care more about one class (say you want to catch as many fake news as possible), you can adjust the decision threshold. For instance, if you want higher recall for fakes, you might mark news as fake if the model says probability > 0.3 (instead of 0.5). This will catch more fakes at the expense of more false alarms. This can be tuned based on validation precision-recall tradeoff.
* **Experiment with multi-task learning:** Since Fakeddit has 6-way labels too, you could train a single model that outputs both a fine-grained label and a binary label (multi-task). This might help the model learn more nuanced features (this is advanced and would require designing the model to have two output layers).
* **Model ensembling:** Train multiple models (e.g., different initializations or one with BERT, one with DistilBERT, or different seeds) and average their outputs – ensembling often yields a boost in accuracy at inference time. This, however, doubles the inference cost per model added.

Remember that each enhancement might add complexity or require more computation. It's usually best to implement one at a time and evaluate if it helps.

For example, implementing attention in the fusion might involve a significant code change – ensure the current pipeline works correctly first. Data augmentation is relatively easy to plug into the data preprocessing (just add transforms from `torchvision.transforms` for image, or slight text modifications in the Dataset).

**Expected Performance:** As a rough ballpark, a well-trained multimodal model on Fakeddit binary classification could achieve \~85-95% accuracy on the test set (since the task can be easier when blatantly fake content is included). If your model is performing significantly lower, consider whether it’s underfitting (maybe increase model capacity or train longer) or overfitting (maybe regularize more, or the dataset size used was too small).

Lastly, keep track of **experiments** and settings. It’s good practice to log training details (learning rate, any freezing, best validation score, etc.) either by simply writing them down or using a library like TensorBoard.

## Directory Structure and Code Organization

To keep the project neat and manageable, organize your files in a logical structure. Here’s a suggested directory layout:

```
Multimodal-FakeNews-Detection/
├── README.md               # The project documentation (this file)
├── data/
│   ├── train.tsv           # Training set metadata (titles, labels, etc.)
│   ├── val.tsv             # Validation set metadata
│   ├── test.tsv            # Test set metadata
│   └── images/
│       ├── train/          # Folder containing training images (if separated)
│       ├── val/            # Folder containing validation images
│       └── test/           # Folder containing test images
├── src/
│   ├── dataset.py          # Code for FakedditDataset class and data loading functions
│   ├── model.py            # Code for the MultimodalFakeNewsClassifier model definition
│   ├── train.py            # Training loop script (could read data, initialize model, train and save model)
│   ├── evaluate.py         # (Optional) script to evaluate the model on test set and print metrics
│   └── utils.py            # (Optional) any utility functions (e.g., for calculating metrics or plotting)
├── app.py                  # Streamlit app script for the demo
├── requirements.txt        # (Optional) list of packages and versions used, for reproducibility
└── saved_models/
    └── multimodal_model.pth    # Directory to save trained model weights (we saved our model here)
```

**Explanations:**

* Keep **data** in a separate folder. You might not commit the actual images to your repository (since it’s huge). Typically, one would include instructions to download the data (as we did) and not upload all data to GitHub. If you use a subset for demonstration, that subset (or its link) can be included.
* The **src** directory contains all the core code. Splitting into multiple files is helpful:

  * `dataset.py` can contain the `FakedditDataset` class and perhaps a function to create DataLoaders given file paths. This isolates data handling.
  * `model.py` contains the definition of the neural network. This makes it easy to import the model architecture in both training script and Streamlit app (to load and use it).
  * `train.py` will be the script you run to train the model. It will use `dataset.py` and `model.py`. It could accept command-line arguments (like epochs, batch size) for flexibility. This script will output logs to the console and save the model.
  * `evaluate.py` can load a saved model and run it on the test set to report accuracy, etc. (You could combine this with train.py or do it in a Jupyter notebook as well.)
  * `utils.py` might include things like a function to calculate class weights, or a function to plot a confusion matrix, etc. Not mandatory, but useful for cleanliness.
* The **Streamlit app** (`app.py`) lives in the root (or you could put it in its own directory). Keep in mind the app will need access to the model architecture and weights. So in `app.py` you will `from src.model import MultimodalFakeNewsClassifier` and maybe `from src.dataset import image_transform, tokenizer` if you defined them there. Alternatively, you might re-initialize tokenizer and transforms inside app.py consistent with training.
* `requirements.txt` should list the libraries (with version numbers) required to run the project. This makes it easy for others to install dependencies. You can generate it with `pip freeze` but manually cleaning it to only include relevant packages is better.

**Good Practices:**

* Use **version control (git)** throughout development. Commit your code at logical points (after implementing data loading, after getting the model to train, etc.). Avoid adding large files to the repo (like the dataset or model weights); instead add them to `.gitignore`.
* Write **docstrings or comments** in your code. For example, in `model.py`, describe the model class and its forward inputs/outputs. This helps others (and future you) understand the code quickly.
* Test components separately if possible. For instance, test the Dataset by printing a couple of samples to ensure images and texts are loading correctly. Test the model forward pass with dummy data to ensure dimensions match. By modularizing, you can catch bugs in one part before they cascade.
* Maintain **consistency** in how you preprocess in training and in inference (the Streamlit app). It’s easy to accidentally use a different text preprocessing in the app – to avoid this, you could move the preprocessing (tokenizer and transforms) into a common file or object that both train.py and app.py import. For example, define `MAX_LENGTH = 64` in a config part and use that everywhere.

By following these guidelines, you ensure that your project is reproducible and easy to navigate. A fellow student (or a grader) should be able to read the README (and associated code) and replicate your results or run your demo without confusion. Good organization also makes it simpler to extend the project with new ideas.

---

**Conclusion:** You now have a complete blueprint for a Multimodal Fake News Detection System using text and images. We covered everything from dataset acquisition, data preprocessing, model architecture design, training with attention to class imbalance, and deploying an interactive demo. By building this step-by-step, you will gain experience in handling multimodal data, integrating pretrained models, and addressing practical issues like data imbalance and model serving. Good luck with your implementation, and have fun experimenting with this powerful approach to combat fake news!

**Sources and References:** This project was inspired by the Fakeddit dataset paper and various approaches in multimodal machine learning. We referenced the official Fakeddit documentation for dataset details and usage guidelines. The model architecture and training tips are informed by standard practices in NLP and CV, including the use of BERT for text and ResNet50 for images, as well as fusion strategies discussed in research blogs. Handling class imbalance is guided by machine learning fundamentals. The goal is to provide a comprehensive, beginner-friendly walkthrough so that you can build and expand this system on your own. Happy coding!
