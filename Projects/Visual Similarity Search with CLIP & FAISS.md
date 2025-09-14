# Visual Similarity Search with CLIP & FAISS

*Visual Similarity Search with CLIP & FAISS* is a project that demonstrates a modern multimodal visual search system. It enables both **image-to-image** and **text-to-image** similarity search by leveraging OpenAI’s CLIP model for vision-language embeddings and the FAISS vector database for fast similarity lookup. This README provides an overview of the project, instructions to set it up, and guidance on how to run and deploy the system. **No large language models or external APIs are required** – everything runs with local models (CLIP) and libraries.

## Project Objective

The goal of this project is to build a practical **visual search engine** that can retrieve images based on either an input image or a text description. We use **CLIP (Contrastive Language–Image Pretraining)**, a powerful multimodal model from OpenAI that maps images and text into the same embedding space. In this shared latent space, similar images have nearby embeddings, and likewise an image and a matching caption will be close together. By encoding dataset images and queries into CLIP’s vector space, we can perform similarity search to find the closest matches. To make this search efficient even for large datasets, we use **FAISS (Facebook AI Similarity Search)** – a library designed for fast vector similarity queries on large-scale data. The combination of CLIP for representation learning and FAISS for vector indexing allows us to build an intuitive image search system that supports:

* **Image-to-Image Search:** find images in a dataset that are most similar to a query image.
* **Text-to-Image Search:** find images that best match a text query (e.g. *“a yellow school bus on a city street”*).

This project showcases experience in modern visual search systems and multimodal AI by integrating a vision–language model (CLIP) with a vector database (FAISS) for similarity search. It is designed to be beginner-friendly and entirely **self-contained (no external AI services needed)**, making it suitable for hands-on learning and demonstrations.

## Dataset

For demonstration purposes, we use **COCO-128** as the dataset. *COCO-128* is a small, manageable subset of the Microsoft COCO dataset consisting of 128 images (the first 128 images from the COCO 2017 training set). Despite its limited size, COCO-128 is diverse enough to include various objects and scenes, which makes it ideal for testing and debugging visual search pipelines. Using this mini-dataset allows us to get the system running quickly and visualize results without heavy computation. (By comparison, the full MS COCO dataset contains **118,000+ images** and is much more resource-intensive to work with.)

**Downloading COCO-128:** The dataset can be downloaded as a zip file (approximately 7 MB). For example, Ultralytics provides a direct download: **[`coco128.zip`](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)**. Download this file and extract it into the project’s `data/` directory. After extraction, you should have a folder structure like `data/coco128/images/train2017/*.jpg` containing 128 JPEG images. (The exact directory structure follows COCO conventions, with all images in an `images/train2017` subfolder, which our code will handle accordingly.)

**Option to Scale Up:** Although we use COCO-128 for convenience, the code can be scaled to the full **MS COCO** dataset or any larger image collection. To use MS COCO, download the full training set from the [official COCO website](https://cocodataset.org) (or other sources) and update the image directory path accordingly. Keep in mind that the full dataset has thousands of images, so processing will require more time and memory (but the approach remains the same). COCO-128 provides a good middle ground for initial development, offering diversity while remaining easily manageable.

## Required Libraries

Make sure to install the following libraries (listed with their Python package names) before running the project:

* **`openai-clip`** – OpenAI’s CLIP model implementation for generating image and text embeddings.
* **`faiss-cpu`** – FAISS (CPU version) for efficient similarity search over vector embeddings.
* **`torch`** – PyTorch, used as the backbone for loading the CLIP model and computing embeddings.
* **`numpy`** – For array and vector operations (handling embedding data, etc.).
* **`pillow`** (`PIL`) – Python Imaging Library, for image loading and preprocessing.
* **`streamlit`** – To build the interactive web application interface for the search engine.
* **`scikit-learn`** (optional) – Used for the optional clustering step (PCA for dimensionality reduction and KMeans for clustering).
* **`typing`**, `os`, etc. – (Standard library modules commonly used for file handling and type annotations, no special installation required.)

You can install the required packages using a single command if a `requirements.txt` is provided, for example:

```bash
pip install -r requirements.txt
```

Or install them individually with pip:

```bash
pip install openai-clip faiss-cpu torch numpy pillow streamlit scikit-learn
```

> **Note:** If you have a CUDA-capable GPU and plan to use it, ensure you have the correct PyTorch version installed with CUDA support. FAISS also has a GPU version (`faiss-gpu`), but for this project `faiss-cpu` is sufficient unless you scale to very large datasets.

## Step-by-Step Instructions

Below is a step-by-step guide to implementing the visual similarity search system. Each step corresponds to part of the pipeline, from data preparation to building the interactive application:

1. **Load and Preprocess the Images:**
   Start by loading the COCO-128 images into memory and preprocessing them for the model. We use PIL (`Image.open`) to read each image file, and then **resize and normalize** the image as required by the CLIP model. CLIP’s image encoder expects images at a fixed size (e.g. 224×224 pixels for the ViT-B/32 model) with specific normalization (mean and std) – we can use CLIP’s provided preprocessing function to handle this. For example, when you load the model via the `clip` library, it returns a `preprocess` transform that will resize and normalize PIL images appropriately. We apply this transform to each image in the dataset. The result is that each image is converted into a tensor suitable for the CLIP model. We also may want to batch the images if the dataset is large, rather than loading all at once, to manage memory usage.

   ```python
   import os
   from PIL import Image
   import clip, torch

   # Load CLIP model and preprocessing transform (ViT-B/32 in this example)
   model, preprocess = clip.load("ViT-B/32", device="cpu")  # use "cuda" if GPU is available
   image_dir = "data/coco128/images/train2017"
   image_tensors = []

   for filename in os.listdir(image_dir):
       img_path = os.path.join(image_dir, filename)
       image = Image.open(img_path).convert("RGB")
       image_tensor = preprocess(image)  # apply CLIP preprocessing (resize, normalize)
       image_tensors.append(image_tensor)
   ```

   In the above code, `preprocess` handles resizing to 224×224 and normalizing pixel values to the range expected by CLIP’s image encoder. We store all processed image tensors in a list. (Alternatively, one could use a PyTorch `DataLoader` for this, especially if the dataset is large, to load on the fly.)

2. **Generate Image Embeddings with CLIP:**
   Once images are preprocessed, the next step is to feed them through the CLIP model’s image encoder to obtain embeddings. CLIP’s image encoder will produce a high-dimensional vector (for CLIP ViT-B/32, a 512-dimensional embedding for each image). We concatenate our list of image tensors into a batch and pass them through the model in batches to utilize vectorized computations:

   ```python
   device = "cuda" if torch.cuda.is_available() else "cpu"
   model.to(device)
   image_tensors = torch.stack(image_tensors)  # shape: [N, 3, 224, 224]
   # Compute image feature vectors in batches to avoid memory overload
   batch_size = 32
   image_embeddings = []
   with torch.no_grad():  # no need to compute gradients
       for i in range(0, len(image_tensors), batch_size):
           batch = image_tensors[i:i+batch_size].to(device)
           features = model.encode_image(batch)
           features = features / features.norm(dim=-1, keepdim=True)  # normalize embeddings
           image_embeddings.append(features.cpu().numpy())
   image_embeddings = np.concatenate(image_embeddings, axis=0)  # shape: [N, 512]
   ```

   Here we use the CLIP model to encode images in batches. We also normalize each embedding vector to unit length (this is a common practice to use cosine similarity; it makes subsequent similarity searches using dot-product equivalent to cosine similarity). The output is an array of shape `(N, D)` where `N` is the number of images (128 for COCO-128) and `D` is the embedding dimension (512 for CLIP ViT-B/32). These vectors capture the semantic content of the images, meaning similar images will have vectors that are close in this 512-D space.

   > **Text Embeddings for Queries:** We will also need to handle text queries. CLIP includes a text encoder that can convert a query string into a 512-D embedding in the same space as the image embeddings. For a text query, we would tokenize the input text (using CLIP’s tokenizer, e.g. `clip.tokenize(["a dog on a beach"])`) and then use `model.encode_text(tokenized_text)` to get the text embedding. This text embedding can then be compared to the image embeddings in the index to find the best matches. Because CLIP maps images and text to the **same latent space**, we can directly compare a text vector to image vectors for similarity search.

3. **Build a FAISS Vector Index:**
   With all image embeddings computed, we construct a FAISS index to enable fast similarity search. We choose a simple flat index (no clustering or compression) since our dataset is small; specifically, we can use an **IndexFlatIP** (inner-product) or **IndexFlatL2** index. If using cosine similarity, an inner-product index on normalized vectors is appropriate. We initialize the index with the embedding dimension and add all image vectors:

   ```python
   import faiss
   d = image_embeddings.shape[1]  # dimensionality of embeddings (e.g., 512)
   index = faiss.IndexFlatIP(d)   # build the index for inner-product search
   index.add(image_embeddings.astype('float32'))  # add vectors to the index
   ```

   This creates a flat index in memory. FAISS is highly optimized for large datasets, and even though 128 vectors is trivial, the same code will scale to many thousands or millions of vectors if needed. After adding the vectors, the index is ready to answer similarity queries. We can (optionally) save the index to disk with `faiss.write_index(index, "index.faiss")` so that we don’t have to recompute embeddings every run.

4. **Implement Similarity Search (Image↦Image and Text↦Image):**
   With the FAISS index in place, we can now implement functions to perform searches. The two main query types are:

   * **Image-to-Image Search:** Given a new query image, compute its CLIP embedding (using the same preprocess and `encode_image` as above), then use FAISS to find the nearest neighbor image embeddings in the dataset. We might exclude the image itself if the query is from the dataset. In code:

     ```python
     def search_by_image(query_image_path, k=5):
         image = Image.open(query_image_path).convert("RGB")
         query_tensor = preprocess(image).unsqueeze(0).to(device)
         with torch.no_grad():
             query_vec = model.encode_image(query_tensor)
             query_vec = query_vec / query_vec.norm(dim=-1, keepdim=True)
         # FAISS search
         query_vec_np = query_vec.cpu().numpy().astype('float32')
         distances, indices = index.search(query_vec_np, k)
         return distances[0], indices[0]  # top-k distances and indices
     ```

     This function returns the top *k* closest matches from the dataset index, along with their similarity scores (or distances). We can then retrieve the actual image file paths for those indices to display results.

   * **Text-to-Image Search:** Given a text string (e.g. *“a cat sitting on a bench”*), tokenize it and get CLIP text embedding. Then perform a similar FAISS search in the image index:

     ```python
     def search_by_text(query_text, k=5):
         text_tokens = clip.tokenize([query_text]).to(device)
         with torch.no_grad():
             text_vec = model.encode_text(text_tokens)
             text_vec = text_vec / text_vec.norm(dim=-1, keepdim=True)
         text_vec_np = text_vec.cpu().numpy().astype('float32')
         distances, indices = index.search(text_vec_np, k)
         return distances[0], indices[0]
     ```

     The result is again the top-*k* closest images to the query description. Thanks to CLIP, this works remarkably well: CLIP’s joint image-text embedding space allows us to compare a text description directly with image content. For example, a query like *“a red fire truck”* should retrieve images of fire trucks from the dataset even though no explicit classifier was trained – the model has learned those concepts from its pretraining.

   In both cases, the `index.search` function returns two arrays: one for distances (or similarity scores) and one for indices of the nearest images in our dataset. A lower distance or higher score indicates a closer match. We use these indices to look up filenames of the images and present them to the user.

5. **Build the Streamlit Web Interface:**
   We wrap the functionality into a simple web app using Streamlit. The interface will allow users to either upload an image or enter a text query and then view the top similar images from the dataset:

   * **Sidebar Controls:** In the Streamlit app, we can use a sidebar to let the user choose the query mode (Image or Text), and input the query accordingly. For image queries, Streamlit’s file uploader (`st.file_uploader`) can be used to upload an image. For text queries, a text input box (`st.text_input`) is provided. We also allow the user to adjust parameters like the number of results *k* to return (e.g., via a slider).
   * **Displaying Results:** After the user submits a query, we run the appropriate search function (as implemented above) to get the top results. We then display the query itself (show the uploaded image, or echo the query text) and the result images. In Streamlit, we can use `st.image()` to display images. We might format results in a grid for better visibility (e.g., use columns to place images side by side). Each result can be annotated with its similarity score or distance for reference.

   A minimal `app.py` using Streamlit might look like:

   ```python
   import streamlit as st
   from PIL import Image

   st.title("🔍 Visual Similarity Search with CLIP & FAISS")
   query_mode = st.sidebar.selectbox("Search mode", ["Text query", "Image query"])
   k = st.sidebar.slider("Number of results", min_value=1, max_value=10, value=5)

   if query_mode == "Text query":
       user_text = st.text_input("Enter a search phrase (e.g. 'a cat on a bicycle'):")
       if user_text:
           st.write(f"**Query:** {user_text}")
           distances, indices = search_by_text(user_text, k=k)
           for dist, idx in zip(distances, indices):
               img_path = dataset_image_paths[idx]  # list of image file paths indexed same as embeddings
               st.image(img_path, caption=f"Distance: {dist:.4f}", width=150)
   else:  # Image query
       uploaded_file = st.file_uploader("Upload an image for search", type=["png", "jpg", "jpeg"])
       if uploaded_file is not None:
           query_img = Image.open(uploaded_file).convert("RGB")
           st.image(query_img, caption="Query Image", use_column_width=True)
           distances, indices = search_by_image(uploaded_file, k=k)
           for dist, idx in zip(distances, indices):
               result_path = dataset_image_paths[idx]
               st.image(result_path, caption=f"Distance: {dist:.4f}", width=150)
   ```

   This interface provides a clean way for users to interact with the system. In the sidebar, they can toggle between text or image search. When an image is uploaded or text is entered, the app displays the query and the resulting images with their similarity scores. The results update in real-time as soon as a query is made.

   We make use of Streamlit’s reactive nature: each time the user inputs a new query, the app will re-run the search and update the results. The `dataset_image_paths` would be a list of all image file paths in the dataset (populated during data loading) so we can retrieve the path by index.

6. **(Optional) Image Clustering for Visual Categories:**
   As an advanced extension, we can cluster the image embeddings to discover **visual categories** in an unsupervised way. For example, the images might naturally group into clusters like “animals”, “vehicles”, “outdoor scenes”, etc., based on their content. To achieve this, we can use PCA (Principal Component Analysis) to reduce the 512-dimensional CLIP embeddings to a lower dimension (e.g. 50 or 2 for visualization) and then apply K-Means clustering:

   * **Dimensionality Reduction:** High-dimensional embeddings (512-d) can be difficult for clustering algorithms due to the *curse of dimensionality*. It’s beneficial to first reduce the embedding vectors to a lower-dimensional space while preserving as much variance as possible. We could use PCA to project the image embeddings down to, say, 50 dimensions (or even 2 dimensions if we intend to visualize the clusters on a plot). Another alternative is t-SNE or UMAP for visualization purposes, but PCA is fast and sufficient for KMeans.
   * **K-Means Clustering:** After reducing dimensions, run KMeans to group the images into *K* clusters. We can experiment with the number of clusters *K* – for instance, setting K=10 to find 10 groupings of similar images. Each cluster can be interpreted by looking at its member images; ideally, images in the same cluster share some semantic theme or visual similarity. (For example, you might find one cluster contains mostly **animals**, another cluster contains **vehicles**, etc., depending on the dataset content.)

   If implemented, the clustering results can be displayed or used in the app. For instance, we could have a section in the app that shows a 2D scatter plot of image embeddings colored by their cluster, or allow the user to filter search results by cluster. Clustering is optional but demonstrates another useful application of the embeddings: automatically organizing a photo collection by similarity.

   *Implementation tip:* Use `sklearn.decomposition.PCA` for dimensionality reduction and `sklearn.cluster.KMeans` for clustering. Ensure to fit these on the **image\_embeddings** array. Because CLIP embeddings are quite high-dimensional (512), reducing to a few principal components can greatly improve clustering quality.

## Code Structure

The project repository is organized into logical directories for clarity and modularity:

* **`data/`** – Contains datasets and related files. After downloading, the COCO-128 images should reside here (e.g., in a `coco128/` subfolder as described above). This folder can also hold the FAISS index file or any cached embeddings for quick reload.
* **`notebooks/`** – Jupyter notebooks for experimentation, prototyping, or documentation. You might use notebooks here to initially explore the CLIP model, test the search pipeline on a small sample, or visualize embedding clusters during development.
* **`src/`** – All source code modules for the project. This includes:

  * `data_loader.py` (functions to load images from `data/` and apply preprocessing),
  * `embedder.py` (code to generate image/text embeddings using CLIP),
  * `index.py` (functions to build the FAISS index and perform search queries),
  * `clustering.py` (optional module for PCA and KMeans clustering of embeddings),
  * `utils.py` (any helper functions, e.g., for visualization or file management).
    These modules encapsulate the core logic so they can be tested or used independently (for example, one could run `embedder.py` to regenerate embeddings, etc.).
* **`app/`** – The Streamlit web application code and assets. For example, `app/app.py` contains the Streamlit interface described in the steps above. This folder might also include any static images or files used by the web app. By separating it, we clarify which code is for the front-end (user interaction) versus the back-end logic (which resides in `src/`).
* **Top-level files:** In the repository root, we include configuration and metadata files such as `requirements.txt` (listing all required Python packages as above) and this `README.md`. There may also be a `.streamlit/` directory for Streamlit configuration or an optional `Dockerfile` if containerizing the app, etc., depending on the deployment scenario.

This structure ensures a clean separation of concerns: data, experiments, core implementation, and the user-facing app are all organized. It makes the project easier to navigate for others (for example, fellow students or recruiters reviewing your code) and aligns with professional project organization practices.

## Performance Tips and Optimization

Working with image embeddings and similarity search can be resource-intensive. Here are some performance tips to make the system run efficiently, especially on a machine with a GPU (e.g., an NVIDIA RTX 4050 with 16GB RAM, as assumed):

* **Utilize GPU for Embeddings:** If a GPU is available, always move the CLIP model and data to GPU for encoding. Computing embeddings on a GPU is significantly faster than on CPU for batch operations. In the code, this means using `model.to('cuda')` and sending image tensors to the GPU (`tensor.to('cuda')`) before `encode_image` or `encode_text`.
* **Batch Processing:** Avoid encoding images one by one. Instead, process in batches that maximize GPU utilization without overflowing memory. For example, with 16GB GPU memory, you might be able to encode dozens of images at once (batch size 32, 64, or even higher) depending on image size and model. Batch processing greatly improves throughput and can prevent memory crashes on smaller GPUs. One developer reported that their 4GB VRAM GPU would crash on large sets until they implemented batch processing, which resolved the issue and kept memory usage in check. The provided code uses `batch_size = 32` as a safe default, but you should adjust based on your hardware.
* **No Gradient Calculations:** Wrap inference code with `torch.no_grad()` to disable gradient tracking. This saves memory and speed, since we don’t need backpropagation for mere embedding extraction.
* **Normalize and Use Efficient Distance Metrics:** If you normalize embeddings (as we did to unit vectors), you can use **inner product** as a similarity metric which effectively becomes cosine similarity. FAISS’s `IndexFlatIP` is optimized for this. Normalized vectors also have the benefit of bounding the distance/similarity values to a known range, which can sometimes help with numerical stability.
* **Memory Optimization:** CLIP embeddings are 512 floats (typically float32 by default). To cut memory usage in half, you can convert embeddings to float16 (`.half()` in PyTorch) when storing or querying, at a slight precision trade-off. This can be useful if you have very large datasets. Also, when building the FAISS index, ensure you use `float32` arrays (FAISS might require float32), but you can experiment with FAISS’s compression or quantization indices for huge datasets.
* **Scaling FAISS for Large Data:** For extremely large image collections (millions of images), a flat index might become slow or memory-heavy. FAISS provides alternative index types (like IVF indices or HNSW) that approximate search for better scalability. These are advanced topics; for moderate sizes (tens of thousands of images), the flat index is usually fine on a CPU. If you need even faster search and have a compatible GPU, using `faiss-gpu` to build indices on GPU can accelerate the indexing and search phases.
* **CPU vs GPU for FAISS:** Our pipeline uses FAISS on CPU (faiss-cpu) which is generally very fast for a few thousand vectors. If your image dataset grows large and you have a GPU, you can switch to FAISS-GPU for potentially faster querying. However, note that maintaining the index on GPU means it occupies GPU memory; with 16GB of RAM on a typical system vs maybe smaller GPU VRAM, sometimes CPU indexing is fine while GPU is better used for computing embeddings.
* **Caching Results:** If you frequently reuse the same dataset, it’s a good idea to cache the computed embeddings and/or the built index to disk (as mentioned, via pickling or `faiss.write_index`). This way you don’t have to redo all computations every time you run the app. Loading a pre-saved index can initialize the search engine almost instantly.

By following these tips, the system should run smoothly. For example, on a system with an RTX 4050 (which has ample compute for this task), you could easily embed the 128 demo images in under a second and handle interactive queries with sub-second latency. Even scaling to the full COCO dataset (118k images) is feasible with these optimizations – you would likely batch the embedding computation and perhaps use an IVF index to keep query times snappy.

## Deployment

After setting up and testing the search engine locally, you have a couple of options to deploy or share the application:

* **Local Launch:** You can run the Streamlit app on your local machine for personal use or live demos. Make sure you have all dependencies installed and the `app/app.py` ready. Then simply execute:

  ```bash
  streamlit run app/app.py
  ```

  Streamlit will start a local web server (by default at `http://localhost:8501`) where you can interact with the app through your browser. This is great for development and showcasing the project on your own laptop. Ensure that the `data/` folder and model files are in the correct place relative to the app script so it can load everything.
* **Hugging Face Spaces (Free Hosting):** To share the app with others without requiring them to run code, you can deploy it on **Hugging Face Spaces**, which provides free hosting for ML demos. Spaces supports Streamlit and Gradio apps out-of-the-box. You have two approaches:

  1. **Deploy Streamlit App:** Simply create a new Space on Hugging Face, select *Streamlit* as the SDK, and push your repository (or upload files) to that Space. The `app/app.py` (or you can put it as `app.py` at root for simplicity) will be executed. The free tier gives about 16GB of RAM and 2 CPU cores, which is sufficient for the COCO-128 demo. Note that Spaces storage is ephemeral on the free tier, so you might need to have your app download the dataset at startup or include the small dataset in the repo.
  2. **Use Gradio Interface (Optional):** Alternatively, you could implement a Gradio interface for the search (Gradio is another library for web UIs) and host that on Spaces. This might be simpler to deploy (Spaces has a Gradio template as well). However, since we already have a Streamlit app, you can stick with it unless you prefer Gradio’s UI components.

  Hugging Face Spaces are an easy way to showcase your project to others – you can share the URL of your Space, and others can try out the image search in their browser without any setup. Just keep in mind that on the free tier the hardware is CPU-only; CLIP’s image encoding on CPU will be slower than on GPU. Given COCO-128’s small size, this is still workable (the app might take a few seconds to compute a query). If performance is an issue, one could consider uploading precomputed embeddings with the app or using a smaller model variant.

Regardless of deployment method, the project does not rely on any proprietary API keys or external services, so deployment is straightforward. Just ensure the app can access the model weights (the `openai-clip` package will handle downloading CLIP model weights on first run, which requires internet access or a cached copy) and the dataset images.

## Example Results and Usage

Finally, let’s look at some sample outputs from the visual similarity search system to illustrate how it works. We ran the app on the COCO-128 dataset and performed both an image-based query and a text-based query. Below we show screenshots of the Streamlit interface with results:

&#x20;*Example of an **image-to-image** search query using the Streamlit app.* In this screenshot, the user uploaded a **query image** (displayed on the left). The system computed the query image’s embedding and retrieved the top 5 most similar images from the COCO-128 dataset (displayed on the right, in a grid). Each result is annotated with a “Distance” score, which indicates how far the image’s embedding is from the query’s embedding (lower means more similar). As shown, the retrieved images closely resemble the query image in content and appearance – the system has effectively found other images that are visually similar to the query. This demonstrates the image-to-image search capability: given an input image, we can find look-alikes or related images from a large collection.

&#x20;*Example of a **text-to-image** search query (query text: "bear") and the retrieved results.* In this example, the user entered a text query **“bear”** into the app. The CLIP model generated an embedding for the word “bear” and the FAISS index was queried for the nearest image embeddings. The results (shown above) are images of bears, confirming that the system successfully learned the semantic connection between the word *bear* and images of bears. Each result again shows a distance score (here, since we normalize vectors and use inner product, a higher score actually means closer similarity – but the interface labels it as “Distance”). The important thing is that all top images contain bears, which matches the user’s query intent. This showcases CLIP’s multimodal capability: even without explicit training on a “bear” classifier, the pre-trained model’s embedding space allows us to match a text description to relevant images.

These examples illustrate the core functionality of the project. You can experiment with other queries as well – for instance, try searching for **“dog”**, **“a group of people”**, or **“bicycle”** as text queries, or upload any image from the dataset (or even outside the dataset) to see what it finds. The results should make intuitive sense because CLIP’s embeddings capture high-level concepts: images that *look* alike or *mean* similar things end up clustered in the vector space, and our similarity search surfaces those relationships.

---

With this project, we have built a complete visual similarity search engine using state-of-the-art tools. It demonstrates how a pretrained vision-language model like CLIP can be repurposed for powerful search and retrieval applications, and how FAISS enables these capabilities to scale. The code is organized for clarity, and the interactive app makes it easy to showcase the results. We encourage you to explore the code, try the demo, and even extend the project – for example, by using a larger dataset, trying different CLIP models (there are larger versions with potentially better accuracy), or improving the UI/UX of the web app. Happy searching!

**Sources:** The concepts and implementation are based on established research and examples in the field of multimodal AI and similarity search, including OpenAI’s CLIP paper and FAISS documentation. Notably, CLIP provides a shared embedding space for images and text which makes cross-modal search possible, and FAISS is optimized for searching in high-dimensional spaces. The COCO dataset is used as a standard benchmark for image tasks. We also took inspiration from community projects and blogs that built similar image search engines with CLIP and FAISS, and we acknowledge their insights in guiding this project’s development.
