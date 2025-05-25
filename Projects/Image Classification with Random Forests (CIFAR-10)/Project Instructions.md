# Image Classification with Random Forests (CIFAR-10)

## Project Overview

This project is a beginner-friendly introduction to image classification using classical machine learning. We will build a pipeline to classify images from the CIFAR-10 dataset using Decision Trees and Random Forests in Python. The goal is to give hands-on experience with a real-world image dataset – including loading data, preprocessing images for machine learning, exploratory analysis, model training, evaluation, and saving the trained model. By the end, you will understand how a Random Forest classifier can be applied to image data and how to evaluate its performance compared to a baseline model.

**Objective:** Learn how to preprocess image data and train a Random Forest classifier to recognize image categories. We will start with a simple Decision Tree as a baseline and then use a Random Forest (an ensemble of many trees) to improve accuracy. We’ll use the popular CIFAR-10 dataset (60,000 color images across 10 classes) as our example. Along the way, we’ll visualize sample images, convert images to features, and evaluate the model with accuracy, precision, recall, F1-score, and a confusion matrix.

## Dataset: CIFAR-10

CIFAR-10 is an established computer vision dataset that contains 60,000 32x32 color images in 10 classes (such as airplanes, cars, cats, etc.), with 6,000 images per class. There are 50,000 training images and 10,000 test images in the official split. The 10 object categories in CIFAR-10 are: **airplane**, **automobile**, **bird**, **cat**, **deer**, **dog**, **frog**, **horse**, **ship**, and **truck**.

Each image is small (32x32 pixels) and has 3 color channels (RGB). Despite the low resolution, the dataset is diverse and challenging for traditional machine learning methods. We will use it to illustrate the workflow.

**Source and Download:** The dataset is publicly available. You have a few options to obtain it:

* **Using Keras API:** The easiest way is via the Keras utility in TensorFlow, which will download the data for you. (This requires an internet connection on first use.)
* **Direct Download:** Alternatively, you can download the CIFAR-10 binary files from the [official website](https://www.cs.toronto.edu/~kriz/cifar.html) and use Python code to load them, or use a platform like Kaggle to access the data.

For simplicity, we will use the Keras API to load CIFAR-10 in code. (If you prefer not to use TensorFlow/Keras, you can skip ahead and see other methods, but Keras makes it convenient.)

## Installation and Requirements

Make sure you have the following libraries installed in your Python environment:

* **Python 3.x** (the code uses Python 3 syntax)
* **NumPy** – for numerical operations on image data.
* **Pandas** – for optional data inspection and manipulation (e.g., creating data frames for analysis).
* **Matplotlib** – for plotting images and graphs.
* **scikit-learn (sklearn)** – for the machine learning models and evaluation metrics.
* **OpenCV (cv2)** *or* **Pillow (PIL)** – for image processing (optional, used if converting images to grayscale or reading images from files).
* **joblib** – for saving and loading trained models (this is included with sklearn by default).

You can install any missing packages using pip, for example:

```bash
pip install numpy pandas matplotlib scikit-learn opencv-python pillow joblib
```

*(OpenCV is large; if you only need basic image loading, Pillow is a lighter alternative.)*

It’s also recommended to use a Jupyter Notebook or an interactive environment for this project, so you can run each step and inspect outputs. However, the code can be adapted into a script as well.

## Step-by-Step Guide

Follow these steps to work through the project:

1. **Loading the Dataset:** First, load the CIFAR-10 dataset. We will use Keras (from TensorFlow) to download and import the data easily. This gives us training and test sets immediately.

   ```python
   from tensorflow.keras.datasets import cifar10

   # Load CIFAR-10 dataset (first time will download ~163MB)
   (X_train, y_train), (X_test, y_test) = cifar10.load_data()
   print("Training data shape:", X_train.shape, "Training labels shape:", y_train.shape)
   print("Test data shape:", X_test.shape, "Test labels shape:", y_test.shape)
   ```

   **Output:** The training set has 50,000 images and the test set has 10,000 images. For example, you should see something like:

   ```
   Training data shape: (50000, 32, 32, 3) Training labels shape: (50000, 1)  
   Test data shape: (10000, 32, 32, 3) Test labels shape: (10000, 1)
   ```

   This means we have 50,000 training images, each of size 32x32 with 3 color channels, and 50,000 labels. The labels are integers 0–9 corresponding to the 10 classes. (Keras provides labels as shape (N,1); you can reshape or flatten `y_train` to a 1D array for convenience: e.g., `y_train = y_train.ravel()`.)

2. **Inspecting and Exploring the Data:** Before building models, do some basic exploratory data analysis (EDA) on the dataset:

   * **Class Distribution:** Check how many images belong to each class. Since CIFAR-10 is balanced, you should find \~5,000 images per class in the training set. For example:

     ```python
     import numpy as np
     classes, counts = np.unique(y_train, return_counts=True)
     print("Classes:", classes)
     print("Train images per class:", counts)
     ```

     **Output:** `Classes: [0 1 2 3 4 5 6 7 8 9]` and `Train images per class: [5000 5000 ... 5000]` (each class has 5000 images). Likewise, the test set has 1000 images of each class.
   * **Sample Images:** It’s helpful to see what these images look like. We can use Matplotlib to plot a few random samples or the first image of each class. Each image is 32x32 pixels, so they will appear tiny. Let’s display one example image:

     ```python
     import matplotlib.pyplot as plt
     # Display the first training image
     plt.imshow(X_train[0])
     plt.title(f"Label: {y_train[0][0]}")
     plt.show()
     ```

     This will show a 32x32 image and its label (the numeric class code). To make it meaningful, map the label to the actual class name. CIFAR-10’s classes in order are:

     ```python
     class_names = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
     print("First image class:", class_names[y_train[0][0]])
     ```

     Now we know what the first image depicts. You can similarly plot a grid of images to see one example from each class.

     &#x20;*Example CIFAR-10 image (32x32 color). This small image belongs to the "ship" category.*  We observe that CIFAR-10 images are low-resolution, making the classification task challenging for simple models.

3. **Data Preprocessing:** Before feeding images to a scikit-learn model, we need to preprocess them into the right shape and scale:

   * **Grayscale Conversion (Optional):** By default, CIFAR-10 images are in color (RGB). You *may* convert images to grayscale to reduce dimensionality (32×32×1 instead of 32×32×3 pixels). However, keep in mind this discards color information which might be useful for classification. If you choose to do this, you can use OpenCV or PIL. For example, using OpenCV:

     ```python
     import cv2
     # Convert the first training image to grayscale as an example
     gray_img = cv2.cvtColor(X_train[0], cv2.COLOR_BGR2GRAY)
     print("Grayscale image shape:", gray_img.shape)  # (32, 32)
     ```

     If using PIL (Pillow):

     ```python
     from PIL import Image
     gray_img = Image.fromarray(X_train[0]).convert('L')  # 'L' mode is grayscale
     gray_img = np.array(gray_img)
     ```

     You would need to convert **all** images to grayscale if you plan to use grayscale for training. This step is optional – you can also proceed with color images.
   * **Normalization:** It's generally good practice to scale pixel values to a 0-1 range. Currently, pixel intensities are 0 to 255. We can simply divide by 255:

     ```python
     X_train = X_train.astype('float32') / 255.0
     X_test  = X_test.astype('float32') / 255.0
     ```

     This makes the pixel features normalized, which can help some algorithms. (For tree-based models like Random Forests this normalization isn’t strictly required, but it doesn’t hurt.)
   * **Flattening Images:** **This is a crucial step** – scikit-learn models expect 2D arrays for input (shape: `[n_samples, n_features]`). Currently, each image is 32x32x3, which is 3-dimensional. We need to **reshape** each image into a 1D vector of length 3072 (since 32×32×3 = 3072). This will be our feature vector for each image.

     ```python
     # Flatten the images
     X_train_flat = X_train.reshape(X_train.shape[0], -1)  # shape becomes (50000, 3072)
     X_test_flat = X_test.reshape(X_test.shape[0], -1)     # shape becomes (10000, 3072)
     print("Flattened training data shape:", X_train_flat.shape)
     ```

     **Output:** `Flattened training data shape: (50000, 3072)`. Now each image is a row in a 2D array of features. If you converted to grayscale earlier, the vector length would be 1024 (since 32×32×1).
   * **Dimensionality Reduction (Optional):** With 3072 features per image, some models might be slow. An optional step is to use PCA (Principal Component Analysis) to reduce feature dimensionality while preserving variance. For example, you could reduce to, say, 100 principal components:

     ```python
     from sklearn.decomposition import PCA
     pca = PCA(n_components=100)
     X_train_pca = pca.fit_transform(X_train_flat)
     X_test_pca = pca.transform(X_test_flat)
     print("Transformed shape with PCA:", X_train_pca.shape)
     ```

     This would output `(50000, 100)`, reducing feature count to 100. Keep in mind that using PCA means the model will work on these transformed features (and you must transform any new input in the same way). We will proceed without PCA for the baseline, but this is a good experiment to try.

4. **Baseline Model – Decision Tree:** With data prepared, we start with a simple classifier: a single Decision Tree. This will give us a baseline performance to compare against the Random Forest.

   ```python
   from sklearn.tree import DecisionTreeClassifier
   from sklearn.metrics import accuracy_score, classification_report

   # Initialize a Decision Tree and train it
   dt_model = DecisionTreeClassifier(random_state=42)
   dt_model.fit(X_train_flat, y_train.ravel())  # ravel to convert labels to 1D

   # Predict on the test set
   y_pred_dt = dt_model.predict(X_test_flat)

   # Evaluate the performance
   acc_dt = accuracy_score(y_test, y_pred_dt)
   print("Decision Tree Accuracy:", acc_dt)
   print("Decision Tree Classification Report:")
   print(classification_report(y_test, y_pred_dt, target_names=class_names))
   ```

   This will train a default decision tree on the training data. We then predict on the test set and calculate accuracy and a classification report:

   * **Accuracy** is the overall fraction of images correctly classified.
   * **Classification Report** gives precision, recall, and F1-score for each class. Precision is the correctness of positive predictions for a class, recall is the ability to find all images of a class, and F1-score is their harmonic mean (a balance between precision and recall).

   **Expected Results:** Don’t be surprised if the accuracy is quite low. A single decision tree on CIFAR-10 might achieve somewhere around 25-30% accuracy only. (Since random guessing would be 10%, the model is learning some structure but not a lot.) The classification report will show which classes the tree performs best and worst on. Likely, it struggles to distinguish certain animals or vehicles properly. This low performance is because CIFAR-10 is complex for such a simple model.

5. **Random Forest Classifier:** Now we build a Random Forest model. A Random Forest is an ensemble of many decision trees, each trained on random subsets of the data and features, and it averages their predictions for better performance. We expect this to improve results over a single tree by reducing overfitting and stabilizing predictions.

   ```python
   from sklearn.ensemble import RandomForestClassifier

   rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
   rf_model.fit(X_train_flat, y_train.ravel())

   y_pred_rf = rf_model.predict(X_test_flat)
   acc_rf = accuracy_score(y_test, y_pred_rf)
   print("Random Forest Accuracy:", acc_rf)
   print("Random Forest Classification Report:")
   print(classification_report(y_test, y_pred_rf, target_names=class_names))
   ```

   Here we use 100 trees (`n_estimators=100`), which is the default in scikit-learn. You can adjust this (more trees can improve accuracy but slow down training). We then evaluate the same way.

   **Expected Results:** The Random Forest should significantly outperform the single tree. For CIFAR-10, you might see accuracy in the range of 40-50% or higher with tuning. For example, one experiment showed a Decision Tree at \~27% accuracy versus a Random Forest around \~47%. You should see improvement in precision/recall for most classes in the classification report as well. However, note that even \~50% is still far from perfect on CIFAR-10 – this is because CIFAR-10 usually requires more powerful models (like deep neural networks) to reach 90%+ accuracy. Our focus here is learning the process, not achieving state-of-the-art results.

6. **Confusion Matrix and Error Analysis:** To better understand the classifier’s performance, plot a **confusion matrix**. This is a grid showing how often each class was predicted versus its true label.

   ```python
   from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

   cm = confusion_matrix(y_test, y_pred_rf)
   plt.figure(figsize=(6,6))
   disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
   disp.plot(cmap=plt.cm.Blues, values_format='d', colorbar=False)
   plt.title("Random Forest - Confusion Matrix")
   plt.show()
   ```

   This will display a 10x10 matrix. Ideally, most counts will be along the diagonal (correct predictions). Off-diagonals indicate mistakes (e.g., many “cat” images might be misclassified as “dog”). Use this matrix to identify which classes the model confuses the most. For instance, you might see that ships vs. airplanes are rarely confused (they look very different), but cats vs. dogs are more frequently mistaken.

   Additionally, we can inspect **misclassified images** to get a sense of what the model is getting wrong:

   ```python
   import numpy as np
   mis_idxs = np.where(y_pred_rf != y_test.ravel())[0]  # indices of wrong predictions
   print("Number of misclassified images:", len(mis_idxs))
   # Display a few misclassified examples
   for i in mis_idxs[:5]:
       plt.imshow(X_test[i])
       plt.title(f"True: {class_names[y_test[i][0]]}, Predicted: {class_names[y_pred_rf[i]]}")
       plt.show()
   ```

   This will show a few images that the model got wrong, along with the true label and what the model predicted. Looking at these can sometimes explain why the model might be confused (maybe the image is blurry, or the object is at an odd angle, etc.).

7. **Saving the Model with Joblib (Optional):** Training the Random Forest can take some time, so it’s useful to save the trained model to disk. This way, you can reload it later without retraining.

   ```python
   import joblib
   # Save the random forest model to a file
   joblib.dump(rf_model, "cifar10_rf_model.joblib")
   # Later on, or in another script/notebook, you can reload it:
   rf_model = joblib.load("cifar10_rf_model.joblib")
   ```

   This uses **joblib** (an efficient object serialization library) to save the model. The saved file `cifar10_rf_model.joblib` will contain the state of the RandomForestClassifier. Make sure to use the same environment with the required libraries to load it, as the scikit-learn object may not be portable across versions. (Alternatively, one could use `pickle` in a similar way, but joblib is more efficient for objects containing large numpy arrays.)

8. **Command-Line Inference Script (Optional):** You can create a simple CLI tool to classify a new image using the trained model. For example, suppose you have an image file and want to predict its class:

   * Ensure the image is 32x32 pixels (CIFAR-10 size). If not, you’ll need to resize it.
   * Convert it to the same format as the training data (color channels, and flattened).
   * Load the saved model and call `predict`.

   Here’s a pseudo-code for a script (you could integrate with Python’s `argparse` for CLI arguments):

   ```python
   import cv2, joblib, numpy as np
   import sys
   # Load model and class names
   model = joblib.load("cifar10_rf_model.joblib")
   class_names = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

   img_path = sys.argv[1]  # take image path from command line argument
   img = cv2.imread(img_path)
   img_resized = cv2.resize(img, (32, 32))        # resize to 32x32
   img_array = img_resized.astype('float32') / 255.0
   img_flat = img_array.reshape(1, -1)            # flatten to (1, 3072)
   pred = model.predict(img_flat)
   print("Predicted class:", class_names[pred[0]])
   ```

   This script reads an image file, preprocesses it the same way as our training data (including resizing and flattening, and normalization if applied), then prints out the predicted label. You can test it on images of airplanes, cats, etc., to see if the model works. (Remember that our model isn’t extremely accurate, so it may make mistakes on clear images too.)

## Extensions and Further Ideas

* **Hyperparameter Tuning:** The Random Forest model can likely achieve better than the default settings. You could try tuning parameters (like `max_depth` of trees, `n_estimators` number of trees, `max_features` for splits, etc.) using grid search or random search to see if you can push the accuracy higher. Also, trying other classifiers (e.g., K-Nearest Neighbors or SVM) on the flattened images could be an interesting comparison.

* **Using PCA or Feature Extraction:** We mentioned using PCA for dimensionality reduction. Another approach is to use feature extraction techniques (e.g., SIFT, HOG features) on the images before feeding to the classifier. This can sometimes improve classical model performance on image data by providing more salient features than raw pixels.

* **Build a GUI with Tkinter:** For a more user-friendly experience, you can create a simple graphical interface using Tkinter. The GUI can have a button to load an image file and then display the image along with the predicted class. This would involve integrating the model inference code into a Tkinter app (for example, using `tkinter.filedialog` to choose an image, then processing it and showing the result in a label).

* **Deploy as a Web App with Streamlit:** Streamlit is an easy-to-use library for turning Python scripts into web apps. You could make a small web app that lets users upload an image and see the classification result. This would be an excellent way to showcase your project, allowing others to interact with the model. The app would load the trained model (you can bundle the joblib file) and perform the same preprocessing and prediction steps on the uploaded image.

* **Try a Convolutional Neural Network:** As an advanced extension, you might explore training a CNN on CIFAR-10 (using frameworks like Keras/PyTorch). CNNs are the state-of-the-art for image classification and will vastly outperform a Random Forest on this task. For instance, a simple CNN can easily exceed 70% accuracy on CIFAR-10, and with tuning, above 90%. Comparing the CNN results with your Random Forest could solidify why deep learning is popular for image data. However, this goes beyond the scope of the current project focused on scikit-learn.

## References and Documentation

For further reading and reference, you may find these links useful:

* Scikit-Learn Documentation: **RandomForestClassifier** – official documentation on the Random Forest classifier, its parameters, and usage. Also, the user guide section on ensemble methods provides deeper insight.
* Scikit-Learn Documentation: **classification\_report** – details on interpreting the precision, recall, and F1-score metrics in the classification report.
* Scikit-Learn Documentation: **confusion\_matrix** – how to compute and use confusion matrices.
* **Joblib Documentation** – using `joblib.dump` and `joblib.load` to persist models efficiently.
* **CIFAR-10 Dataset** – background on the dataset and baseline results from research papers.
* **Analytics Vidhya Tutorial** – *Image Classification using Machine Learning*, an article that inspired parts of this project, comparing multiple ML algorithms on CIFAR-10.

Feel free to explore these resources for a deeper understanding. Happy coding and experimenting with image classification!
