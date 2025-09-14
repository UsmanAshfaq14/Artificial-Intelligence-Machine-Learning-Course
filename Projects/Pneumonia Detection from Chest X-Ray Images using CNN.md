# Pneumonia Detection from Chest X-Ray Images using CNN

## Introduction

Pneumonia is a severe lung infection and is one of the leading causes of illness and death worldwide, especially among young children and the elderly. In fact, pneumonia kills more children under 5 than any other infectious disease – over 700,000 children annually. Early detection and treatment of pneumonia are critical for improving patient outcomes. Chest X-ray imaging is a common diagnostic tool for pneumonia, where radiologists look for visual markers like lung opacities (cloudy areas) indicating infection in the lungs. However, examining X-rays manually can be time-consuming and subjective.

In this project, we will build a **Convolutional Neural Network (CNN)** model to **automatically detect pneumonia from chest X-ray images**. CNNs are a class of deep learning neural networks that excel at image recognition tasks by learning visual patterns (such as edges, textures, shapes) from raw pixel data. By training a CNN on a labeled dataset of chest X-ray images (pneumonia vs. normal), the model can learn to recognize features associated with pneumonia. This can help in developing an assistive tool for radiologists or in areas lacking specialists, making pneumonia screening faster and more accessible.

**Project Goal:** Develop a step-by-step solution to classify chest X-ray images as *“Pneumonia”* or *“Normal”* using a CNN. By following this README, you will be able to recreate the project, from obtaining the data to training the model and evaluating its performance, without needing any external help beyond standard documentation. The instructions will ensure you can complete the project using Python and popular machine learning libraries.

## Dataset

For this project, we will use the public **Chest X-Ray Images (Pneumonia)** dataset. This dataset contains chest X-ray scans of pediatric patients, categorized into two classes: **Pneumonia** and **Normal**. The data is organized into training, validation, and test sets:

* **Total Images:** 5,863 chest X-ray images (JPEG format).
* **Categories:** 2 classes – *Pneumonia* and *Normal* (healthy lungs).
* **Source:** The images were collected from Guangzhou Women and Children’s Medical Center. All images went through quality control, and diagnoses were verified by multiple expert physicians.
* **Structure:** The dataset is split into three folders – `train`, `val`, `test` – each containing two subfolders (`PNEUMONIA` and `NORMAL`) with the respective X-ray images.

&#x20;*Example chest X-ray images from the dataset. Left: **Normal** lungs (clear fields, no opacities). Right: **Pneumonia** (cloudy areas in lungs indicating infection).*

**Where to get the data:** The dataset can be downloaded from its [Kaggle page](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). You will need to create a free Kaggle account if you don’t have one. On Kaggle, go to the dataset page and download the dataset archive (`chest-xray-pneumonia.zip`). This ZIP file is large (around 1.5 GB) because it contains thousands of high-resolution X-ray images – a suitably large, real-world dataset as required.

**Download Instructions:**

1. **Via Web UI:** Click the “Download” button on the Kaggle dataset page. Save the `chest-xray-pneumonia.zip` file to your local machine.
2. **Via Kaggle API (optional):** If you have the Kaggle API set up, you can run: `kaggle datasets download -d paultimothymooney/chest-xray-pneumonia` in a terminal to download the dataset.

After downloading, extract the ZIP file. You should see a folder named `chest_xray` with three subfolders: `train`, `val`, and `test`, each containing `PNEUMONIA` and `NORMAL` subdirectories.

**Understanding the Data:**

* The **training set** has the bulk of the images (around 5,216 images total). For example, \~3,875 pneumonia images and \~1,341 normal images are in the training set. This imbalance means pneumonia cases outnumber normals, which we will address via techniques like data augmentation.
* The **validation set** contains only 16 images (8 pneumonia, 8 normal) – a very small set provided for validation during model development.
* The **test set** contains 624 images (390 pneumonia, 234 normal). We will use this set to evaluate the final model’s performance on unseen data.

Each image is a chest radiograph (frontal view). Pneumonia X-rays often show lung opacities (white cloudy regions) in one or both lungs, whereas normal X-rays have clear lung fields. Keep in mind that identifying pneumonia in X-rays can be subtle and even experts may disagree on some cases, which is why a robust model and evaluation are important.

## Project Requirements and Setup

Before we proceed to implementation, make sure you have the following installed and configured:

* **Programming Language:** Python 3.x (such as Python 3.8 or above).
* **Libraries:** We will primarily use the following Python libraries:

  * `TensorFlow` (which includes Keras) – for building and training the CNN. We recommend TensorFlow 2.x which comes with Keras high-level API integrated.
  * `NumPy` – for numerical operations.
  * `matplotlib` – for plotting images and results.
  * `scikit-learn` – for utilities like confusion matrix and accuracy calculation (optional, but useful for evaluation).
  * `Pillow` (PIL) – for image loading/manipulation (if needed, although Keras/TensorFlow can handle images).
* **Hardware:** Training a CNN on image data can be computationally intensive. It is recommended to use a machine with a GPU. If you have access to a GPU (NVIDIA CUDA), ensure the proper CUDA drivers and CuDNN are installed for TensorFlow to use the GPU. However, for this project’s dataset, it is also feasible to train on a CPU, albeit slower.

You can install the required libraries using pip. For example:

```bash
pip install tensorflow numpy matplotlib scikit-learn pillow
```

This will install TensorFlow (which includes Keras), and other dependencies.

Make sure you have the dataset extracted and note the path to the `chest_xray` directory. Our code will need to load images from those folders.

## Methodology and Step-by-Step Implementation

We will implement the pneumonia detection project in a sequence of clear steps. By following each step and the provided code snippets, you will be able to replicate the entire process from data loading to model evaluation:

### **Step 1: Data Preparation and Preprocessing**

**1.1. Directory Structure and Loading Data:**

We will use Keras’s Image Data Generation utilities to load images directly from the directory structure. Keras can read images from subfolders and assign labels based on folder names. Given our dataset’s organized structure (`train/PNEUMONIA`, `train/NORMAL`, etc.), this is very convenient.

First, set up the paths to your dataset folders in your Python script or notebook:

```python
import os

# Define dataset directory paths
base_dir = "path/to/chest_xray"  # TODO: replace with your actual path
train_dir = os.path.join(base_dir, "train")
val_dir   = os.path.join(base_dir, "val")
test_dir  = os.path.join(base_dir, "test")
```

Make sure to replace `"path/to/chest_xray"` with the actual path where you extracted the dataset.

**1.2. Image Preprocessing:**

Neural networks expect input data in a consistent format. We will preprocess the images as follows:

* **Resize images:** X-ray images come in varying resolutions. We will resize all images to a fixed size (for example, 150x150 pixels) so they can be batched for training. Common practice is 150x150 or 224x224 for image classification tasks (smaller images reduce computation but too small may lose detail). We will use 150x150 here for a good balance.
* **Scale pixel values:** Pixel intensity values range from 0 to 255. It’s important to scale these to a 0-1 range (by dividing by 255) to help the network train faster and more reliably.
* **Augmentation:** The training dataset is somewhat imbalanced (more pneumonia cases than normal). We can apply random transformations to training images (flips, rotations, zooms) to augment the data. This helps reduce overfitting and exposes the model to more varied examples. For example, horizontal flipping of an X-ray is a valid augmentation (lungs are symmetric left-right in appearance), small rotations or zooms can also simulate slight variations in how X-rays are taken.

We will use Keras’s `ImageDataGenerator` for these tasks:

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define image size and batch size
IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# Training data generator with augmentations
train_datagen = ImageDataGenerator(rescale=1.0/255,   # normalize pixel values
                                   shear_range=0.2,   # small shear transformation
                                   zoom_range=0.2,    # random zoom
                                   horizontal_flip=True)  # flip images horizontally

# Validation and test data generator (no augmentation, just rescaling)
test_datagen = ImageDataGenerator(rescale=1.0/255)
```

In the code above, `train_datagen` will randomly apply transformations to the training images each epoch (shearing, zooming, flipping), which creates “new” variations of images. The validation and test data should **not** be augmented; we only perform a rescale on those.

**1.3. Create Data Iterators:**

Using the generators, we now create iterators that will read images from the directories in batches:

```python
# Flow training images in batches from the directory
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'  # binary classification (Pneumonia vs Normal)
)

# Flow validation images (from val directory)
val_generator = test_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# Flow test images (from test directory)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False  # important: do not shuffle test data for consistent evaluation
)
```

When you run these, Keras will output how many images were found in each directory, for example:

```
Found 5216 images belonging to 2 classes.
Found 16 images belonging to 2 classes.
Found 624 images belonging to 2 classes.
```

This confirms our earlier dataset breakdown: 5,216 training images, 16 val, 624 test. The `class_mode='binary'` tells Keras we have two classes, so it will assign labels 0/1 (often one class is 0 and the other 1, you can check `train_generator.class_indices` to see which is which). Likely, `'NORMAL': 0` and `'PNEUMONIA': 1` in the class indices mapping.

**1.4. Inspect Data (Optional):**

It’s often helpful to visualize a few images to ensure that data loading and augmentation are working properly. You can fetch one batch from `train_generator` and plot a few images:

```python
import matplotlib.pyplot as plt

# Get a batch of training data
images, labels = next(train_generator)  # first batch
# Plot the first 5 images in the batch
plt.figure(figsize=(10,5))
for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(images[i])        # images are scaled 0-1, matplotlib can display them directly
    plt.title("Pneumonia" if labels[i] == 1 else "Normal")
    plt.axis('off')
plt.show()
```

This will display 5 images with their labels. You should see a mix of 'Normal' and 'Pneumonia' images, possibly augmented (e.g., some might appear flipped or zoomed compared to original). Visually, pneumonia images often show hazy white patches in the lung area, whereas normal images have dark, clear lungs.

### **Step 2: Building the CNN Model**

With data ready, we will now define our Convolutional Neural Network architecture. We will use Keras (TensorFlow) to build a Sequential model layer-by-layer:

**2.1. Choosing an Architecture:**

For this binary classification, we can start with a relatively simple CNN and see how it performs. A basic architecture might consist of a few convolutional layers for feature extraction followed by a couple of dense layers for classification. Here’s a simple architecture to begin with:

* **Input layer:** Takes 150x150 RGB image (we will treat X-rays as 3-channel images; even though they are grayscale, the generator might load them as RGB by default, which is fine).
* **Convolution + Pooling layers:** e.g., 2 or 3 Conv2D layers each followed by a MaxPooling2D. Use small 3x3 filters and ReLU activation. Pooling will reduce spatial size gradually.
* **Dense layers:** After flattening the features, include one or two Dense layers. For binary classification, the final layer will have 1 neuron with sigmoid activation (outputting a probability of class = pneumonia).
* We will use **binary crossentropy** as the loss function (since it’s two classes) and **accuracy** as a metric for evaluation.

Let’s define the model:

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Define the CNN model
model = Sequential()

# Convolutional layer 1
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)))
model.add(MaxPooling2D(pool_size=(2,2)))

# Convolutional layer 2
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

# Convolutional layer 3 (optional – add another for complexity)
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

# Flatten the feature maps into a 1D vector
model.add(Flatten())

# Dense layer
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))  # Dropout for regularization

# Output layer
model.add(Dense(1, activation='sigmoid'))  # 1 neuron for binary classification
```

In this architecture:

* The first Conv2D has 32 filters of size 3x3 and expects input shape (150,150,3). We use ReLU activation which is standard for CNNs.
* MaxPooling2D with (2,2) will halve the image dimensions each time, reducing computation and focusing on the most salient features.
* We then have 64 and 128 filters in subsequent conv layers to learn more complex features.
* After flattening, we have a Dense layer with 128 units (with ReLU). We also applied a Dropout of 50% to reduce overfitting by randomly dropping half the neurons’ outputs during training.
* The final Dense layer with sigmoid gives a probability between 0 and 1 (where we can interpret value > 0.5 as pneumonia, < 0.5 as normal, since Keras will likely map one class to 0 and the other to 1).

Feel free to adjust the architecture (e.g., add another Dense layer or adjust filter counts) if needed. However, even this simple model can perform quite well on this task with proper training.

**2.2. Compile the Model:**

Before training, we need to compile the model with a loss function and optimizer:

```python
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])
```

We use the Adam optimizer (a good default for CNNs) and binary crossentropy loss (suitable for binary classification). We also track accuracy during training for convenience.

**2.3. Model Summary:**

It’s good practice to print `model.summary()` to see a summary of layers, output shapes, and number of parameters at this point. It will show the structure and confirm that everything is set up correctly.

```python
model.summary()
```

You should see a summary where the last layer has 1 parameter (as output), and the total number of parameters is on the order of a few million, which is manageable.

### **Step 3: Training the CNN Model**

Now we will train the model using the training data generator, and validate on the validation set.

**3.1. Training Configuration:**

* **Epochs:** Set the number of epochs (complete passes through the training data). For a first try, you might train for, say, 10-15 epochs and see how it goes. You can adjust based on results (if still improving, train more; if overfitting, maybe stop earlier).
* **Steps per epoch:** Since our data generator yields batches, one epoch should ideally cover all training images. Keras’s `flow_from_directory` automatically calculates `steps_per_epoch` if not given, but you can manually set it as `steps_per_epoch = len(train_generator)` or `train_generator.n // train_generator.batch_size` (which should equal \~163 steps for 5216 images with batch 32).
* **Validation steps:** Similarly, `validation_data=val_generator` can automatically handle validation steps or we specify `validation_steps = len(val_generator)`.

**3.2. Model Fitting:**

We call `model.fit()` or `model.fit_generator()` (in TF2, `model.fit` works with generators as well). Let’s train for 10 epochs as a start:

```python
EPOCHS = 10

history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
)
```

During training, you will see output each epoch showing the training loss, training accuracy, validation loss, and validation accuracy. For example, epoch 1 might output something like:

```
Epoch 1/10
163/163 [==================] - 30s 185ms/step - loss: 0.3801 - accuracy: 0.830 - val_loss: 0.5102 - val_accuracy: 0.7500
```

The exact numbers will vary, but typically:

* The initial epochs might show training accuracy increasing from \~70-80% up towards 90%+, and training loss decreasing.
* The validation accuracy might fluctuate especially because the val set is tiny (only 16 images, which is actually too small for stable validation metrics). In the above hypothetical, val\_accuracy was 75% (0.75) which, out of 16, means 12/16 correct – just a difference of a couple of images can swing it.
* Don’t be alarmed if validation accuracy jumps or dips dramatically; with only 16 samples it’s not very reliable. We will rely more on the final test set for a true evaluation.

**3.3. Monitor for Overfitting:**

Watch how training vs validation accuracy and loss behave:

* If training accuracy keeps rising but validation accuracy saturates or starts dropping, the model might be overfitting. In our case, given the extremely small val set, it may not be a clear indicator. One option is to merge the val images into train (since 16 is negligible) and instead use a portion of training as validation (e.g., use `ImageDataGenerator(..., validation_split=0.2, ...)` to split a fraction for val).
* Use of augmentation and dropout (as we did) helps mitigate overfitting.

**3.4. Example Results:**

With the above setup, a simple CNN can achieve reasonably good performance on the training data. For instance, similar projects have reported reaching around 90%+ training accuracy within a few epochs. However, what matters is how it does on the separate test set, which we will check next.

*(If you want a more powerful model, you could try using a pre-trained CNN via **transfer learning**. For example, using a model like ResNet50 or MobileNet as a base and fine-tuning it on these X-rays can boost accuracy. One study using a pre-trained ResNet50 achieved about 94% accuracy on this dataset. Implementing transfer learning is more advanced but a great extension to consider once the basic model is working.)*

### **Step 4: Evaluating the Model**

After training, we need to evaluate how well our model generalizes to unseen data. We will use the test set (which the model has never seen) for a final evaluation.

**4.1. Evaluate on Test Set:**

Keras makes it easy to evaluate using the generator:

```python
test_loss, test_acc = model.evaluate(test_generator, steps=test_generator.samples // BATCH_SIZE, verbose=1)
print(f"Test Accuracy: {test_acc*100:.2f}%")
```

This will compute the overall loss and accuracy on the test set. Because we set `shuffle=False` on the test\_generator and we use `steps = test_generator.samples // BATCH_SIZE`, it will go through the test set once. The `test_acc` returned is the fraction of images correctly classified. For example, if our model got \~90% accuracy, it means about 90% of the 624 test X-rays were labeled correctly as pneumonia or normal.

Given the nature of the problem, a well-trained CNN (especially if using transfer learning or a deeper network) could achieve **around 90% test accuracy or higher** on this dataset. Simpler models might get slightly lower but should still be well above random guess (50%). If your accuracy is much lower, you may need to tweak the model or training (more epochs, different architecture, etc.).

**4.2. Detailed Evaluation – Confusion Matrix:**

Accuracy alone can be misleading, especially with class imbalance. We should also look at the **confusion matrix** to see how the model performs on each class:

* True Positives (TP): pneumonia correctly identified.
* True Negatives (TN): normal correctly identified.
* False Positives (FP): normal misclassified as pneumonia (type I error).
* False Negatives (FN): pneumonia misclassified as normal (type II error).

In medical diagnosis, **false negatives** are particularly concerning (missing a pneumonia case). So we want to minimize FN.

We can compute predictions on test set and then derive a confusion matrix using scikit-learn:

```python
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# Get true labels and predicted labels for test set
Y_true = test_generator.classes  # true labels from the generator (0 or 1)
Y_pred_prob = model.predict(test_generator)  # model predictions (probabilities)
Y_pred = (Y_pred_prob > 0.5).astype(int).reshape(-1)  # convert probabilities to 0/1 labels using 0.5 threshold

# Confusion matrix
cm = confusion_matrix(Y_true, Y_pred)
print("Confusion Matrix:\n", cm)

# Classification report (precision, recall, f1 for each class)
target_names = ['Normal', 'Pneumonia']
print("\nClassification Report:")
print(classification_report(Y_true, Y_pred, target_names=target_names))
```

The confusion matrix output might look something like (just an example):

```
Confusion Matrix:
 [[210  24]
  [ 15 375]]
```

This would imply:

* 210 Normal images correctly identified as Normal (TN)
* 24 Normal images wrongly identified as Pneumonia (FP)
* 15 Pneumonia images wrongly identified as Normal (FN)
* 375 Pneumonia images correctly identified as Pneumonia (TP)

In this example, out of 234 normal X-rays, 210 were correctly flagged as normal and 24 were incorrectly marked pneumonia. Out of 390 pneumonia X-rays, 375 were correctly detected but 15 were missed (false negatives). This yields accuracy = (TP+TN)/total = (210+375)/624 ≈ 93.75%, which is a great result. More importantly, the recall for pneumonia cases = TP/(TP+FN) = 375/390 ≈ 96.2%, meaning the model caught most of the pneumonia cases (which is crucial). The precision for pneumonia = TP/(TP+FP) = 375/(375+24) ≈ 94%, meaning when it predicts pneumonia, it’s usually correct. These metrics give a fuller picture of performance.

Check the classification report output for precision, recall, and F1-score for each class. Aim for high recall on pneumonia class even if that means a few more false alarms (FP) on normal – in medical diagnosis, it’s generally better to have a false alarm than to miss a disease.

**4.3. Examine Misclassifications:**

It can be insightful to look at some X-ray images the model got wrong. You could take indices from the confusion matrix (or use `test_generator.filenames` which lists file names) to identify which images were misclassified. Plotting a few false negatives and false positives and inspecting them might reveal patterns (e.g., maybe some pneumonia images were very mild or tricky, or some normal images had some artifacts causing confusion). This analysis can guide improvements.

### **Step 5: Using the Model for Predictions**

After evaluation, you can also integrate this model into an application. For example, given a new chest X-ray image (say, as a JPEG file), how to predict if it shows pneumonia:

```python
from tensorflow.keras.preprocessing import image

# Load an image (for instance "my_xray.jpg") and preprocess it
img = image.load_img("my_xray.jpg", target_size=IMG_SIZE)
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)  # model expects batch dimension

prediction_prob = model.predict(img_array)[0][0]  # probability of pneumonia
if prediction_prob > 0.5:
    print("Prediction: PNEUMONIA ({:.2f}% confidence)".format(prediction_prob*100))
else:
    print("Prediction: NORMAL ({:.2f}% confidence)".format((1-prediction_prob)*100))
```

This will output whether the model thinks the X-ray shows pneumonia or not, along with a confidence percentage. You can test this with a few images if you have any (or even take some from the test set).

### **Step 6: Saving and Loading the Model**

Training a model can take time, so it’s good to save the trained model to disk. This way you can reuse it without retraining:

```python
model.save("pneumonia_cnn_model.h5")
```

This saves the model architecture, weights, and optimizer state in one file (HDF5 format). Later, you can load it via:

```python
from tensorflow.keras.models import load_model
model = load_model("pneumonia_cnn_model.h5")
```

This can be useful if you deploy the model or share it with others.

## Conclusion and Next Steps

Congratulations! You have built a complete deep learning project for pneumonia detection. By following this README, you successfully:

* Obtained a real-world, large dataset of chest X-rays for pneumonia.
* Preprocessed and augmented the data to be suitable for training a neural network.
* Built a CNN from scratch using Keras and trained it to classify images with high accuracy.
* Evaluated the model’s performance on unseen data, analyzing accuracy as well as precision/recall for a thorough understanding.
* Learned how to use the trained model to predict new samples and how to save/load models.

This project demonstrates the impact of AI in healthcare – an automated pneumonia detector could assist doctors in diagnosis or help screen large numbers of X-rays quickly in under-resourced settings. Of course, such a model would need rigorous clinical validation before deployment, but it’s a valuable proof-of-concept.

**Next Steps and Improvements:**

* **Improve the model:** Try using transfer learning with a pretrained model like **MobileNet, VGG16, or ResNet50**. These models, pre-trained on ImageNet, have learned rich feature representations. By fine-tuning them on the X-ray data, you can often achieve higher accuracy with fewer training epochs. For example, researchers have successfully used transfer learning to reach \~94% accuracy on this task.
* **More data:** The provided dataset is a great start. For even better performance, consider training on larger datasets or combining multiple datasets (e.g., adding adult chest X-ray data if available, or more normal examples to balance the classes).
* **Multi-class classification:** In our project, we treated it as binary classification (pneumonia or not). Pneumonia itself can be caused by bacteria, viruses, etc., and X-rays can show different patterns. A more advanced project could attempt to classify *bacterial vs viral pneumonia* if labeled data is available, or distinguish pneumonia from other chest diseases.
* **Deployment:** You could deploy this model as a simple web application where a user uploads an X-ray image and the model returns a prediction. Frameworks like TensorFlow Lite or TensorFlow\.js could even run the model on mobile devices or in the browser.
* **Model tuning:** Experiment with different image sizes, architectures (more layers or different layer sizes), optimizers (SGD, RMSprop), and learning rate schedules. Use techniques like **early stopping** (stop training when val loss stops improving) and **learning rate decay** to potentially get better results.

By iterating on these improvements, you can further increase the impact and accuracy of your pneumonia detection project. Good luck, and happy coding!

## References

* Paul Mooney, **“Chest X-Ray Images (Pneumonia) Dataset”** – *Kaggle*. (Contains 5,863 pediatric chest X-ray images categorized as Normal/Pneumonia).
* UNICEF Data, **“Pneumonia in Children – Statistics”** (Nov 2024) – Pneumonia is the leading infectious cause of child mortality, killing over 700k children under 5 annually.
* Abhik Jha, **“Pneumonia Chest X-rays — Image Classifier”** – *Medium Article (2019)*. Describes using CNN (fastai/ResNet50) on the same dataset, achieving \~94% accuracy. This demonstrates the efficacy of transfer learning for pneumonia detection.
* Rishabh Nimje, **Project on Chest X-ray Pneumonia Classification** – *GitHub Pages*. Provided code examples for data loading and a simple CNN model, which inspired parts of this implementation guide.
