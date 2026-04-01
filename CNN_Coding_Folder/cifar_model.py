import numpy as np
import matplotlib.pyplot as plt




# Baseline Methods (Brief Notes):
#For msot of this I just went through the sklearn documentation about how to test the splits. A lot of code i got from my own code regarding xgboost, especially the test train splits
# and the classification for each things (similar to features I want to extract) It took a bit to figure out how to do the conversion and pooling since it isn't up front in a lot of texts
# the confusion matrix was something I thought would help with visually seeing how the data works,
# 
 

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import tensorflow as tf
from tensorflow.keras import datasets, layers, models

#loading training/testing from cifar10 dataset
(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()

#makes 0-1, since pixels 0-255 become a value from 0-1
#prevents large gradients
X_train = X_train / 255.0
X_test = X_test / 255.0

#makes 1D
y_train = y_train.flatten()
y_test = y_test.flatten()

#different image types
class_names = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

#models
#sequential means layer by layer
model = models.Sequential([
    #32 filter, filter 3x3 (RGB), edges, corners, textures
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    #shrinks it by making the max value 2x2 blocks
    layers.MaxPooling2D((2, 2)),
    #64 filters as oppposed to 32. Shapes/object parts.
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    #combinations
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

#optimizer=adam controls how weights are updated during training
model.compile(
    optimizer='adam',
    #0-9 on how wrong predictions are
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#training
model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

#prediction
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

#metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\n CNN Results \n")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

#each image broken down by precision, recall, f1-score, and support.
print("\n Each Image Report")
print(classification_report(y_test, y_pred, target_names=class_names))

#confusion matrix (scikit-learn)
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

#labeling everything
plt.xticks(range(len(class_names)), class_names, rotation=45)
plt.yticks(range(len(class_names)), class_names)

#numbers for each image.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.show()