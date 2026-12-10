import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import cv2
import os
import warnings
warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser(description="Train and evaluate facial emotion models.")
parser.add_argument(
    "--smoke-test",
    action="store_true",
    help="Run one epoch per model on a small, balanced dataset sample.",
)
args = parser.parse_args()

# Setting here for random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("Setup complete! TensorFlow version:", tf.__version__)
print("Keras version:", tf.keras.__version__)


# Finding the dataset directories
project_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(project_dir, 'Data', 'train')
test_dir = os.path.join(project_dir, 'Data', 'test')

print(f"Training directory: {train_dir}")
print(f"Test directory: {test_dir}")

# Counting images in each emotion category
print("=== DATASET STRUCTURE ANALYSIS ===")
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

print("\n--- TRAINING SET ---")
train_counts = {}
total_train = 0

for emotion in emotion_labels:
    emotion_path = os.path.join(train_dir, emotion)
    if os.path.exists(emotion_path):
        count = len([f for f in os.listdir(emotion_path) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        train_counts[emotion] = count
        total_train += count
        print(f"{emotion.capitalize()}: {count} images")
    else:
        train_counts[emotion] = 0
        print(f"{emotion.capitalize()}: Directory not found")

print(f"Total training images: {total_train}")

print("\n--- TEST SET ---")
test_counts = {}
total_test = 0

for emotion in emotion_labels:
    emotion_path = os.path.join(test_dir, emotion)
    if os.path.exists(emotion_path):
        count = len([f for f in os.listdir(emotion_path) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        test_counts[emotion] = count
        total_test += count
        print(f"{emotion.capitalize()}: {count} images")
    else:
        test_counts[emotion] = 0
        print(f"{emotion.capitalize()}: Directory not found")

print(f"Total test images: {total_test}")
print(f"Total dataset size: {total_train + total_test}")

# Creating visualizations of the dataset distribution
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Training the set distribution
emotions = list(train_counts.keys())
train_values = list(train_counts.values())

axes[0, 0].bar(emotions, train_values, color='lightblue', alpha=0.7)
axes[0, 0].set_title('Training Set - Emotion Distribution', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Emotions')
axes[0, 0].set_ylabel('Number of Images')
axes[0, 0].tick_params(axis='x', rotation=45)

# Testing the set distribution
test_values = list(test_counts.values())
axes[0, 1].bar(emotions, test_values, color='lightcoral', alpha=0.7)
axes[0, 1].set_title('Test Set - Emotion Distribution', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Emotions')
axes[0, 1].set_ylabel('Number of Images')
axes[0, 1].tick_params(axis='x', rotation=45)

# The Combined comparison
x = np.arange(len(emotions))
width = 0.35
axes[1, 0].bar(x - width/2, train_values, width, label='Training', alpha=0.7)
axes[1, 0].bar(x + width/2, test_values, width, label='Test', alpha=0.7)
axes[1, 0].set_title('Train vs Test Distribution', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Emotions')
axes[1, 0].set_ylabel('Number of Images')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(emotions, rotation=45)
axes[1, 0].legend()

total_counts = [train_counts[emotion] + test_counts[emotion] for emotion in emotions]
axes[1, 1].pie(total_counts, labels=emotions, autopct='%1.1f%%', startangle=90)
axes[1, 1].set_title('Overall Emotion Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()


# Displaying sample images from each emotion category
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.ravel()

for i, emotion in enumerate(emotion_labels):
    emotion_path = os.path.join(train_dir, emotion)
    if os.path.exists(emotion_path):
        image_files = [f for f in os.listdir(emotion_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if image_files:
            # Loading and displaying first image
            img_path = os.path.join(emotion_path, image_files[0])
            img = load_img(img_path, color_mode='grayscale')
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f'{emotion.capitalize()}', fontsize=12, fontweight='bold')
            axes[i].axis('off')
        else:
            axes[i].text(0.5, 0.5, 'No images', ha='center', va='center')
            axes[i].set_title(f'{emotion.capitalize()}', fontsize=12, fontweight='bold')
            axes[i].axis('off')


if len(emotion_labels) < 8:
    axes[-1].axis('off')

plt.tight_layout()
plt.show()

def load_images_from_directory(directory, img_size=48, samples_per_class=None):
    """Load images from directory structure"""
    images = []
    labels = []
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Dataset directory not found: {directory}")
    
    for emotion_idx, emotion in enumerate(emotion_labels):
        emotion_path = os.path.join(directory, emotion)
        if not os.path.isdir(emotion_path):
            raise FileNotFoundError(f"Emotion directory not found: {emotion_path}")
        image_files = sorted(
            f for f in os.listdir(emotion_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        )
        if samples_per_class is not None:
            if len(image_files) < samples_per_class:
                raise ValueError(
                    f"Expected at least {samples_per_class} images for {emotion} "
                    f"in {directory}, found {len(image_files)}"
                )
            sample_indices = np.random.RandomState(42 + emotion_idx).choice(
                len(image_files), samples_per_class, replace=False
            )
            image_files = [image_files[index] for index in sample_indices]

        for img_file in image_files:
            img_path = os.path.join(emotion_path, img_file)
            try:
                img = load_img(img_path, color_mode='grayscale', target_size=(img_size, img_size))
                img_array = img_to_array(img) / 255.0  # Normalize to [0,1]
                images.append(img_array)
                labels.append(emotion_idx)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
    
    return np.array(images), np.array(labels, dtype=np.int64)

def preprocess_images(images):
    """Apply preprocessing techniques to images"""
    processed_images = []
    
    for img in images:
        # Converting into uint8 for OpenCV operations
        img_uint8 = (img.squeeze() * 255).astype(np.uint8)
        
        # Applying histogram equalization for better contrast
        img_eq = cv2.equalizeHist(img_uint8)
        
        # Applying Gaussian blur to reduce noise
        img_blur = cv2.GaussianBlur(img_eq, (3, 3), 0)
        
        # Normalizing back to [0,1] and reshaping
        img_normalized = img_blur.astype(np.float32) / 255.0
        processed_images.append(img_normalized.reshape(48, 48, 1))
    
    return np.array(processed_images)


# Loading the training and the testing data
print("Loading training data...")
samples_per_class = 8 if args.smoke_test else None
X_train, y_train = load_images_from_directory(
    train_dir, samples_per_class=samples_per_class
)
print(f"Loaded {len(X_train)} training images")

print("Loading test data...")
test_samples_per_class = 4 if args.smoke_test else None
X_test, y_test = load_images_from_directory(
    test_dir, samples_per_class=test_samples_per_class
)
print(f"Loaded {len(X_test)} test images")

if any(np.bincount(y_train, minlength=len(emotion_labels)) < 2):
    raise ValueError("Each emotion needs at least two valid training images.")
if any(np.bincount(y_test, minlength=len(emotion_labels)) == 0):
    raise ValueError("Each emotion needs at least one valid test image.")

print("Preprocessing images...")
X_train = preprocess_images(X_train)
X_test = preprocess_images(X_test)


# Converting labels into categorical
y_train_cat = tf.keras.utils.to_categorical(y_train, len(emotion_labels))

X_train, X_val, y_train_cat, y_val_cat = train_test_split(
    X_train, y_train_cat, test_size=0.2, random_state=42, stratify=y_train
)

print(f"Final dataset sizes:")
print(f"Training: {X_train.shape[0]} images")
print(f"Validation: {X_val.shape[0]} images") 
print(f"Test: {X_test.shape[0]} images")

# Creating the data generators with augmentation
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator()
test_datagen = ImageDataGenerator()

# Fitting the generators
train_generator = train_datagen.flow(X_train, y_train_cat, batch_size=32)
val_generator = val_datagen.flow(X_val, y_val_cat, batch_size=32)

print("Data augmentation setup complete!")

# Creating the simple CNN model from scratch
def create_simple_cnn():
    """Create a simple CNN model from scratch"""
    model = models.Sequential()
    
    # First convolutional block
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Second convolutional block
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Third convolutional block
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Fourth convolutional block
    model.add(layers.Conv2D(256, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.5))
    
    # Flatten and dense the layers
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(len(emotion_labels), activation='softmax'))
    
    return model

# Creating and compiling the model
print("Creating Simple CNN model...")
simple_cnn = create_simple_cnn()


simple_cnn.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Displaying the model architecture
simple_cnn.summary()

# Defining some callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'best_simple_cnn.keras',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Training the model
print("Training Simple CNN model...")
history_simple = simple_cnn.fit(
    train_generator,
    steps_per_epoch=int(np.ceil(len(X_train) / 32)),
    epochs=1 if args.smoke_test else 20,
    validation_data=val_generator,
    validation_steps=int(np.ceil(len(X_val) / 32)),
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

def create_resnet_model():
    """Create model using ResNet50 as base"""
    # Loading the pre-trained ResNet50 (without top layers)
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(48, 48, 3)  # ResNet expects 3 channels
    )
    
    # Freezing the base model layers
    base_model.trainable = False

    model = models.Sequential([
        layers.Input(shape=(48, 48, 1)),
        # Converting the grayscale to RGB
        layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1)),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(len(emotion_labels), activation='softmax')
    ])
    
    return model

# Creating the ResNet model
print("Creating ResNet50 model...")
resnet_model = create_resnet_model()

resnet_model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

resnet_model.summary()

# Defining some callbacks for ResNet
checkpoint_resnet = ModelCheckpoint(
    'best_resnet.keras',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Training the ResNet model
print("Training ResNet50 model...")
history_resnet = resnet_model.fit(
    train_generator,
    steps_per_epoch=int(np.ceil(len(X_train) / 32)),
    epochs=1 if args.smoke_test else 20,
    validation_data=val_generator,
    validation_steps=int(np.ceil(len(X_val) / 32)),
    callbacks=[early_stopping, reduce_lr, checkpoint_resnet],
    verbose=1
)

def create_vgg_model():
    """Create model using VGG16 as base"""
    # Load pre-trained VGG16 (without top layers)
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=(48, 48, 3)
    )
    

    base_model.trainable = False
    
    # Adding some custom layers on top
    model = models.Sequential([
        layers.Input(shape=(48, 48, 1)),
        # Converting the grayscale to RGB
        layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1)),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(len(emotion_labels), activation='softmax')
    ])
    
    return model

# Creating the VGG model
print("Creating VGG16 model...")
vgg_model = create_vgg_model()

vgg_model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Training the VGG model
print("Training VGG16 model...")
checkpoint_vgg = ModelCheckpoint(
    'best_vgg.keras',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

history_vgg = vgg_model.fit(
    train_generator,
    steps_per_epoch=int(np.ceil(len(X_train) / 32)),
    epochs=1 if args.smoke_test else 20,
    validation_data=val_generator,
    validation_steps=int(np.ceil(len(X_val) / 32)),
    callbacks=[early_stopping, reduce_lr, checkpoint_vgg],
    verbose=1
)



def plot_training_history(history, model_name):
    """Plot training and validation metrics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plotting the accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title(f'{model_name} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    

    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title(f'{model_name} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

# Plotting the training histories
plot_training_history(history_simple, 'Simple CNN')
plot_training_history(history_resnet, 'ResNet50')
plot_training_history(history_vgg, 'VGG16')



def evaluate_model(model, X_test, y_test, model_name):
    """Comprehensive model evaluation"""
    print(f"\n=== {model_name} EVALUATION ===")
    
    # Predicting on the test set
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Calculating metrics
    accuracy = accuracy_score(y_test, y_pred_classes)
    precision = precision_score(y_test, y_pred_classes, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred_classes, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred_classes, average='weighted', zero_division=0)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # The Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred_classes,
        labels=range(len(emotion_labels)),
        target_names=emotion_labels,
        zero_division=0,
    ))
    

    cm = confusion_matrix(y_test, y_pred_classes, labels=range(len(emotion_labels)))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=emotion_labels, yticklabels=emotion_labels)
    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    
    return accuracy, precision, recall, f1

# Evaluating all the models
simple_metrics = evaluate_model(simple_cnn, X_test, y_test, 'Simple CNN')
resnet_metrics = evaluate_model(resnet_model, X_test, y_test, 'ResNet50')
vgg_metrics = evaluate_model(vgg_model, X_test, y_test, 'VGG16')

# Creating comparison dataframe
comparison_df = pd.DataFrame({
    'Model': ['Simple CNN', 'ResNet50', 'VGG16'],
    'Accuracy': [simple_metrics[0], resnet_metrics[0], vgg_metrics[0]],
    'Precision': [simple_metrics[1], resnet_metrics[1], vgg_metrics[1]],
    'Recall': [simple_metrics[2], resnet_metrics[2], vgg_metrics[2]],
    'F1-Score': [simple_metrics[3], resnet_metrics[3], vgg_metrics[3]]
})

print("\n=== MODEL COMPARISON ===")
print(comparison_df.round(4))

# Plotting the comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
for i, metric in enumerate(metrics):
    ax = axes[i//2, i%2]
    ax.bar(comparison_df['Model'], comparison_df[metric], alpha=0.7)
    ax.set_title(f'{metric} Comparison')
    ax.set_ylabel(metric)
    ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()


