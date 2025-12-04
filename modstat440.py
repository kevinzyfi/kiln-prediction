import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split

random.seed(440)
np.random.seed(440)
tf.random.set_seed(440)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

# Preview a sample image 
sample_path = 'train/K0000.png'
if os.path.exists(sample_path):
    im1 = Image.open(sample_path)

    plt.imshow(im1)
    plt.axis('off')
    plt.title("Original K0000")
    plt.show()

# Image loading and preprocessing
D = 512 # 256 recommended but 512 works for me, this took an hour

if os.path.exists(sample_path):
    im2 = im1.copy()
    im2 = im2.resize((D, D), Image.Resampling.LANCZOS)
    fr1 = np.asarray(im2)

    plt.imshow(im2)
    plt.axis('off')
    plt.title(f"Resized to {D}x{D}")
    plt.show()

# Training labels
Ytr = pd.read_csv("train/data.csv")["label"].values.astype(np.float32)

Itr = range(0, 1617)
Ntr = len(Itr)

Xtr = np.empty([Ntr, D, D, 3], dtype=np.float32)

print("Loading training images")
for i in range(Ntr):
    if i % 200 == 0:
        print(f"{i} / {Ntr}")
    img_path = 'train/K%04d.png' % i
    im1 = Image.open(img_path)
    im2 = im1.copy()
    im2 = im2.resize((D, D), Image.Resampling.LANCZOS)
    Xtr[i] = preprocess_input(np.array(im2, dtype=np.float32))

# Test images
test_range = range(1617, 2341)
Nte = len(test_range)
Xte = np.empty([Nte, D, D, 3], dtype=np.float32)

print("Loading test images")
for j, i in enumerate(test_range):
    if j % 100 == 0:
        print(f"{j} / {Nte}")
    img_path = 'test/K%04d.png' % i
    im1 = Image.open(img_path)
    im2 = im1.copy()
    im2 = im2.resize((D, D), Image.Resampling.LANCZOS)
    Xte[j] = preprocess_input(np.array(im2, dtype=np.float32))

print("Train images loaded:", Xtr.shape)
print("Test images loaded:", Xte.shape)

# Class weights (to handle imbalance)
unique, counts = np.unique(Ytr, return_counts=True)
class_counts = dict(zip(unique, counts))
print("Class counts:", class_counts)

total = len(Ytr)
class_weight = {cls: total / (len(unique) * count) for cls, count in class_counts.items()}
print("Class weights:", class_weight)

# Train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    Xtr, Ytr,
    test_size=0.2,
    random_state=440,
    stratify=Ytr
)
print("Train set:", X_train.shape, "Val set:", X_val.shape)


# Data augmentation
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest',
    brightness_range=[0.8, 1.2],
    channel_shift_range=10.0
)

val_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(
    X_train,
    y_train,
    batch_size=32,
    shuffle=True
)

val_generator = val_datagen.flow(
    X_val,
    y_val,
    batch_size=32,
    shuffle=False
)

# EfficientNetB0 base with custom head
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(D, D, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Callbacks
checkpoint_path = "best_efficientnet_b0.keras"

callbacks = [
    ModelCheckpoint(
        checkpoint_path,
        monitor='val_auc',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_auc',
        mode='max',
        patience=4,
        restore_best_weights=True,
        verbose=1
    )
]

# Phase 1
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=[
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.BinaryAccuracy(name='acc', threshold=0.5)
    ]
)

print("Starting Phase 1 training")
history_phase1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=8,
    class_weight=class_weight,
    callbacks=callbacks
)

# Phase 2
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=[
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.BinaryAccuracy(name='acc', threshold=0.5)
    ]
)

print("Starting Phase 2 training")
history_phase2 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    class_weight=class_weight,
    callbacks=callbacks
)

model.load_weights(checkpoint_path)

# Analyse validation: pick best threshold for accuracy
print("Computing best threshold on validation set")
val_probs = model.predict(X_val, batch_size=32).flatten()

thresholds = np.linspace(0.1, 0.9, 81)
best_thr = 0.5
best_acc = 0.0

for t in thresholds:
    preds = (val_probs >= t).astype(np.float32)
    acc = (preds == y_val).mean()
    if acc > best_acc:
        best_acc = acc
        best_thr = t

print(f"Best val accuracy: {best_acc:.4f} at threshold {best_thr:.3f}")

# Test-time augmentation for predictions
def predict_tta(model, X, n=5, batch_size=32):

    all_preds = []
    for _ in range(n):
        X_aug = X.copy()
        # Random horizontal flip
        flip_mask = np.random.rand(len(X_aug)) < 0.5
        X_aug[flip_mask] = X_aug[flip_mask, :, ::-1, :]
        preds = model.predict(X_aug, batch_size=batch_size, verbose=0).flatten()
        all_preds.append(preds)
    return np.mean(all_preds, axis=0)


print("Predicting on test set with TTA")
scores = predict_tta(model, Xte, n=5, batch_size=32)

results = pd.DataFrame({
    "index": [f"K{i}" for i in test_range],
    "score": scores
})

out_name = "predictions_Kilns.csv"
results.to_csv(out_name, index=False)

print(f"Saved predictions to {out_name}")
print(results.head())

# Plot training curves
plt.figure()
plt.plot(history_phase1.history['auc'], label='Phase1 train AUC')
plt.plot(history_phase1.history['val_auc'], label='Phase1 val AUC')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.title('Training AUC for Phase 1')
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.plot(history_phase2.history['auc'], label='Phase2 train AUC')
plt.plot(history_phase2.history['val_auc'], label='Phase2 val AUC')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.title('Training AUC for Phase 2')
plt.legend()
plt.grid(True)
plt.show()

model.summary()
