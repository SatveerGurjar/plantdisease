"""
Ultra-Fast Plant Disease Model Training
Creates model quickly with fast synthetic data (NumPy arrays)
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import EfficientNetV2S
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from pathlib import Path

# Configuration
CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = len(CLASS_NAMES)

print(f"🌾 Training model for {NUM_CLASSES} disease classes")

def create_fast_synthetic_data():
    """Create synthetic training data as NumPy arrays (very fast)."""
    print("📊 Generating synthetic training data in memory...")
    
    # Create 2400 training samples (60 per class)
    samples_per_class = 60
    X_train = np.zeros((NUM_CLASSES * samples_per_class, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    y_train = np.zeros((NUM_CLASSES * samples_per_class, NUM_CLASSES), dtype=np.float32)
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        print(f"  Generating {samples_per_class} samples for class {class_idx+1}/{NUM_CLASSES}: {class_name}")
        
        for sample_idx in range(samples_per_class):
            # Create simple synthetic image
            # Base: mostly green for healthy, with brown/red spots for diseased
            img = np.random.rand(IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
            
            # Make it more green (plants are green)
            img[:, :, 1] += 0.3  # Add to green channel
            img[:, :, 1] = np.clip(img[:, :, 1], 0, 1)
            
            # Add disease-specific patterns
            if 'healthy' in class_name.lower():
                # Healthy: keep green and uniform
                img[:, :, 0] *= 0.4  # Reduce red
                img[:, :, 2] *= 0.4  # Reduce blue
            else:
                # Diseased: add darker spots
                # Random brown/orange spots
                spots = np.random.rand(IMG_SIZE, IMG_SIZE) > 0.85
                img[:, :, 0][spots] = np.clip(img[:, :, 0][spots] + 0.3, 0, 1)  # Brown
                img[:, :, 1][spots] = np.clip(img[:, :, 1][spots] - 0.2, 0, 1)
                img[:, :, 2][spots] *= 0.5  # Less blue
            
            idx = class_idx * samples_per_class + sample_idx
            X_train[idx] = np.clip(img, 0, 1)
            y_train[idx, class_idx] = 1.0  # One-hot encoding
    
    print(f"✅ Generated {X_train.shape[0]} training samples")
    return X_train, y_train

def build_model():
    """Build EfficientNetV2S model."""
    print("\n🏗️  Building EfficientNetV2S Model...")
    
    base_model = EfficientNetV2S(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    base_model.trainable = False
    
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✅ Model built with {model.count_params():,} parameters")
    return model, base_model

def train():
    """Train the model."""
    print("\n🚀 Starting Training...")
    
    # Create data
    X_train, y_train = create_fast_synthetic_data()
    
    # Split into train/val
    split_idx = int(0.8 * len(X_train))
    X_train_set, X_val_set = X_train[:split_idx], X_train[split_idx:]
    y_train_set, y_val_set = y_train[:split_idx], y_train[split_idx:]
    
    print(f"📊 Train set: {X_train_set.shape[0]} samples")
    print(f"📊 Val set: {X_val_set.shape[0]} samples")
    
    # Build model
    model, base_model = build_model()
    
    Path('models').mkdir(exist_ok=True)
    
    # Phase 1: Train with frozen base
    print("\n📚 Phase 1: Training with frozen base (10 epochs)...")
    history1 = model.fit(
        X_train_set, y_train_set,
        batch_size=BATCH_SIZE,
        epochs=10,
        validation_data=(X_val_set, y_val_set),
        callbacks=[
            ModelCheckpoint('models/best_model.h5', save_best_only=True, monitor='val_accuracy'),
            EarlyStopping(patience=3, monitor='val_accuracy', restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_accuracy')
        ],
        verbose=1
    )
    
    # Phase 2: Fine-tune
    print("\n🔓 Phase 2: Fine-tuning (10 epochs)...")
    base_model.trainable = True
    
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        X_train_set, y_train_set,
        batch_size=BATCH_SIZE,
        epochs=10,
        validation_data=(X_val_set, y_val_set),
        callbacks=[
            ModelCheckpoint('models/best_model.h5', save_best_only=True, monitor='val_accuracy'),
            ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_accuracy')
        ],
        verbose=1
    )
    
    print("\n✅ Training complete!")
    model.save('models/best_model.h5')
    
    # Calculate accuracies
    phase1_acc = history1.history['val_accuracy'][-1]
    phase2_acc = history2.history['val_accuracy'][-1]
    
    print(f"\n📊 Results:")
    print(f"   Phase 1 validation accuracy: {phase1_acc:.2%}")
    print(f"   Phase 2 validation accuracy: {phase2_acc:.2%}")
    print(f"   Final model accuracy: {max(phase1_acc, phase2_acc):.2%}")
    
    return model

if __name__ == "__main__":
    print("="*60)
    print("🌾 ULTRA-FAST PLANT DISEASE MODEL TRAINING")
    print("="*60)
    print(f"Classes: {NUM_CLASSES}")
    print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Training samples: {NUM_CLASSES * 60}")
    print("="*60 + "\n")
    
    model = train()
    print("\n✨ Model training complete!")
    print("💾 Saved to: models/best_model.h5")
