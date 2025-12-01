from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# Dataset directory (must contain two folders: 'green' and 'blue')
train_dir = 'dataset'

# Data preprocessing and augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    brightness_range=[0.8, 1.2],
    zoom_range=0.3,
    shear_range=0.3,
    horizontal_flip=True,
    vertical_flip=True
)

# Training data generator
train_data = datagen.flow_from_directory(
    directory=train_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode='binary',
    subset='training',
    shuffle=True
)

# Validation data generator
val_data = datagen.flow_from_directory(
    directory=train_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# Use MobileNetV2 as the feature extractor
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(128, 128, 3)
)
base_model.trainable = False  # Freeze convolutional base

# Add custom classifier
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=25
)

# Save the model
model.save('waste_model.h5')
print("✅ Model trained and saved as waste_model.h5")
