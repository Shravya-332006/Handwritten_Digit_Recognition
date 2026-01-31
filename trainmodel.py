import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

print("Loading MNIST dataset...")
# 1. Load Data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Pre-process Data
# Reshape to (num_samples, 28, 28, 1) and normalize
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# One-hot encode labels (optional, but good practice for categorical_crossentropy)
# y_train = to_categorical(y_train, 10)
# y_test = to_categorical(y_test, 10)
# Note: We will use 'sparse_categorical_crossentropy' so we don't need to one-hot encode

print("Building CNN model...")
# 3. Build the CNN Model
model = Sequential([
    # Convolutional layer 1
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Convolutional layer 2
    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Flatten the feature maps
    Flatten(),
    
    # Fully connected dense layer
    Dense(128, activation='relu'),
    Dropout(0.5),
    
    # Output layer
    Dense(10, activation='softmax') # 10 classes (digits 0-9)
])

# 4. Compile the Model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy', # Use this if labels are integers
              metrics=['accuracy'])

print("Training the model...")
# 5. Train the Model
model.fit(x_train, y_train,
          batch_size=128,
          epochs=10,
          validation_data=(x_test, y_test))

# 6. Save the Model
model.save('mnist_cnn_model.h5')
print("Model trained and saved as 'mnist_cnn_model.h5'")