import tensorflow as tf

# 1. Load MNIST
print("Loading data...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Normalize AND reshape for CNN
# CNNs expect shape (batch, height, width, channels)
# MNIST is grayscale, so channels = 1
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

print(f"Training shape: {x_train.shape}")  # (60000, 28, 28, 1)

# 3. Build the CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    # First convolutional block
    tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Second convolutional block
    tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Flatten and classify
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 4. Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Show the architecture
model.summary()

# 6. Train
print("\nTraining CNN...")
model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1)

# 7. Evaluate
print("\nEvaluating on test set...")
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"\nCNN Test accuracy: {test_accuracy * 100:.2f}%")

# 8. Save the trained model (learning #4 from your list, for free)
model.save('mnist_cnn.keras')
print("Model saved as mnist_cnn.keras")