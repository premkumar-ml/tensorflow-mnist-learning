import tensorflow as tf

# 1. Load MNIST (70,000 handwritten digit images)
print("Loading data...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Normalize pixel values from 0-255 to 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

print(f"Training images: {x_train.shape}")
print(f"Test images: {x_test.shape}")

# 3. Build the model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 4. Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Show structure
model.summary()

# 6. Train for 5 epochs
print("\nTraining...")
model.fit(x_train, y_train, epochs=5)

# 7. Evaluate
print("\nEvaluating on test set...")
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"\nTest accuracy: {test_accuracy * 100:.2f}%")