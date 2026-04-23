import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Load data again
print("Loading data...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0

# 2. Rebuild and train the same model (quick — 3 epochs this time)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Training quickly...")
model.fit(x_train, y_train, epochs=3, verbose=1)

# 3. Pick 9 random test images and predict
print("\nMaking predictions on 9 test images...")
indices = np.random.choice(len(x_test), 9, replace=False)
images = x_test[indices]
true_labels = y_test[indices]
predictions = model.predict(images)
predicted_labels = np.argmax(predictions, axis=1)

# 4. Show them in a 3x3 grid
fig, axes = plt.subplots(3, 3, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i], cmap='gray')
    confidence = predictions[i][predicted_labels[i]] * 100
    correct = predicted_labels[i] == true_labels[i]
    color = 'green' if correct else 'red'
    ax.set_title(
        f"Predicted: {predicted_labels[i]} ({confidence:.1f}%)\nActual: {true_labels[i]}",
        color=color, fontsize=10
    )
    ax.axis('off')

plt.tight_layout()
plt.savefig('predictions.png', dpi=100, bbox_inches='tight')
print("Saved predictions.png — opening it now...")
plt.show()