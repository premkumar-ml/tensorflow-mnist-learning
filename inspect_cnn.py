import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the trained model from disk
print("Loading saved model...")
model = tf.keras.models.load_model('mnist_cnn.keras')
model.summary()

# 2. Load test data
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

# 3. Pick one test image
sample_idx = 7  # try changing this: 0, 1, 42, 100...
sample_image = x_test[sample_idx:sample_idx+1]
actual_digit = y_test[sample_idx]
print(f"\nInspecting a '{actual_digit}'")

# 4. Build an activation model by re-running inputs through each layer
#    This is the Keras 3 way — works regardless of how the model was built
inputs = tf.keras.Input(shape=(28, 28, 1))
x = inputs
outputs = []
layer_names = []
for layer in model.layers:
    x = layer(x)
    if 'conv' in layer.name or 'pool' in layer.name:
        outputs.append(x)
        layer_names.append(layer.name)

activation_model = tf.keras.Model(inputs=inputs, outputs=outputs)

# 5. Get activations for our sample image
activations = activation_model.predict(sample_image, verbose=0)

# 6. Visualize: original image + first 8 filters from each conv/pool layer
fig, axes = plt.subplots(len(layer_names) + 1, 8, figsize=(14, 2.5 * (len(layer_names) + 1)))

# Top row: original image in first cell
axes[0, 0].imshow(sample_image[0, :, :, 0], cmap='gray')
axes[0, 0].set_title(f"Input: digit {actual_digit}", fontsize=10)
axes[0, 0].axis('off')
for j in range(1, 8):
    axes[0, j].axis('off')

# Rows below: first 8 filter activations per layer
for i, (name, activation) in enumerate(zip(layer_names, activations), start=1):
    for j in range(8):
        axes[i, j].imshow(activation[0, :, :, j], cmap='viridis')
        axes[i, j].axis('off')
    axes[i, 0].set_title(f"{name} (filter 0)", fontsize=9)

plt.tight_layout()
plt.savefig('cnn_activations.png', dpi=100, bbox_inches='tight')
print("Saved cnn_activations.png")
plt.show()

# 7. Show the model's prediction
prediction = model.predict(sample_image, verbose=0)
predicted_digit = np.argmax(prediction)
confidence = prediction[0][predicted_digit] * 100
print(f"\nModel prediction: {predicted_digit} ({confidence:.2f}% confident)")
print(f"Actual: {actual_digit}")