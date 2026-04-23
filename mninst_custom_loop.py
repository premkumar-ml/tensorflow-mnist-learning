import tensorflow as tf
import time

# 1. Load data
print("Loading data...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# 2. Build batched datasets using tf.data (production pattern)
BATCH_SIZE = 128
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
    .shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# 3. Build the same CNN as before
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10)  # NOTE: no softmax here — we use from_logits=True below
])

# 4. Manually define loss, optimizer, and metrics
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = tf.keras.optimizers.Adam()

train_loss = tf.keras.metrics.Mean(name='train_loss')
train_acc = tf.keras.metrics.SparseCategoricalAccuracy(name='train_acc')
test_loss = tf.keras.metrics.Mean(name='test_loss')
test_acc = tf.keras.metrics.SparseCategoricalAccuracy(name='test_acc')

# 5. Define one training step — THIS IS THE HEART OF IT
@tf.function  # compiles this function to a fast graph
def train_step(images, labels):
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)     # 1. Forward pass
        loss = loss_fn(labels, predictions)            # 2. Compute loss

    gradients = tape.gradient(loss, model.trainable_variables)  # 3. Backward pass
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))  # 4. Update

    train_loss(loss)
    train_acc(labels, predictions)

# 6. Define one test step (no gradients needed)
@tf.function
def test_step(images, labels):
    predictions = model(images, training=False)
    loss = loss_fn(labels, predictions)
    test_loss(loss)
    test_acc(labels, predictions)

# 7. The training loop — YOU are the trainer now, not .fit()
EPOCHS = 5
for epoch in range(EPOCHS):
    # Reset metrics at the start of each epoch
    train_loss.reset_state()
    train_acc.reset_state()
    test_loss.reset_state()
    test_acc.reset_state()

    start = time.time()

    # Loop through all training batches
    for images, labels in train_ds:
        train_step(images, labels)

    # Loop through all test batches
    for images, labels in test_ds:
        test_step(images, labels)

    elapsed = time.time() - start
    print(
        f"Epoch {epoch+1}/{EPOCHS} ({elapsed:.1f}s) | "
        f"Train loss: {train_loss.result():.4f}, acc: {train_acc.result()*100:.2f}% | "
        f"Test loss: {test_loss.result():.4f}, acc: {test_acc.result()*100:.2f}%"
    )

print("\nDone! You just trained a model without .fit() — you wrote the loop yourself.")