import tensorflow as tf
import numpy as np
import time

print("Creating imbalanced dataset...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

keep_seven = np.random.rand(len(y_train)) < 0.01
mask = (y_train != 7) | keep_seven
x_train_imb = x_train[mask]
y_train_imb = y_train[mask]

print(f"Original training set: {len(y_train)} samples")
print(f"Imbalanced training set: {len(y_train_imb)} samples")
print(f"Number of 7s: {(y_train_imb == 7).sum()} (was {(y_train == 7).sum()})")

BATCH_SIZE = 128
train_ds = tf.data.Dataset.from_tensor_slices((x_train_imb, y_train_imb)) \
    .shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)) \
    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10)
    ])

def focal_loss(y_true, y_pred, gamma=2.0):
    y_true_onehot = tf.one_hot(y_true, depth=10)
    y_pred_probs = tf.nn.softmax(y_pred)
    p_t = tf.reduce_sum(y_true_onehot * y_pred_probs, axis=-1)
    loss = -tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t + 1e-7)
    return tf.reduce_mean(loss)

def train_model(loss_fn, loss_name, epochs=5):
    model = build_model()
    optimizer = tf.keras.optimizers.Adam()
    train_acc = tf.keras.metrics.SparseCategoricalAccuracy()

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            predictions = model(x, training=True)
            loss = loss_fn(y, predictions)
        gradients = tape.gradient(loss, model.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        train_acc(y, predictions)
        return loss

    print(f"\n--- Training with {loss_name} ---")
    for epoch in range(epochs):
        train_acc.reset_state()
        start = time.time()
        for x, y in train_ds:
            train_step(x, y)
        print(f"Epoch {epoch+1}/{epochs} ({time.time()-start:.1f}s) | Train acc: {train_acc.result()*100:.2f}%")

    preds = np.argmax(model.predict(x_test, verbose=0), axis=1)
    print(f"\nPer-class test accuracy ({loss_name}):")
    for digit in range(10):
        class_mask = y_test == digit
        correct = (preds[class_mask] == digit).sum()
        total = class_mask.sum()
        marker = " <-- rare class" if digit == 7 else ""
        print(f"  Digit {digit}: {correct}/{total} ({correct/total*100:.2f}%){marker}")

    overall = (preds == y_test).mean() * 100
    print(f"Overall test accuracy: {overall:.2f}%")
    return model

standard_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
train_model(standard_loss, "Standard Cross-Entropy")
train_model(focal_loss, "Focal Loss (gamma=2)")