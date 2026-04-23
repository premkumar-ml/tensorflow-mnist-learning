import tensorflow as tf

# A simple variable we want to optimize
x = tf.Variable(3.0)

# Record operations with GradientTape
with tf.GradientTape() as tape:
    y = x ** 2  # y = x squared

# Ask the tape: "what's dy/dx when x=3?"
gradient = tape.gradient(y, x)

print(f"x = {x.numpy()}")
print(f"y = x^2 = {y.numpy()}")
print(f"dy/dx = 2x = {gradient.numpy()}")