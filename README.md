\# TensorFlow MNIST Learning



Hands-on TensorFlow 2.21 projects built while learning the core deep learning workflow — from simple linear regression to custom training loops with focal loss for imbalanced data.



\## Projects



| File | Description | Test Accuracy |

|------|-------------|---------------|

| `first\_model.py` | Simple regression (`y = 2x + 1`) with a single-neuron dense network | — |

| `mnist.py` | Dense neural network for handwritten digit classification | 97.63% |

| `cnn\_mnist.py` | Convolutional neural network with 2 Conv2D + MaxPooling blocks | \*\*99.09%\*\* |

| `inspect\_cnn.py` | Extracts and visualizes intermediate activations to interpret what the CNN learned | — |

| `focal\_loss\_mnist.py` | Custom training loop with focal loss and gradient clipping on a simulated imbalanced dataset (rare class = 1% of training data) | 96.54% overall, 74% on rare class |



\## Key Techniques Demonstrated



\- \*\*Keras Sequential API\*\* — model building with Dense, Conv2D, MaxPooling, Dropout layers

\- \*\*tf.data pipelines\*\* — efficient batching, shuffling, and prefetching

\- \*\*Model persistence\*\* — saving and loading trained models with the `.keras` format

\- \*\*Activation visualization\*\* — interpretable AI by inspecting intermediate layer outputs

\- \*\*Custom training loops\*\* — manual forward pass, gradient computation, and weight updates using `tf.GradientTape`

\- \*\*`@tf.function` graph compilation\*\* — for performance-optimized training steps

\- \*\*Custom loss functions\*\* — implementing focal loss from scratch for class imbalance

\- \*\*Gradient clipping\*\* — `tf.clip\_by\_global\_norm` for training stability



\## Tech Stack



\- Python 3.13

\- TensorFlow 2.21

\- Keras 3.14

\- NumPy, Matplotlib



\## How to Run



```bash

\# Create and activate a virtual environment

python -m venv tf\_env

tf\_env\\Scripts\\activate  # Windows

\# source tf\_env/bin/activate  # macOS/Linux



\# Install dependencies

pip install tensorflow matplotlib numpy



\# Run any script

python cnn\_mnist.py

```



\## Results Highlight — Focal Loss vs Cross-Entropy on Imbalanced Data



Simulated fraud-detection-style imbalance by keeping only 1% of the "7" class in training data. Focal loss with `gamma=2` significantly improves minority class recall compared to standard cross-entropy, while preserving majority class accuracy — a critical technique for real-world imbalanced classification problems such as fraud and anomaly detection.



\## Author



\*\*Premkumar Narla\*\* — AI/ML Engineer 

\[LinkedIn](https://linkedin.com/in/premkumar2905) · \[GitHub](https://github.com/premkumar-ml)

