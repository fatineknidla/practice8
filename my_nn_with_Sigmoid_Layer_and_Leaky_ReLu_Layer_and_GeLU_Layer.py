import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 1. Chargement des données
# ==========================================

def load_mnist_from_csv(train_csv_path, test_csv_path, val_split=0.1):
    try:
        train_data = pd.read_csv(train_csv_path)
        test_data = pd.read_csv(test_csv_path)
    except FileNotFoundError:
        print("Erreur : Fichiers CSV non trouvés.")
        return None

    y_train_full = train_data.iloc[:, 0].to_numpy(np.int64)
    X_train_full = train_data.iloc[:, 1:].to_numpy(np.float32) / 255.0

    y_test = test_data.iloc[:, 0].to_numpy(np.int64)
    X_test = test_data.iloc[:, 1:].to_numpy(np.float32) / 255.0

    n_val = int(len(X_train_full) * val_split)
    np.random.seed(42)
    val_indices = np.random.choice(len(X_train_full), n_val, replace=False)

    train_mask = np.ones(len(X_train_full), dtype=bool)
    train_mask[val_indices] = False

    X_val = X_train_full[val_indices]
    y_val = y_train_full[val_indices]
    X_train = X_train_full[train_mask]
    y_train = y_train_full[train_mask]

    return X_train, y_train, X_val, y_val, X_test, y_test

# ==========================================
# 2. Structure des Couches (Layers)
# ==========================================

class Layer:
    def forward(self, input): return input
    def backward(self, grad_output): return grad_output

class Dense(Layer):
    def __init__(self, input_units, output_units, learning_rate=0.1, init_type="he"):
        self.learning_rate = learning_rate
        # Initialisation adaptée à l'activation
        if init_type == "he":
            self.weights = np.random.randn(input_units, output_units) * np.sqrt(2.0 / input_units)
        else: # Xavier / Glorot
            self.weights = np.random.randn(input_units, output_units) * np.sqrt(1.0 / input_units)
        self.biases = np.zeros(output_units)

    def forward(self, input):
        self.input = input
        return np.dot(input, self.weights) + self.biases

    def backward(self, grad_output):
        grad_weights = np.dot(self.input.T, grad_output)
        grad_biases = np.sum(grad_output, axis=0)
        grad_input = np.dot(grad_output, self.weights.T)

        self.weights -= self.learning_rate * grad_weights
        self.biases -= self.learning_rate * grad_biases
        return grad_input

# ==========================================
# 3. Fonctions d'Activation
# ==========================================

class ReLU(Layer):
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        return grad_output * (self.input > 0)

class Sigmoid(Layer):
    def forward(self, input):
        self.output = 1 / (1 + np.exp(-np.clip(input, -500, 500))) # Clip pour stabilité
        return self.output

    def backward(self, grad_output):
        return grad_output * (self.output * (1 - self.output))

class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, input):
        self.input = input
        return np.where(input > 0, input, self.alpha * input)

    def backward(self, grad_output):
        dx = np.ones_like(self.input)
        dx[self.input < 0] = self.alpha
        return grad_output * dx

class GELU(Layer):
    def forward(self, input):
        self.input = input
        # Approximation : 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))
        self.output = 0.5 * input * (1 + np.tanh(np.sqrt(2 / np.pi) * (input + 0.044715 * np.power(input, 3))))
        return self.output

    def backward(self, grad_output):
        x = self.input
        cdf = 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * np.power(x, 3))))
        pdf = np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * x**2) * (1 - np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))**2)
        derivative = cdf + 0.5 * x * pdf
        return grad_output * derivative

# ==========================================
# 4. Logique d'Entraînement & Loss
# ==========================================

def softmax_crossentropy_with_logits(logits, labels):
    batch_size = logits.shape[0]
    exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    
    one_hot = np.zeros_like(logits)
    one_hot[np.arange(batch_size), labels] = 1
    
    loss = -np.sum(one_hot * np.log(probs + 1e-9)) / batch_size
    grad = (probs - one_hot) / batch_size
    return loss, grad

def forward(network, X):
    input = X
    for layer in network:
        input = layer.forward(input)
    return input

def predict(network, X):
    logits = forward(network, X)
    return np.argmax(logits, axis=-1)

def train_step(network, X, y):
    # Forward
    input = X
    activations = [X]
    for layer in network:
        input = layer.forward(input)
        activations.append(input)
    
    logits = activations[-1]
    loss, grad = softmax_crossentropy_with_logits(logits, y)

    # Backward
    for i in reversed(range(len(network))):
        grad = network[i].backward(grad)
    return loss

# ==========================================
# 5. Exécution
# ==========================================

def run_mnist_experiment(X_train, y_train, X_val, y_val, epochs=50):
    # Exemple de réseau utilisant les nouvelles couches
    network = [
        Dense(784, 128, learning_rate=0.1, init_type="he"),
        GELU(),
        Dense(128, 64, learning_rate=0.1, init_type="he"),
        LeakyReLU(alpha=0.1),
        Dense(64, 10, learning_rate=0.1, init_type="xavier")
    ]

    print(f"\nDébut de l'entraînement sur {len(X_train)} images...")
    
    for epoch in range(epochs):
        loss = train_step(network, X_train, y_train)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            val_preds = predict(network, X_val)
            acc = np.mean(val_preds == y_val)
            print(f"Époque {epoch+1}/{epochs} | Loss: {loss:.4f} | Val Acc: {acc:.4f}")

if __name__ == "__main__":
    data = load_mnist_from_csv("./mnist_train.csv", "./mnist_test.csv")
    if data:
        run_mnist_experiment(*data[:4])