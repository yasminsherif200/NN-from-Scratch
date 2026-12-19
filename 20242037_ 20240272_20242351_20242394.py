import numpy as np

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def load_data(path):
    train = np.loadtxt(path + "/fashion-mnist_train.csv", delimiter=",", skiprows=1, dtype=np.float32)
    test = np.loadtxt(path + "/fashion-mnist_test.csv", delimiter=",", skiprows=1, dtype=np.float32)
    data = np.vstack([train, test])      # 70,000 rows

    y = data[:, 0].astype(int)           # first column = label
    X = data[:, 1:]                      # other 784 columns = pixels

    print("X shape:", X.shape, " y shape:", y.shape)
    return X, y

def check_data(X, y):
    print("Missing values:", np.isnan(X).sum())
    print("Pixel range:", X.min(), "to", X.max())
    print("Labels found:", np.unique(y))
    print("Images per class:", np.bincount(y))

def clean_data(X, y):
    valid = (~np.isnan(X).any(axis=1)
             & (X >= 0).all(axis=1) & (X <= 255).all(axis=1)
             & (y >= 0) & (y <= 9))
    X, y = X[valid], y[valid]
    print("Removed invalid rows:", (~valid).sum())

    _, keep = np.unique(X, axis=0, return_index=True)
    keep = np.sort(keep)
    print("Removed duplicate images:", len(X) - len(keep))
    return X[keep], y[keep]

def split_data(X, y):
    np.random.seed(42)                      
    order = np.random.permutation(len(X))
    X, y = X[order], y[order]

    a = int(0.70 * len(X))                 
    b = int(0.85 * len(X))                 

             # Split into train, validation, test sets
    return X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:]

def preprocess(X, mean=None): #scale pixel values to [0, 1] and subtract mean
    X = X / 255.0
    if mean is None:
        mean = X.mean(axis=0)
    return X - mean, mean


def evaluate(X_test, y_test, params, activation):
    probs, cache = forward(X_test, params, activation)   # Person 2's function
    y_pred = np.argmax(probs, axis=1)

    accuracy = np.mean(y_pred == y_test)

    # confusion matrix: rows = true class, columns = predicted class
    cm = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_test, y_pred):
        cm[true, pred] += 1

    print("Test accuracy: {:.2f}%".format(accuracy * 100))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(cm)
    return accuracy, cm

def _ask_int(message, minimum=1):
    while True:
        text = input(message).strip()
        try:
            value = int(text)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if value < minimum:
            print("The number must be at least", minimum)
            continue
        return value

def get_user_config():
    num_hidden = _ask_int("Number of hidden layers: ")
    hidden_sizes = []

    for i in range(num_hidden):
        hidden_sizes.append(_ask_int("Neurons in hidden layer {}: ".format(i + 1)))

    while True:
        activation = input("Hidden activation (sigmoid / relu): ").strip().lower()
        if activation in ("sigmoid", "relu"):
            break
        print("Please type exactly 'sigmoid' or 'relu'.")

    return hidden_sizes, activation

def sigmoid(Z):
    Z = np.clip(Z, -500, 500)            #overflow prevention
    return 1.0 / (1.0 + np.exp(-Z))

def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):  # score -> probability
    Z = Z - np.max(Z, axis=1, keepdims=True)  
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

def apply_activation(Z, activation):
    if activation == "relu":
        return relu(Z)
    if activation == "sigmoid":
        return sigmoid(Z)
    raise ValueError("activation must be 'relu' or 'sigmoid'")

def init_params(layer_sizes, activation, seed=0):
    rng = np.random.RandomState(seed) #random number generator for weights and biases
    params = {}
    num_layers = len(layer_sizes) - 1 #no. of transitions between layers

    for l in range(1, num_layers + 1):
        n_in, n_out = layer_sizes[l - 1], layer_sizes[l]
        is_output = (l == num_layers) 
        if activation == "relu" and not is_output:
            scale = np.sqrt(2.0 / n_in)          
        else:
            scale = np.sqrt(1.0 / n_in)          
        params["W" + str(l)] = rng.randn(n_in, n_out) * scale
        params["b" + str(l)] = np.zeros((1, n_out))

    return params

def forward(X, params, activation):
    num_layers = len(params) // 2
    cache = {"A0": X}
    A = X
    for l in range(1, num_layers):              
        Z = A @ params["W" + str(l)] + params["b" + str(l)]
        A = apply_activation(Z, activation)
        cache["Z" + str(l)] = Z
        cache["A" + str(l)] = A

    L = num_layers                               
    Z = A @ params["W" + str(L)] + params["b" + str(L)]
    probs = softmax(Z)
    cache["Z" + str(L)] = Z
    cache["A" + str(L)] = probs

    return probs, cache

def one_hot_encode(y, num_classes=10):
    return np.eye(num_classes)[y]

def compute_loss(probs, Y):
    epsilon = 1e-12 #to avoid log(0)=-00
    probs = np.clip(probs, epsilon, 1.0)
    loss = -np.sum(Y * np.log(probs)) / len(Y) 
    return loss

def backward(Y, params, cache, activation):
    num_layers = len(params) // 2 # w,b
    grads = {}
    m = Y.shape[0] 
    probs = cache["A" + str(num_layers)] 
    dZ = probs - Y #o/p error

    for l in range(num_layers,0,-1): #calc w and b gradients
        A_prev = cache["A" + str(l - 1)]
        grads["dW" + str(l)] = (A_prev.T @ dZ) / m
        grads["db" + str(l)] = np.sum(dZ, axis=0, keepdims=True) / m

        # move to previous hidden layer
        if l > 1:
            W = params["W" + str(l)]
            dA_prev = dZ @ W.T

            Z_prev = cache["Z" + str(l - 1)]
            A_prev = cache["A" + str(l - 1)]

            #calc activation derivative & previous layer error
            if activation == "relu":
                dZ = dA_prev * (Z_prev > 0)
            elif activation == "sigmoid":
                dZ = dA_prev * A_prev * (1 - A_prev)
            else:
                raise ValueError("activation must be 'relu' or 'sigmoid'")
    return grads

def update_params(params, grads, learning_rate):
    num_layers = len(params) // 2
    for l in range(1, num_layers + 1):
        params["W" + str(l)] -= learning_rate * grads["dW" + str(l)]
        params["b" + str(l)] -= learning_rate * grads["db" + str(l)]
    return params

#ISRAAAAAAAAAAAA

def train(X_train, y_train, X_val, y_val, params, activation, epochs=20, batch_size=64 ,learning_rate=0.01):
    history = {"train_loss": [], "val_loss": [] , "train_acc": [], "val_acc": []}
    m = X_train.shape[0]
    Y_val = one_hot_encode(y_val)

    for epoch in range(epochs):
        indices = np.random.permutation(m) #shuffle for best training

        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            batch_indices = indices[start:end]
            X_batch, y_batch = X_train[batch_indices], y_train[batch_indices]
            Y_batch = one_hot_encode(y_batch) #one hot encoding for loss calculation
            probs, cache = forward(X_batch, params, activation)
            grads = backward(Y_batch, params, cache, activation)
            params = update_params(params, grads, learning_rate)
        train_probs, _ = forward(X_train, params, activation)
        train_loss= compute_loss(train_probs, one_hot_encode(y_train))
        train_acc = np.mean(np.argmax(train_probs, axis=1) == y_train)

        val_probs, _ = forward(X_val, params, activation)
        val_loss = compute_loss(val_probs, Y_val)
        val_acc = np.mean(np.argmax(val_probs, axis=1) == y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    return params, history


def predict(sample, params, activation , mean=None):
    sample = sample.reshape(1, -1)  # reshape to (1, 784)
    sample,_ = preprocess(sample, mean)
    probs, _ = forward(sample , params, activation)
    class_index = np.argmax(probs ,axis=1)[0]
    print("Predicted class:" , CLASS_NAMES[class_index])
    return class_index

def main():
    path = "data"
    X, y = load_data(path)
    check_data(X, y)
    X, y = clean_data(X, y)
    X_train_raw, y_train, X_val_raw, y_val, X_test_raw, y_test = split_data(X, y)
    X_train, mean = preprocess(X_train_raw)
    X_val, _ = preprocess(X_val_raw, mean)
    X_test, _ = preprocess(X_test_raw, mean)

    hidden_sizes, activation = get_user_config()
    layer_sizes = [784] + hidden_sizes + [10]
    params = init_params(layer_sizes, activation)

    params, history = train(
        X_train, y_train,
        X_val, y_val,
        params, activation,
        epochs=20,
        batch_size=64,
        learning_rate=0.01
    )
    evaluate(X_test, y_test, params, activation)
    print("\nTesting prediction on one image:")
    predict(X_test_raw[0], params, activation, mean)
if __name__ == "__main__":
    main()
