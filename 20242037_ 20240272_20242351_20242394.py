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
    Z = np.clip(Z, -500, 500)           
    return 1.0 / (1.0 + np.exp(-Z))

def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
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
    rng = np.random.RandomState(seed)
    params = {}
    num_layers = len(layer_sizes) - 1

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
    return grads

def update_params(params, grads, learning_rate):
    num_layers = len(params) // 2
    for l in range(1, num_layers + 1):
        params["W" + str(l)] -= learning_rate * grads["dW" + str(l)]
        params["b" + str(l)] -= learning_rate * grads["db" + str(l)]
    return params

##########################temporary part##############
if __name__ == "__main__":
    X, y = load_data(".")      
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    X_train, mean = preprocess(X_train)
    X_val, _ = preprocess(X_val, mean)
    X_test, _ = preprocess(X_test, mean)

    print("Train:", X_train.shape, y_train.shape)
    print("Val:  ", X_val.shape, y_val.shape)
    print("Test: ", X_test.shape, y_test.shape)

    def forward(X, params, activation):
        scores = np.random.rand(len(X), 10)
        return scores / scores.sum(axis=1, keepdims=True), None

    evaluate(X_test, y_test, None, "relu")
    #######################################################