import numpy as np
import matplotlib.pyplot as plt
from common import generate_moons

def sigmoid(x):
    return 1/(1 + np.exp(-x))

def act(z, kind):
    if kind == 'leaky_relu':
        return np.where( z > 0, z, 0.05*z)
    else:
        return np.tanh(z)


def act_grad(z, kind):
    if kind == 'leaky_relu':
        return np.where( z > 0, 1, 0.05)
    else :
        return 1 - np.tanh(z)**2


class ScratchMLP:
    def __init__(self, n_hidden, activation = 'leaky_relu', lr = 0.1, reg_lambda = 1e-4, n_epochs = 2000, seed = 42):
        self.n_hidden = n_hidden
        self.activation = activation
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.n_epochs = n_epochs
        self.seed = seed

        rng = np.random.RandomState(seed)
        W1 = rng.normal(0, np.sqrt(1/2), (2, n_hidden))
        W2 = rng.normal(0, np.sqrt(1/n_hidden), (n_hidden, 1))
        b1 = np.zeros((1, n_hidden))
        b2 = np.zeros((1, 1))

        self.params = {'W1': W1, 'W2' : W2, 'b1': b1, 'b2': b2}
        self.loss_history_ = []
        self.snapshots = {}

    def _forward(self, X):
        W1 = self.params['W1']
        W2 = self.params['W2']
        b1 = self.params['b1']
        b2 = self.params['b2']

        Z1 = np.dot(X, W1) + b1
        A1 = act(Z1, self.activation)
        Z2 = np.dot(A1, W2) + b2
        y_hat = sigmoid(Z2)
        
        return Z1, A1, y_hat
    
    def loss_and_grads(self, X , y):
        #First let's deal with the loss. 
        Z1, A1, y_hat = self._forward(X)
        N = X.shape[0] #Number of rows
        y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15)
        bce = -np.mean(y*np.log(y_hat) + (1-y)*np.log(1-y_hat))
        W1 = self.params['W1']
        W2 = self.params['W2']
        L2 = (self.reg_lambda/(2*N))*(np.sum(W1**2) + np.sum(W2**2))
        loss = bce + L2

        #Now let's deal with the gradients. 
        dZ2 = (y_hat - y)/N
        dW2 = np.dot(A1.T, dZ2) + (self.reg_lambda/N) * W2
        db2 = np.sum(dZ2, axis = 0, keepdims = True)
        dA1 = np.dot(dZ2, W2.T)
        dZ1 = dA1 * act_grad(Z1, self.activation)
        dW1 = np.dot(X.T, dZ1) + (self.reg_lambda/N) * W1
        db1 = np.sum(dZ1, axis = 0, keepdims = True)

        return loss, {'W1': dW1, 'W2': dW2, 'b1': db1, 'b2': db2}
    
    def fit(self, X, y, snapshot_epochs=None):
        for t in range(1, self.n_epochs+1):
            loss, grads = self.loss_and_grads(X, y)
            self.loss_history_.append(loss)
            for k in self.params:
                self.params[k] -= self.lr * grads[k]
            
            if snapshot_epochs and t in snapshot_epochs:
                self.snapshots[t] = {k: v.copy() for k, v in self.params.items()}
    
    def predict_proba(self, X):
        _, _, y_hat = self._forward(X)
        return y_hat
    
    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

def grad_check( X, y, activation):
    model = ScratchMLP(3, activation)
    _, grads = model.loss_and_grads(X, y)
    eps = 1e-5
    max_err = 0

    for name in ['W1', 'W2']:
        P = model.params[name]
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                old = P[i, j]
                P[i, j] = old + eps
                Lp = model.loss_and_grads(X, y)[0]
                P[i, j] = old - eps
                Lm = model.loss_and_grads(X, y)[0]
                P[i, j] = old
                num = (Lp - Lm)/(2*eps)
                ana = grads[name][i, j]
                err = abs(ana - num)/max(abs(ana) + abs(num), 1e-12)
                max_err = max(max_err, err)
    return max_err

def plot_boundary(ax, model, params, X, y, title):
    model.params = params
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid).reshape(300, 300)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='coolwarm', s=10)
    ax.set_title(title)

def main():
    X_train, y_train, X_test, y_test = generate_moons()
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)
    for act_name in ['leaky_relu', 'tanh']:
        print(act_name, "grad check:", grad_check(X_train[:5], y_train[:5], act_name))
    for act_name in ['leaky_relu', 'tanh']:
        for H in [1, 2, 8, 32]:
            model = ScratchMLP(H, act_name )
            model.fit(X_train, y_train)
            loss = model.loss_history_[-1]
            train_acc = (model.predict(X_train) == y_train).mean() * 100
            test_acc = (model.predict(X_test) == y_test).mean() * 100
            print(f"{act_name} H={H} loss={loss:.4f} train={train_acc:.2f} test={test_acc:.2f}")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for r, act_name in enumerate(['leaky_relu', 'tanh']):
        model = ScratchMLP(8, act_name)
        model.fit(X_train, y_train, snapshot_epochs=[10, 200, 2000])
        for c, t in enumerate([10, 200, 2000]):
            plot_boundary(axes[r, c], model, model.snapshots[t], X_train, y_train, f"{act_name}, epoch {t}")
    plt.tight_layout()
    plt.savefig("part1_boundaries.png")

if __name__ == "__main__":
    main()


