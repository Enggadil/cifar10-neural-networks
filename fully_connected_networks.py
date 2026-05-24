"""
Implements fully connected networks in PyTorch.
WARNING: you SHOULD NOT use ".to()" or ".cuda()" in each implementation block.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from a5_utils import softmax_loss, Solver


def hello_fully_connected_networks():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print('Hello from fully_connected_networks.py!')


class Linear(object):

    @staticmethod
    def forward(x, w, b):
        """
        Computes the forward pass for an linear (fully-connected) layer.
        The input x has shape (N, d_1, ..., d_k) and contains a mini-batch of N
        examples, where each example x[i] has shape (d_1, ..., d_k). We will
        reshape each input into a vector of dimension D = d_1 * ... * d_k, and
        then transform it to an output vector of dimension M.
        Inputs:
        - x: A tensor containing input data, of shape (N, d_1, ..., d_k)
        - w: A tensor of weights, of shape (D, M)
        - b: A tensor of biases, of shape (M,)
        Returns a tuple of:
        - out: output, of shape (N, M)
        - cache: (x, w, b)
        """
        # Reshape input into rows
        N = x.shape[0]
        x_row = x.reshape(N, -1)
        out = x_row.mm(w) + b
        cache = (x, w, b)
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Computes the backward pass for a linear layer.
        Inputs:
        - dout: Upstream derivative, of shape (N, M)
        - cache: Tuple of:
          - x: Input data, of shape (N, d_1, ... d_k)
          - w: Weights, of shape (D, M)
          - b: Biases, of shape (M,)
        Returns a tuple of:
        - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
        - dw: Gradient with respect to w, of shape (D, M)
        - db: Gradient with respect to b, of shape (M,)
        """
        x, w, b = cache
        N = x.shape[0]
        x_row = x.reshape(N, -1)

        dw = x_row.t().mm(dout)
        db = dout.sum(dim=0)
        dx_row = dout.mm(w.t())
        dx = dx_row.reshape_as(x)

        return dx, dw, db


class ReLU(object):

    @staticmethod
    def forward(x):
        """
        Computes the forward pass for a layer of rectified
        linear units (ReLUs).
        Input:
        - x: Input; a tensor of any shape
        Returns a tuple of:
        - out: Output, a tensor of the same shape as x
        - cache: x
        """
        out = x.clamp(min=0)
        cache = x
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Computes the backward pass for a layer of rectified
        linear units (ReLUs).
        Input:
        - dout: Upstream derivatives, of any shape
        - cache: Input x, of same shape as dout
        Returns:
        - dx: Gradient with respect to x
        """
        x = cache
        dx = dout * (x > 0).type_as(dout)
        return dx


class Linear_ReLU(object):

    @staticmethod
    def forward(x, w, b):
        """
        Convenience layer that performs a linear transform
        followed by a ReLU.
        """
        a, fc_cache = Linear.forward(x, w, b)
        out, relu_cache = ReLU.forward(a)
        cache = (fc_cache, relu_cache)
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Backward pass for the linear-relu convenience layer
        """
        fc_cache, relu_cache = cache
        da = ReLU.backward(dout, relu_cache)
        dx, dw, db = Linear.backward(da, fc_cache)
        return dx, dw, db


class TwoLayerNet(object):
    """
    A two-layer fully-connected neural network with ReLU nonlinearity and
    softmax loss. Architecture: linear - relu - linear - softmax.
    """

    def __init__(self, input_dim=3*32*32, hidden_dim=100, num_classes=10,
                 weight_scale=1e-3, reg=0.0,
                 dtype=torch.float32, device='cpu'):
        self.params = {}
        self.reg = reg

        # Initialize weights and biases
        self.params['W1'] = weight_scale * torch.randn(input_dim, hidden_dim,
                                                       dtype=dtype, device=device)
        self.params['b1'] = torch.zeros(hidden_dim, dtype=dtype, device=device)
        self.params['W2'] = weight_scale * torch.randn(hidden_dim, num_classes,
                                                       dtype=dtype, device=device)
        self.params['b2'] = torch.zeros(num_classes, dtype=dtype, device=device)

    def save(self, path):
        checkpoint = {
          'reg': self.reg,
          'params': self.params,
        }
        torch.save(checkpoint, path)
        print("Saved in {}".format(path))

    def load(self, path, dtype, device):
        checkpoint = torch.load(path, map_location='cpu')
        self.params = checkpoint['params']
        self.reg = checkpoint['reg']
        for p in self.params:
            self.params[p] = self.params[p].type(dtype).to(device)
        print("load checkpoint file: {}".format(path))

    def loss(self, X, y=None):
        """
        Compute loss and gradient for a mini-batch of data.
        """
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']

        # Forward pass
        h1, cache1 = Linear_ReLU.forward(X, W1, b1)
        scores, cache2 = Linear.forward(h1, W2, b2)

        # Test mode
        if y is None:
            return scores

        # Compute loss
        data_loss, dscores = softmax_loss(scores, y)
        reg_loss = self.reg * (W1.pow(2).sum() + W2.pow(2).sum())
        loss = data_loss + reg_loss

        # Backward pass
        grads = {}
        dh1, dW2, db2 = Linear.backward(dscores, cache2)
        dX, dW1, db1 = Linear_ReLU.backward(dh1, cache1)

        # Regularization gradients (no 0.5 factor for TwoLayerNet)
        dW2 = dW2 + 2 * self.reg * W2
        dW1 = dW1 + 2 * self.reg * W1

        grads['W1'] = dW1
        grads['b1'] = db1
        grads['W2'] = dW2
        grads['b2'] = db2

        return loss, grads


class FullyConnectedNet(object):
    """
    A fully-connected neural network with an arbitrary number of hidden layers,
    ReLU activation functions, and a softmax loss function.

    {linear - relu - [dropout]} x (L - 1) - linear - softmax
    """

    def __init__(self, hidden_dims, input_dim=3*32*32, num_classes=10,
                 dropout=0.0, reg=0.0, weight_scale=1e-2, seed=None,
                 dtype=torch.float32, device='cpu'):
        self.use_dropout = dropout != 0
        self.reg = reg
        self.num_layers = 1 + len(hidden_dims)
        self.dtype = dtype
        self.weight_scale = weight_scale
        self.params = {}

        dims = [input_dim] + list(hidden_dims) + [num_classes]
        for i in range(1, len(dims)):
            self.params[f'W{i}'] = weight_scale * torch.randn(
                dims[i-1], dims[i], dtype=dtype, device=device
            )
            self.params[f'b{i}'] = torch.zeros(dims[i], dtype=dtype, device=device)

        # Dropout params
        self.dropout_param = {}
        if self.use_dropout:
            self.dropout_param = {'mode': 'train', 'p': dropout}
            if seed is not None:
                self.dropout_param['seed'] = seed

    def save(self, path):
        checkpoint = {
          'reg': self.reg,
          'dtype': self.dtype,
          'params': self.params,
          'num_layers': self.num_layers,
          'use_dropout': self.use_dropout,
          'dropout_param': self.dropout_param,
        }
        torch.save(checkpoint, path)
        print("Saved in {}".format(path))

    def load(self, path, dtype, device):
        checkpoint = torch.load(path, map_location='cpu')
        self.params = checkpoint['params']
        self.dtype = dtype
        self.reg = checkpoint['reg']
        self.num_layers = checkpoint['num_layers']
        self.use_dropout = checkpoint['use_dropout']
        self.dropout_param = checkpoint['dropout_param']

        for p in self.params:
            self.params[p] = self.params[p].type(dtype).to(device)

        print("load checkpoint file: {}".format(path))

    def loss(self, X, y=None):
        """
        Compute loss and gradient for the fully-connected net.
        """
        X = X.to(self.dtype)
        mode = 'test' if y is None else 'train'

        if self.use_dropout:
            self.dropout_param['mode'] = mode

        # Forward pass
        caches = {}
        dropout_caches = {}
        out = X
        for i in range(1, self.num_layers):
            Wi, bi = self.params[f'W{i}'], self.params[f'b{i}']
            out, cache = Linear_ReLU.forward(out, Wi, bi)
            caches[i] = cache
            if self.use_dropout:
                out, dcache = Dropout.forward(out, self.dropout_param)
                dropout_caches[i] = dcache

        WL, bL = self.params[f'W{self.num_layers}'], self.params[f'b{self.num_layers}']
        scores, cache_last = Linear.forward(out, WL, bL)
        caches[self.num_layers] = cache_last

        if mode == 'test':
            return scores

        # Loss
        data_loss, dscores = softmax_loss(scores, y)
        reg_loss = 0.0
        for i in range(1, self.num_layers + 1):
            Wi = self.params[f'W{i}']
            reg_loss += 0.5 * self.reg * Wi.pow(2).sum()
        loss = data_loss + reg_loss

        # Backward pass
        grads = {}
        dout, dWL, dbL = Linear.backward(dscores, caches[self.num_layers])
        grads[f'W{self.num_layers}'] = dWL + self.reg * WL
        grads[f'b{self.num_layers}'] = dbL

        for i in range(self.num_layers - 1, 0, -1):
            if self.use_dropout:
                dout = Dropout.backward(dout, dropout_caches[i])
            dx, dWi, dbi = Linear_ReLU.backward(dout, caches[i])
            Wi = self.params[f'W{i}']
            grads[f'W{i}'] = dWi + self.reg * Wi
            grads[f'b{i}'] = dbi
            dout = dx

        return loss, grads


def create_solver_instance(data_dict, dtype, device):
    # A slightly larger init scale + Adam tends to hit >=50% val acc quickly.
    model = TwoLayerNet(hidden_dim=200, weight_scale=1e-2, reg=1e-3,
                        dtype=dtype, device=device)

    solver = Solver(
        model, data_dict,
        update_rule=adam,
        optim_config={'learning_rate': 1e-3},
        lr_decay=0.95,
        num_epochs=10,
        batch_size=200,
        print_every=100,
        device=device,
    )
    return solver


def get_three_layer_network_params():
    # Values that typically overfit 50 examples within 20 epochs.
    weight_scale = 1e-2
    learning_rate = 1e-2
    return weight_scale, learning_rate


def get_five_layer_network_params():
    # Slightly smaller init + a bit lower LR tends to help deeper nets.
    weight_scale = 1e-2
    learning_rate = 5e-3
    return weight_scale, learning_rate


def sgd(w, dw, config=None):
    """
    Performs vanilla stochastic gradient descent.
    """
    if config is None:
        config = {}
    config.setdefault('learning_rate', 1e-2)
    w -= config['learning_rate'] * dw
    return w, config


def sgd_momentum(w, dw, config=None):
    """
    Performs stochastic gradient descent with momentum.
    """
    if config is None:
        config = {}
    config.setdefault('learning_rate', 1e-2)
    config.setdefault('momentum', 0.9)
    v = config.get('velocity', torch.zeros_like(w))

    v = config['momentum'] * v - config['learning_rate'] * dw
    next_w = w + v

    config['velocity'] = v
    return next_w, config


def rmsprop(w, dw, config=None):
    """
    Uses the RMSProp update rule.
    """
    if config is None:
        config = {}
    config.setdefault('learning_rate', 1e-2)
    config.setdefault('decay_rate', 0.99)
    config.setdefault('epsilon', 1e-8)
    config.setdefault('cache', torch.zeros_like(w))

    cache = config['cache']
    cache = config['decay_rate'] * cache + (1 - config['decay_rate']) * (dw * dw)
    next_w = w - config['learning_rate'] * dw / (cache.sqrt() + config['epsilon'])

    config['cache'] = cache
    return next_w, config


def adam(w, dw, config=None):
    """
    Uses the Adam update rule.
    """
    if config is None:
        config = {}
    config.setdefault('learning_rate', 1e-3)
    config.setdefault('beta1', 0.9)
    config.setdefault('beta2', 0.999)
    config.setdefault('epsilon', 1e-8)
    config.setdefault('m', torch.zeros_like(w))
    config.setdefault('v', torch.zeros_like(w))
    config.setdefault('t', 0)

    # NOTE: increment t BEFORE using it
    config['t'] += 1
    t = config['t']

    beta1, beta2 = config['beta1'], config['beta2']
    m = config['m']
    v = config['v']

    m = beta1 * m + (1 - beta1) * dw
    v = beta2 * v + (1 - beta2) * (dw * dw)

    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)

    next_w = w - config['learning_rate'] * m_hat / (v_hat.sqrt() + config['epsilon'])

    config['m'] = m
    config['v'] = v
    return next_w, config


################# CNN Models #################

class ConvNet(nn.Module):
    """
    Configurable CNN for image classification.

    Architecture: [Conv-(BN)-ReLU-MaxPool] x len(num_filters)
                  -> Flatten
                  -> [Linear-ReLU-(Dropout)] x len(fc_dims)
                  -> Linear (output)

    Args:
        num_filters: sequence of output-channel counts, one per conv block
        fc_dims: sequence of hidden sizes for the fully-connected head
        num_classes: number of output classes (10 for CIFAR-10)
        use_batchnorm: insert BatchNorm2d after each conv
        dropout_rate: dropout probability after each FC-ReLU (0 = off)
        input_channels: channels in the input image (3 for RGB)
        input_size: spatial side length of input (32 for CIFAR-10)
    """
    def __init__(self, num_filters=(32, 64), fc_dims=(512,), num_classes=10,
                 use_batchnorm=False, dropout_rate=0.0,
                 input_channels=3, input_size=32):
        super().__init__()

        conv_layers = []
        in_ch = input_channels
        for out_ch in num_filters:
            conv_layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            if use_batchnorm:
                conv_layers.append(nn.BatchNorm2d(out_ch))
            conv_layers.append(nn.ReLU(inplace=True))
            conv_layers.append(nn.MaxPool2d(2, 2))
            in_ch = out_ch
        self.conv = nn.Sequential(*conv_layers)

        spatial = input_size // (2 ** len(num_filters))
        flat_dim = in_ch * spatial * spatial

        fc_layers = []
        in_dim = flat_dim
        for out_dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, out_dim))
            fc_layers.append(nn.ReLU(inplace=True))
            if dropout_rate > 0.0:
                fc_layers.append(nn.Dropout(dropout_rate))
            in_dim = out_dim
        fc_layers.append(nn.Linear(in_dim, num_classes))
        self.fc = nn.Sequential(*fc_layers)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def train_convnet(model, data_dict, num_epochs=20, batch_size=200,
                  learning_rate=1e-3, lr_decay=0.95, device='cpu', verbose=True):
    """
    Train a ConvNet (nn.Module) with Adam and epoch-wise LR decay.

    Saves the best-validation checkpoint and restores it at the end,
    mirroring the behaviour of the Solver class used for dense nets.

    Returns a stats dict with keys:
        loss_history, train_acc_history, val_acc_history, best_val_acc
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    X_train = data_dict['X_train'].to(device)
    y_train = data_dict['y_train'].to(device)
    X_val   = data_dict['X_val'].to(device)
    y_val   = data_dict['y_val'].to(device)
    model   = model.to(device)

    N = X_train.shape[0]
    loss_history       = []
    train_acc_history  = []
    val_acc_history    = []
    best_val_acc       = 0.0
    best_state         = None

    for epoch in range(num_epochs):
        model.train()
        perm         = torch.randperm(N, device=device)
        epoch_losses = []

        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())
            epoch_losses.append(loss.item())

        for pg in optimizer.param_groups:
            pg['lr'] *= lr_decay

        model.eval()
        with torch.no_grad():
            train_acc = _batch_accuracy(model, X_train[:5000], y_train[:5000], batch_size)
            val_acc   = _batch_accuracy(model, X_val, y_val, batch_size)

        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose:
            avg_loss = sum(epoch_losses) / len(epoch_losses)
            print(f'(Epoch {epoch+1}/{num_epochs}) loss: {avg_loss:.4f}; '
                  f'train acc: {train_acc:.4f}; val acc: {val_acc:.4f}')

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        'loss_history':      loss_history,
        'train_acc_history': train_acc_history,
        'val_acc_history':   val_acc_history,
        'best_val_acc':      best_val_acc,
    }


def _batch_accuracy(model, X, y, batch_size=200):
    """Accuracy of an nn.Module over (X, y) computed in batches."""
    correct = 0
    for i in range(0, X.shape[0], batch_size):
        xb, yb = X[i:i+batch_size], y[i:i+batch_size]
        correct += (model(xb).argmax(dim=1) == yb).sum().item()
    return correct / X.shape[0]


def compute_classification_metrics(model, X, y, num_classes=10, batch_size=200):
    """
    Compute accuracy, macro precision, recall, and F1 for an nn.Module.

    Move X and y to the correct device before calling.

    Returns:
        dict with 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1'
    """
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            xb, yb = X[i:i+batch_size], y[i:i+batch_size]
            all_preds.append(model(xb).argmax(dim=1).cpu())
            all_labels.append(yb.cpu())

    preds  = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    accuracy = (preds == labels).float().mean().item()

    tp = torch.zeros(num_classes)
    fp = torch.zeros(num_classes)
    fn = torch.zeros(num_classes)
    for c in range(num_classes):
        tp[c] = ((preds == c) & (labels == c)).sum().float()
        fp[c] = ((preds == c) & (labels != c)).sum().float()
        fn[c] = ((preds != c) & (labels == c)).sum().float()

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        'accuracy':        accuracy,
        'macro_precision': precision.mean().item(),
        'macro_recall':    recall.mean().item(),
        'macro_f1':        f1.mean().item(),
    }


################# Dropout (dense-net regularization) #################

class Dropout(object):

    @staticmethod
    def forward(x, dropout_param):
        """
        Performs the forward pass for (inverted) dropout.
        """
        p, mode = dropout_param['p'], dropout_param['mode']
        if 'seed' in dropout_param:
            torch.manual_seed(dropout_param['seed'])

        mask = None
        if mode == 'train':
            # Keep probability is 1 - p
            keep_prob = 1.0 - p
            mask = (torch.rand_like(x) < keep_prob).type_as(x) / keep_prob
            out = x * mask
        elif mode == 'test':
            out = x
        else:
            raise ValueError(f"Invalid dropout mode '{mode}'")

        cache = (dropout_param, mask)
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Perform the backward pass for (inverted) dropout.
        """
        dropout_param, mask = cache
        mode = dropout_param['mode']

        if mode == 'train':
            dx = dout * mask
        elif mode == 'test':
            dx = dout
        else:
            raise ValueError(f"Invalid dropout mode '{mode}'")
        return dx
