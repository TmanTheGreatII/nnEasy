import numpy as np

class Layer:
    def __init__(self, inputs, neurons, activation=None):
        self.weights = np.random.randn(inputs, neurons) * 0.1
        self.biases = np.zeros((1, neurons))
        self.activation = activation

    def forward(self, input):
        self.input = np.array(input)
        self.output = np.dot(input, self.weights) + self.biases
        self.output = self.activation.forward(self.output) if self.activation is not None else self.output
        return self.output

class ActivationReLU:
    def forward(self, input):
        self.output = np.maximum(0, input)
        return self.output

class ActivationSoftmax:
    def forward(self, input):
        exp_values = np.exp(input - np.max(input, axis=1, keepdims=True))
        normalized = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = normalized
        return self.output

class Loss:
    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        data_loss = np.mean(sample_losses)
        return data_loss

class LossCategoricalCrossentropy(Loss):
    def forward(self, y_pred, y_true):
        samples = y_pred.shape[0]
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis=1)

        negative_log_likelihoods = -np.log(correct_confidences)
        return negative_log_likelihoods