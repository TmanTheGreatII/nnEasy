import nnEasy.NeuralNetwork as NeuralNetwork
import pickle
from keras.datasets import mnist
from keras.utils import to_categorical
from nnEasy.Optimizers import GradientDescent
import numpy as np

(trainx, trainy), (test_x, test_y) = mnist.load_data()

trainx = trainx.reshape(trainx.shape[0], 784)
test_x = test_x.reshape(test_x.shape[0], 784)

trainy = to_categorical(trainy, num_classes=10)
test_y = to_categorical(test_y, num_classes=10)

trainx = trainx[0:60000]
trainy = trainy[0:60000]

trainx = trainx.astype(np.float32) / 255.0
test_x = test_x.astype(np.float32) / 255.0

layers = []

layers.append(NeuralNetwork.Layer(784, 784, NeuralNetwork.ActivationReLU()))
layers.append(NeuralNetwork.Layer(784, 100, NeuralNetwork.ActivationReLU()))
layers.append(NeuralNetwork.Layer(100, 100, NeuralNetwork.ActivationReLU()))
layers.append(NeuralNetwork.Layer(100, 100, NeuralNetwork.ActivationReLU()))
layers.append(NeuralNetwork.Layer(100, 10, NeuralNetwork.ActivationSoftmax()))

Optimizer = GradientDescent(layers, 1e-3)

for i in range(4000):
    Optimizer.optimize(trainx, trainy, 32)

with open("mnistnums.Tnet", "xb") as file:
    file.write(pickle.dumps(layers))