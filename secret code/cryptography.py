from nnEasy import NeuralNetwork as NN,Optimizers as Optim
import pickle

layers = []

inpu = input(": ")
out = input(": ")

d = {
    'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4,
    'f': 5, 'g': 6, 'h': 7, 'i': 8, 'j': 9,
    'k': 10, 'l': 11, 'm': 12, 'n': 13, 'o': 14,
    'p': 15, 'q': 16, 'r': 17, 's': 18, 't': 19,
    'u': 20, 'v': 21, 'w': 22, 'x': 23, 'y': 24,
    'z': 25, ' ': 26
}

reverse_d = {
    0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e',
    5: 'f', 6: 'g', 7: 'h', 8: 'i', 9: 'j',
    10: 'k', 11: 'l', 12: 'm', 13: 'n', 14: 'o',
    15: 'p', 16: 'q', 17: 'r', 18: 's', 19: 't',
    20: 'u', 21: 'v', 22: 'w', 23: 'x', 24: 'y',
    25: 'z', 26: ' '
}

inpu = [d[i] for i in inpu]
inpu = [[0 for e in range(i)] + [1,] + [0 for e in range(26-i)] for i in inpu]
out = [d[i] for i in out]
out = [[0 for e in range(i)] + [1,] + [0 for e in range(26-i)] for i in out]


layers.append(NN.Layer(27,8, NN.ActivationReLU()))
layers.append(NN.Layer(8,8, NN.ActivationReLU()))
layers.append(NN.Layer(8,27, NN.ActivationSoftmax()))

optimizer = Optim.GradientDescent(layers, 1e-1)

for i in range(4000):
    bf = layers[0].weights.copy()
    optimizer.optimize(inpu, out)
    aft = layers[0].weights.copy()

with open("decoder.Tnet", "wb") as file:
    file.write(pickle.dumps(layers))