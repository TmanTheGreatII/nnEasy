import numpy as np

class GradientDescent:
    def __init__(self, Layers, learning_rate):
        self.Layers = Layers
        self.learning_rate = learning_rate

    def optimize(self, Xs, ys, batch_size=32):
        
        Xs, ys = self.splitBatches(batch_size, Xs, ys)

        weight_avg=[]
        bias_avg=[]

        for X_batch, y_batch in zip(Xs, ys):
             
            X = X_batch
            
            for layer in self.Layers:
                X = layer.forward(X)
            
            weight_gradients = []
            bias_gradients = []
            
            E = X-y_batch

            for count in reversed(range(len(self.Layers))):
                weight_gradients.append(self.Layers[count].input.T @ E)
                bias_gradients.append(np.sum(E, axis=0))
                
                weight_gradients[-1] /= X_batch.shape[0]
                bias_gradients[-1]   /= X_batch.shape[0]

                if count!=0:
                    deract = self.Layers[count-1].output>0
                    E = (E @ self.Layers[count].weights.T)*deract

            weight_gradients.reverse()
            bias_gradients.reverse()

            weight_avg.append(weight_gradients)
            bias_avg.append(bias_gradients)

        weight_avg_final = []
        bias_avg_final = []

        num_layers = len(self.Layers)

        for i in range(num_layers):
            layer_weights_batches = [batch[i] for batch in weight_avg]
            layer_biases_batches  = [batch[i] for batch in bias_avg]
            
            weight_avg_final.append(np.mean(layer_weights_batches, axis=0))
            bias_avg_final.append(np.mean(layer_biases_batches, axis=0))

        weight_avg = weight_avg_final
        bias_avg = bias_avg_final


        for lwg,lbg,layer in zip(weight_avg, bias_avg, self.Layers):
             layer.weights -= self.learning_rate * lwg
             layer.biases -= self.learning_rate * lbg

    def splitBatches(self, batch_size, Xs, ys):
            nXs = [np.array([Xs[i+e] for e in range(min(batch_size, len(Xs)-i))]) for i in range(0, len(Xs), batch_size)]
            nys = [np.array([ys[i+e] for e in range(min(batch_size, len(ys)-i))]) for i in range(0, len(ys), batch_size)]
            return nXs, nys