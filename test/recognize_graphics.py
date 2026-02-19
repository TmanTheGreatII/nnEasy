import pygame
import pickle
import numpy as np
from nnEasy.NeuralNetwork import *
import nnEasy.NeuralNetwork as NeuralNetwork
import math

def show3():
    global pixels
    from keras.datasets import mnist
    from keras.utils import to_categorical
    from nnEasy.Optimizers import GradientDescent

    (trainx, trainy), (test_x, test_y) = mnist.load_data()

    trainx = trainx.reshape(trainx.shape[0], 784)
    test_x = test_x.reshape(test_x.shape[0], 784)

    trainy = to_categorical(trainy, num_classes=10)
    test_y = to_categorical(test_y, num_classes=10)

    trainx = trainx[0:60000]
    trainy = trainy[0:60000]

    trainx = trainx.astype(np.float32) / 255.0
    test_x = test_x.astype(np.float32) / 255.0

    trainx = trainx.reshape(60000,28,28)
    pixels = trainx[7]

pygame.init()

window = pygame.display.set_mode((1000, 1000))
screen = pygame.surface.Surface((980, 980))

with open("mnistnums.Tnet", "rb") as file:
    layers = pickle.loads(file.read())

Done = False

pixels = np.zeros((28, 28))

pixels = pixels.astype(np.float32)

ind = 0
out = 0

#show3()

while not Done:
    screen.fill((0, 0, 0))
    for row, pixelr in enumerate(pixels):
        for col, pixel in enumerate(pixelr):
            pygame.draw.rect(screen, (pixel*255,pixel*255,pixel*255), (35*col+5, 35*row+5, 32.5,  32.5))
    
    try:    
        mousey = int(pygame.mouse.get_pos()[1]//(window.get_width()/28)+1)
        mousex = int(pygame.mouse.get_pos()[0]//(window.get_width()/28)+1)
        if pygame.mouse.get_pressed()[0]==1:
            pixels[mousey-3:mousey+1, mousex-3:mousex+1] = np.where(pixels[mousey-3:mousey+1, mousex-3:mousex+1]==0, 0.05, pixels[mousey-3:mousey+1, mousex-3:mousex+1])
            pixels[mousey-2:mousey, mousex-2:mousex] = 1

    except:
        print("no")

    pygame.display.flip()

    window.blit(pygame.transform.scale(screen, (window.get_width(), window.get_height())), (0,0))

    if pygame.key.get_pressed()[pygame.K_s]:
        end = False
    
        binpixs = (pixels>0).astype(int)
        
        row = -1
        col = -1
        
        backrow = -1
        backcol = -1
        
        for i in range(28):
        
            if 1 in binpixs[i] and row<0:
                row = i
            
            if 1 in binpixs[:, i] and col<0:
                col = i
            
            if 1 in binpixs[-i-1] and backrow<0:
                backrow = 27-i
            
            if 1 in binpixs[:, -i-1] and backcol<0:
                backcol = 27-i
        
        topleft = [row, col]
        bottomright = [backrow, backcol]
        
        img = pixels[topleft[0]:bottomright[0]+1, topleft[1]:bottomright[1]+1]
        
        pixels = np.array([[0 for i in range(28)] for i in range(28)])
        
        height = bottomright[0] - topleft[0]
        width = bottomright[1] - topleft[1]
        
        pixels = pixels.astype(np.float32)
        pixels[14-math.ceil((height)/2):14+math.ceil((height+1)/2), 14-math.ceil((width)/2):14+math.ceil((width+1)/2)] = img
        
        for row, pixelr in enumerate(pixels):
            for col, pixel in enumerate(pixelr):
                pygame.draw.rect(screen, (pixel*255,pixel*255,pixel*255), (35*col+5, 35*row+5, 32.5,  32.5))

    if pygame.key.get_pressed()[pygame.K_c]:
        pixels = np.zeros((28, 28))

    X = pixels.reshape(1,784)

    X = X.astype(np.float32)
    
    for layer in layers:
        X = layer.forward(X)

    out = 0

    for index,i in enumerate(X[0]):
            if i>out:
                ind=index
                out=i

    pygame.display.set_caption(f"{ind} {round(out*100, 2)}%")

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            Done = True
