import pygame
from scipy.signal import fftconvolve
import numpy as np

pygame.init()

window = pygame.display.set_mode((1000, 1000))
screen = pygame.surface.Surface((980, 980))

Done = False

pixels = np.zeros((28, 28))

pixels = pixels.astype(np.float32)

ind = 0
out = 0

"""kernel = np.array([
    [-0.5,-1,0,1,0.5],
    [-0.5,-1,0,1,0.5],
    [-0.5,-1,0,1,0.5],
    [-0.5,-1,0,1,0.5],
    [-0.5,-1,0,1,0.5]
])
"""

kernel = np.array([
    [-1,0,1],
    [-1,0,1],
    [-1,0,1],
])

print(-0*5)

while not Done:
    screen.fill((0, 0, 0))
    for row, pixelr in enumerate(pixels):
        for col, pixel in enumerate(pixelr):
            pygame.draw.rect(screen, (pixel,pixel,pixel), (35*col+5, 35*row+5, 32.5,  32.5))
    
    try:    
        mousey = int(pygame.mouse.get_pos()[1]//(window.get_width()/28)+1)
        mousex = int(pygame.mouse.get_pos()[0]//(window.get_width()/28)+1)
        if pygame.mouse.get_pressed()[0]==1:
            pixels[mousey-3:mousey+1, mousex-3:mousex+1] = np.where(pixels[mousey-3:mousey+1, mousex-3:mousex+1]==0, 0.05, pixels[mousey-3:mousey+1, mousex-3:mousex+1])
            pixels[mousey-2:mousey, mousex-2:mousex] = 255

    except:
        print("no")

    window.blit(pygame.transform.scale(screen, (window.get_width(), window.get_height())), (0,0))

    pygame.display.flip()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            Done = True
        
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_c:
                pixels = fftconvolve(pixels, kernel, mode="same")
                pixels = np.abs(np.round(pixels/pixels.max()*255))
                print(pixels)
    
    if pygame.key.get_pressed()[pygame.K_e]:
        pixels = np.zeros((28, 28))
