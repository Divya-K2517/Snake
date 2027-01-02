#to replay with run4's weights

import numpy as np
import pygame
import agent
from snake import SnakeGame

data = np.load("run_4.npz")
agent.dense1.weights = data["layer_0_weights"]
agent.dense1.biases  = data["layer_0_biases"]
agent.dense2.weights = data["layer_1_weights"]
agent.dense2.biases  = data["layer_1_biases"]

game = SnakeGame(size=18)
state = game.reset()

while True: 
    #play as normal
    for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit
                
    action, epsilon = agent.choose_action(state, epsilon) 
    #

    next_state, reward, done = game.step(action)