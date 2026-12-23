import pygame
import numpy as np
from snake import CELL, SnakeGame, draw
from network import Layer_Dense, Activation_ReLU
from logger import RunLog

#11 nodes in input layer, 64 nodes in hidden layer, 3 nodes in output layer
#the 11 inputs are from the observe() function of SnakeGame
    #^which returns and array of 11 elems
        #danger = [straight, right, left] (1 if deadly, 0 if safe)
        #heading = [up, right, down, left] (1 if heading that way, 0 otherwise)
        #food = [left, right, up, down] (1 if food is in that direction, 0 otherwise)
dense1 = Layer_Dense(11, 64)
relu1 = Activation_ReLU() #the relu activation function determines which neurons are activated based on the input
dense2 = Layer_Dense(64, 3) #3 outputs for the 3 possible actions: straight(0), right(1), left(2)

def choose_action(state):
    #takes in a state (the observation from the SnakeGame) and returns an action (0, 1, or 2)
    dense1.forward(state.reshape(1, 11)) 
        #reshape the observation to be a 2D array with 1 row and 11 columns
        #since to pass it through the neural network, it needs to be a 2D array (batch size, features)
    relu1.forward(dense1.output)
    dense2.forward(relu1.output)

    action = int(np.argmax(dense2.output)) #choose the action with the highest output value
    print(state, dense2.output)
    return action

def compute_target(reward, next_q, done, gamma=0.9):
    #target value is: reward you just got + γ × the best Q-value in the new state
    #target is either 10 (ate food), 0(moved), or -10(died)
    #gamma is how much future reward counts
    #next-q is an array of the Q-values for the next state, which is the output of the neural network for the next state
    #if the game is done, then gamma = 0 because there is no next state to consider
    #later on will compare the target value to the Q-value for the action that was taken
    if done:
        gamma = 0
    return reward + gamma * np.max(next_q)

def compute_gradient(target, q_values, action):
    #loss is the difference between the target value and the Q-value for the action that was taken
    #loss = (guess-target)^2
    #gradient is the derivative of the loss (2*(guess-target)) with respect to q
    #q_values is an array of the 3 q-values for the 3 possible actions, which is the output of the neural network for the current state
    #action is the action that was taken (0, 1, or 2)
    gradients = np.zeros_like(q_values) #create an array of zeros with the same shape as q_values
    gradients[action] = 2 * (q_values[action] - target) #set the gradient for the action that was taken to be the derivative of the loss with respect to q
    return gradients #return the gradients for all actions

game = SnakeGame(size=18)
runLogging = RunLog(path="run_1.csv") #create a RunLog object to log the results of each run of the snake game to a csv file

pygame.init()
screen = pygame.display.set_mode((game.size * CELL, game.size * CELL)) #create a pygame window to display the snake game
clock = pygame.time.Clock()
state = game.reset() #reset the game and get the initial state (observation)

episode = 1
steps = 0
total_reward = 0

while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            raise SystemExit
    #make the next move through choose_action
    state, reward, done = game.step(choose_action(state))
    steps += 1
    total_reward += reward
    if done:
        print(f"episode {episode}  score {game.score}  length {len(game.body)}  died by {game.death}")
        runLogging.log(episode, game.score, len(game.body), total_reward, steps,
                epsilon=0, avg_loss=0, died_by=game.death)
        episode += 1
        steps, total_reward = 0, 0
        state = game.reset()
    draw(screen, game)
    clock.tick(10)