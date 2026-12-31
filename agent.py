import pygame
import numpy as np
import random
from snake import CELL, SnakeGame, draw
from network import Layer_Dense, Activation_ReLU, Optimizer_Adam, save_model
from logger import RunLog

random.seed(0)   
np.random.seed(0) 

#14 nodes in input layer, 64 nodes in hidden layer, 3 nodes in output layer
#the 14 inputs are from the observe() function of SnakeGame
    #^which returns and array of 11 elems
        #danger = [straight, right, left] (1 if deadly, 0 if safe)
        #heading = [up, right, down, left] (1 if heading that way, 0 otherwise)
        #food = [left, right, up, down] (1 if food is in that direction, 0 otherwise)
dense1 = Layer_Dense(14, 64)
relu1 = Activation_ReLU() #the relu activation function determines which neurons are activated based on the input
dense2 = Layer_Dense(64, 3) #3 outputs for the 3 possible actions: straight(0), right(1), left(2)
optimizer1 = Optimizer_Adam(learning_rate=0.001)
optimizer2 = Optimizer_Adam(learning_rate=0.001)


def choose_action(state, epsilon):
    #takes in a state (the observation from the SnakeGame) and returns an action (0, 1, or 2)
    dense1.forward(state.reshape(1, 14)) 
        #reshape the observation to be a 2D array with 1 row and 11 columns
        #since to pass it through the neural network, it needs to be a 2D array (batch size, features)
    relu1.forward(dense1.output)
    dense2.forward(relu1.output)

    #epsilon is wto introduce some type of randomness to choose_action()
    if np.random.rand() < epsilon: #with probability epsilon, choose random action
        #choose randomly from 0, 1, or 2
        action = np.random.choice([0,1,2])
    else:
        #choose the action with the highest output value
        action = int(np.argmax(dense2.output)) 

    #print(state, dense2.output)
    return action, epsilon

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

def train_step (state, action, reward, next_state, done, optimizer1, optimizer2):
    #forward pass on next_state to get the next_q values
    #forward pass on state to get the q_values for the current state
        #each layer's forward pass remembers its last input and backward pass uses that last input
        #so if we did forward() on state then would have this: 
            #1. forward(state) -> self.inputs = state
            #2. forward(next_state) -> self.inputs = next_state
            #3. backward(gradient) -> uses self.inputs (next_state)
                #^ essentially does "the guess for the next state was wrong by x" instead of "the guess for the current state was wrong by x"
        #so instead do forward() on next_state first:
            #1. forward(next_state) -> save next_q
            #2. forward(state) -> self.inputs = state
            #3. backward(gradient) -> uses self.inputs (state)
    dense1.forward(next_state.reshape(1, 14))
    relu1.forward(dense1.output)
    dense2.forward(relu1.output)
    next_q = dense2.output[0] #save the next_q values for the next state
    dense1.forward(state.reshape(1, 14))
    relu1.forward(dense1.output)
    dense2.forward(relu1.output)
    q = dense2.output[0] #get the q_values for the current state
        #q has shape (1,3), so q[0] is the first and only row of q

    #get target value for the action that was taken
    #get gradient for the action that was taken
    target = compute_target(reward, next_q, done)
    gradient = compute_gradient(target, q, action)

    #backward pass
        #during backwards pass the term 2 * l2_lambda * self.weights is added to self.dweights
        #this term shrinks weights towards 0 and is useful when weights get too large
        #^^this is not a problem rn
    dense2.backward(gradient.reshape(1, 3), l2_lambda=0) #reshape gradient to be a 2D array with 1 row and 3 columns
    relu1.backward(dense2.dinputs)
    dense1.backward(relu1.dinputs, l2_lambda=0)

    #update dense1 and dense2, using adam optimizer
    optimizer1.update_params(dense1)
    optimizer2.update_params(dense2)

    #return loss 
    return (q[action] - target) ** 2 

def train():
    #main training loop
    game = SnakeGame(size=18)
    runLogging = RunLog(path="run_4.csv") #create a RunLog object to log the results of each run of the snake game to a csv file

    pygame.init()
    screen = pygame.display.set_mode((game.size * CELL, game.size * CELL)) #create a pygame window to display the snake game
    clock = pygame.time.Clock()
    state = game.reset() #reset the game and get the initial state (observation)

    episode = 1
    steps = 0
    total_reward = 0
    epsilon = 1.0
    losses = [] #will be used later to get avg loss
    recent_scores = [] #save last 100 scores
    recent_scores_best_avg = 0

    # #danger = [straight, right, left] (1 if deadly, 0 if safe)
    # #heading = [up, right, down, left] (1 if heading that way, 0 otherwise)
    # #food = [left, right, up, down] (1 if food is in that direction, 0 otherwise)
    # state = np.array([0,0,0, 1,0,0,0, 0,0,1,0], dtype=np.float32) #no danger heading up food up
    # action = 0
    # reward = 10
    # done = True
    # for i in range (500):
    #     loss = train_step(state, action, reward, next_state=state, done=done, optimizer1=optimizer1, optimizer2=optimizer2)
    #     if i % 50 == 0 or i == 499:
    #         print(i, "q:", dense2.output[0].round(3), "loss:", round(float(loss), 4))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
        #decide on the next action through choose_action
        action, epsilon = choose_action(state, epsilon) #returns an index 0-2
        # if steps > 300:
        #     print("steps >300", state, dense2.output[0], action)
        #make the action, record the reward, done state, and next state
        next_state, reward, done = game.step(action)
        #train step:
            #does a forward pass on the state and next state
            #determines gradient of the loss with respect to q
                #positive gradient means q was too high, so lower it. vice versa
                #gradient of greater magnitude means the loss was more sensitive to q
                #gradient = 2*(q-target) for the action taken
            #does backward pass to understand how the weights/biases should change
            #optimizers update weights/biases of the network
        loss = train_step(state, action, reward, next_state, done, optimizer1, optimizer2)
        losses.append(loss)

        steps += 1
        total_reward += reward

        state = next_state

        if done:
            print(f"episode {episode}  score {game.score}  length {len(game.body)}  died by {game.death}")
            avg_loss = np.average(losses)
            runLogging.log(episode, game.score, len(game.body), total_reward, steps,
                    epsilon=epsilon, avg_loss=avg_loss, died_by=game.death)
            episode += 1
            epsilon = max(epsilon*0.99, 0.01)
            steps, total_reward = 0, 0

            losses = []
            #update avg scores
            recent_scores.append(game.score)
            if len(recent_scores) > 100:
                recent_scores.pop(0)
            avg = np.average(recent_scores)
            if avg > recent_scores_best_avg and len(recent_scores) == 100:
                recent_scores_best_avg = avg
                save_model([dense1, dense2], "run_4", "best_model_run4")

            state = game.reset()
        draw(screen, game)
        clock.tick(1000)

if __name__ == "__main__":
    train()