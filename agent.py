from snake import SnakeGame
from network import Layer_Dense, Activation_ReLU
from logger import RunLog

game = SnakeGame(size=18)
runLogging = RunLog(path="run1.csv") #create a RunLog object to log the results of each run of the snake game to a csv file

#11 nodes in input layer, 64 nodes in hidden layer, 3 nodes in output layer
#the 11 inputs are from the observe() function of SnakeGame
    #^which returns and array of 11 elems
        #danger = [straight, right, left] (1 if deadly, 0 if safe)
        #heading = [up, right, down, left] (1 if heading that way, 0 otherwise)
        #food = [left, right, up, down] (1 if food is in that direction, 0 otherwise)
dense1 = Layer_Dense(11, 64)
relu1 = Activation_ReLU() #the relu activation function determines which neurons are activated based on the input
dense2 = Layer_Dense(64, 3) #3 outputs for the 3 possible actions: turn left, go straight, turn right


state = game.reset().reshape(1, 11) #inputs
    #reshape the observation to be a 2D array with 1 row and 11 columns
    #since to pass it through the neural network, it needs to be a 2D array (batch size, features)
dense1.forward(state)
relu1.forward(dense1.output)
dense2.forward(relu1.output)
print(dense2.output) #the output of the neural network, which will be used to decide the next action for the snake
