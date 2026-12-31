
import random
import numpy as np
import pygame

SIZE = 18    # board is SIZE x SIZE
CELL = 40    # pixels per square when drawn

# directions in clockwise order: up, right, down, left
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]

# actions are relative to where the snake is heading
STRAIGHT, RIGHT, LEFT = 0, 1, 2
TURN = {STRAIGHT: 0, RIGHT: 1, LEFT: -1}


class SnakeGame:
    def __init__(self, size=SIZE):
        self.size = size
        self.reset()

    def reset(self):
        #start a new game and return the first observation 
        mid = self.size // 2
        #self.body is a list of (x, y) coordinates, with the head first and the tail last
        #starts out with a snake of length 3 in the middle of the board, facing right
        self.body = [(mid, mid), (mid - 1, mid), (mid - 2, mid)]  # head first
        self.direction = 1          # facing right
        self.score = 0
        self.steps_since_food = 0
        self._place_food()
        self.death = None
        return self.observe()

    def _place_food(self):
        #self.food is set to a random free cell, or None if the board is full
        free = [(x, y) for x in range(self.size) for y in range(self.size)
                if (x, y) not in self.body]
        self.food = random.choice(free) if free else None 

    def _next_cell(self, direction):
        #returns the coordinates of the cell that would be entered if the snake moved in the given direction
        x, y = self.body[0]
        dx, dy = DIRS[direction]
        return (x + dx, y + dy)

    def is_deadly(self, cell):
        #deadly if the cell is off the board or in the snake's body (except for the tail tip)
        x, y = cell
        off_board = not (0 <= x < self.size and 0 <= y < self.size)
        # the tail tip moves out of the way, so it is safe to step there
        return off_board or cell in self.body[:-1]

    def step(self, action):
        #makes the snake move
        #returns (observation, reward, done)
        self.direction = (self.direction + TURN[action]) % 4 #update direction based on action
        head = self._next_cell(self.direction) #new head
        self.steps_since_food += 1 

        if self.is_deadly(head): #if the snake hits a wall or itself, the game is over
            #-10 points for dying
            x,y = head
            off = not (0 <= x < self.size and 0 <= y < self.size) #if x and y are not in the range of the board size, then the snake has hit a wall
            self.death = "wall" if off else "self"
            return self.observe(), -10, True

        self.body.insert(0, head) #add the new head to the body
        if head == self.food: #when snale eats
            self.score += 1 
            self.steps_since_food = 0
            self._place_food() 
            #10 points for eating food, game over if the board is full (no more food can be placed)
            return self.observe(), 10, self.food is None   # board full = win

        self.body.pop() #takes off the tail tip if no food eaten
        #end games where the snake just circles forever
        stuck = self.steps_since_food > self.size * self.size
        if stuck:
            self.death = "timeout"
        return self.observe(), 0, stuck

    def observe(self):
        #returns:
        #danger = [straight, right, left] (1 if deadly, 0 if safe)
        #heading = [up, right, down, left] (1 if heading that way, 0 otherwise)
        #food = [left, right, up, down] (1 if food is in that direction, 0 otherwise)
        hx, hy = self.body[0] #head coordinates
        fx, fy = self.food if self.food else (hx, hy) #food coordinates (if no food, pretend it's on the head)
        danger = [self.is_deadly(self._next_cell((self.direction + TURN[a]) % 4))
                  for a in (STRAIGHT, RIGHT, LEFT)]
        heading = [self.direction == d for d in range(4)]
        food = [fx < hx, fx > hx, fy < hy, fy > hy] 
        #for each direction we can turn, find the num of reachable cells in that direction
        space = [self.reachable(self._next_cell((self.direction + TURN[a]) % 4))/(self.size * self.size)
                  for a in (STRAIGHT, RIGHT, LEFT)] #divide so that space is between 0-1
        return np.array(danger + heading + food + space, dtype=np.float32)

    def reachable(self, start):
        #will return the number of free cells that can be reached from the start
        #begin at start, check each of its neighbors

        if self.is_deadly(start): #base case 
            return 0

        seen = {start}
        stack = [start]
        count = 0

        while stack:
            #pop a cell 
            curr = stack.pop() #pops last elem
            count += 1
            #for each of the neighbors if !deadly + !seen + !blocked
                #then add to seen and stack
            neighbors = [(curr[0], curr[1]-1), (curr[0]+1, curr[1]), (curr[0], curr[1]+1), (curr[0]-1, curr[1])]
            for n in neighbors:
                if (not self.is_deadly(n)) and (n not in seen):
                    #is_deadly checks that the sqaure is in bounds and not a part of the body
                    seen.add(n) #seen is a set 
                    stack.append(n)
        return count

def draw(screen, game):
    screen.fill((20, 20, 28)) #fills the screen with a dark color

    #will draw a single sqaure
    def square(cell, color):
        x, y = cell
        pygame.draw.rect(screen, color, (x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2))
    
    if game.food: #if food is set somewhere, draw it
        square(game.food, (230, 70, 70))
    for i, part in enumerate(game.body): #draw each part of the snake's body, with the head in a lighter color
        square(part, (140, 240, 140) if i == 0 else (60, 170, 90))
    pygame.display.set_caption(f"Snake  |  score {game.score}")
    pygame.display.flip() #flips the display buffer to the screen, showing what has been drawn


def play():
    
    pygame.init()
    game = SnakeGame()
    screen = pygame.display.set_mode((game.size * CELL, game.size * CELL))
    clock = pygame.time.Clock()
    keys = {pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3}
    wanted = game.direction

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key in keys:
                wanted = keys[event.key]

        # turn an arrow key into a relative action (reversing is ignored)
        diff = (wanted - game.direction) % 4
        action = {1: RIGHT, 3: LEFT}.get(diff, STRAIGHT)
        _, _, done = game.step(action)
        if done:
            print("score:", game.score)
            game.reset()
            wanted = game.direction
        draw(screen, game)
        clock.tick(6)   # moves per second


if __name__ == "__main__":
    play()
    
