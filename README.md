A complete Snake Game AI project built using Reinforcement Learning, Gymnasium, Stable-Baselines3 PPO, and Pygame.
The agent learns how to play Snake automatically by interacting with the environment and maximizing rewards.

### Project files:

* snake_env.py → Gymnasium Environment Wrapper
* snake_game.py → Core Game Logic + Rendering
* train_snake.py → PPO Training + Testing + GIF Generation

### Project Objective

The goal of this project is to train an AI agent that can:

* Move inside the Snake game environment
* Find food intelligently
* Avoid wall collisions
* Avoid colliding with itself
* Maximize score over time 

The agent learns through trial and error using Reinforcement Learning.

### Environment Design

The environment inherits from:

```python
gym.Env
```

This makes the Snake game compatible with RL algorithms.

### Environment Components

**A. Action Space**

```python
self.action_space = spaces.Discrete(4)
```
Actions: Continue Straight, Turn Right, Turn Left, (Unused / Reserved)

The agent decides movement using these actions.

**B. Observation Space**

```python
shape=(11,)
```

The state contains 11 binary features.

File: `snake_game.py` → `_get_observation()`

**Why These Observations?**

These observations help the AI learn:

* Safe movement
* Direction awareness
* Food tracking
* Collision avoidance

This compact representation makes learning faster.

### Snake Game Logic

**A. Reset Function**

Responsibilities:

* Create snake at center
* Reset score
* Spawn food
* Reset `game_over`

**B. Food Generation**

Food is generated randomly at positions not occupied by the snake.

**C. Movement Logic**

Steps:

* Update direction
* Move snake head
* Check collisions
* Check food
* Return reward

*Rewards and Punishments:*
Eat food → +10
Hit wall → -10
Hit itself → -10
Normal movement → 0

Rewards guide the learning process.

The AI tries to:

* Maximize positive rewards
* Avoid negative rewards

**D. Collision Detection**

Checks:

* Wall collision
* Self collision

Returns:

* `True` if collision exists
* `False` otherwise

### PPO Algorithm

File: `train_snake.py`

**Stable-Baselines3 PPO**

PPO = Proximal Policy Optimization

A modern RL algorithm that:

* Learns stable policies
* Avoids huge policy updates
* Performs well in games

```python
learning_rate=0.0003
n_steps=2048
batch_size=64
gamma=0.99
```

Each parameter affects:

* Learning speed
* Stability
* Memory usage
* Long-term intelligence
* Training quality

**1. learning_rate = 0.0003**

-> If Learning Rate is TOO HIGH

Example:

```python
learning_rate = 0.1
```

Problem:

* AI changes too aggressively
* Learning becomes unstable
* Snake forgets previous learning
* Random behavior happens

The model keeps jumping wildly.

-> If Learning Rate is TOO LOW

Example:

```python
learning_rate = 0.0000001
```

Problem:

* Learning becomes extremely slow
* Training takes forever
* AI improves very little

So:

```python
learning_rate = 0.0003
```

This is a balanced value.

It provides:

* Stable learning
* Smooth improvement
* Good convergence
* Less randomness

This value is commonly used in:

* PPO
* Reinforcement Learning games
* Stable-Baselines3 defaults

**2. gamma = 0.99**

-> If Gamma = 0

```python
gamma = 0
```

AI only cares about:

* Immediate reward

Problem:

* Snake becomes greedy
* No planning
* Poor survival

-> If Gamma = 1

```python
gamma = 1
```

AI cares equally about:

* Present reward
* Future reward

Problem:

* Learning becomes unstable
* Future becomes too important
* Harder optimization

So:

```python
gamma = 0.99
```

This means:

* Future rewards matter A LOT
* But slightly less than immediate rewards

The snake learns:

* Long-term survival
* Strategic movement
* Safe navigation

**3. batch_size = 64**

-> If Batch Size is TOO SMALL

Example:

```python
batch_size = 1
```

Problems:

* Very noisy learning
* Unstable updates
* Random behavior

-> If Batch Size is TOO LARGE

Example:

```python
batch_size = 4096
```

Problems:

* Huge memory usage
* Slow learning
* Less frequent updates

So: 

```python
batch_size = 64
```

Because it provides:

* Stable gradient updates
* Good GPU/CPU efficiency
* Balanced memory usage
* Smooth learning

64 is a very common deep learning value.

**4. n_steps = 2048**

1. Snake plays game
2. Collect experiences
3. Store experiences
4. Train on them

-> If n_steps TOO SMALL

Example:

```python
n_steps = 10
```

Problems:

* Very little experience
* Weak learning
* Unstable policy updates

-> If n_steps TOO LARGE

Example:

```python
n_steps = 100000
```

Problems:

* Huge memory usage
* Slow updates
* Delayed learning

So:

```python
n_steps = 2048
```

This is:

* Stable
* Efficient
* Standard PPO value

Benefits:

* Enough gameplay diversity
* Better gradient estimation
* More stable learning

### Training Process

Function: `train_snake()`

Steps:

* Create environment
* Create PPO model
* Train agent
* Save model

```python
model.save("snake_model")
```

This saves trained weights.

Later the model can:

* Continue training
* Play automatically

### Playing with Trained Model

Function: `play_trained_model()`

Responsibilities:

* Load trained model
* Run gameplay
* Display scores

### Hole Mechanics

**Number of Holes**

Added holes in the envirenment:

3 fixed holes

**Hole Behavior**

The holes:

* remain fixed during all episodes
* do not move
* are treated as deadly obstacles
* cannot contain food
* are included in collision detection

If the snake enters a hole:

* the episode terminates
* -20 negative reward is given

This means the PPO agent can detect holes indirectly through danger states.

# To Run the project

### 1. Create Virtual Environment

Open terminal inside project folder.

```bash
python3 -m venv venv
```

### 2. Activate Virtual Environment

```bash
source venv/bin/activate
```

### 3. Install Requirements

If you already have `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Train the AI Agent

Run default training:

```bash
python train_snake.py
```

This will:

* create environment
* start PPO training
* save trained model

### 5. Train with Custom Timesteps

I train with this Timesteps:

```bash
python train_snake.py train 3000000 
```

Meaning:

* Train for 3000k steps

More timesteps:

* better learning
* higher scores
* longer training time


### 6. Play Using Trained Model

```bash
python train_snake.py play
```

This:

* loads saved model
* plays automatically
* shows scores


### 7. Play Specific Model

I played 40 episodes:

```bash
python train_snake.py play snake_model 40
```

Meaning:

* use model `snake_model`
* play 40 episodes


### 8. Generate Gameplay GIF

During play mode:

* frames are captured
* best episode is saved

Generated output:

```text
best_snake_run.gif
```