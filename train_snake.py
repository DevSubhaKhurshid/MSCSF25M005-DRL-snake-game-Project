# Training

from stable_baselines3 import PPO
from snake_env import SnakeEnv

def train_snake(timesteps=100000, render=False):
    """Train Snake AI with PPO"""

    print("Training Snake with PPO")
    print(f"Total timesteps: {timesteps}")
    print("-" * 40)

    # Create environment
    render_mode = "human" if render else None
    env = SnakeEnv(render_mode=render_mode)

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
    )

    # Train the model
    print("Starting training...")
    model.learn(total_timesteps=timesteps)

    # Save the model
    model.save("snake_model")
    print("Model saved as 'snake_model'")

    env.close()
    return model

def play_trained_model(model_path="snake_model", episodes=5):
    """Watch the trained model play"""

    print(f"Loading model: {model_path}")

    # Create environment with rendering
    env = SnakeEnv(render_mode="human")

    # Load model
    model = PPO.load(model_path, env=env)

    print(f"Watching trained agent play {episodes} episodes...")
    print("Close the window to stop early")

    scores = []
    for episode in range(episodes):
        obs, info = env.reset()
        done = False

        print(f"Episode {episode + 1}:")

        while not done:
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)

            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        score = info.get('score', 0)
        scores.append(score)
        print(f"Score: {score}")

    env.close()

    print(f"\nResults:")
    print(f"Average Score: {sum(scores)/len(scores):.2f}")
    print(f"Best Score: {max(scores)}")

    return scores

def main():
    """Main function with simple command line interface"""
    import sys

    if len(sys.argv) == 1:
        # Default training
        train_snake()
    elif sys.argv[1] == "train":
        # Custom training
        timesteps = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
        render = "--render" in sys.argv
        train_snake(timesteps, render)

    elif sys.argv[1] == "play":

        import imageio

        model_path = sys.argv[2] if len(sys.argv) > 2 else "snake_model"
        episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 5

        env = SnakeEnv(render_mode="human")

        model = PPO.load(model_path)

        best_score = -1
        best_frames = []

        for episode in range(episodes):

            print(f"\nEpisode {episode + 1}")

            frames = []

            obs, _ = env.reset()

            done = False

            last_score = 0

            while not done:

                frame = env.render()

                if frame is not None:
                    frames.append(frame)

                action, _ = model.predict(obs)

                obs, reward, done, truncated, info = env.step(action)

                if env.game.score != last_score:
                    last_score = env.game.score

                done = done or truncated

            final_score = env.game.score

            print("Final Score:", final_score)

            # Save best episode
            if final_score > best_score:
                best_score = final_score
                best_frames = frames.copy()

        env.close()

        # Save ONLY best episode GIF
        imageio.mimsave(
            "best_snake_run_holes.gif",
            best_frames,
            fps=12
        )

        print(f"\nBest Score: {best_score}")
        print("Best episode GIF saved as best_snake_run.gif")

    else:
        print("Usage:")
        print("  python train_snake.py                    # Train with defaults")
        print("  python train_snake.py train 200000       # Train for 200k steps")
        print("  python train_snake.py train 3000000       # Train for 3000k steps")
        print("  python train_snake.py train 50000 --render # Train with rendering")
        print("  python train_snake.py play               # Watch trained model")
        print("  python train_snake.py play snake_model 3 # Watch model play 3 games")

if __name__ == "__main__":
    main()