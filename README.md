# Learn2Slither 🐍🤖

Learn2Slither is a reinforcement learning project where an intelligent agent learns to play a custom Snake game. Developed as part of the 42 curriculum, the goal is to train an agent to navigate a 10x10 board, eat green apples to grow, and avoid red apples and obstacles using Q-Learning techniques.

## 🌟 Features

- **Reinforcement Learning**: Supports Deep Q-Network (DQN) and traditional Q-Learning.
- **Dynamic Visualization**: Real-time Pygame-based GUI to monitor agent behavior.
- **Configurable Environment**: Adjust board size, apple count, rewards, and snake length.
- **Training Control**:
  - Interactive configuration screen.
  - Variable simulation speed (1 step/s to "Max").
  - Step-by-step execution mode.
- **Analysis Tools**: Visualization of training metrics like snake length, duration, and rewards over sessions.

## 🛠️ Installation

### Prerequisites
- Python 3.x
- pip

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/hucarpent/Learn2Slither.git
   cd Learn2Slither
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Running the Application
Launch the main application to access the GUI and configuration menu:
```bash
python app.py
```

### Command Line Arguments
You can specify the number of sessions to run directly from the CLI:
```bash
python app.py --sessions 100
```

### Modes of Operation
- **Train**: The agent learns from trial and error, updating its Q-values.
- **Test**: Load a pre-trained model to evaluate the agent's performance without further learning.

## 🧪 Technical Overview

### Agent Vision
The agent operates with restricted visibility, only "seeing" in four cardinal directions (UP, LEFT, DOWN, RIGHT) from its head, ensuring a fair challenge in line with project requirements.

### Reward System
- **Green Apple**: +1 reward, +1 length.
- **Red Apple**: -1 reward, -1 length.
- **Game Over**: -10 reward (hitting walls, self, or length reaching 0).
- **Step Penalty**: A small negative reward to encourage the agent to find the most efficient path.

### Model Export/Import
Models are saved as `.pth` files (for DQN) or equivalent state files, allowing you to pause training and resume later or distribute trained agents.

## 📁 Project Structure

- `app.py`: Entry point of the application.
- `agent.py`: RL Agent implementation (DQN, Replay Buffer).
- `environment.py`: Snake game logic and rules.
- `game.py`: Main game loop and interaction logic.
- `config.py`: Interactive configuration and parameter management.
- `ui.py`: Pygame UI components and rendering.
- `models/`: Directory for saving/loading trained agent weights.

## 🎓 42 Project Context
This project follows the strict guidelines of the Learn2Slither subject, including:
- 10x10 board constraints.
- Mandatory vision limitations.
- Requirement for specific training session benchmarks (1, 10, 100 sessions).

---
Developed by [hucarpent](https://github.com/hucarpent)
