# 🏎️ Autonomous Racing Agent Using Q-Learning

A reinforcement learning project implementing Q-Learning from scratch to train autonomous racing agents. Two cars compete in a multi-agent environment, learning to navigate a track through trial and error.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Pygame](https://img.shields.io/badge/pygame-2.5.0-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 🎯 Project Overview

This project demonstrates practical reinforcement learning by training autonomous agents to race on a custom track. Starting from random actions, the agents learn to:
- Navigate complex track layouts
- Avoid walls using distance sensors
- Reach strategic checkpoints
- Complete full racing circuits
- Compete against each other

**Key Achievement:** 39.6% race completion rate after 2,518 training episodes (~11 hours).

## 📊 Results

### Final Performance Metrics

| Metric | Car 1 | Car 2 |
|--------|-------|-------|
| **Win Rate** | 38.4% (968 wins) | 39.5% (995 wins) ✅ |
| **Finish Rate** | 38.5% | 39.6% |
| **Collision Rate** | 49.0% | 42.3% |
| **Avg Distance** | 1,281.8 px | 1,448.9 px |
| **Avg Checkpoints** | 3.13 / 5 | 3.54 / 5 |
| **Q-Table Size** | 186 states | 185 states |

### Learning Progression

- **Episodes 0-500:** Random exploration, ~15% success rate
- **Episodes 500-1200:** Breakthrough period, 15% → 90% success rate
- **Episodes 1200-2518:** Stable high performance, 70-95% success rate

## 🚀 Features

- **Pure Q-Learning Implementation:** No external RL libraries
- **Multi-Agent Training:** Two cars learning simultaneously through competition
- **5-Sensor System:** Distance-based wall detection (simplified lidar)
- **Dynamic Reward System:** 
  - +500 for finishing race
  - +700 for first place
  - +30 per checkpoint
  - -10 for crashes
- **Comprehensive Logging:** Episode data, rewards, collisions tracked
- **Visualization Tools:** Matplotlib graphs for analysis
- **Anti-Freeze Mechanisms:** Three-layer solution prevents agent exploitation

## 🛠️ Installation

### Prerequisites

```bash
python >= 3.8
pygame >= 2.5.0
numpy >= 1.21.0
matplotlib >= 3.5.0
seaborn >= 0.11.0
```

### Setup

```bash
# Clone the repository
git clone https://github.com/khaled7172/RL-racing-agent.git
cd rl-racing-agent

# Install dependencies
pip install -r requirements.txt

# Run the training
python main.py
```

## 🎮 Usage

### Training

```bash
# Start training with default settings
python main.py

# Controls during training:
# T - Toggle TRAIN/TEST mode
# M - Toggle MULTI-AGENT (1 car vs 2 cars)
# S - Save models and training data
# R - Reset current episode
# V - Toggle sensor visualization
# Q - Quit and save
```

### Generating Visualizations

```bash
# After training, generate analysis graphs
python visualize_training.py

# Outputs:
# - learning_curve_*.png (distance over time)
# - reward_progression_*.png (rewards over time)
# - checkpoints_progress_*.png (checkpoint completion)
# - success_rate_*.png (finish rate over time)
# - statistics_summary_*.png (distribution analysis)
# - car_comparison.png (head-to-head comparison)
```

## 📁 Project Structure

```
rl-racing-agent/
├── main.py                      # Main training script
├── data_collection.py           # Training data logger
├── visualize_training.py        # Graph generation
├── track.png                    # Racing track image
├── car.png                      # Car sprite
├── q_table_car1.pkl            # Trained Q-table (Car 1)
├── q_table_car2.pkl            # Trained Q-table (Car 2)
├── training_data_car1.json     # Training logs (Car 1)
├── training_data_car2.json     # Training logs (Car 2)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── report/                     # Academic report and graphs
    ├── report.pdf
    └── visualizations/
```

## 🧠 Algorithm Details

### Q-Learning Update Rule

```
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
```

**Hyperparameters:**
- Learning rate (α): 0.15
- Discount factor (γ): 0.95
- Initial epsilon (ε): 0.50
- Final epsilon (ε): 0.05
- Decay rate: 0.98 every 10 episodes

### State Space

- **5 distance sensors** at angles: -60°, -30°, 0°, +30°, +60°
- **4-bin discretization** per sensor: [0-0.33, 0.33-0.67, 0.67-1.0, 1.0]
- **Total states:** 4^5 = 1,024 possible states
- **Explored states:** ~186 (18% of state space)

### Action Space

1. Accelerate forward
2. Turn left
3. Turn right
4. Accelerate + turn left
5. Accelerate + turn right
6. ~~Do nothing~~ (disabled to prevent freezing exploit)

## 🐛 Bug Fixes

### Epsilon Mode-Switching Bug (Fixed)

**Problem:** Toggling between TRAIN and TEST modes incorrectly reset epsilon to 0.10 instead of preserving the learned value.

**Solution:** Modified mode-switching logic to preserve epsilon when returning to training mode.

```python
# Before (buggy):
agent.epsilon = 0 if not training else max(0.1, agent.epsilon)

# After (fixed):
if not training:
    agent.epsilon = 0  # Test mode: no exploration
else:
    agent.epsilon = max(0.05, agent.epsilon) if agent.epsilon > 0 else 0.05
```

### Frozen Car Bug (Fixed)

**Problem:** Agents learned to exploit "do nothing" action to avoid crashes.

**Solution:** Three-layer fix:
1. Ban action 0 (force it to action 1)
2. Enforce minimum speed (1.5 units)
3. Penalize stillness (-2.0 reward for movement < 0.1)

## 📈 Performance Analysis

### Surprising Findings

1. **Multi-agent training converged 20% faster** than single-agent baseline
2. **Only 18% of state space needed** for optimal performance
3. **5% exploration always helps** - ε=0.05 outperformed ε=0
4. **Bimodal outcome distribution** - episodes either crash early or complete 4-5 checkpoints

### Checkpoint Difficulty

| Checkpoint | Location | Completion Rate | Difficulty |
|-----------|----------|----------------|------------|
| CP1 | (200, 500) | 95% | Easy |
| CP2 | (200, 200) | 93% | Medium |
| CP3 | (500, 150) | 78% | **Hard** |
| CP4 | (800, 200) | 87% | Medium |
| CP5 | (800, 500) | 91% | Easy |

**CP3 is hardest** because it requires precise angle and speed control at the top center of the track.

## 🔬 Real-World Applications

This project's principles apply to:
- **Autonomous Vehicles** (Waymo, Tesla)
- **Warehouse Robots** (Amazon Robotics)
- **Game AI** (Forza, Gran Turismo)
- **Financial Trading** (algorithmic strategies)
- **Robot Control** (manipulation, locomotion)

## 📚 Academic Report

Full academic report available in `report/report.pdf` covering:
- Detailed algorithm explanation
- Experimental methodology
- Comprehensive results analysis
- Real-world applications
- Future improvements

## 🤝 Contributing

Contributions welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **CSCI441 Machine Learning Course** - American University of Beirut
- **Watkins & Dayan (1992)** - Original Q-Learning paper
- **Sutton & Barto (2018)** - Reinforcement Learning textbook
- **Pygame Community** - Excellent game development framework

## 📧 Contact

**Khaled Hammoud**  
Student ID: 12331527  
Email: khaledhmmddd123@gmail.com  
Course: CSCI441 Machine Learning  
Date: January 2026

---

⭐ If you found this project interesting, please give it a star!

## 🎓 Citation

If you use this project in your research or coursework, please cite:

```bibtex
@misc{hammoud2026rlracing,
  author = {Hammoud, Khaled},
  title = {Autonomous Racing Agent Using Q-Learning},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/khaled7172/RL-racing-agent}
}
```