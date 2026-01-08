import json
import time
from datetime import datetime
import numpy as np

class TrainingLogger:
    def __init__(self):
        self.episodes = []
        self.start_time = time.time()
        self.q_table_sizes = []
        self.epsilon_history = []
        self.collision_count = 0
        self.finish_count = 0
        
    def log_episode(self, episode, distance, checkpoints, finished, steps, reward):
        """Log data for each episode"""
        episode_data = {
            'episode': int(episode),  # Convert to native Python int
            'distance_traveled': float(distance),
            'checkpoints_passed': int(checkpoints),  # Convert to native Python int
            'finished': bool(finished),  # Convert to native Python bool
            'steps': int(steps),  # Convert to native Python int
            'total_reward': float(reward),
            'timestamp': float(time.time() - self.start_time)
        }
        self.episodes.append(episode_data)
        
        if finished:
            self.finish_count += 1
        
    def log_q_table_size(self, size):
        """Track Q-table growth"""
        self.q_table_sizes.append(int(size))  # Convert to native Python int
    
    def log_epsilon(self, epsilon):
        """Track epsilon decay"""
        self.epsilon_history.append(float(epsilon))
    
    def log_collision(self):
        """Count collisions"""
        self.collision_count += 1
    
    def get_statistics(self):
        """Calculate comprehensive statistics"""
        if not self.episodes:
            return {}
        
        distances = [ep['distance_traveled'] for ep in self.episodes]
        rewards = [ep['total_reward'] for ep in self.episodes]
        checkpoints = [ep['checkpoints_passed'] for ep in self.episodes]
        steps_list = [ep['steps'] for ep in self.episodes]
        
        # Calculate moving averages (last 10 episodes)
        window = 10
        moving_avg_distance = []
        moving_avg_reward = []
        moving_avg_checkpoints = []
        
        for i in range(len(distances)):
            start_idx = max(0, i - window + 1)
            moving_avg_distance.append(float(np.mean(distances[start_idx:i+1])))
            moving_avg_reward.append(float(np.mean(rewards[start_idx:i+1])))
            moving_avg_checkpoints.append(float(np.mean(checkpoints[start_idx:i+1])))
        
        stats = {
            'total_episodes': int(len(self.episodes)),
            'total_finishes': int(self.finish_count),
            'finish_rate': float(self.finish_count / len(self.episodes) if self.episodes else 0),
            'total_collisions': int(self.collision_count),
            'collision_rate': float(self.collision_count / len(self.episodes) if self.episodes else 0),
            'average_distance': float(np.mean(distances)),
            'max_distance': float(np.max(distances)),
            'min_distance': float(np.min(distances)),
            'std_distance': float(np.std(distances)),
            'average_reward': float(np.mean(rewards)),
            'max_reward': float(np.max(rewards)),
            'min_reward': float(np.min(rewards)),
            'average_checkpoints': float(np.mean(checkpoints)),
            'max_checkpoints': int(np.max(checkpoints)),
            'average_steps': float(np.mean(steps_list)),
            'training_time_seconds': float(time.time() - self.start_time),
            'moving_averages': {
                'distance': moving_avg_distance,
                'reward': moving_avg_reward,
                'checkpoints': moving_avg_checkpoints
            }
        }
        return stats
    
    def save_to_file(self, filename="training_data.json"):
        """Save all training data to JSON"""
        data = {
            'episodes': self.episodes,
            'statistics': self.get_statistics(),
            'q_table_sizes': [int(s) for s in self.q_table_sizes],  # Convert list items
            'epsilon_history': [float(e) for e in self.epsilon_history],  # Convert list items
            'metadata': {
                'saved_at': datetime.now().isoformat(),
                'total_training_time': float(time.time() - self.start_time)
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Training data saved to {filename}")
        return data
    
    def print_summary(self):
        """Print a summary of training"""
        stats = self.get_statistics()
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Total Episodes: {stats['total_episodes']}")
        print(f"Finish Rate: {stats['finish_rate']*100:.1f}%")
        print(f"Collision Rate: {stats['collision_rate']*100:.1f}%")
        print(f"Average Distance: {stats['average_distance']:.1f}")
        print(f"Max Distance: {stats['max_distance']:.1f}")
        print(f"Average Reward: {stats['average_reward']:.2f}")
        print(f"Average Checkpoints: {stats['average_checkpoints']:.2f}")
        print(f"Training Time: {stats['training_time_seconds']:.1f}s")
        print("="*60)