import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set style for professional-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

def load_training_data(filename):
    """Load training data from JSON"""
    with open(filename, 'r') as f:
        return json.load(f)

def plot_learning_curve(data, car_name="Car 1"):
    """Plot distance traveled over episodes with moving average"""
    episodes_data = data['episodes']
    episodes = [ep['episode'] for ep in episodes_data]
    distances = [ep['distance_traveled'] for ep in episodes_data]
    
    # Calculate moving average
    window = 10
    moving_avg = []
    for i in range(len(distances)):
        start_idx = max(0, i - window + 1)
        moving_avg.append(np.mean(distances[start_idx:i+1]))
    
    plt.figure(figsize=(12, 6))
    plt.plot(episodes, distances, alpha=0.3, label='Raw Distance', color='lightblue')
    plt.plot(episodes, moving_avg, label=f'Moving Average (window={window})', 
             color='darkblue', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Distance Traveled')
    plt.title(f'Learning Curve: {car_name} - Distance Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'learning_curve_{car_name.lower().replace(" ", "_")}.png', dpi=300)
    print(f"✅ Saved: learning_curve_{car_name.lower().replace(' ', '_')}.png")
    plt.close()

def plot_reward_progression(data, car_name="Car 1"):
    """Plot total reward over episodes"""
    episodes_data = data['episodes']
    episodes = [ep['episode'] for ep in episodes_data]
    rewards = [ep['total_reward'] for ep in episodes_data]
    
    # Moving average
    window = 10
    moving_avg = []
    for i in range(len(rewards)):
        start_idx = max(0, i - window + 1)
        moving_avg.append(np.mean(rewards[start_idx:i+1]))
    
    plt.figure(figsize=(12, 6))
    plt.plot(episodes, rewards, alpha=0.3, label='Raw Reward', color='lightgreen')
    plt.plot(episodes, moving_avg, label=f'Moving Average (window={window})', 
             color='darkgreen', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title(f'Reward Progression: {car_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'reward_progression_{car_name.lower().replace(" ", "_")}.png', dpi=300)
    print(f"✅ Saved: reward_progression_{car_name.lower().replace(' ', '_')}.png")
    plt.close()

def plot_checkpoints_progress(data, car_name="Car 1"):
    """Plot checkpoints passed over episodes"""
    episodes_data = data['episodes']
    episodes = [ep['episode'] for ep in episodes_data]
    checkpoints = [ep['checkpoints_passed'] for ep in episodes_data]
    
    # Moving average
    window = 10
    moving_avg = []
    for i in range(len(checkpoints)):
        start_idx = max(0, i - window + 1)
        moving_avg.append(np.mean(checkpoints[start_idx:i+1]))
    
    plt.figure(figsize=(12, 6))
    plt.scatter(episodes, checkpoints, alpha=0.3, label='Checkpoints', color='orange', s=10)
    plt.plot(episodes, moving_avg, label=f'Moving Average (window={window})', 
             color='darkorange', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Checkpoints Passed')
    plt.title(f'Checkpoint Progress: {car_name}')
    plt.ylim(-0.5, 5.5)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'checkpoints_progress_{car_name.lower().replace(" ", "_")}.png', dpi=300)
    print(f"✅ Saved: checkpoints_progress_{car_name.lower().replace(' ', '_')}.png")
    plt.close()

def plot_success_rate(data, car_name="Car 1"):
    """Plot success rate (finishing) over time"""
    episodes_data = data['episodes']
    
    # Calculate success rate in bins of 50 episodes
    bin_size = 50
    bins = []
    success_rates = []
    
    for i in range(0, len(episodes_data), bin_size):
        bin_episodes = episodes_data[i:i+bin_size]
        finishes = sum(1 for ep in bin_episodes if ep['finished'])
        success_rate = (finishes / len(bin_episodes)) * 100 if bin_episodes else 0
        bins.append(i + bin_size // 2)
        success_rates.append(success_rate)
    
    plt.figure(figsize=(12, 6))
    plt.bar(bins, success_rates, width=bin_size*0.8, alpha=0.7, color='purple')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate (%)')
    plt.title(f'Success Rate Over Time: {car_name} (bins of {bin_size} episodes)')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'success_rate_{car_name.lower().replace(" ", "_")}.png', dpi=300)
    print(f"✅ Saved: success_rate_{car_name.lower().replace(' ', '_')}.png")
    plt.close()

def plot_comparison(data1, data2):
    """Compare two cars side by side"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Distance comparison
    episodes1 = [ep['episode'] for ep in data1['episodes']]
    distances1 = [ep['distance_traveled'] for ep in data1['episodes']]
    episodes2 = [ep['episode'] for ep in data2['episodes']]
    distances2 = [ep['distance_traveled'] for ep in data2['episodes']]
    
    window = 10
    moving_avg1 = [np.mean(distances1[max(0,i-window+1):i+1]) for i in range(len(distances1))]
    moving_avg2 = [np.mean(distances2[max(0,i-window+1):i+1]) for i in range(len(distances2))]
    
    axes[0, 0].plot(episodes1, moving_avg1, label='Car 1', color='red', linewidth=2)
    axes[0, 0].plot(episodes2, moving_avg2, label='Car 2', color='blue', linewidth=2)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Distance (Moving Avg)')
    axes[0, 0].set_title('Distance Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Reward comparison
    rewards1 = [ep['total_reward'] for ep in data1['episodes']]
    rewards2 = [ep['total_reward'] for ep in data2['episodes']]
    moving_avg_r1 = [np.mean(rewards1[max(0,i-window+1):i+1]) for i in range(len(rewards1))]
    moving_avg_r2 = [np.mean(rewards2[max(0,i-window+1):i+1]) for i in range(len(rewards2))]
    
    axes[0, 1].plot(episodes1, moving_avg_r1, label='Car 1', color='red', linewidth=2)
    axes[0, 1].plot(episodes2, moving_avg_r2, label='Car 2', color='blue', linewidth=2)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Reward (Moving Avg)')
    axes[0, 1].set_title('Reward Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Checkpoints comparison
    checkpoints1 = [ep['checkpoints_passed'] for ep in data1['episodes']]
    checkpoints2 = [ep['checkpoints_passed'] for ep in data2['episodes']]
    moving_avg_c1 = [np.mean(checkpoints1[max(0,i-window+1):i+1]) for i in range(len(checkpoints1))]
    moving_avg_c2 = [np.mean(checkpoints2[max(0,i-window+1):i+1]) for i in range(len(checkpoints2))]
    
    axes[1, 0].plot(episodes1, moving_avg_c1, label='Car 1', color='red', linewidth=2)
    axes[1, 0].plot(episodes2, moving_avg_c2, label='Car 2', color='blue', linewidth=2)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Checkpoints (Moving Avg)')
    axes[1, 0].set_title('Checkpoint Comparison')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Statistics comparison (bar chart)
    stats1 = data1['statistics']
    stats2 = data2['statistics']
    
    metrics = ['Avg Distance', 'Avg Reward', 'Avg Checkpoints', 'Finish Rate']
    car1_values = [
        stats1['average_distance'],
        stats1['average_reward'],
        stats1['average_checkpoints'],
        stats1['finish_rate'] * 100
    ]
    car2_values = [
        stats2['average_distance'],
        stats2['average_reward'],
        stats2['average_checkpoints'],
        stats2['finish_rate'] * 100
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[1, 1].bar(x - width/2, car1_values, width, label='Car 1', color='red', alpha=0.7)
    axes[1, 1].bar(x + width/2, car2_values, width, label='Car 2', color='blue', alpha=0.7)
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].set_title('Performance Metrics Comparison')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(metrics, rotation=15, ha='right')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('car_comparison.png', dpi=300)
    print("✅ Saved: car_comparison.png")
    plt.close()

def plot_statistics_summary(data, car_name="Car 1"):
    """Create a summary statistics visualization"""
    stats = data['statistics']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Distribution of distances
    distances = [ep['distance_traveled'] for ep in data['episodes']]
    axes[0, 0].hist(distances, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(stats['average_distance'], color='red', linestyle='--', 
                       linewidth=2, label=f"Mean: {stats['average_distance']:.1f}")
    axes[0, 0].set_xlabel('Distance Traveled')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Distance Traveled')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Distribution of rewards
    rewards = [ep['total_reward'] for ep in data['episodes']]
    axes[0, 1].hist(rewards, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].axvline(stats['average_reward'], color='red', linestyle='--', 
                       linewidth=2, label=f"Mean: {stats['average_reward']:.1f}")
    axes[0, 1].set_xlabel('Total Reward')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Total Reward')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Checkpoint distribution
    checkpoints = [ep['checkpoints_passed'] for ep in data['episodes']]
    checkpoint_counts = [checkpoints.count(i) for i in range(6)]
    axes[1, 0].bar(range(6), checkpoint_counts, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 0].set_xlabel('Checkpoints Passed')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Checkpoints Passed')
    axes[1, 0].set_xticks(range(6))
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Key metrics summary
    metrics = ['Finish\nRate', 'Collision\nRate', 'Avg\nCheckpoints', 'Avg\nDistance']
    values = [
        stats['finish_rate'] * 100,
        stats['collision_rate'] * 100,
        stats['average_checkpoints'],
        stats['average_distance'] / 100  # Scale for visualization
    ]
    colors = ['green', 'red', 'blue', 'purple']
    
    axes[1, 1].bar(metrics, values, alpha=0.7, color=colors, edgecolor='black')
    axes[1, 1].set_ylabel('Value (%)')
    axes[1, 1].set_title('Key Performance Metrics')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'{car_name} - Statistical Summary', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'statistics_summary_{car_name.lower().replace(" ", "_")}.png', dpi=300)
    print(f"✅ Saved: statistics_summary_{car_name.lower().replace(' ', '_')}.png")
    plt.close()

def generate_all_visualizations():
    """Generate all visualizations for the report"""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS FOR REPORT")
    print("="*60)
    
    # Load data
    try:
        data1 = load_training_data('training_data_car1.json')
        print("✅ Loaded Car 1 data")
    except:
        print("❌ Could not load training_data_car1.json")
        return
    
    try:
        data2 = load_training_data('training_data_car2.json')
        print("✅ Loaded Car 2 data")
        has_car2 = True
    except:
        print("⚠️  No Car 2 data found, generating single-agent visualizations only")
        has_car2 = False
    
    # Generate Car 1 visualizations
    print("\n📊 Generating Car 1 visualizations...")
    plot_learning_curve(data1, "Car 1")
    plot_reward_progression(data1, "Car 1")
    plot_checkpoints_progress(data1, "Car 1")
    plot_success_rate(data1, "Car 1")
    plot_statistics_summary(data1, "Car 1")
    
    # Generate Car 2 visualizations if available
    if has_car2:
        print("\n📊 Generating Car 2 visualizations...")
        plot_learning_curve(data2, "Car 2")
        plot_reward_progression(data2, "Car 2")
        plot_checkpoints_progress(data2, "Car 2")
        plot_success_rate(data2, "Car 2")
        plot_statistics_summary(data2, "Car 2")
        
        print("\n📊 Generating comparison visualizations...")
        plot_comparison(data1, data2)
    
    print("\n" + "="*60)
    print("✅ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  • learning_curve_*.png")
    print("  • reward_progression_*.png")
    print("  • checkpoints_progress_*.png")
    print("  • success_rate_*.png")
    print("  • statistics_summary_*.png")
    if has_car2:
        print("  • car_comparison.png")
    print("\nUse these images in your report!")

if __name__ == "__main__":
    generate_all_visualizations()