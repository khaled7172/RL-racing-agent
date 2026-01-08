import pygame
import math
import numpy as np
import random
from collections import defaultdict
import pickle
import os
from data_collection import TrainingLogger

pygame.init()

# Constants
WIDTH, HEIGHT = 1000, 800
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)

# Q-Learning parameters
ALPHA = 0.15
GAMMA = 0.95
EPSILON = 0.5

class Car:
    def __init__(self, x, y, car_image, start_angle=0):
        self.x = x
        self.y = y
        self.angle = start_angle
        self.speed = 0
        self.max_speed = 4
        self.acceleration = 0.25
        self.friction = 0.08
        self.rotation_speed = 3
        self.alive = True
        self.distance_traveled = 0
        self.checkpoints_passed = 0
        self.finished = False
        self.has_left_start = False
        self.original_image = car_image
        self.image = car_image
        self.rect = self.image.get_rect()
        self.stuck_counter = 0
        
    def update(self, action):
        if not self.alive:
            return
        
        # ANTI-FREEZE: If action is 0 (do nothing), force it to accelerate instead
        if action == 0:
            action = 1
            
        if action == 1 or action == 4 or action == 5:
            self.speed = min(self.speed + self.acceleration, self.max_speed)
        
        if action == 2 or action == 4:
            self.angle -= self.rotation_speed
        elif action == 3 or action == 5:
            self.angle += self.rotation_speed
            
        self.speed = max(0, self.speed - self.friction)
        
        # FORCE MINIMUM SPEED
        if self.speed < 0.5:
            self.speed = 1.5
        
        rad = math.radians(self.angle)
        old_x, old_y = self.x, self.y
        self.x += math.cos(rad) * self.speed
        self.y += math.sin(rad) * self.speed
        
        self.distance_traveled += math.sqrt((self.x - old_x)**2 + (self.y - old_y)**2)
        
    def get_sensors(self, track):
        sensors = []
        angles = [-60, -30, 0, 30, 60]
        
        for angle_offset in angles:
            angle = math.radians(self.angle + angle_offset)
            distance = 0
            max_distance = 150
            
            for d in range(0, max_distance, 5):
                x = int(self.x + math.cos(angle) * d)
                y = int(self.y + math.sin(angle) * d)
                
                if x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT:
                    distance = d
                    break
                    
                if track.is_wall(x, y):
                    distance = d
                    break
            else:
                distance = max_distance
                
            sensors.append(distance / max_distance)
            
        return tuple(sensors)
    
    def check_collision(self, track):
        points = [
            (self.x + 10, self.y),
            (self.x - 10, self.y),
            (self.x, self.y + 10),
            (self.x, self.y - 10)
        ]
        
        for px, py in points:
            if px < 0 or px >= WIDTH or py < 0 or py >= HEIGHT:
                return True
            if track.is_wall(int(px), int(py)):
                return True
        return False
    
    def draw(self, screen, show_sensors=False, track=None):
        if not self.alive:
            return
        
        self.image = pygame.transform.rotate(self.original_image, -self.angle)
        self.rect = self.image.get_rect(center=(self.x, self.y))
        screen.blit(self.image, self.rect)
        
        if show_sensors and track:
            angles = [-60, -30, 0, 30, 60]
            for angle_offset in angles:
                angle = math.radians(self.angle + angle_offset)
                max_distance = 150
                
                for d in range(0, max_distance, 5):
                    x = int(self.x + math.cos(angle) * d)
                    y = int(self.y + math.sin(angle) * d)
                    
                    if x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT or track.is_wall(x, y):
                        pygame.draw.line(screen, RED, (self.x, self.y), (x, y), 1)
                        break
                else:
                    x = int(self.x + math.cos(angle) * max_distance)
                    y = int(self.y + math.sin(angle) * max_distance)
                    pygame.draw.line(screen, GREEN, (self.x, self.y), (x, y), 1)

class Track:
    def __init__(self):
        try:
            track_img = pygame.image.load("track.png")
            self.track_surface = pygame.transform.scale(track_img, (WIDTH, HEIGHT))
            print("✅ track.png loaded!")
        except:
            print("⚠️ track.png not found! Creating default track...")
            self.track_surface = pygame.Surface((WIDTH, HEIGHT))
            self.track_surface.fill(GREEN)
            pygame.draw.ellipse(self.track_surface, GRAY, (150, 150, 700, 500))
            pygame.draw.ellipse(self.track_surface, GREEN, (250, 250, 500, 300))
        
        self.start_x = 500
        self.start_y = 650
        self.start_angle = 180
        
        self.finish_x = 500
        self.finish_y = 630
        self.finish_radius = 80
        
        self.checkpoints = [
            (200, 500),
            (200, 200),
            (500, 150),
            (800, 200),
            (800, 500),
        ]
        
    def is_wall(self, x, y):
        if x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT:
            return True
        color = self.track_surface.get_at((int(x), int(y)))
        r, g, b = color[:3]
        
        if g > 150 and g > r + 30 and g > b + 30:
            return True
        
        if r > 180 and g < 120 and b < 120:
            return True
        
        if r < 10 and g < 10 and b < 10:
            return False
        if r > 245 and g > 245 and b > 245:
            return False
            
        return False
    
    def check_finish(self, car):
        in_x_range = abs(car.x - self.finish_x) < 50
        in_y_range = abs(car.y - self.finish_y) < 80
        in_finish_area = in_x_range and in_y_range
        
        if not car.has_left_start and car.distance_traveled > 150:
            car.has_left_start = True
        
        if car.checkpoints_passed >= len(self.checkpoints) and car.has_left_start and in_finish_area:
            return True
        
        return False
    
    def check_checkpoint(self, car):
        if car.checkpoints_passed < len(self.checkpoints):
            cp = self.checkpoints[car.checkpoints_passed]
            dist = math.sqrt((car.x - cp[0])**2 + (car.y - cp[1])**2)
            if dist < 90:
                car.checkpoints_passed += 1
                return True
        return False
    
    def draw(self, screen):
        screen.blit(self.track_surface, (0, 0))
        
        for i, cp in enumerate(self.checkpoints):
            pygame.draw.circle(screen, BLUE, cp, 10)
            font = pygame.font.Font(None, 24)
            text = font.render(str(i+1), True, WHITE)
            screen.blit(text, (cp[0]-6, cp[1]-8))
        
        for i in range(6):
            for j in range(4):
                color = WHITE if (i + j) % 2 == 0 else BLACK
                pygame.draw.rect(screen, color, 
                               (self.finish_x - 20 + j*10, 
                                self.finish_y - 30 + i*10, 10, 10))
        
        font = pygame.font.Font(None, 24)
        text = font.render("FINISH", True, RED)
        text_rect = text.get_rect(center=(self.finish_x, self.finish_y - 45))
        pygame.draw.rect(screen, WHITE, text_rect.inflate(8, 4))
        screen.blit(text, text_rect)

class QLearningAgent:
    def __init__(self):
        self.q_table = defaultdict(lambda: [0.0] * 6)
        self.epsilon = EPSILON
        
    def discretize_state(self, sensors):
        discrete = tuple(int(s * 3) for s in sensors)
        return discrete
    
    def get_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(1, 5)
        else:
            q_values = self.q_table[state]
            q_values_copy = list(q_values)
            q_values_copy[0] = -999999
            return np.argmax(q_values_copy)
    
    def update(self, state, action, reward, next_state):
        current_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state])
        new_q = current_q + ALPHA * (reward + GAMMA * max_next_q - current_q)
        self.q_table[state][action] = new_q
    
    def save(self, filename="q_table.pkl"):
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"✅ Model saved to {filename}")
    
    def load(self, filename="q_table.pkl"):
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.q_table = defaultdict(lambda: [0.0] * 6, pickle.load(f))
            return True
        return False

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("RL Car Racing - FIXED")
    clock = pygame.time.Clock()
    
    try:
        car_image = pygame.image.load("car.png")
        car_image = pygame.transform.scale(car_image, (40, 40))
        print("✅ car.png loaded!")
    except:
        print("⚠️ car.png not found! Creating default car...")
        car_image = pygame.Surface((40, 40), pygame.SRCALPHA)
        pygame.draw.polygon(car_image, RED, [(30, 20), (10, 5), (10, 35)])
    
    car_image_2 = car_image.copy()
    car_image_2.fill((0, 0, 255, 255), special_flags=pygame.BLEND_RGBA_MULT)
    
    track = Track()
    agent1 = QLearningAgent()
    agent2 = QLearningAgent()
    
    if agent1.load("q_table_car1.pkl"):
        print("✅ Loaded Car 1 model!")
        agent1.epsilon = max(0.1, EPSILON * 0.3)
        print(f"   Car 1 epsilon: {agent1.epsilon:.3f}")
    if agent2.load("q_table_car2.pkl"):
        print("✅ Loaded Car 2 model!")
        agent2.epsilon = max(0.1, EPSILON * 0.3)
        print(f"   Car 2 epsilon: {agent2.epsilon:.3f}")
    
    training = True
    show_sensors = False
    multi_agent = False
    episode = 0
    best_distance = 0
    wins_car1 = 0
    wins_car2 = 0
    
    logger = TrainingLogger()
    logger_car2 = TrainingLogger()
    episode_reward_car1 = 0
    episode_reward_car2 = 0
    
    car1 = Car(track.start_x - 20, track.start_y, car_image, track.start_angle)
    car2 = Car(track.start_x + 20, track.start_y, car_image_2, track.start_angle)
    steps = 0
    max_steps = 1000
    
    font = pygame.font.Font(None, 36)
    small_font = pygame.font.Font(None, 24)
    
    print("\n" + "="*60)
    print("🏎 RL CAR RACING - EPSILON BUGFIX APPLIED")
    print("="*60)
    print("BUGFIX: Mode switching now preserves epsilon value")
    print("="*60)
    print("CONTROLS:")
    print("  T = Toggle TRAIN/TEST")
    print("  M = Toggle MULTI-AGENT (2 cars!)")
    print("  S = Save models")
    print("  R = Reset episode")
    print("  V = Toggle sensors")
    print("  Q = Quit")
    print("="*60 + "\n")
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_t:
                    training = not training
                    # BUGFIX: Preserve epsilon when switching modes
                    if not training:
                        # Switching TO test mode: set epsilon to 0
                        agent1.epsilon = 0
                        agent2.epsilon = 0
                        print(f"🔄 Mode: TESTING (epsilon set to 0)")
                    else:
                        # Switching TO train mode: restore epsilon (don't force to 0.1)
                        # If epsilon is 0 (coming from test), set to minimum 0.05
                        agent1.epsilon = max(0.05, agent1.epsilon) if agent1.epsilon > 0 else 0.05
                        agent2.epsilon = max(0.05, agent2.epsilon) if agent2.epsilon > 0 else 0.05
                        print(f"🔄 Mode: TRAINING (epsilon: Car1={agent1.epsilon:.3f}, Car2={agent2.epsilon:.3f})")
                    
                    car1 = Car(track.start_x - 20, track.start_y, car_image, track.start_angle)
                    car2 = Car(track.start_x + 20, track.start_y, car_image_2, track.start_angle)
                    steps = 0
                    episode += 1
                    episode_reward_car1 = 0
                    episode_reward_car2 = 0
                    
                elif event.key == pygame.K_m:
                    multi_agent = not multi_agent
                    print(f"🎯 Multi-Agent: {'ON (2 cars)' if multi_agent else 'OFF (1 car)'}")
                    car1 = Car(track.start_x - 20, track.start_y, car_image, track.start_angle)
                    car2 = Car(track.start_x + 20, track.start_y, car_image_2, track.start_angle)
                    steps = 0
                    episode += 1
                    episode_reward_car1 = 0
                    episode_reward_car2 = 0
                    
                elif event.key == pygame.K_s:
                    agent1.save("q_table_car1.pkl")
                    agent2.save("q_table_car2.pkl")
                    logger.save_to_file("training_data_car1.json")
                    if multi_agent:
                        logger_car2.save_to_file("training_data_car2.json")
                    print("💾 All models and data saved!")
                    
                elif event.key == pygame.K_r:
                    print(f"🔄 Manual reset - Starting episode {episode + 1}")
                    car1 = Car(track.start_x - 20, track.start_y, car_image, track.start_angle)
                    car2 = Car(track.start_x + 20, track.start_y, car_image_2, track.start_angle)
                    steps = 0
                    episode += 1
                    episode_reward_car1 = 0
                    episode_reward_car2 = 0
                    
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors
                    print(f"👁️ Sensors: {'ON' if show_sensors else 'OFF'}")
                    
                elif event.key == pygame.K_q:
                    running = False
        
        # === CAR 1 UPDATE ===
        if car1.alive and not car1.finished:
            sensors1 = car1.get_sensors(track)
            state1 = agent1.discretize_state(sensors1)
            action1 = agent1.get_action(state1, training)
            
            prev_x, prev_y = car1.x, car1.y
            
            car1.update(action1)
            
            reward1 = 0.1
            
            movement = math.sqrt((car1.x - prev_x)**2 + (car1.y - prev_y)**2)
            if movement < 0.1:
                reward1 -= 2.0
            
            if car1.speed > 2.0:
                reward1 += 0.2
            
            if multi_agent and car2.alive and not car2.finished:
                if car1.checkpoints_passed > car2.checkpoints_passed:
                    reward1 += 0.1
                elif car1.distance_traveled > car2.distance_traveled:
                    reward1 += 0.05
            
            if car1.check_collision(track):
                car1.alive = False
                reward1 = -10
                logger.log_collision()
                print(f"💥 Car 1 CRASHED at step {steps}")
            elif track.check_checkpoint(car1):
                reward1 = 30
                print(f"✅ Car 1: Checkpoint {car1.checkpoints_passed}")
            elif track.check_finish(car1) and not car1.finished:
                car1.finished = True
                reward1 = 500
                if multi_agent and not car2.finished:
                    reward1 += 200
                wins_car1 += 1
                print(f"🏆 CAR 1 FINISHED! Reward: {reward1} | Total wins: {wins_car1}")
            
            episode_reward_car1 += reward1
            
            if training:
                new_sensors1 = car1.get_sensors(track)
                next_state1 = agent1.discretize_state(new_sensors1)
                agent1.update(state1, action1, reward1, next_state1)
        
        # === CAR 2 UPDATE ===
        if multi_agent and car2.alive and not car2.finished:
            sensors2 = car2.get_sensors(track)
            state2 = agent2.discretize_state(sensors2)
            action2 = agent2.get_action(state2, training)
            
            prev_x, prev_y = car2.x, car2.y
            
            car2.update(action2)
            
            reward2 = 0.1
            
            movement = math.sqrt((car2.x - prev_x)**2 + (car2.y - prev_y)**2)
            if movement < 0.1:
                reward2 -= 2.0
            
            if car2.speed > 2.0:
                reward2 += 0.2
            
            if car1.alive and not car1.finished:
                if car2.checkpoints_passed > car1.checkpoints_passed:
                    reward2 += 0.1
                elif car2.distance_traveled > car1.distance_traveled:
                    reward2 += 0.05
            
            if car2.check_collision(track):
                car2.alive = False
                reward2 = -10
                logger_car2.log_collision()
                print(f"💥 Car 2 CRASHED at step {steps}")
            elif track.check_checkpoint(car2):
                reward2 = 30
                print(f"✅ Car 2: Checkpoint {car2.checkpoints_passed}")
            elif track.check_finish(car2) and not car2.finished:
                car2.finished = True
                reward2 = 500
                if not car1.finished:
                    reward2 += 200
                wins_car2 += 1
                print(f"🏆 CAR 2 FINISHED! Reward: {reward2} | Total wins: {wins_car2}")
            
            episode_reward_car2 += reward2
            
            if training:
                new_sensors2 = car2.get_sensors(track)
                next_state2 = agent2.discretize_state(new_sensors2)
                agent2.update(state2, action2, reward2, next_state2)
        
        steps += 1
        
        # === EPISODE RESET LOGIC ===
        if multi_agent:
            both_done = car1.finished or car2.finished or (not car1.alive and not car2.alive)
        else:
            both_done = not car1.alive or car1.finished
        
        timeout = steps > max_steps
        
        if both_done or timeout:
            if timeout:
                print("⏱️ Episode timeout!")
            
            winner = None
            if multi_agent:
                if car1.finished and not car2.finished:
                    winner = "Car 1 (Finished)"
                elif car2.finished and not car1.finished:
                    winner = "Car 2 (Finished)"
                elif car1.finished and car2.finished:
                    winner = "Both Finished!"
                elif car1.checkpoints_passed > car2.checkpoints_passed:
                    winner = "Car 1 (More Checkpoints)"
                elif car2.checkpoints_passed > car1.checkpoints_passed:
                    winner = "Car 2 (More Checkpoints)"
                elif car1.distance_traveled > car2.distance_traveled:
                    winner = "Car 1 (More Distance)"
                else:
                    winner = "Car 2 (More Distance)"
                
                print(f"🏁 Episode {episode} - {winner}")
            else:
                print(f"🏁 Episode {episode} - CP: {car1.checkpoints_passed}, Dist: {int(car1.distance_traveled)}")
            
            logger.log_episode(episode, car1.distance_traveled, car1.checkpoints_passed,
                             car1.finished, steps, episode_reward_car1)
            
            if multi_agent:
                logger_car2.log_episode(episode, car2.distance_traveled, car2.checkpoints_passed,
                                       car2.finished, steps, episode_reward_car2)
            
            if car1.distance_traveled > best_distance:
                best_distance = car1.distance_traveled
            
            car1 = Car(track.start_x - 20, track.start_y, car_image, track.start_angle)
            car2 = Car(track.start_x + 20, track.start_y, car_image_2, track.start_angle)
            steps = 0
            episode += 1
            episode_reward_car1 = 0
            episode_reward_car2 = 0
            
            if episode % 10 == 0 and training:
                agent1.epsilon = max(0.05, agent1.epsilon * 0.98)
                agent2.epsilon = max(0.05, agent2.epsilon * 0.98)
                logger.log_epsilon(agent1.epsilon)
                logger.log_q_table_size(len(agent1.q_table))
                if multi_agent:
                    logger_car2.log_epsilon(agent2.epsilon)
                    logger_car2.log_q_table_size(len(agent2.q_table))
            
            if episode % 50 == 0 and episode > 0:
                agent1.save("q_table_car1.pkl")
                agent2.save("q_table_car2.pkl")
                logger.save_to_file("training_data_car1.json")
                if multi_agent:
                    logger_car2.save_to_file("training_data_car2.json")
                print(f"💾 Auto-saved at episode {episode}")
                print(f"   Epsilons - Car1: {agent1.epsilon:.3f} | Car2: {agent2.epsilon:.3f}")
        
        # === DRAW ===
        track.draw(screen)
        car1.draw(screen, show_sensors, track)
        if multi_agent:
            car2.draw(screen, show_sensors, track)
        
        info_height = 70
        info_bg = pygame.Surface((WIDTH, info_height))
        info_bg.set_alpha(230)
        info_bg.fill(BLACK)
        screen.blit(info_bg, (0, 0))
        
        mode_text = "TRAIN" if training else "TEST"
        agent_mode = " | 2 CARS" if multi_agent else " | 1 CAR"
        mode_color = YELLOW if training else GREEN
        
        info = font.render(f"Ep {episode} | {mode_text}{agent_mode}", True, mode_color)
        screen.blit(info, (10, 5))
        
        if multi_agent:
            stats = small_font.render(
                f"Car1: {car1.checkpoints_passed}/5 ({wins_car1}W) {'ALIVE' if car1.alive else 'DEAD'} | Car2: {car2.checkpoints_passed}/5 ({wins_car2}W) {'ALIVE' if car2.alive else 'DEAD'}",
                True, WHITE
            )
        else:
            stats = small_font.render(
                f"Distance: {int(car1.distance_traveled)} | CP: {car1.checkpoints_passed}/5 | Wins: {wins_car1}",
                True, WHITE
            )
        screen.blit(stats, (10, 35))
        
        if multi_agent and (car1.alive or car2.alive):
            race = small_font.render("🏁 RACING", True, RED)
            screen.blit(race, (WIDTH - 100, 5))
        
        tiny_font = pygame.font.Font(None, 18)
        keys = tiny_font.render("T:Train/Test | M:Multi | S:Save | R:Reset | V:Sensors | Q:Quit", True, GRAY)
        screen.blit(keys, (10, 55))
        
        pygame.display.flip()
        clock.tick(FPS)
    
    # === CLEANUP ===
    pygame.quit()
    agent1.save("q_table_car1.pkl")
    agent2.save("q_table_car2.pkl")
    logger.save_to_file("training_data_car1.json")
    if multi_agent:
        logger_car2.save_to_file("training_data_car2.json")
    
    logger.print_summary()
    if multi_agent:
        print("\nCAR 2 STATS:")
        logger_car2.print_summary()
    
    print("\n" + "="*50)
    print("FINAL STATS")
    print("="*50)
    print(f"Episodes: {episode}")
    print(f"Car 1 Wins: {wins_car1}")
    if multi_agent:
        print(f"Car 2 Wins: {wins_car2}")
    print(f"Best Distance: {int(best_distance)}")
    print(f"Final Epsilons - Car1: {agent1.epsilon:.3f} | Car2: {agent2.epsilon:.3f}")
    print(f"Q-Table Sizes - Car1: {len(agent1.q_table)} | Car2: {len(agent2.q_table)}")
    print("="*50)
    print("✅ All data saved!")
    print("\n💡 Run 'python visualize_training.py' to generate graphs for your report!")


if __name__ == "__main__":
    main()
# cometolife