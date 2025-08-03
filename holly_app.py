import pygame
import pygame_gui
import threading
import random
import math
import sys
from holly_ai import HollyAI

# --- Constants and Configuration ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
BACKGROUND_COLOR = (0, 0, 0)
HOLLY_SIZE = (250, 250)
FPS = 60

class HollyApp:
    def __init__(self):
        pygame.init()
        pygame.mixer.init()

        # Set up the display
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Holly AI Avatar")
        
        self.ui_manager = pygame_gui.UIManager((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()

        # Load and scale Holly's image
        try:
            self.holly_base_image = pygame.image.load("holly.png").convert_alpha()
            self.holly_base_image = pygame.transform.scale(self.holly_base_image, HOLLY_SIZE)
        except pygame.error:
            print("Error: 'holly.png' not found. Please place the image in the same directory.")
            sys.exit()
            
        self.holly_rect = self.holly_base_image.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2))

        # --- Physics-based movement variables ---
        self.center_x = SCREEN_WIDTH // 2
        self.center_y = SCREEN_HEIGHT // 2
        self.dx = 0.0
        self.dy = 0.0
        self.attraction_strength = 0.001
        self.jitter_strength = 0.05
        self.damping = 0.98
        self.max_speed = 1.0

        # Animation state for "talking"
        self.is_talking = False
        self.talk_anim_frame = 0
        self.talk_anim_speed = 0.2

        # Status and state management
        self.status_text = "Press SPACE to talk to Holly"
        self.is_listening = False
        self.is_processing = False
        self.font = pygame.font.Font(None, 28)

        # AI Backend
        self.holly_ai = HollyAI()

    def _update_holly_position(self):
        """ Handles the slow, physics-based floating movement of Holly's head. """
        vector_to_center_x = self.center_x - self.holly_rect.centerx
        vector_to_center_y = self.center_y - self.holly_rect.centery

        attraction_ax = vector_to_center_x * self.attraction_strength
        attraction_ay = vector_to_center_y * self.attraction_strength
        
        jitter_ax = (random.random() - 0.5) * self.jitter_strength
        jitter_ay = (random.random() - 0.5) * self.jitter_strength
        
        self.dx += attraction_ax + jitter_ax
        self.dy += attraction_ay + jitter_ay
        
        self.dx *= self.damping
        self.dy *= self.damping
        
        speed = math.sqrt(self.dx**2 + self.dy**2)
        if speed > self.max_speed:
            self.dx = (self.dx / speed) * self.max_speed
            self.dy = (self.dy / speed) * self.max_speed

        self.holly_rect.x += self.dx
        self.holly_rect.y += self.dy

    def _animate_talking(self):
        """ Simulates a talking animation by slightly scaling the image. """
        if self.is_talking:
            self.talk_anim_frame += self.talk_anim_speed
            scale_factor = 1.0 + math.sin(self.talk_anim_frame) * 0.05
            
            new_width = int(HOLLY_SIZE[0] * scale_factor)
            new_height = int(HOLLY_SIZE[1] * scale_factor)
            
            current_center = self.holly_rect.center
            scaled_image = pygame.transform.scale(self.holly_base_image, (new_width, new_height))
            self.holly_rect = scaled_image.get_rect(center=current_center)
            return scaled_image
        else:
            self.holly_rect.size = HOLLY_SIZE
            return self.holly_base_image
            
    def _draw_status_text(self):
        """ Renders the status text at the bottom of the screen. """
        text_surface = self.font.render(self.status_text, True, (200, 200, 200))
        text_rect = text_surface.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 30))
        self.screen.blit(text_surface, text_rect)

    def handle_conversation(self):
        """
        This function runs in a separate thread to handle the entire
        conversation flow without freezing the main UI. NOW WITH DETAILED LOGGING.
        """
        print("\n--- NEW CONVERSATION TURN ---")
        
        # 1. Listen for user input
        print("[LOG] STEP 1: Listening for user input...")
        self.is_listening = True
        self.status_text = "Listening..."
        user_input = self.holly_ai.listen()
        self.is_listening = False
        
        if user_input:
            print(f"[LOG] STEP 1 COMPLETE: Speech recognized as: '{user_input}'")
            
            # 2. Process and get AI response
            print("[LOG] STEP 2: Sending text to Ollama for a response...")
            self.is_processing = True
            self.status_text = "Thinking... (probably about toast)"
            holly_response = self.holly_ai.get_holly_response(user_input)
            
            if holly_response:
                print(f"[LOG] STEP 2 COMPLETE: Ollama responded.")
                
                # 3. Speak the response
                print("[LOG] STEP 3: Sending response to ElevenLabs to generate audio...")
                self.status_text = "Speaking..."
                success = self.holly_ai.speak(holly_response, pygame.mixer)
                
                if success:
                    self.is_talking = True
                    print("[LOG] STEP 3 COMPLETE: Audio generation and playback started successfully.")
                else:
                    self.is_talking = False
                    print("[LOG] STEP 3 FAILED: Could not generate or play audio. Check error above.")
            else:
                 print("[LOG] STEP 2 FAILED: Ollama did not return a valid response.")
        else:
            print("[LOG] STEP 1 FAILED: No valid speech was detected.")
        
        # 4. Reset state after speaking or if listening failed
        self.is_processing = False
        if not self.is_talking: # Only reset status if not currently speaking
            self.status_text = "Press SPACE to talk to Holly"
        print("--- CONVERSATION TURN END ---\n")


    def run(self):
        """ The main application loop. """
        running = True
        while running:
            time_delta = self.clock.tick(FPS) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE and not self.is_listening and not self.is_processing and not self.is_talking:
                        threading.Thread(target=self.handle_conversation, daemon=True).start()

                self.ui_manager.process_events(event)

            if self.is_talking and not pygame.mixer.music.get_busy():
                self.is_talking = False
                self.status_text = "Press SPACE to talk to Holly"

            self.ui_manager.update(time_delta)
            self._update_holly_position()

            self.screen.fill(BACKGROUND_COLOR)
            
            current_holly_image = self._animate_talking()
            self.screen.blit(current_holly_image, self.holly_rect)
            
            self._draw_status_text()
            self.ui_manager.draw_ui(self.screen)

            pygame.display.flip()

        pygame.quit()
        sys.exit()

if __name__ == '__main__':
    app = HollyApp()
    app.run()