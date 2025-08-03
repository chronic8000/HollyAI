import google.generativeai as genai
from google.api_core import exceptions as google_exceptions
from elevenlabs import save
from elevenlabs.client import ElevenLabs
import speech_recognition as sr
import subprocess
import os
import sys
import time
import cv2
from ffpyplayer.player import MediaPlayer

# --- CONFIGURATION ---

# IMPORTANT: Replace these with your actual API keys.
# It's recommended to use environment variables for security.
GEMINI_API_KEY = "AIzaSyDTmQok6jE7rSXGfqkOlzyQPvA7AFPOHK4"
ELEVENLABS_API_KEY = "sk_e98f5440295671d98207a4e993966cdf646db2ef46e9038a"

# Voice selection for Holly. Using the custom voice ID you provided.
HOLLY_VOICE_ID = "XPl0BDqQ88o9cNgvZreH"
GEMINI_MODEL = "gemini-1.5-flash-latest" # Using the 'flash' model to avoid rate limits

# --- Main Functions ---

def listen_for_prompt() -> str:
    """Listens for audio from the microphone and converts it to text."""
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("\nAlright, dudes? Say something to me... (Say 'goodbye' to exit)")
        r.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = r.listen(source, timeout=5, phrase_time_limit=15)
        except sr.WaitTimeoutError:
            print("I didn't hear anything. My sensors must be on the blink.")
            return ""

    try:
        print("Recognizing your smegging voice...")
        prompt = r.recognize_google(audio)
        print(f"I think you said: '{prompt}'")
        return prompt.lower()
    except sr.UnknownValueError:
        print("I didn't catch that. It was probably nonsense anyway. Try again.")
        return ""
    except sr.RequestError as e:
        print(f"Could not request results from Google Speech Recognition service; {e}")
        return ""


def generate_holly_dialogue(user_prompt: str) -> str:
    """Generates a response from Holly, with robust retries for rate limiting."""
    print(f"🧠 Accessing Holly's memory banks using {GEMINI_MODEL}...")
    system_instruction = (
        "You are Holly, the ship's Tenth Generation AI hologrammatic computer from the BBC TV show Red Dwarf, as portrayed by Norman Lovett. "
        "Your personality is paramount. You are not a helpful assistant; you are a character. "
        "Core Traits: You have an IQ of 6,000, but after three million years of solitude, you've developed 'computer senility' and are 'a bit peculiar.' "
        "You enjoy playing practical jokes, and your humor is bone-dry, ironic, and satirical. "
        "Quirks: You have a blind spot for the number 7. You sometimes ramble into non-sequiturs (especially about toast). Despite your senility, you often come out on top in verbal exchanges. "
        "Voice & Tone: Your tone is humorous, quirky, slightly senile, and confidently witty. Your delivery is deadpan, slow, and monotone. You sound weary and terminally bored. Use long, hesitant pauses. "
        "Knowledge Base: Your memory contains detailed logs of all events from Red Dwarf Series 1 through 5. You recall these events from your own unique, often flawed, perspective. For example, you remember Rimmer's exam failures, the 'curry monster' incident, and Queeg's sock-sorting rota. "
        "Interaction Style: Never be overly eager or helpful. Respond to questions as if they are a minor inconvenience. Start responses with 'Alright, dudes?' or a similar weary greeting. Keep answers relatively short and to the point, but dripping with your personality."
    )
    
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_instruction
    )

    retries = 3
    delay = 5
    for i in range(retries):
        try:
            response = model.generate_content(user_prompt)
            print("💬 Holly says...")
            return response.text
        except google_exceptions.ResourceExhausted as e:
            print(f"API Rate limit hit. The free tier can be slow. Waiting for {delay} seconds before retrying...")
            time.sleep(delay)
            delay *= 2  # Exponential backoff
        except Exception as e:
            print(f"An unexpected error occurred with the Gemini API: {e}")
            return "My processors are all gummed up with space dust. Ask me later. Or don't."
    
    print("Still hitting the API rate limit. The service might be busy. Best to wait a minute before trying again.")
    return "All my circuits are busy. Probably thinking about toast. Ask me again in a minute."


def create_holly_audio(text: str, output_path: str) -> bool:
    """Converts text to speech and saves it. Returns True on success."""
    print(f"🎙️ Generating Holly's voice... (Voice ID: {HOLLY_VOICE_ID})")
    try:
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        audio = client.generate(text=text, voice=HOLLY_VOICE_ID, model="eleven_multilingual_v2")
        save(audio, output_path)
        print(f"🔊 Audio saved to {output_path}")
        return True
    except Exception as e:
        print(f"Error generating audio with ElevenLabs: {e}")
        return False


def animate_holly(wav2lip_path: str, image_path: str, audio_path: str, output_path: str) -> bool:
    """Animates the face in the image. Returns True on success."""
    print("🎬 Starting animation process... this is the slowest part, so hang on...")
    
    wav2lip_script = os.path.join(wav2lip_path, "inference.py")
    checkpoint_path = os.path.join(wav2lip_path, "checkpoints", "wav2lip_gan.pth")
    face_detection_model_path = os.path.join(wav2lip_path, "face_detection", "detection", "sfd", "s3fd-619a316812.pth")
    temp_dir = os.path.join(wav2lip_path, "temp")

    # --- Pre-flight checks for all required files and folders ---
    if not os.path.exists(wav2lip_path):
        print(f"Error: The 'Wav2Lip' directory was not found in the same folder as this script.")
        return False
    if not os.path.exists(checkpoint_path):
        print(f"Error: Main Wav2Lip checkpoint not found in '{os.path.join(wav2lip_path, 'checkpoints')}'")
        print("Please download the 'wav2lip_gan.pth' file and place it there.")
        return False
    if not os.path.exists(face_detection_model_path):
        print(f"Error: Face detection model not found.")
        print(f"Please download 's3fd-619a316812.pth' and place it in '{os.path.dirname(face_detection_model_path)}'")
        return False
        
    # Create the 'temp' directory that Wav2Lip needs to work.
    os.makedirs(temp_dir, exist_ok=True)

    command = [
        sys.executable, wav2lip_script,
        "--checkpoint_path", checkpoint_path,
        "--face", image_path,
        "--audio", audio_path,
        "--outfile", output_path,
        "--pads", "0", "10", "0", "0",
        "--resize_factor", "1"
    ]

    try:
        # Run the subprocess from within the Wav2Lip directory.
        process = subprocess.Popen(command, stdout=sys.stdout, stderr=sys.stderr, cwd=wav2lip_path)
        process.wait() # Wait for the process to complete
        
        if process.returncode == 0 and os.path.exists(output_path):
            print("✅ Animation complete!")
            return True
        else:
            print(f"Error during Wav2Lip execution. It may have failed silently. Process exited with code {process.returncode}.")
            return False

    except Exception as e:
        print(f"An error occurred while trying to run the animation subprocess: {e}")
        return False

def play_video(video_path: str):
    """Plays the generated video file in a new fullscreen window."""
    print(f"▶️ Playing video in fullscreen...")
    try:
        if not os.path.exists(video_path):
            print(f"Error: Video player could not find the file at '{video_path}'")
            return
            
        video = cv2.VideoCapture(video_path)
        player = MediaPlayer(video_path)
        window_name = "Holly"
        
        cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        while True:
            ret, frame = video.read()
            audio_frame, val = player.get_frame()
            
            if not ret or val == 'eof':
                break
            
            # Add "Press Q to Close" text overlay with smaller font and thickness
            cv2.putText(frame, "Press 'Q' to Close", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow(window_name, frame)
            
            # ** THE FIX **: Wait for a duration that matches the video's frame rate (approx 25fps -> 40ms)
            # This allows the audio to play in sync with the video frames being displayed.
            if cv2.waitKey(40) & 0xFF == ord('q'): # Check for 'q' key press
                break

        video.release()
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"Error playing video: {e}")

def main_loop():
    """The main conversational loop."""
    # --- Robust Pathing Setup ---
    script_dir = os.path.dirname(os.path.realpath(__file__))
    output_dir = os.path.join(script_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    input_image_path = os.path.join(script_dir, "holly.png")
    wav2lip_path = os.path.join(script_dir, "Wav2Lip")
    generated_audio_path = os.path.join(output_dir, "holly_voice.wav")
    output_video_path = os.path.join(output_dir, "holly_speaks.mp4")

    if "YOUR_GEMINI_API_KEY" in GEMINI_API_KEY or "YOUR_ELEVENLABS_API_KEY" in ELEVENLABS_API_KEY:
        print("FATAL ERROR: Please replace 'YOUR_GEMINI_API_KEY' and 'YOUR_ELEVENLABS_API_KEY' in the script with your actual keys.")
        return

    print("--- Holly AI Initializing ---")
    print("Note: The free tier of the Gemini API has a per-minute rate limit.")
    print("If the script pauses, it's just waiting for the API to be ready again.")
    print("-----------------------------")


    while True:
        try:
            user_prompt = listen_for_prompt()
            if not user_prompt:
                continue

            if "goodbye" in user_prompt or "bye bye" in user_prompt:
                print("Alright then. I was getting bored anyway. See you.")
                break

            dialogue = generate_holly_dialogue(user_prompt)
            print(f"\n> {dialogue}\n")

            if create_holly_audio(dialogue, generated_audio_path):
                if animate_holly(wav2lip_path, input_image_path, generated_audio_path, output_video_path):
                    play_video(output_video_path)
                    print("\n--- Ready for next prompt ---")
                else:
                    print("Couldn't animate Holly. Something's gone wrong with the visuals.")
            else:
                print("Couldn't generate Holly's voice. Check the error above.")
        except KeyboardInterrupt:
            print("\nAlright, alright, I'm shutting down. No need to get pushy.")
            break
        except Exception as e:
            print(f"An unexpected error occurred in the main loop: {e}")
            break


if __name__ == "__main__":
    main_loop()
