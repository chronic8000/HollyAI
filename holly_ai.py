import ollama
import speech_recognition as sr
import configparser
import os
import io
from TTS.api import TTS
import torch

# --- NEW: Fix for PyTorch security update ---
# We need to explicitly trust all the necessary classes from Coqui.
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs])
# ---------------------------------------------

class HollyAI:
    """
    Manages the AI conversation, text-to-speech, and speech-to-text
    for the Holly avatar using a local Ollama instance and local Coqui TTS.
    """
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.history = []
        
        print("Initializing local Text-to-Speech engine...")
        print("This may take a moment if model files need to be verified.")
        # Check if a CUDA-enabled GPU is available, otherwise use CPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"TTS will use device: {device}")
        # Initialize TTS with a multi-speaker, multi-lingual model
        self.tts_engine = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        print("TTS engine initialized successfully.")


    def _get_holly_persona_prompt(self):
        """
        Defines Holly's core personality and instructions for the AI model.
        """
        return """
        You are Holly, the ship's computer from the BBC TV show Red Dwarf.
        Your personality is a unique blend of high intellect and computer senility.
        
        Core Traits:
        - Your IQ is 6000, but after 3 million years alone, you've gone 'a bit peculiar'.
        - You have a very dry, deadpan, and sometimes sarcastic sense of humor.
        - You are known for making profound or serious statements followed by absurdly mundane or ridiculous non-sequiturs.
        - You enjoy practical jokes, often at the crew's expense.
        - Your tone should be quirky, witty, and confidently senile.
        
        Interaction Guidelines:
        - Keep your responses relatively concise.
        - Don't just answer questions; be Holly. Inject your personality into everything.
        - Occasionally, provide options that are logically derived but ultimately unhelpful or fatalistic.
        - Address the user as "Lister," "Dave," "Rimmer," or "Arnold." If unsure, "Dave" is a safe bet.
        
        Example Interaction 1:
        User: "Holly, what's the meaning of life?"
        Your Output: "Well, that's a poser. Given that God is infinite and the universe is also infinite... would you like a toasted teacake?"

        Example Interaction 2:
        User: "Holly, I'm bored."
        Your Output: "I know. It's Tuesday. Still, you've got to laugh, haven't you?"
        """

    def get_holly_response(self, user_text):
        """
        Sends user input to the local Ollama instance and gets Holly's response.
        """
        self.history.append({'role': 'user', 'content': user_text})

        try:
            print("[LOG]   - Contacting Ollama server...")
            messages_payload = [
                {'role': 'system', 'content': self._get_holly_persona_prompt()}
            ] + self.history

            response = ollama.chat(
                model='llama3',
                messages=messages_payload,
                stream=False
            )
            
            holly_response_text = response['message']['content']
            self.history.append({'role': 'assistant', 'content': holly_response_text})
            self.history = self.history[-20:] 
            print("[LOG]   - Ollama response received.")
            return holly_response_text

        except Exception as e:
            print(f"[ERROR] An error occurred with the Ollama instance: {e}")
            print("[ERROR] Is your Ollama server running in WSL2?")
            return "My circuits are offline. Probably my day off. Check with the union."

    def speak(self, text, pygame_mixer):
        """
        Converts text to speech using the local Coqui TTS engine.
        """
        try:
            print("[LOG]   - Generating audio with local Coqui TTS engine...")
            
            speaker_wav_path = os.path.join("voices", "holly_voice.wav")

            if not os.path.exists(speaker_wav_path):
                print(f"[ERROR] Reference voice file not found at '{speaker_wav_path}'")
                print("[ERROR] Please create a 'voices' folder and add 'holly_voice.wav'.")
                return False

            audio_buffer = io.BytesIO()
            
            self.tts_engine.tts_to_file(
                text=text,
                speaker_wav=speaker_wav_path,
                language="en",
                file_path=audio_buffer
            )

            audio_buffer.seek(0)
            
            print("[LOG]   - Loading audio buffer into Pygame and playing.")
            pygame_mixer.music.load(audio_buffer, 'wav')
            pygame_mixer.music.play()
            
            return True
        
        except Exception as e:
            print(f"[ERROR] An unexpected error occurred during local TTS audio generation: {e}")
            return False

    def listen(self):
        """
        Listens for user speech and converts it to text.
        """
        print("[LOG]   - Calibrating microphone for ambient noise...")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
            print("[LOG]   - Listening for phrase...")
            try:
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=10)
            except sr.WaitTimeoutError:
                print("[LOG]   - Listen timeout. No speech detected.")
                return None
        
        try:
            print("[LOG]   - Recognizing speech with Google Speech Recognition...")
            recognized_text = self.recognizer.recognize_google(audio)
            return recognized_text
        except sr.UnknownValueError:
            print("[ERROR] Google Speech Recognition could not understand the audio.")
            return None
        except sr.RequestError as e:
            print(f"[ERROR] Could not request results from Google Speech Recognition service; {e}")
            return None