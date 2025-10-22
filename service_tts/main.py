import os
import time
import uuid
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
# FIX 2: On importe JSONResponse pour les vraies erreurs
from fastapi.responses import FileResponse, JSONResponse 
from starlette.background import BackgroundTask
from TTS.api import TTS

# --- FIX 1: Correction du chemin ---
# On récupère le chemin absolu du script actuel (main.py)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# On construit un chemin absolu vers question.wav (qui est un dossier au-dessus)
SPEAKER_WAV_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "test_audio.mp3"))
print(f"--- Fichier speaker_wav (voix) : {SPEAKER_WAV_PATH} ---")
# On vérifie qu'il existe
if not os.path.exists(SPEAKER_WAV_PATH):
    print(f"ERREUR: Fichier speaker introuvable ! Assure-toi que 'question.wav' est à la racine.")
    # On peut s'arrêter ici, mais on va laisser le code planter pour voir l'erreur
    
# --- Configuration ---
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

print(f"--- Chargement du modèle TTS {MODEL_NAME} ---")
try:
    # On force l'utilisation du CPU. 
    tts = TTS(model_name=MODEL_NAME, gpu=False) 
    print("--- Modèle TTS chargé avec succès ---")
except Exception as e:
    print(f"Erreur lors du chargement du modèle TTS: {e}")
    exit()

# Crée l'application FastAPI
app = FastAPI(
    title="Service de Synthèse Vocale (TTS)",
    description="API pour générer de l'audio à partir de texte avec Coqui-TTS."
)

# Modèle de données pour la requête (le texte à synthétiser)
class TTSRequest(BaseModel):
    text: str

# --- Point d'entrée (Endpoint) ---

@app.post("/synthesize")
async def synthesize_speech(request: TTSRequest):
    """
    Synthétiser du texte en parole (fichier audio .wav).
    """
    print(f"Réception du texte: {request.text}")
    start_time = time.time() # Début du chrono

    # Nom de fichier audio unique pour éviter les conflits
    output_filename = f"temp_audio_{uuid.uuid4()}.wav"
    output_path = os.path.join(os.getcwd(), output_filename)

    try:
        # 1. Générer le fichier audio
        print("Génération audio en cours...")
        tts.tts_to_file(
            text=request.text,
            file_path=output_path,
            language="fr",
            speaker_wav=SPEAKER_WAV_PATH # <-- FIX 1: On utilise le chemin absolu
        )
        
        end_time = time.time() # Fin du chrono
        processing_time = end_time - start_time
        
        print(f"Génération terminée en {processing_time:.2f}s")
        print(f"Fichier audio sauvegardé: {output_path}")

        # 2. Renvoyer le fichier
        cleanup_task = BackgroundTask(os.remove, output_path)
        return FileResponse(
            output_path,
            media_type="audio/wav",
            filename="response.wav",
            background=cleanup_task
        )

    except Exception as e:
        print(f"Erreur durant la synthèse: {e}")
        # --- FIX 2: On renvoie une VRAIE erreur 500 ---
        return JSONResponse(
            status_code=500,
            content={"error": f"Erreur durant la synthèse: {e}"}
        )

# --- Lancement du serveur (pour le développement) ---
if __name__ == "__main__":
    # IMPORTANT: On utilise le port 8003
    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True)