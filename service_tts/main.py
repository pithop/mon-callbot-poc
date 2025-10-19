import os
import time
import uuid
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from TTS.api import TTS

# --- Configuration ---
# On choisit un modèle VITS pour le français.
# Il est de très bonne qualité et plus léger que XTTS.
MODEL_NAME = "tts_models/fr/css10/vits"

print(f"--- Chargement du modèle TTS {MODEL_NAME} ---")
# On charge le modèle au démarrage.
# Le téléchargement se fera au premier lancement (par le serveur GitHub, pas toi).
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
        # On utilise 'tts_to_file' pour sauvegarder le .wav
        tts.tts_to_file(
            text=request.text,
            file_path=output_path
        )
        
        end_time = time.time() # Fin du chrono
        processing_time = end_time - start_time
        
        print(f"Génération terminée en {processing_time:.2f}s")
        print(f"Fichier audio sauvegardé: {output_path}")

        # 2. Renvoyer le fichier
        # On crée une "tâche de fond" pour supprimer le fichier APRÈS
        # que la réponse ait été envoyée au client.
        cleanup_task = BackgroundTask(os.remove, output_path)

        return FileResponse(
            output_path,
            media_type="audio/wav",
            filename="response.wav", # Nom du fichier que l'utilisateur téléchargera
            background=cleanup_task
        )

    except Exception as e:
        print(f"Erreur durant la synthèse: {e}")
        return {"error": str(e)}, 500

# --- Lancement du serveur (pour le développement) ---
if __name__ == "__main__":
    # IMPORTANT: On utilise le port 8003
    uvicorn.run("main:app", host="0.0.0.0", port=8003, reload=True)