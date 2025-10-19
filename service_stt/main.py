import os
import time
import uuid
import uvicorn
from fastapi import FastAPI, UploadFile, File
from faster_whisper import WhisperModel

# --- Configuration ---
# On choisit le modèle. "tiny.en" est petit et rapide, mais "base" ou "base"
# sont meilleurs pour le français. "base" est un bon équilibre.
MODEL_SIZE = "base" 
MODEL_DEVICE = "cpu" # Change "cpu" en "cuda" si tu as un GPU NVIDIA
MODEL_COMPUTE_TYPE = "int8" # "float16" si tu es sur GPU

print(f"--- Chargement du modèle {MODEL_SIZE} ---")
# On charge le modèle au démarrage du service (pas à chaque appel !)
# Cela peut prendre du temps au premier lancement (téléchargement)
try:
    model = WhisperModel(MODEL_SIZE, device=MODEL_DEVICE, compute_type=MODEL_COMPUTE_TYPE)
    print(f"--- Modèle {MODEL_SIZE} chargé avec succès ---")
except Exception as e:
    print(f"Erreur lors du chargement du modèle: {e}")
    exit()

# Crée l'application FastAPI
app = FastAPI(
    title="Service de Transcription (STT)",
    description="API pour transcrire l'audio en texte avec faster-whisper."
)

# --- Point d'entrée (Endpoint) ---

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Transcrire un fichier audio et renvoyer le texte.
    """
    print(f"Réception du fichier: {file.filename}")

    # On utilise un nom de fichier unique pour éviter les conflits
    # C'est une étape cruciale dans un système temps-réel
    temp_filename = f"temp_{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
    
    start_time = time.time() # Début du chrono

    try:
        # 1. Sauvegarder temporairement le fichier uploadé
        with open(temp_filename, "wb") as buffer:
            buffer.write(await file.read())
        
        print(f"Fichier sauvegardé temporairement: {temp_filename}")

        # 2. Transcrire le fichier audio
        # 'beam_size=5' est le réglage par défaut, bon pour la précision
        # 'language="fr"' force la détection en français
        segments, info = model.transcribe(
            temp_filename, 
            beam_size=5,
            language="fr"
        )
        
        print(f"Transcription en cours... (Langue détectée: {info.language})")

        # 3. Concaténer les segments de texte
        transcription = " ".join([segment.text for segment in segments])
        
        end_time = time.time() # Fin du chrono
        processing_time = end_time - start_time

        print(f"Transcription terminée en {processing_time:.2f}s")
        print(f"Texte: {transcription}")

        # 4. Renvoyer le résultat
        return {
            "filename": file.filename,
            "language": info.language,
            "transcription": transcription.strip(), # .strip() pour enlever les espaces au début/fin
            "processing_time_sec": round(processing_time, 2)
        }

    except Exception as e:
        print(f"Erreur durant la transcription: {e}")
        return {"error": str(e)}, 500
    
    finally:
        # 5. Nettoyer le fichier temporaire (très important !)
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
            print(f"Fichier temporaire supprimé: {temp_filename}")

# --- Lancement du serveur (pour le développement) ---
if __name__ == "__main__":
    # Ceci permet de lancer le script avec "python main.py"
    # --reload : le serveur redémarre si tu modifies le code
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)