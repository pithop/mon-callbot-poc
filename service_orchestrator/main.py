import time
import uvicorn
import httpx # La librairie pour appeler nos autres services
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import os
import uuid
from starlette.background import BackgroundTask

# --- Configuration ---
app = FastAPI(
    title="Service Orchestrateur",
    description="Le chef d'orchestre qui connecte STT, NLP, et TTS."
)

# Adresses de nos microservices.
# Puisqu'ils tournent tous dans le même conteneur Codespaces,
# on peut utiliser 'localhost' pour qu'ils se parlent entre eux.
STT_SERVICE_URL = "http://localhost:8001/transcribe"
NLP_SERVICE_URL = "http://localhost:8002/generate"
TTS_SERVICE_URL = "http://localhost:8003/synthesize"

# On crée un "client" HTTP réutilisable
# 'timeout=120.0' pour laisser le temps aux modèles IA de répondre
client = httpx.AsyncClient(timeout=120.0) 

@app.post("/chat-audio")
async def chat_audio_pipeline(file: UploadFile = File(...)):
    """
    Pipeline complète : Audio In -> STT -> NLP -> TTS -> Audio Out
    """
    print("--- Pipeline /chat-audio démarrée ---")
    start_total_time = time.time()
    
    # 1. Sauvegarder temporairement le fichier audio reçu
    temp_in_filename = f"temp_in_{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
    with open(temp_in_filename, "wb") as buffer:
        buffer.write(await file.read())
    print(f"Fichier audio reçu: {file.filename}")

    try:
        # --- ÉTAPE 1: Appel du Service STT (Audio -> Texte) ---
        print("Étape 1: Appel STT (Port 8001)...")
        stt_start_time = time.time()
        
        with open(temp_in_filename, "rb") as f:
            files = {'file': (file.filename, f, file.content_type)}
            response_stt = await client.post(STT_SERVICE_URL, files=files)
        
        if response_stt.status_code != 200:
            raise HTTPException(status_code=500, detail=f"Erreur STT: {response_stt.text}")
        
        stt_data = response_stt.json()
        transcribed_text = stt_data['transcription']
        print(f"STT (terminé en {time.time() - stt_start_time:.2f}s): '{transcribed_text}'")

        # --- ÉTAPE 2: Appel du Service NLP (Texte -> Texte) ---
        print("Étape 2: Appel NLP (Port 8002)...")
        nlp_start_time = time.time()
        
        response_nlp = await client.post(NLP_SERVICE_URL, json={
            "prompt": transcribed_text,
            "max_tokens": 100
        })
        
        if response_nlp.status_code != 200:
            raise HTTPException(status_code=500, detail=f"Erreur NLP: {response_nlp.text}")
            
        nlp_data = response_nlp.json()
        response_text = nlp_data['reponse_generee']
        print(f"NLP (terminé en {time.time() - nlp_start_time:.2f}s): '{response_text}'")

        # --- ÉTAPE 3: Appel du Service TTS (Texte -> Audio) ---
        print("Étape 3: Appel TTS (Port 8003)...")
        tts_start_time = time.time()
        
        response_tts = await client.post(TTS_SERVICE_URL, json={"text": response_text})

        if response_tts.status_code != 200:
            raise HTTPException(status_code=500, detail=f"Erreur TTS: {response_tts.text}")
        
        # Le service TTS renvoie directement le fichier audio, pas du JSON
        # On le sauvegarde temporairement
        temp_out_filename = f"temp_out_{uuid.uuid4()}.wav"
        with open(temp_out_filename, "wb") as f:
            f.write(response_tts.content)
            
        print(f"TTS (terminé en {time.time() - tts_start_time:.2f}s): Fichier audio généré.")

        # --- ÉTAPE 4: Renvoyer l'audio final ---
        end_total_time = time.time()
        print(f"--- Pipeline terminée en {end_total_time - start_total_time:.2f}s ---")
        
        # On renvoie le fichier et on le supprime après (BackgroundTask)
        return FileResponse(
            temp_out_filename,
            media_type="audio/wav",
            filename="final_response.wav",
            background=BackgroundTask(os.remove, temp_out_filename)
        )

    except Exception as e:
        print(f"Erreur dans la pipeline: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Nettoyer le fichier audio initial dans tous les cas
        if os.path.exists(temp_in_filename):
            os.remove(temp_in_filename)

if __name__ == "__main__":
    # IMPORTANT: On utilise un port différent (8000) !
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)