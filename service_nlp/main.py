import os
import time
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq # Nouvelle librairie


API_KEY = os.environ.get("GROQ_API_KEY")
if not API_KEY:
    print("ERREUR: La variable d'environnement GROQ_API_KEY n'est pas définie.")
    print("Veuillez la définir avec : export GROQ_API_KEY='votre_clé'")
    exit()


try:
    client = Groq(api_key=API_KEY)
    print("--- Client Groq (NLP) initialisé avec succès ---")
except Exception as e:
    print(f"Erreur lors de l'initialisation du client Groq: {e}")
    exit()


MODEL = "llama-3.3-70b-versatile" 


app = FastAPI(
    title="Service de Génération de Texte (NLP)",
    description="API pour générer des réponses avec Groq (LLaMA 3)."
)

# Modèle de données pour la requête (inchangé)
class GenerationRequest(BaseModel):
    prompt: str
    max_tokens: int = 150

# --- Point d'entrée (Endpoint) ---
@app.post("/generate")
async def generate_response(request: GenerationRequest):
    """
    Générer une réponse textuelle à partir d'un prompt.
    """
    print(f"Réception du prompt: {request.prompt}")
    start_time = time.time() # Début du chrono

    system_prompt = "Tu es un assistant IA pour un callbot. Réponds de manière concise et naturelle en français."

    try:
        print("Génération Groq en cours...")
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.prompt}
            ],
            model=MODEL,
            temperature=0.7,
            max_tokens=request.max_tokens,
        )

        response_text = chat_completion.choices[0].message.content

        end_time = time.time() 
        processing_time = end_time - start_time

        print(f"Génération (Groq) terminée en {processing_time:.2f}s")
        print(f"Réponse: {response_text}")

        return {
            "prompt_recu": request.prompt,
            "reponse_generee": response_text.strip(),
            "processing_time_sec": round(processing_time, 2)
        }

    except Exception as e:
        print(f"Erreur durant la génération Groq: {e}")
        return {"error": str(e)}, 500

if __name__ == "__main__":
    #port 8002
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)