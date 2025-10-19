import time
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from ctransformers import AutoModelForCausalLM

# --- Configuration (MODIFIÉE) ---
# On prend un modèle beaucoup plus léger : TinyLlama-1.1B-Chat
# Il ne fait que ~670 Mo au lieu de 4.1 Go.
MODEL_ID = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
MODEL_FILE = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" 
MODEL_TYPE = "llama" # Le type de modèle est 'llama'

print(f"--- Chargement du modèle {MODEL_ID} ---")
# On charge le modèle au démarrage (téléchargement de ~670 Mo)
try:
    llm = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        model_file=MODEL_FILE,
        model_type=MODEL_TYPE,
    )
    print("--- Modèle NLP (léger) chargé avec succès ---")
except Exception as e:
    print(f"Erreur lors du chargement du modèle: {e}")
    exit()

# Crée l'application FastAPI
app = FastAPI(
    title="Service de Génération de Texte (NLP)",
    description="API pour générer des réponses avec TinyLlama (version légère)."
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

    # --- Prompt Template (MODIFIÉ) ---
    # Chaque modèle a sa propre façon de "comprendre" les instructions.
    # TinyLlama-Chat utilise ce format spécifique.
    system_prompt = "Tu es un assistant IA pour un callbot. Réponds de manière concise et naturelle en français."
    
    # Formatage spécifique pour TinyLlama
    formatted_prompt = f"""<|system|>
{system_prompt}
<|user|>
{request.prompt}
<|assistant|>"""

    try:
        # 1. Générer la réponse
        print("Génération en cours...")
        response_text = llm(
            formatted_prompt,
            max_new_tokens=request.max_tokens,
            temperature=0.7,
            stop=["<|user|>"] # On l'arrête s'il essaie de simuler l'utilisateur
        )
        
        end_time = time.time() # Fin du chrono
        processing_time = end_time - start_time
        
        print(f"Génération terminée en {processing_time:.2f}s")
        print(f"Réponse: {response_text}")

        # 2. Renvoyer le résultat
        return {
            "prompt_recu": request.prompt,
            "reponse_generee": response_text.strip(),
            "processing_time_sec": round(processing_time, 2)
        }

    except Exception as e:
        print(f"Erreur durant la génération: {e}")
        return {"error": str(e)}, 500

# --- Lancement du serveur (inchangé) ---
if __name__ == "__main__":
    # On utilise toujours le port 8002
    uvicorn.run("main:app", host="0.0.0.0", port=8002, reload=True)