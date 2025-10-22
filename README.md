# PoC Callbot IA (Inspiré par NOVAIA)

## Pourquoi ce projet ?

En découvrant l'offre "Tech Lead IA" de NOVAIA SASU, j'ai été vraiment intéressé par le défi : créer un callbot IA francophone, rapide et naturel. Même si je sais que je n'ai pas encore l'expérience pour être Tech Lead, le projet m'a tellement plu que j'ai voulu prouver que j'en comprenais les bases techniques.

J'ai donc décidé de construire ce Proof of Concept (PoC) sur mon temps libre. Mon but : montrer que je pouvais assembler une chaîne complète (parler -> comprendre -> répondre) en utilisant des technos similaires à celles de l'offre (Whisper, un LLM comme LLaMA/Mistral, XTTS) et en gardant à l'esprit le problème de la rapidité (latence).

Ce PoC montre qu'une pipeline STT → NLP → TTS est faisable avec les bons outils.

## Comment ça marche ? (L'Architecture)

J'ai construit ça comme un ensemble de petits services qui se parlent entre eux :

1.  **STT (La Transcription)** - Port `8001`
    * Prend l'audio, sort le texte.
    * Fait avec : FastAPI, `faster-whisper` (modèle `base`).
2.  **NLP (Le Cerveau)** - Port `8002`
    * Prend le texte, génère une réponse intelligente.
    * Fait avec : FastAPI, et surtout l'API [Groq](https://groq.com/) pour utiliser `llama-3.3-70b-versatile`. C'est super rapide et bien meilleur que ce que je pouvais faire tourner localement !
3.  **TTS (La Voix)** - Port `8003`
    * Prend la réponse texte, la transforme en audio naturel.
    * Fait avec : FastAPI, `coqui-tts` (le modèle `xtts_v2` donne une voix vraiment bien, clonée à partir du fichier `test_audio.mp3`).
4.  **L'Orchestrateur** - Port `8000`
    * Le point d'entrée. Il reçoit l'audio, appelle les autres services dans l'ordre (STT -> NLP -> TTS), et renvoie l'audio final.
    * Fait avec : FastAPI, `httpx`.

## Les technos utilisées

* **Langage :** Python 3.11
* **API :** FastAPI, Uvicorn
* **STT :** `faster-whisper` (`base`)
* **NLP :** API [Groq](https://groq.com/) (`llama-3.3-70b-versatile`)
* **TTS :** `coqui-tts` (`xtts_v2`)
* **Appels entre services :** `httpx`
* **Pour que ça marche :** J'ai utilisé GitHub Codespaces. C'était indispensable pour gérer les versions compliquées des librairies IA et l'espace disque !

## Lancer le projet (Le plus simple : Codespaces)

Franchement, le plus simple est d'utiliser GitHub Codespaces. Ça évite les galères d'installation et ça ne consomme pas votre forfait data pour télécharger les modèles.

### Ce qu'il faut :

* Un compte GitHub.
* Une clé API gratuite de [Groq](https://groq.com/).

### Les étapes :

1.  **Ouvrir Codespaces :** Sur cette page GitHub, cliquez sur `Code` > `Codespaces` > `Create codespace on main`. Patientez 1-2 min.
2.  **Préparer l'environnement (dans le terminal Codespaces) :**
    * Créez un environnement virtuel :
        ```bash
        python3 -m venv venv
        source venv/bin/activate
        ```
    * Installez tout (avec les versions qui marchent bien ensemble !) :
        ```bash
        pip install "numpy<2.0" "torch<2.2" "torchaudio<2.2" coqui-tts "fastapi[all]" uvicorn httpx faster-whisper ctransformers groq "pandas==1.5.3" "transformers==4.36.2"
        ```
    * **TRÈS IMPORTANT :** Mettez votre clé API Groq (remplacez `VOTRE_CLE_GROQ`) :
        ```bash
        export GROQ_API_KEY="VOTRE_CLE_GROQ_gsk_..."
        ```
        *(Elle n'est valable que dans ce terminal précis)*
3.  **Lancer les 4 services :** Il faut 4 terminaux (faites clic-droit > Split Terminal).
    * **Terminal 1 (NLP - Celui avec la clé API !) :**
        ```bash
        source venv/bin/activate
        cd service_nlp
        uvicorn main:app --host 0.0.0.0 --port 8002
        ```
    * **Terminal 2 (STT) :**
        ```bash
        source venv/bin/activate
        cd service_stt
        uvicorn main:app --host 0.0.0.0 --port 8001
        ```
    * **Terminal 3 (TTS) :**
        ```bash
        source venv/bin/activate
        cd service_tts
        uvicorn main:app --host 0.0.0.0 --port 8003
        ```
    * **Terminal 4 (Orchestrateur) :**
        ```bash
        source venv/bin/activate
        cd service_orchestrator
        uvicorn main:app --host 0.0.0.0 --port 8000
        ```
4.  **Tester :**
    * Codespaces va vous proposer d'ouvrir le port 8000 dans un navigateur (popup en bas à droite). Cliquez dessus.
    * Ajoutez `/docs` à l'adresse URL.
    * Testez l'endpoint `/chat-audio` avec `question.wav` (ou `test_audio.mp3`).
    * Écoutez le fichier `final_response.wav` !

## (Alternative) Lancer sur votre machine

**Attention :** C'est compliqué ! Il faut Python 3.11, et les librairies (`torch`, `numpy`, `transformers`, `coqui-tts`) sont très capricieuses sur les versions. En plus, les modèles IA prennent beaucoup de place (plusieurs Go). **Je recommande vraiment Codespaces.**

Si vous voulez essayer :
1.  Python 3.11 obligatoire.
2.  Clonez le projet.
3.  Créez un venv : `python3.11 -m venv venv` & `source venv/bin/activate`.
4.  Installez avec la longue commande `pip install ...` ci-dessus.
5.  Exportez votre clé API Groq.
6.  Lancez les 4 services dans 4 terminaux.
7.  Testez sur `http://127.0.0.1:8000/docs`.

## Et la vitesse (Latence) ?

Ce PoC n'est **pas optimisé** pour être super rapide (< 300ms comme dans l'offre). Sur le CPU de Codespaces, ça prend plutôt **5-10 secondes** :
* **STT (Whisper `base` CPU) :** ~2-3 s.
* **NLP (Groq API) :** Moins de 1 s (c'est bluffant !).
* **TTS (XTTSv2 CPU) :** ~2-5 s.

Pour aller plus vite, il faudrait des GPU, des modèles plus légers (mais moins bons ?), etc. Ce PoC montre surtout que j'ai compris comment **assembler les briques** et que la latence est **le** gros challenge. Ça a été un vrai apprentissage de surmonter tous les problèmes de compatibilité !

## La suite ?

* **Docker !** Mettre chaque service dans un conteneur Docker et utiliser `docker-compose`. C'est la base pour du MLOps propre.
* **Monitoring :** Ajouter Prometheus/Grafana pour voir les temps de réponse de chaque service.
* **Tests :** Écrire des tests pour être sûr que ça ne casse pas.
* **CI/CD :** Un petit workflow GitHub Actions pour automatiser.

## Auteur

* Idriss CHAHRAOUI
* https://www.linkedin.com/in/chahraoui-idriss-9356a722a/
* Idriss@yonyalabs.com