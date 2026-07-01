# Assistant RAG pour l'IIoT (Internet Industriel des Objets)

Ce projet est une application web interactive développée avec **Streamlit** qui permet d'interroger un support de cours PDF (`LFI_Doc9_IIoT.pdf`) en langage naturel. 

L'application utilise une architecture RAG (Retrieval-Augmented Generation) pour fournir des réponses précises et sourcées en français à partir du document fourni.

## 🚀 Fonctionnalités
- **Recherche sémantique locale** : Utilisation de **TF-IDF** (via `scikit-learn`) pour trouver instantanément les extraits du cours pertinents sans aucun coût d'API ni téléchargement lourd.
- **Génération de réponses** : Intégration de l'API ultra-rapide de **Groq** (modèle `llama-3.3-70b-versatile`) pour formuler des réponses claires en français à partir du contexte extrait.
- **Interface Premium** : Design soigné avec historique de chat et visualisation claire des sources de cours utilisées (numéro de chunk et score de similarité).
- **100% Gratuit** : Nécessite uniquement une clé API Groq (gratuite).

---

## 🛠️ Installation et Lancement

### 1. Prérequis
Assurez-vous d'avoir Python 3.8+ installé sur votre machine.

### 2. Cloner le projet
```bash
git clone <URL_DE_VOTRE_DEPOT_GITHUB>
cd NLP
```

### 3. Installer les dépendances
Installez les bibliothèques requises :
```bash
pip install streamlit pypdf scikit-learn pandas numpy groq faiss-cpu
```

### 4. Lancer l'application
Démarrez le serveur local Streamlit :
```bash
python -m streamlit run app.py
```
L'interface s'ouvrira automatiquement à l'adresse **`http://localhost:8501`** (ou `http://localhost:8502`).

---

## ⚙️ Configuration de la Clé API Groq

1. Obtenez une clé API gratuite sur la console Groq : **[console.groq.com](https://console.groq.com)**.
2. Une fois connecté, allez dans **API Keys** ➔ **Create API Key**.
3. Saisissez cette clé directement dans la barre latérale gauche de l'application Streamlit ou configurez-la comme variable d'environnement :
   ```bash
   export GROQ_API_KEY="votre_cle_ici"
   ```
