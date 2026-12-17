import calendar
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 0. Correctifs de compatibilité pour charger modele_portefeuille_intelligent.pkl
# ---------------------------------------------------------------------------
def log1p_clip(x):
    return np.log1p(np.clip(x, a_min=0, a_max=None))

setattr(sys.modules["__main__"], "log1p_clip", log1p_clip)

if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

app = FastAPI(title="API Portefeuille Intelligent — SGCI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# 1. Chargement des modèles au démarrage
# ---------------------------------------------------------------------------
modele_principal = joblib.load("modele_portefeuille_intelligent.pkl")

kmeans_scaler = joblib.load("kmeans_scaler.joblib")
kmeans_model = joblib.load("kmeans_model.joblib")

# Association automatique des clusters aux profils métier
# (triés du plus bas au plus élevé selon dep_cum, colonne index 1)
_centres_reels = kmeans_scaler.inverse_transform(kmeans_model.cluster_centers_)
_ordre_clusters = np.argsort(_centres_reels[:, 1])
CLUSTER_LABELS = {
    int(_ordre_clusters[0]): "Profil Économe / Maîtrisé",
    int(_ordre_clusters[1]): "Profil Équilibré / Vigilant",
    int(_ordre_clusters[2]): "Profil Dynamique / Dépensier",
}

# ---------------------------------------------------------------------------
# 2. Schéma des données reçues depuis Flutter
# ---------------------------------------------------------------------------
class TransactionInput(BaseModel):
    montant: float
    categorie: str
    recurrent: str
    numero_mois: int
    jour_mois: int
    depenses_cumulees_avant: float
    revenus_cumules_avant: float
    depenses_7j_avant: float
    # Champs optionnels (valeurs par défaut si non envoyés par le client)
    annee: int = 2026
    type_transaction: str = "Dépense"
    mode_paiement: str = "Mobile Money"
    type_compte: str = "Courant"
    nb_depenses_7j_avant: int = 3


# ---------------------------------------------------------------------------
# 3. Routes de l'API
# ---------------------------------------------------------------------------
@app.get("/")
def accueil():
    return {
        "statut": "en ligne",
        "service": "API Portefeuille Intelligent (Classification + K-Means)",
    }


@app.post("/analyser")
def analyser_transaction(data: TransactionInput):
    # Calcul automatique des variables temporelles attendues par le modèle
    mois = max(1, min(12, data.numero_mois))
    jours_dans_mois = calendar.monthrange(data.annee, mois)[1]
    jour = max(1, min(jours_dans_mois, data.jour_mois))

    dt = date(data.annee, mois, jour)
    jour_semaine = dt.weekday()  # 0 = lundi, ..., 6 = dimanche
    est_weekend = 1 if jour_semaine >= 5 else 0
    jours_restants_mois = max(0, jours_dans_mois - jour)
    avancement_mois = jour / float(jours_dans_mois)
    solde_mensuel_avant = data.revenus_cumules_avant - data.depenses_cumulees_avant

    # A. DataFrame complet avec toutes les colonnes attendues par le ColumnTransformer
    X_input = pd.DataFrame([{
        "montant": data.montant,
        "categorie": data.categorie,
        "recurrent": data.recurrent,
        "numero_mois": mois,
        "jour_mois": jour,
        "depenses_cumulees_avant": data.depenses_cumulees_avant,
        "revenus_cumules_avant": data.revenus_cumules_avant,
        "depenses_7j_avant": data.depenses_7j_avant,
        "jour_semaine": jour_semaine,
        "jours_dans_mois": jours_dans_mois,
        "jours_restants_mois": jours_restants_mois,
        "est_weekend": est_weekend,
        "avancement_mois": avancement_mois,
        "solde_mensuel_avant": solde_mensuel_avant,
        "nb_depenses_7j_avant": data.nb_depenses_7j_avant,
        "type_compte": data.type_compte,
        "type_transaction": data.type_transaction,
        "mode_paiement": data.mode_paiement,
    }])

    decision = str(modele_principal.predict(X_input)[0])
    probs_raw = modele_principal.predict_proba(X_input)[0]
    classes = modele_principal.classes_
    probabilites = {str(cls): float(p) for cls, p in zip(classes, probs_raw)}

    # B. Prédiction du profil comportemental (K-Means) avec noms de colonnes valides
    X_km_input = pd.DataFrame([{
        "montant": data.montant,
        "depenses_cumulees_avant": data.depenses_cumulees_avant,
        "revenus_cumules_avant": data.revenus_cumules_avant,
        "depenses_7j_avant": data.depenses_7j_avant,
    }])
    X_km_scaled = kmeans_scaler.transform(X_km_input)
    cluster_id = int(kmeans_model.predict(X_km_scaled)[0])
    profil_kmeans = CLUSTER_LABELS.get(cluster_id, f"Cluster {cluster_id}")

    return {
        "decision": decision,
        "probabilites": probabilites,
        "profil_kmeans": profil_kmeans,
        "cluster_id": cluster_id,
    }