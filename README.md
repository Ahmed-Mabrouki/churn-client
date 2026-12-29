# Prédire le départ des clients (churn)

Quels clients d'un opérateur télécom risquent de résilier leur abonnement ? Ce projet répond avec une **régression logistique** programmée avec NumPy, puis vérifiée avec scikit-learn.

![Taux de départ par type de contrat](images/depart_par_contrat.png)

## Résultats

Sur 1 409 clients de test, jamais vus par le modèle :

| Mesure | Toujours « reste » | Régression logistique (seuil 0,45) |
|---|---|---|
| Exactitude | 71,0 % | 80,1 % |
| Précision | non définie | 66,8 % |
| Rappel | 0 % | 62,8 % |
| F1 | 0 | 0,647 |

- Le modèle détecte 257 départs sur 409.
- Les signaux les plus forts sont l'ancienneté et le contrat de deux ans : tous deux vont avec moins de départs.
- Les paramètres appris sont les mêmes que ceux de scikit-learn, à trois décimales.

![Poids du modèle](images/poids.png)

## Contenu

| Fichier | Rôle |
|---|---|
| `churn_clients.ipynb` | le projet expliqué pas à pas, avec des exercices |
| `src/logistique.py` | sigmoïde, coût, gradient, descente de gradient, mesures |
| `tests/test_logistique.py` | vérifications du code |
| `data/clients_telecom.csv` | les données (7 043 clients) |

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter notebook churn_clients.ipynb
python -m pytest
```

## Notions travaillées

Classification, sigmoïde, coût logistique, descente de gradient, mise à l'échelle, one-hot, classes déséquilibrées, précision et rappel, choix du seuil, régularisation.

## Données et limites

Données d'exemple « Telco Customer Churn » [publiées par IBM](https://github.com/IBM/telco-customer-churn-on-icp4d) (licence Apache 2.0). L'entreprise est fictive, donc les chiffres ne se transposent pas à un vrai opérateur. Le modèle montre des liens, pas des causes.
