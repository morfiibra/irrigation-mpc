# Irrigation prédictive · Predictive irrigation

**BELLABSILI Adnane · MAHRACH Abdelghfour · MORFI Brahim · TOE Seydou**

[Rapport / Report (PDF)](publication/Rapport_Irrigation.pdf) · [Résultats / Results](publication/) · [Simulation 3D en ligne / Live demo](https://morfiibra.github.io/irrigation-mpc/)

[Français](#fr) · [English](#en) | [Vidéo · Video](results/simulation_3d_cinema.mp4) · [Notes techniques · FR](NOTES_TECHNIQUES.md)

<a id="fr"></a>
## Français

**Une pompe, quatre parcelles.** Chaque heure, le système peut arroser une parcelle ou attendre. Peut-on pomper moins sans laisser les cultures manquer d’eau plus longtemps ?

### Voir la simulation

Téléchargez et décompressez le dépôt, puis ouvrez [cinema_3d/index.html](cinema_3d/index.html) dans un navigateur. La scène fonctionne hors ligne, sans Python. Choisissez une stratégie et déplacez le curseur pour comparer les décisions à la même heure.

### Résultats sur sept jours

| Stratégie | Volume pompé | Économie par rapport à A | Stress cumulé |
|---|---:|---:|---:|
| A · Deux seuils d’humidité | 20,00 m³ | Référence | 0 h-zone |
| B · Commande prédictive (MPC) avec bilan hydrique | 12,20 m³ | 39 % | 64 h-zone |
| C · MPC avec XGBoost | 10,40 m³ | 48 % | 166 h-zone |

Sur ces 168 heures, C pompe 1,80 m³ de moins que B mais ajoute 102 heures-zone de stress. Deux parcelles sous leur seuil pendant une heure comptent pour deux heures-zone. Ces résultats proviennent de la [simulation fournie](cinema_3d/data/cinema_trajectory.json). Ils ne mesurent pas le rendement des cultures sur le terrain.

### Lancer le projet

Depuis la racine du dépôt, utilisez Python 3.11 dans un environnement virtuel activé. Le premier script génère les données, entraîne les modèles et compare les stratégies. Le tableau de bord est en français.

~~~bash
python -m pip install -r requirements.txt
python main.py
python -m streamlit run app.py
~~~

Pour exécuter les tests sans lancer toutes les comparaisons, installez les dépendances puis utilisez les commandes suivantes. Après une exécution réussie de `main.py`, seule la seconde est nécessaire.

~~~bash
python prepare_tests.py
python -m pytest -q tests
~~~

Le projet utilise des sondes virtuelles. Le [firmware ESP32](firmware/esp32_irrigation_hil/esp32_irrigation_hil.ino) est expérimental. Aucun montage physique n’a été validé.

[Paramètres](configs/default_config.yaml) · [Code source](src/) · [Tests](tests/) · [Documentation technique](NOTES_TECHNIQUES.md)

---

<a id="en"></a>
## English

**One pump, four plots.** Every hour, the controller can irrigate one plot or wait. Can it pump less water without leaving crops short of water for longer?

### Explore the simulation

Download and extract the repository, then open [cinema_3d/index.html](cinema_3d/index.html) in a browser. The scene runs offline without Python. Select a strategy and move the slider to compare decisions at the same hour.

### Seven-day results

| Strategy | Water pumped | Savings relative to A | Cumulative stress |
|---|---:|---:|---:|
| A · Two moisture thresholds | 20.00 m³ | Baseline | 0 plot-hours |
| B · Model predictive control (MPC) with a water balance | 12.20 m³ | 39% | 64 plot-hours |
| C · MPC with XGBoost | 10.40 m³ | 48% | 166 plot-hours |

Over 168 hours, C pumped 1.80 m³ less than B but added 102 plot-hours of water stress. Two plots below their moisture thresholds for one hour count as two plot-hours. These figures come from the [included simulation](cinema_3d/data/cinema_trajectory.json). They do not measure crop yield in the field.

### Run the project

Use Python 3.11 in an active virtual environment at the repository root. The main script generates the datasets, trains the models and compares the strategies. The dashboard is in French.

~~~bash
python -m pip install -r requirements.txt
python main.py
python -m streamlit run app.py
~~~

To run the tests without the full comparison, install the dependencies and run the following commands. If `main.py` has already completed successfully, only the second command is needed.

~~~bash
python prepare_tests.py
python -m pytest -q tests
~~~

The project uses virtual sensors. The [ESP32 firmware](firmware/esp32_irrigation_hil/esp32_irrigation_hil.ino) is experimental. No physical installation has been validated.

[Configuration](configs/default_config.yaml) · [Source code](src/) · [Tests](tests/) · [Technical notes in French](NOTES_TECHNIQUES.md)

---

### Sources et licences · Sources and licenses

- Safi, mai 2024 / May 2024 — [Open-Meteo](https://open-meteo.com/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Données horaires traitées / Processed hourly data](data/safi_real_weather.csv)
- [Three.js](https://threejs.org/) · [MIT](THREE-LICENSE.txt)

[Français](#fr) · [English](#en)
