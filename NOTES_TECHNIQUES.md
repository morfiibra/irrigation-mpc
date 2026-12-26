# Notes techniques · Français

[Retour au projet](README.md)

Le montage ESP32 décrit ici est une proposition de banc expérimental. Les résultats présentés proviennent de simulations.

## Arborescence du projet

```text
irrigation-mpc/
├── configs/default_config.yaml   # Paramètres centralisés (graines, sols, bruit, poids MPC, budgets)
├── src/
│   ├── __init__.py               # Chargement de la configuration YAML
│   ├── simulator.py              # Simulateur hydrologique horaire & météo synthétique
│   ├── features.py               # Extraction de variables (batch pandas = vectorisé NumPy) & prévision T/RH
│   ├── dataset_builder.py        # Génération de 30 épisodes exploratoires et découpage train/val/test
│   ├── models.py                 # Entraînement et évaluation multi-horizons (LR, DT, RF, XGBoost, Persistance)
│   ├── controllers.py            # Stratégies A (Hystérésis), B (MPC Physique), C (MPC XGBoost) et D (Adaptatif)
│   ├── experiments.py            # Tuning sur validation, benchmark apparié, sensibilité, figures et rapport
│   ├── weather_safi.py           # Chargeur météo réelle Safi (Open-Meteo Archive + repli hors ligne)
│   ├── hil_bridge.py             # Pont série Hardware-in-the-Loop (ESP-32S réel ou MockESP32Serial)
│   ├── cinema_exporter.py        # Export JSON/JS des trajectoires 168 h pour la scène 3D
│   └── cinema_video.py           # Générateur vidéo MP4 3D comparatif (Stratégie A vs Stratégie C)
├── cinema_3d/
│   ├── index.html                # Scène 3D WebGL autonome (ouvrable directement via file://)
│   ├── cinema.js                 # Moteur Three.js : 4 parcelles, station, particules, cycle solaire, caméras
│   ├── vendor/three.min.js       # Three.js embarqué localement (100 % hors ligne)
│   └── data/                     # cinema_trajectory.json et trajectory_bundle.js
├── firmware/
│   └── esp32_irrigation_hil/
│       └── esp32_irrigation_hil.ino # Firmware Arduino C++ NodeMCU ESP-32S
├── tests/
│   ├── test_system.py            # Suite de tests pytest (simulateur, ML, MPC)
│   ├── test_hil.py               # Suite de tests pytest du banc matériel HIL
│   └── test_cinema.py            # Suite de tests pytest de la simulation 3D et vidéo MP4
├── data/                         # Jeux de données CSV (train, val, test) et safi_real_weather.csv
├── models/                       # Modèles sérialisés via joblib
├── results/                      # Métriques CSV, rapport_synthese.md, simulation_3d_cinema.mp4 et figures
├── app.py                        # Interface Streamlit à 7 onglets en français (incl. HIL et 3D Cinéma)
├── main.py                       # Pipeline complet de bout en bout
└── requirements.txt
```

## Hypothèse d'acquisition virtuelle et séparation des états

Les contrôleurs et les modèles d'apprentissage automatique observent **exclusivement** :
- la température de l'air mesurée (`T_air_meas`),
- l'humidité relative de l'air mesurée (`RH_air_meas`),
- l'humidité volumique mesurée par des sondes virtuelles sur chaque parcelle (`theta_meas[0..3]`),
- les commandes connues appliquées (`action`, `I_net`).

Les états vrais internes (`S_true`, `ET0_true`, `P_eff_true`, rayonnement solaire) sont encapsulés dans `HydrologicalSimulator` et ne sont jamais exposés par `get_observation()`.

## Limites : capteurs

Les mesures d'humidité du sol `theta_meas[0..3]` utilisées dans cette simulation reposent sur des **capteurs virtuels** bruités. Un prototype physique déployé sur le terrain exigerait impérativement l'installation de **véritables sondes d'humidité du sol** (capacitives, tensiométriques ou TDR) sur chaque parcelle, car un capteur de température et d'humidité de l'air seul ne permet pas de mesurer la teneur en eau du sol.

De plus, l'évapotranspiration de référence `ET0_true` du simulateur repose sur un proxy simplifié piloté par le rayonnement et le déficit de pression de vapeur (et non sur la formule complète de Penman-Monteith), le modèle hydrique est monocouche sans validation agronomique terrain ni modèle de rendement.

## Protocole Matériel : Banc d'Essai Hybride (NodeMCU ESP-32S)

Afin de valider la boucle de commande sur matériel réel tout en conservant le problème multi-zones à 4 parcelles sous contrainte d'électrovanne unique (`action ∈ {0, 1, 2, 3, 4}`), le banc d'essai adopte une architecture **Hardware-in-the-Loop (HIL) hybride** :
- **Zone 1 (`Sableux_Maraichage`) = pot physique réel**, mesuré par la sonde d'humidité du sol sur l'ESP-32S et irrigué physiquement par la pompe DC lorsque `action == 1`.
- **Zones 2, 3 et 4 = parcelles virtuelles** simulées en parallèle dans `HydrologicalSimulator`, alimentées par les **mesures réelles `T_air_meas` et `RH_air_meas`** issues du capteur physique `DHT22`.

### Tableau de câblage complet

| Composant | Broche composant | Broche `NodeMCU ESP-32S` | Rôle / Remarque |
|---|---|---|---|
| **Capteur Air `DHT22 / AM2302`** | `VCC` / `DATA` / `GND` | `3V3` / **`GPIO 4`** / `GND` | Température et humidité de l'air ambiant (prévoir résistance pull-up 4,7–10 kΩ si module nu) |
| **Sonde Humidité du Sol** | `AO` (Signal analogique) | **`GPIO 34`** (`ADC1_CH6`) | Entrée analogique 12 bits (`0..4095`), lecture purement en entrée |
| **Sonde Humidité du Sol** | `VCC` (Excitation pulsée) | **`GPIO 25`** (ou `3V3` si capacitif continu) | Mis à `HIGH` 50 ms avant mesure puis `LOW` pour éviter la corrosion électrolytique (compatible capacitif v1.2) |
| **Sonde Humidité du Sol** | `GND` | `GND` | Masse commune |
| **Module Relais 5V (1 canal)** | `IN` | **`GPIO 26`** | Commande numérique (`active_low: true` par défaut) |
| **Module Relais 5V (1 canal)** | `VCC` / `GND` | **`5V` externe** / `GND` (commun) | Alimentation 5V dédiée pour éviter la chute de tension sur l'ESP-32S |
| **Pompe DC (5V / 12V)** | `+` / `-` | `NO` / `COM` du relais + Alim externe | Circuit de puissance isolé, diode de roue libre recommandée en parallèle de la pompe |

### Avertissements de sécurité électrique et matérielle

1. **Alimentation séparée obligatoire pour la pompe et le relais :** Ne jamais alimenter une pompe DC ni la bobine du relais directement depuis la broche `3V3` ou le régulateur USB de l'ESP-32S (risque de réinitialisation par sous-tension ou d'endommagement du microcontrôleur). Utiliser une alimentation 5V (ou 12V pour la pompe) dédiée, en reliant **obligatoirement les masses (`GND`) en commun** entre l'ESP-32S et l'alimentation 5V de commande du relais.
2. **Contrainte `ADC1` vs `ADC2` sur ESP-32 :** La sonde d'humidité est câblée sur **`GPIO 34` (`ADC1`)** car les broches `ADC2` deviennent indisponibles dès que le Wi-Fi est activé sur ESP-32. De plus, `GPIO 34` étant une broche *input-only*, elle convient parfaitement à la lecture analogique.
3. **Excitation pulsée contre la corrosion (`GPIO 25`) :** Pour les sondes résistives, l'alimentation continue provoque une électrolyse rapide des électrodes. Le firmware alimente `GPIO 25` uniquement pendant 50 ms lors des 10 lectures moyennées puis coupe l'excitation ; ce schéma reste 100 % compatible avec les sondes capacitives v1.2.
4. **Double sécurité temporelle sur la pompe :** Le pont Python plafonne `pulse_ms` à `max_pump_pulse_sec` (5,0 s par défaut) et le firmware ESP-32S exécute un chien de garde logiciel non bloquant basé sur `millis()` qui coupe impérativement le relais après `hard_watchdog_sec` (8,0 s) même en cas de déconnexion USB ou de plantage du PC.

### Procédure de flashage et d'exécution HIL

1. **Flashage du firmware sur `NodeMCU ESP-32S` :**
   - Ouvrir `firmware/esp32_irrigation_hil/esp32_irrigation_hil.ino` dans l'IDE Arduino.
   - Installer la bibliothèque **DHT sensor library** (Adafruit) via le Gestionnaire de bibliothèques.
   - Sélectionner la carte *ESP32 Dev Module* (ou *NodeMCU-32S*), le port série (`COM3` par défaut) et téléverser à `115200` bauds.
2. **Calibration et lancement du pilotage dans Streamlit :**
   - Vérifier les seuils `adc_dry` et `adc_wet` dans `configs/default_config.yaml` ou directement via l'interface (commande série `{"cmd": "CAL"}` disponible).
   - Lancer `streamlit run app.py` et ouvrir l'onglet **« 6. Banc d'Essai Réel (HIL ESP32) »**.
   - Choisir **Simulation Matérielle (Mock ESP32)** pour une démonstration sans carte ou **Port Série Réel (USB)** avec le port `COM` correspondant, puis démarrer la session HIL.

## Visualisation et export vidéo

Une visualisation 3D temps réel (WebGL / Three.js 100 % hors ligne) et un export vidéo MP4 comparatif complètent le banc de simulation :
- **Génération des trajectoires 3D (7 jours = 168 h) :** `python src/cinema_exporter.py` produit `cinema_3d/data/cinema_trajectory.json` et `cinema_3d/data/trajectory_bundle.js`.
- **Ouverture 100 % hors ligne :** double-cliquer directement sur `cinema_3d/index.html` (fonctionne via `file://` sans serveur ni accès Internet grâce à `cinema_3d/vendor/three.min.js`) ou consulter l'onglet **« 7. Simulation 3D Cinéma »** dans Streamlit.
- **5 modes de caméra :** `1. Mode Cinéma (Survol Automatique)`, `2. Vue Drone Panoramique`, `3. Zoom Station Pompage & Vannes`, `4. Gros Plan Parcelle Active` et `5. Caméra Libre (Souris)`.
- **Export vidéo (30 s, 1280×720) :** `python src/cinema_video.py` génère `results/simulation_3d_cinema.mp4` comparant côte-à-côte en 3D `Stratégie A : Hystérésis` et `Stratégie C : XGBoost + MPC` avec compteur d'économie d'eau en direct.

