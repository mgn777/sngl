# WEAVE Spectral Pipeline

Pipeline Python pour extraire les spectres des sources d'un cube WEAVE, fusionner les bras bleu et rouge, estimer les redshifts par corrélation croisée et confirmer les candidats avec les raies spectrales.

## Prérequis

Python et les dépendances de `requirements.txt` sont nécessaires. Depuis la racine du dépôt:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Les données volumineuses ne sont pas incluses dans le dépôt. Le lanceur attend les fichiers suivants:

- `ls_photoz_sources_rad100as.csv`
- `supercubefits/supercube_3120820.fit` et `supercubefits/supercube_3120819.fit`
- `supercubefits/supercube_npy/supercube_blue.npy` et `supercubefits/supercube_npy/supercube_red.npy`
- `eMILES/Ekb1.30Zm0.96T08.0000_iTp0.00_baseFe.fits`

Les deux fichiers `.npy` sont utilisés pour l'extraction; leur création à partir des FITS n'est pas faite par `main.py`.

## Utilisation

Lancer une source, par index de ligne du catalogue (indexation à partir de zéro):

```bash
python main.py --sources 74
```

Traiter plusieurs sources en parallèle:

```bash
python main.py --sources 10 20 74 --workers 4
```

Traiter tout le catalogue:

```bash
python main.py --workers 4
```

Forcer un prior de redshift pour une seule source:

```bash
python main.py --sources 74 --prior 0.375
```

Créer aussi les figures de stacks et des bras bruts:

```bash
python main.py --sources 74 --plots
```

Créer les diagnostics de redshift du notebook, en plus des sorties numériques:

```bash
python main.py --sources 74 --redshift-plots
```

Afficher toutes les options:

```bash
python main.py --help
```

`--workers` vaut `1` par défaut. Augmenter cette valeur parallélise le traitement indépendant des sources; commencer modestement si la mémoire disponible est limitée.

## Étapes

1. `main.py` charge le catalogue, les métadonnées des cubes, et calcule les longueurs d'onde et rayons d'ouverture.
2. `utils.processing.process_cube` extrait les spectres et produit les stacks bleu et rouge une seule fois.
3. `utils.pipeline` traite chaque source: correction d'offset, fusion des bras, detrending, masque des régions instrumentales, CCF, ajustement des raies et choix du redshift final.
4. Les produits spectraux et résultats individuels sont sauvegardés par source. Les lignes des deux CSV récapitulatifs sont ajoutées par le processus parent après le traitement des workers.
5. Si `--redshift-plots` est activé, `utils.redshift_visualisation` enregistre les figures du spectre/template, de la CCF et des ajustements de raies. Un spectre DESI est superposé s'il existe à `WEAVE_extractions/{source_id}_desi_spectrum.dat`.

L'extraction complète des cubes reste séquentielle. Le multiprocessing accélère les étapes à partir du traitement individuel des spectres, pas le parcours initial du cube.

## Sorties

- `WEAVE_stacks/`: stacks FITS bleu et rouge.
- `WEAVE_extractions/mer/`: spectre fusionné par source.
- `WEAVE_extractions/spdet/`: spectre detrended par source.
- `WEAVE_extractions/conts/`: continuum estimé par source.
- `WEAVE_redshift_results/`: résultats détaillés par source et résumés CSV.
- `WEAVE_plots/redshift_plots_v2/`: diagnostics CCF, spectre/template et fits de raies lorsque `--redshift-plots` est utilisé.

## Modules

- `utils/io.py`: lecture des cubes, du catalogue et du template eMILES.
- `utils/processing.py`: extraction des spectres, correction d'offset et detrending.
- `utils/merging.py`: fusion des bras bleu et rouge.
- `utils/analysis.py`: poids, CCF, fits de pics et estimation par raies.
- `utils/pipeline.py`: sélection du redshift et orchestration par source, séquentielle ou multiprocess.
- `utils/extraction.py`: sauvegarde des spectres et des résultats.
- `utils/visualisation.py` et `utils/redshift_visualisation.py`: figures des cubes et diagnostics de redshift.
