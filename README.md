<p align="center">
  <img src="docs/images/banniere.svg" alt="Chkobba et Monte Carlo : jouer aux cartes sans voir celles de l'adversaire" width="100%">
</p>

<p align="center">
  <a href="#état-davancement">Avancement</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#règles-retenues">Règles</a> ·
  <a href="#les-agents">Agents</a> ·
  <a href="#la-recherche-mcts">MCTS</a> ·
  <a href="#lapprentissage-par-renforcement">Apprentissage</a> ·
  <a href="#fonctionnement-du-moteur">Moteur</a> ·
  <a href="#tests">Tests</a>
</p>

Ce projet construit un agent qui joue à la **Chkobba**, le jeu de cartes tunisien, grâce à la recherche arborescente Monte Carlo (MCTS). Il pose une question :

> **Combien coûte l'information cachée ?** Autrement dit, de combien un agent qui voit toutes les cartes joue-t-il mieux qu'un agent qui doit les deviner ?

*Projet universitaire, décembre 2026.*

## L'idée

À la Chkobba, on ne voit ni la main de l'adversaire ni l'ordre du paquet. L'agent imagine donc plusieurs distributions possibles, simule la suite de la manche dans chacune, puis joue le coup qui ressort le plus.

<p align="center">
  <img src="docs/images/determinisation.svg" alt="L'agent voit sa main et la table, imagine plusieurs mains adverses, lance des simulations dans chaque monde, puis joue le coup le plus exploré" width="100%">
</p>

C'est ce que fait `ISMCTSAgent`. Par défaut, il répartit 1 000 simulations entre 10 mondes.

## État d'avancement

Le moteur et tous les agents sont terminés. Les expériences qui répondront à la question du projet restent à faire, et il n'est pas encore possible de jouer contre l'IA.

| Étape | Contenu | État |
|---|---|---|
| M0 | Installation et tests | ✅ Terminé |
| M1 | Cartes, donne et coups légaux | ✅ Terminé |
| M2 | Manche complète et score | ✅ Terminé |
| M3 | Information cachée | ✅ Terminé |
| M4 | Agents aléatoire et glouton | ✅ Terminé |
| M5 | MCTS omniscient | ✅ Terminé |
| M6 | MCTS à information cachée (ISMCTS) | ✅ Terminé |
| M6b | Variante avec apprentissage par renforcement | ✅ Terminé |
| M7 | Expériences et figures | À venir |
| M8 | Application Streamlit pour jouer contre l'IA | À venir |
| M9 | Rapport et soutenance | À venir |

## Installation

Il faut Python 3.11 ou plus récent.

```bash
git clone https://github.com/ranimmhiri/monte-carlos.git
cd monte-carlos
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux et macOS
pip install -r requirements.txt
```

Le moteur et les agents n'utilisent que la bibliothèque standard. Les dépendances servent aux tests (`pytest`), aux futures figures (`matplotlib`) et à la future application (`streamlit`).

## Règles retenues

Le jeu compte 40 cartes. Les cartes de 1 à 7 gardent leur valeur ; la dame vaut 8, le valet 9 et le roi 10.

**Déroulement.** Chaque joueur reçoit 3 cartes et 4 sont posées sur la table. Quand les deux mains sont vides, on redistribue 3 cartes à chacun. Une manche dure 36 coups.

**Jouer une carte.** Le premier cas possible s'applique :

1. Une carte de même valeur est sur la table : on en capture une.
2. Sinon, des cartes de la table ont pour somme la valeur jouée : on capture une de ces combinaisons.
3. Sinon, on pose la carte sur la table.

Ici, le roi a deux captures possibles. Un 5, lui, ne pourrait prendre que le 5.

<p align="center">
  <img src="docs/images/captures.svg" alt="Table : 2, 3, 5 et 7. Le roi vaut 10 : il prend 3 et 7, ou bien 2, 3 et 5" width="85%">
</p>

**Fin de manche.** Les cartes restantes vont au dernier joueur qui a capturé, puis on compte les points :

| Point | Condition |
|---|---|
| Cartes | Plus de 20 cartes ramassées |
| Carreaux | Plus de 5 carreaux |
| Haya | Avoir le 7 de carreau |
| Bermila | Le plus de 7 ; en cas d'égalité, le plus de 6 |
| Chkobba | Vider la table par une capture, sauf au dernier coup (1 point à chaque fois) |

En cas d'égalité complète, personne ne marque le point.

**Match.** On enchaîne les manches, en alternant le premier joueur, jusqu'à ce qu'un joueur ait au moins 11 points et soit en tête.

La capture est obligatoire par défaut ; `Rules(forced_capture=False)` permet aussi de poser une carte qui pourrait capturer.

## Les agents

| Agent | Stratégie | Voit les cartes cachées |
|---|---|---|
| `RandomAgent` | Joue un coup légal au hasard | Non |
| `GreedyAgent` | Prend le meilleur gain immédiat : chkobba, puis haya, puis carreaux, puis nombre de cartes | Non |
| `ISMCTSAgent` | Simule la suite dans plusieurs mondes possibles | Non |
| `LearnedISMCTS` | Comme `ISMCTSAgent`, avec des simulations courtes et une estimation apprise | Non |
| `OmniscientMCTS` | Simule la suite en voyant toutes les cartes, ordre du paquet compris | Oui |

Premiers résultats, sur 200 manches en alternant le premier joueur :

| Match | Gagnées | Nulles | Perdues |
|---|---|---|---|
| Glouton contre aléatoire | 136 | 23 | 41 |
| ISMCTS (200 simulations par coup) contre aléatoire | 147 | 25 | 28 |
| ISMCTS avec apprentissage (200 simulations par coup) contre aléatoire | 164 | 14 | 22 |
| MCTS omniscient (500 simulations par coup) contre glouton | 174 | 10 | 16 |

Ces matchs vérifient que chaque agent joue mieux qu'un adversaire simple. Ils ne suffisent pas à classer les agents entre eux, car les adversaires et les nombres de simulations diffèrent. L'étape M7 fera ces comparaisons.

Pour refaire le premier match :

```python
from agents import GreedyAgent, RandomAgent, play_round

results = [
    play_round(GreedyAgent(), RandomAgent(), seed, first_player=seed % 2).reward(0)
    for seed in range(200)
]
print("Gagnées :", results.count(1.0))
print("Nulles  :", results.count(0.5))
print("Perdues :", results.count(0.0))
```

Les graines sont fixées, donc ce programme redonne toujours les mêmes nombres. Les trois autres matchs sont rejoués par `python -m pytest -m slow -s`, qui affiche leurs résultats.

## La recherche MCTS

Avant chaque coup, l'agent répète quatre étapes, programmées dans [`mcts.py`](mcts.py) :

1. **Sélection.** Descendre dans l'arbre des coups déjà explorés, en suivant le plus prometteur.
2. **Expansion.** Ajouter à l'arbre un coup encore jamais essayé.
3. **Simulation.** Jouer au hasard jusqu'à la fin de la manche.
4. **Rétropropagation.** Ajouter le résultat (1 gagné, 0,5 nul, 0 perdu) à chaque coup du chemin, du point de vue du joueur qui l'a joué.

Il joue ensuite le coup le plus visité. La sélection suit la formule UCT, qui équilibre les coups qui réussissent et ceux qu'on a peu essayés :

$$\frac{Q}{N} + c \sqrt{\frac{\ln N_{parent}}{N}}$$

`Q` est la somme des résultats du coup, `N` son nombre de visites et `c` le poids de l'exploration (1,41 par défaut).

Quand des cartes sont cachées, la recherche a lieu séparément dans chaque monde imaginé. On additionne ensuite les visites de chaque coup sur tous les arbres.

## L'apprentissage par renforcement

`LearnedISMCTS` ne simule pas la manche jusqu'au bout : il joue 4 coups au hasard, puis demande à une fonction de valeur `V` qui est en train de gagner.

- **Le modèle.** `V` est une fonction logistique de 16 nombres : 8 écarts entre les joueurs (cartes, carreaux, 7, 6, haya, chkobbas, dernier à avoir capturé, joueur au trait), et les mêmes multipliés par l'avancement de la manche. Elle n'utilise que l'information publique.
- **L'entraînement.** L'agent joue 20 000 manches contre lui-même. Après chaque coup, la méthode TD(0) rapproche `V` de la valeur de la position suivante, ou du vrai résultat en fin de manche.
- **La précision.** Sur 300 manches aléatoires jamais vues, l'erreur quadratique moyenne est de 0,152, contre 0,216 en répondant toujours 0,5.

Les poids appris sont dans [`models/value.json`](models/value.json). Pour refaire l'entraînement, en moins d'une minute :

```bash
python train.py
```

## Fonctionnement du moteur

Les règles tiennent toutes dans [`game.py`](game.py).

| Élément | Rôle |
|---|---|
| `Card`, `Move`, `Rules` | Données de base, non modifiables |
| `ChkobbaState` | État complet d'une manche : coups légaux, déroulement, score, copie |
| `Obs` | Ce qu'un joueur sait, avec seulement le nombre de cartes cachées |
| `determinize()` | Tire au hasard un état complet compatible avec une observation |

Dans le code, les couleurs sont notées `D` (carreau), `C` (cœur), `P` (pique) et `T` (trèfle).

Trois principes guident le projet :

- **Pas de triche.** Les agents reçoivent une observation, jamais l'état réel. Seul l'agent omniscient voit toutes les cartes, car c'est son rôle dans la comparaison.
- **Des parties reproductibles.** La même graine redonne la même manche, même dans un autre processus Python.
- **Une seule source pour les règles.** Les agents s'appuient sur `game.py`, comme le feront les expériences et l'application.

## Tests

```bash
python -m pytest             # tests rapides
python -m pytest -m slow     # force de jeu : environ 3 minutes sur 8 coeurs
```

Les 148 tests rapides vérifient notamment :

- chaque règle de capture et chaque point du score, égalités comprises ;
- 2 000 manches aléatoires, avec et sans capture obligatoire : 36 coups chacune et 40 cartes uniques après chaque coup ;
- l'absence de fuite : changer les cartes cachées ne change ni l'observation ni le tirage ;
- l'équité du tirage, par carte et par combinaison de 3 cartes ;
- les priorités de l'agent glouton ;
- le MCTS et l'ISMCTS face à une exploration complète : sur 16 fins de manche, ils choisissent toujours un coup optimal ;
- la fonction de valeur : symétrie entre les joueurs, apprentissage reproductible et précision sur des manches jamais vues ;
- la reproductibilité entre deux processus.

## Organisation du dépôt

```
game.py               règles, état, score, information cachée
mcts.py               recherche arborescente Monte Carlo (UCT)
value.py              fonction de valeur apprise
train.py              entraînement contre soi-même
agents.py             agents, manches et matchs
tests/test_game.py    tests du moteur
tests/test_agents.py  tests des agents de référence
tests/test_mcts.py    tests du MCTS et des agents qui l'utilisent
tests/test_value.py   tests de la fonction de valeur et de l'entraînement
tests/test_smoke.py   vérification de l'installation
models/               poids appris
results/              résultats bruts (CSV)
docs/images/          illustrations de ce README
pytest.ini            configuration des tests
requirements.txt      dépendances
```
