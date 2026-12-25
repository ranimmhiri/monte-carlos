# Chkobba et Monte Carlo

Un agent qui joue à la **Chkobba**, le jeu de cartes tunisien, grâce à la recherche arborescente Monte Carlo (MCTS).

À la Chkobba, on ne voit ni la main de l'adversaire ni l'ordre du paquet. L'agent devra donc imaginer plusieurs distributions possibles et simuler la suite de la manche dans chacune d'elles. Le projet pose une question :

> **Combien coûte l'information cachée ?** Autrement dit, de combien un agent qui voit toutes les cartes joue-t-il mieux qu'un agent qui doit les deviner ?

*Projet universitaire, décembre 2026.*

## État d'avancement

Le moteur de jeu est terminé et testé. Les agents ne sont pas encore écrits : il n'est donc pas encore possible de jouer contre l'IA.

| Étape | Contenu | État |
|---|---|---|
| M0 | Installation et tests | Terminé |
| M1 | Cartes, donne et coups légaux | Terminé |
| M2 | Manche complète et score | Terminé |
| M3 | Information cachée | Terminé |
| M4 | Agents aléatoire et glouton | À venir |
| M5 | MCTS omniscient | À venir |
| M6 | MCTS à information cachée (ISMCTS) | À venir |
| M6b | Variante avec apprentissage par renforcement | À venir, si le temps le permet |
| M7 | Expériences et figures | À venir |
| M8 | Application Streamlit pour jouer contre l'IA | À venir |
| M9 | Rapport et soutenance | À venir |

## Installation

Il faut Python 3.11 ou plus récent. Depuis la racine du dépôt :

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux et macOS
pip install -r requirements.txt
```

Le moteur n'utilise que la bibliothèque standard. Les dépendances servent aux tests (`pytest`), aux futures figures (`matplotlib`) et à la future application (`streamlit`).

## Exemple

Une manche entière, jouée au hasard :

```python
import random
from game import ChkobbaState, determinize

rng = random.Random(42)
state = ChkobbaState.new(rng, first_player=0)

# Ce que voit le joueur 0, puis une distribution possible des cartes cachées
obs = state.observation(0)
print("Main :", obs.hand)
print("Cartes adverses :", obs.opponent_hand_size)
print("Main adverse imaginée :", determinize(obs, rng).hands[1])

while not state.is_terminal():
    state.apply(rng.choice(state.legal_moves()))

print("Points :", state.scores())
print("Résultat du joueur 0 :", state.reward(0))  # 1 gagné, 0.5 nul, 0 perdu
```

## Règles retenues

Le jeu compte 40 cartes. Les cartes de 1 à 7 gardent leur valeur ; la dame vaut 8, le valet 9 et le roi 10. Dans le code, les couleurs sont notées `D` (carreau), `C` (cœur), `P` (pique) et `T` (trèfle).

**Déroulement.** Chaque joueur reçoit 3 cartes et 4 sont posées sur la table. Quand les deux mains sont vides, on redistribue 3 cartes à chacun. Une manche dure 36 coups.

**Jouer une carte.** Le premier cas possible s'applique :

1. Une carte de même valeur est sur la table : on en capture une.
2. Sinon, des cartes de la table ont pour somme la valeur jouée : on capture une de ces combinaisons.
3. Sinon, on pose la carte sur la table.

Par exemple, avec 2, 3, 5 et 7 sur la table, un roi (10) prend {3, 7} ou {2, 3, 5}, mais un 5 ne peut prendre que le 5.

**Fin de manche.** Les cartes restantes vont au dernier joueur qui a capturé.

| Point | Condition |
|---|---|
| Cartes | Plus de 20 cartes ramassées |
| Carreaux | Plus de 5 carreaux |
| Haya | Avoir le 7 de carreau |
| Bermila | Le plus de 7 ; en cas d'égalité, le plus de 6 |
| Chkobba | Vider la table par une capture, sauf au dernier coup (1 point à chaque fois) |

En cas d'égalité complète, personne ne marque le point. La capture est obligatoire par défaut ; `Rules(forced_capture=False)` permet aussi de poser une carte qui pourrait capturer.

## Fonctionnement du moteur

Tout le moteur tient dans [`game.py`](game.py).

| Élément | Rôle |
|---|---|
| `Card`, `Move`, `Rules` | Données de base, non modifiables |
| `ChkobbaState` | État complet d'une manche : coups légaux, déroulement, score, copie |
| `Obs` | Ce qu'un joueur sait, avec seulement le nombre de cartes cachées |
| `determinize()` | Tire au hasard un état complet compatible avec une observation |

Trois principes guident le code :

- **Pas de triche possible par `determinize()`.** La fonction reçoit uniquement une observation, jamais l'état réel.
- **Des parties reproductibles.** Le hasard vient toujours d'un générateur passé en argument. La même graine redonne la même manche, même dans un autre processus Python.
- **Une seule source pour les règles.** Les agents, les expériences et l'application utiliseront tous `game.py`.

## Tests

```bash
python -m pytest
```

Les 76 tests vérifient notamment :

- chaque règle de capture et chaque point du score, égalités comprises ;
- 2 000 manches aléatoires, avec et sans capture obligatoire : 36 coups chacune et 40 cartes uniques après chaque coup ;
- l'absence de fuite : changer les cartes cachées ne change ni l'observation ni le tirage ;
- l'équité du tirage, par carte et par combinaison de 3 cartes ;
- la reproductibilité entre deux processus.

## Organisation du dépôt

```
game.py              moteur : règles, état, score, information cachée
tests/test_game.py   tests du moteur
tests/test_smoke.py  vérification de l'installation
pytest.ini           configuration des tests
requirements.txt     dépendances
```
