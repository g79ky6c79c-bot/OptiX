# OptiX

Outil de pricing et d'analyse d'options sur indices : coeur de calcul en
**C++**, orchestration en **Python**, tableau de bord **Flask**.

Il fait trois choses :

1. **Valoriser** une option par tous les modèles classiques (Black-Scholes,
   arbres binomiaux et trinomial, Monte Carlo, différences finies, Heston,
   volatilité locale de Dupire, SABR) et comparer leurs résultats.
2. **Reconstruire la surface de volatilité** du marché à partir d'une chaîne
   d'options réelle, la lisser sans arbitrage (SVI), en dériver la
   volatilité locale, et calibrer Heston et SABR dessus.
3. **Détecter les options mal cotées** en confrontant le prix modèle au prix
   réellement exécutable, puis émettre un signal de trading chiffré, couverture
   delta et P&L théorique compris.

Tout est calculé et affiché **dans la devise de l'indice** : un call sur le
CAC 40 sort en euros, un call sur le Nikkei en yens. Aucune conversion en
dollars nulle part.

---

## Installation

### Windows

```bat
install.bat
```

Le script installe les dépendances, tente de compiler le moteur C++ et vérifie
l'installation. La compilation exige [Microsoft C++ Build
Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/). **Si elle
échoue, l'outil fonctionne quand même** : il bascule sur un moteur Python de
repli qui donne exactement les mêmes résultats, simplement plus lentement sur
les parties Monte Carlo et arbres.

### Linux / macOS

```bash
pip install -r requirements.txt
python setup.py build_ext --inplace
```

### Lancement

```bash
python run.py
```

Puis ouvrir <http://127.0.0.1:5000>.

### Vérification

```bash
python -m pytest tests/ -v
```

76 tests. Ils ne comparent pas à des valeurs figées : ils vérifient des
propriétés que la finance impose (parité call-put, convergence des schémas
vers la formule fermée, bornes de non-arbitrage, aller-retour de la
volatilité implicite, accord entre méthodes indépendantes).

---

## Alimenter l'outil en données

### OptionsDX (source principale)

OptionsDX distribue gratuitement de l'historique de fin de journée sur les
sous-jacents américains (SPX, SPY, QQQ, NDX…), sous forme d'archives ZIP de
CSV. Deux chemins :

**Manuel (le plus fiable).** Télécharger les archives depuis le site et les
déposer dans `data/optionsdx/`. L'outil les détecte, les décompresse et les
normalise automatiquement. Aucune configuration.

**Automatique.** Onglet *Données* → renseigner l'identifiant et le mot de
passe du compte OptionsDX → *Lister* puis *Télécharger*. Les identifiants
peuvent aussi être placés dans `optix.config.json` ou dans les variables
d'environnement `OPTIONSDX_USER` / `OPTIONSDX_PASSWORD`. Ils ne sont jamais
écrits sur disque par l'application.

Le parseur accepte les millésimes en `.csv`, `.txt` et `.zip`, avec ou sans
crochets autour des noms de colonnes, et détecte le séparateur.

### Indices non américains

OptionsDX ne couvre pas le CAC 40, le DAX ni le Nikkei. Deux options :

- **Yahoo Finance** (`pip install yfinance`) : couverture inégale mais gratuite
  et automatique ;
- **Mode démonstration** : une surface simulée réaliste (skew qui s'aplatit en
  racine du temps, structure par terme en contango, fourchettes et liquidité
  crédibles) permet de faire tourner l'outil de bout en bout. Elle est
  **toujours signalée en orange** dans l'interface.

Le format d'entrée étant documenté et le schéma normalisé, brancher une autre
source (broker, Refinitiv, fichier maison) demande une trentaine de lignes dans
`optix/data/`.

---

## Les indices couverts

| Indice | Devise | Multiplicateur | Exercice | Particularité |
|---|---|---|---|---|
| S&P 500 (SPX) | USD | 100 | européen | règlement en cash au SET |
| Nasdaq 100 (NDX) | USD | 100 | européen | |
| Russell 2000 (RUT) | USD | 100 | européen | |
| CAC 40 (PXA) | EUR | 10 | européen | dividendes élevés et saisonniers |
| DAX 40 (ODAX) | EUR | 5 | européen | **indice de performance : q ≈ 0** |
| Euro Stoxx 50 (OESX) | EUR | 10 | européen | |
| Nikkei 225 | JPY | 1 000 | européen | primes cotées en yens entiers |
| FTSE 100 | GBP | 10 | européen | |
| SMI, IBEX, AEX, Hang Seng, KOSPI 200 | CHF / EUR / HKD / KRW | variable | européen | |
| SPY, QQQ (ETF) | USD | 100 | **américain** | dividendes discrets |

La différence DAX / CAC 40 n'est pas anecdotique : le DAX réinvestit ses
dividendes, donc son forward est au-dessus du spot, alors que celui du CAC 40
est nettement en dessous. Un outil qui applique le même `q` aux deux se trompe
de plusieurs pourcents sur les longues maturités. C'est pour cette raison que
le rendement de dividende est **extrait des prix** plutôt qu'imposé.

---

## Ce que fait la chaîne de traitement

### 1. Forward implicite, avant toute chose

Pour chaque maturité, on régresse `C(K) − P(K)` sur `K`. La pente donne le
facteur d'actualisation, l'ordonnée à l'origine donne le forward. On en déduit
le taux sans risque et le rendement de dividende implicites, sans aucune
hypothèse externe. La qualité de l'ajustement (R²) est affichée : quand elle se
dégrade, c'est que la chaîne est trop pauvre ou les cotations désynchronisées,
et l'outil bascule explicitement sur des valeurs de catalogue en le signalant.

### 2. Volatilité implicite, en convention forward

Inversion de Black-Scholes par Newton accéléré (point de départ de
Corrado-Miller) avec repli sur Brent. Seules les options **hors de la monnaie**
sont retenues : les ITM ont une valeur temps faible devant leur fourchette et
leur volatilité implicite est bruitée.

Le bid et l'ask sont inversés **séparément**. La largeur de la fourchette
exprimée en points de volatilité est la grandeur qui sert ensuite de seuil de
décision : c'est ce qui distingue un écart exploitable d'un simple coût de
franchissement.

### 3. Lissage SVI

Une tranche SVI par maturité :

```
w(k) = a + b [ ρ (k − m) + √((k − m)² + σ²) ]
```

calibrée en variance totale, pondérée par le vega (un point de volatilité sur
une option à fort vega coûte bien plus cher qu'un point sur une aile
illiquide). Le Jacobien est **analytique** — sans lui, SciPy différencie
numériquement et la calibration d'une surface complète passe de 1 s à 30 s.

Deux passes :

- **papillon** : condition de Durrleman `g(k) ≥ 0`, imposée sous contrainte ;
- **calendaire** : passe croissante en maturité imposant `w(k, T₁) ≤ w(k, T₂)`,
  avec un repli garanti (translation minimale de la tranche) si la
  re-calibration sous contrainte dégrade trop l'ajustement.

Cette seconde passe n'est pas cosmétique : là où `w` décroît en maturité, la
dérivée `∂w/∂T` de Dupire devient négative et la volatilité locale s'effondre
sur son plancher. Le repricing par EDP décroche alors de plusieurs pourcents.

### 4. Volatilité locale de Dupire

Formule de Gatheral, en variance totale :

```
                     ∂w/∂T
σ²_loc(k,T) = ──────────────────────────────────────────────────
              1 − (k/w)·∂w/∂k
                + ¼(−¼ − 1/w + k²/w²)(∂w/∂k)²
                + ½·∂²w/∂k²
```

Les dérivées en `k` sont analytiques (SVI), la dérivée en `T` est la pente
exacte de l'interpolateur affine par morceaux — pas une différence finie
centrée, qui enjamberait un nœud de maturité et mélangerait deux pentes.

La grille est resserrée en racine du temps (la volatilité locale bouge
beaucoup plus vite sur les premières semaines) et **dédoublée à chaque échéance
cotée**, car la volatilité locale y est discontinue.

**Contrôle de cohérence** : sur une surface propre, un pricing par EDP en
volatilité locale retrouve les prix de la surface implicite à **0,13 % en
moyenne, 0,44 % au pire**. C'est le test central de `tests/test_pipeline.py`.

### 5. Heston et SABR

**Heston** est calibré sur toute la surface par la formule de Lewis (intégrale
unique, quadrature de Gauss-Legendre sur huit panneaux, fonction
caractéristique en formulation « little trap » d'Albrecher, stable en longue
maturité). Recherche globale par évolution différentielle puis raffinement
local. L'objectif est en **points de volatilité**, pondéré par le vega et la
liquidité — pas en prix, où un euro d'écart sur une option à 5 € et sur une
option à 500 € n'ont pas le même sens.

**SABR** est calibré tranche par tranche par la formule de Hagan. `β` n'est
pas calibré (indiscernable de `ρ` sur des données d'indice) ; `α` est résolu
par la relation ATM, et seuls `ρ` et `ν` sont ajustés.

Heston impose une dynamique **cohérente entre maturités**, SABR non. Quand les
deux divergent, c'est cette différence qui parle.

### 6. Signaux de trading

Un écart entre prix modèle et prix marché n'est pas une opportunité tant qu'on
ne peut pas l'exécuter. Trois verrous successifs :

1. **Exécutabilité.** On achète à l'**ask**, on vend au **bid**. Le signal
   exige que le prix théorique dépasse le prix exécutable, pas le mid.
2. **Marge en volatilité.** L'écart doit dépasser un seuil en **points de
   volatilité** (0,75 pt par défaut) *et* la demi-fourchette exprimée en
   volatilité. Un seuil en pourcentage du prix favoriserait mécaniquement les
   options à 0,50 point, où tout est bruit.
3. **Qualité du carnet.** Volume, position ouverte, largeur relative de
   fourchette, distance à la monnaie, vega minimum, maturité minimum, cotation
   deux jambes.

Puis une **confirmation croisée** : au moins un autre modèle indépendant doit
pointer dans le même sens et à moins d'un point de volatilité.

Le score de conviction combine cinq composantes normalisées : ampleur de
l'écart (40 %), liquidité (20 %), qualité de la fourchette (15 %), accord entre
modèles (15 %), dispersion inter-modèles (10 %).

Chaque signal est livré avec un ticket exécutable, la couverture delta en
unités d'indice, le portage quotidien, et le nombre de jours au bout desquels
le thêta aura consommé l'écart.

### 7. Arbitrages statiques

En parallèle, l'outil cherche les violations de bornes qui ne dépendent
**d'aucun modèle** — boîtes (box spreads), verticaux, papillons — en payant les
fourchettes sur chaque jambe. Sur un indice liquide, une détection signale plus
souvent une cotation périmée qu'une vraie opportunité : c'est aussi le meilleur
test de la qualité du fichier chargé.

---

## L'interface

| Onglet | Contenu |
|---|---|
| **Marché** | Structure par terme, forwards / taux / dividendes implicites, chaîne complète enrichie |
| **Pricer** | Une option, tous les modèles, toutes les grecques, étude de convergence |
| **Surfaces 3D** | Deux surfaces côte à côte à échelle partagée, plus la carte de leur écart |
| **Smile & modèles** | Smile d'une maturité, tous modèles superposés, densité risque-neutre, paramètres calibrés |
| **Signaux** | Réglages du détecteur, carte des écarts, tableau des opportunités, ticket et raisonnement |
| **Arbitrages** | Violations statiques, jambe par jambe |
| **Risque & scénarios** | Profils de grecques, position multi-jambes, matrice P&L spot × volatilité |
| **Données** | Fichiers OptionsDX, téléversement, téléchargement direct, référentiel des indices |
| **Méthode** | Ce que fait l'outil, dans l'ordre, et ce qu'il ne fait pas |

Les surfaces 3D laissent **vide** la zone située au-delà des strikes réellement
cotés pour la maturité considérée. Les modèles savent y répondre, mais aucune
option n'y est négociable : extrapoler y produirait des pics de volatilité à
70 % sans contrepartie de marché.

---

## Architecture

```
optix/
├── cpp/                        # coeur de calcul C++17
│   ├── include/optix/
│   │   ├── common.hpp          # normale, inverse normale, interpolation
│   │   ├── black_scholes.hpp   # formule fermée + grecques + Bjerksund-Stensland
│   │   ├── binomial.hpp        # CRR, Jarrow-Rudd, Tian, Leisen-Reimer, trinomial
│   │   ├── montecarlo.hpp      # GBM, Heston QE, vol locale, Longstaff-Schwartz, exotiques
│   │   ├── heston.hpp          # fonction caractéristique, Lewis, échelle de strikes, SABR
│   │   ├── implied_vol.hpp     # Newton + Brent, forward implicite
│   │   └── pde.hpp             # Crank-Nicolson + Rannacher, vol locale, américain
│   └── src/bindings.cpp        # pybind11
│
├── optix/
│   ├── engine.py               # aiguillage C++ / repli Python
│   ├── _fallback.py            # même API, en NumPy/SciPy
│   ├── pipeline.py             # orchestration + cache
│   ├── data/
│   │   ├── indices.py          # référentiel : devise, multiplicateur, exercice
│   │   ├── schema.py           # schéma normalisé d'une chaîne
│   │   ├── optionsdx.py        # parseur + client HTTP
│   │   ├── yahoo.py            # source d'appoint
│   │   ├── synthetic.py        # générateur de marché
│   │   └── loaders.py          # aiguillage des sources
│   ├── models/
│   │   ├── ivsurface.py        # forwards implicites, vol implicite, diagnostics
│   │   ├── svi.py              # SVI + non-arbitrage papillon et calendaire
│   │   ├── dupire.py           # volatilité locale
│   │   ├── heston_calib.py     # calibration Heston
│   │   └── sabr_calib.py       # calibration SABR
│   ├── analytics/
│   │   ├── valuation.py        # valorisation multi-modèles d'une chaîne
│   │   └── signals.py          # signaux + arbitrages statiques
│   └── web/                    # Flask + front Plotly
│
├── tests/                      # 76 tests
├── setup.py                    # build de l'extension
└── run.py                      # point d'entrée
```

### Le double moteur

`optix/engine.py` expose un objet `core` qui pointe soit sur l'extension C++
compilée, soit sur `_fallback.py`. **Les deux implémentent exactement la même
API** et les tests du moteur passent à l'identique sur les deux. Sur les
méthodes déterministes, les résultats coïncident à six décimales près.

Forcer le repli Python (utile pour déboguer) :

```bash
OPTIX_FORCE_PYTHON=1 python run.py
```

---

## Détails d'implémentation qui font la différence

**Réduction de variance en Monte Carlo.** Antithétique + variable de contrôle
sur `E[e^{-rT} S_T]` avec β optimal + stratification de l'uniforme. Sur un call
à la monnaie, 200 000 trajectoires donnent une erreur de 8·10⁻⁶ point d'indice
là où le Monte Carlo brut donne 0,2.

**Grecques Monte Carlo.** Delta et vega par méthode *pathwise*, gamma par ratio
de vraisemblance (le payoff n'étant pas deux fois dérivable, le pathwise ne
s'applique pas au gamma). Résultat : accord à cinq décimales avec les formules
fermées.

**Schéma QE d'Andersen** pour Heston, avec correction de martingale. La
condition de Feller est vérifiée et affichée : elle est le plus souvent violée
sur les indices actions, ce qui est normal et documenté dans l'interface.

**Rannacher.** Les deux premiers pas de temps de la Crank-Nicolson sont
totalement implicites, pour amortir les oscillations dues au coude du payoff.

**Arbre de Leisen-Reimer + extrapolation de Richardson** pour l'américain :
convergence en 1/n² au lieu de 1/n, avec l'erreur qui change de signe à chaque
pas dans CRR.

**Échelles de strikes.** Le Monte Carlo en volatilité locale et Heston évaluent
toute une échelle de strikes sur le **même jeu de trajectoires** : coût quasi
identique à un seul strike, et surtout prix mutuellement cohérents — pas de
bruit différent d'un strike à l'autre, donc pas de faux arbitrage papillon
fabriqué par le simulateur.

---

## Ce que l'outil ne fait pas

Il ne tient pas compte des coûts de transaction au-delà de la fourchette
affichée, ni des appels de marge, ni de l'impact de marché. Il suppose que les
cotations lues sont simultanées, ce qui est faux sur des données de fin de
journée où les séries peu liquides se figent avant la clôture. Il ne modélise
pas les dividendes discrets (pertinent pour SPY et QQQ, pas pour les indices en
règlement cash).

Enfin, un écart persistant est plus souvent le signe d'une donnée périmée ou
d'un dividende mal anticipé que d'une opportunité. Le module d'arbitrage
statique sert précisément à faire ce tri : si un fichier produit des dizaines
de violations de bornes élémentaires, ce sont les données qu'il faut
questionner, pas le marché.

**Ce dépôt est un outil d'analyse et de pédagogie, pas un conseil en
investissement.**
