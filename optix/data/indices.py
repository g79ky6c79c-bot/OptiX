"""
Referentiel des indices couverts.

Chaque indice porte sa devise, son multiplicateur de contrat, son style
d'exercice, son mode de reglement et le ticker utilise par les sources de
donnees. **Tous les calculs de prix sont faits dans la devise de l'indice** :
un prix de call sur le CAC 40 sort en points d'indice puis en EUR une fois
multiplie par le multiplicateur du contrat. Aucune conversion en dollars
n'est appliquee nulle part.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


@dataclass(frozen=True)
class IndexSpec:
    code: str                  # identifiant interne
    name: str                  # nom lisible
    currency: str              # devise de cotation ET de reglement
    ccy_symbol: str            # symbole d'affichage
    yahoo: str                 # ticker Yahoo Finance de l'indice
    option_root: str           # racine du contrat d'option
    exchange: str              # place de cotation des options
    multiplier: float          # valeur d'un point d'indice, en devise
    exercise: str              # "european" ou "american"
    settlement: str            # "cash" (indices) / "physical"
    tick_size: float           # pas de cotation de la prime, en points
    day_count: float = 365.0   # base de calcul du temps (calendaire)
    trading_days: int = 252
    typical_div_yield: float = 0.02   # valeur de depart, ecrasee par le forward implicite
    session_close: str = ""           # heure de cloture locale
    tz: str = ""
    optionsdx_symbol: Optional[str] = None   # symbole dans les fichiers OptionsDX
    notes: str = ""
    aliases: List[str] = field(default_factory=list)

    def fmt(self, amount: float, decimals: int = 2) -> str:
        """Formate un montant dans la devise de l'indice."""
        return f"{amount:,.{decimals}f} {self.ccy_symbol}".replace(",", " ")

    def contract_value(self, premium_points: float) -> float:
        """Prime en points -> valeur d'un contrat, en devise de l'indice."""
        return premium_points * self.multiplier

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
#  Definition des indices. Les multiplicateurs et styles d'exercice suivent
#  les specifications des contrats listes (CME/Cboe, Euronext, Eurex, JPX...).
# --------------------------------------------------------------------------
INDICES: Dict[str, IndexSpec] = {
    "SPX": IndexSpec(
        code="SPX", name="S&P 500", currency="USD", ccy_symbol="$",
        yahoo="^SPX", option_root="SPX", exchange="Cboe",
        multiplier=100.0, exercise="european", settlement="cash",
        tick_size=0.05, typical_div_yield=0.013,
        session_close="16:00", tz="America/New_York",
        optionsdx_symbol="SPX",
        notes="Reglement en cash a l'ouverture (SET) le 3e vendredi. "
              "Les series AM et PM coexistent, attention au DTE.",
        aliases=["SP500", "S&P500", "^SPX", "^GSPC"]),

    "NDX": IndexSpec(
        code="NDX", name="Nasdaq 100", currency="USD", ccy_symbol="$",
        yahoo="^NDX", option_root="NDX", exchange="Nasdaq/Cboe",
        multiplier=100.0, exercise="european", settlement="cash",
        tick_size=0.05, typical_div_yield=0.007,
        session_close="16:00", tz="America/New_York",
        optionsdx_symbol="NDX", aliases=["NASDAQ100", "^NDX"]),

    "RUT": IndexSpec(
        code="RUT", name="Russell 2000", currency="USD", ccy_symbol="$",
        yahoo="^RUT", option_root="RUT", exchange="Cboe",
        multiplier=100.0, exercise="european", settlement="cash",
        tick_size=0.05, typical_div_yield=0.013,
        session_close="16:00", tz="America/New_York",
        optionsdx_symbol="RUT", aliases=["RUSSELL2000"]),

    "CAC40": IndexSpec(
        code="CAC40", name="CAC 40", currency="EUR", ccy_symbol="EUR",
        yahoo="^FCHI", option_root="PXA", exchange="Euronext Paris",
        multiplier=10.0, exercise="european", settlement="cash",
        tick_size=0.1, typical_div_yield=0.031,
        session_close="17:30", tz="Europe/Paris",
        notes="PXA = option mensuelle europeenne sur CAC 40, 10 EUR par point. "
              "Rendement de dividende eleve : le forward est nettement sous le spot.",
        aliases=["CAC", "^FCHI", "PX1"]),

    "DAX": IndexSpec(
        code="DAX", name="DAX 40", currency="EUR", ccy_symbol="EUR",
        yahoo="^GDAXI", option_root="ODAX", exchange="Eurex",
        multiplier=5.0, exercise="european", settlement="cash",
        tick_size=0.1, typical_div_yield=0.0,
        session_close="17:30", tz="Europe/Berlin",
        notes="Indice de PERFORMANCE : dividendes reinvestis, donc q ~ 0. "
              "C'est la difference majeure avec le CAC 40 (indice de prix).",
        aliases=["^GDAXI", "DAX40"]),

    "ESTX50": IndexSpec(
        code="ESTX50", name="Euro Stoxx 50", currency="EUR", ccy_symbol="EUR",
        yahoo="^STOXX50E", option_root="OESX", exchange="Eurex",
        multiplier=10.0, exercise="european", settlement="cash",
        tick_size=0.1, typical_div_yield=0.033,
        session_close="17:30", tz="Europe/Berlin",
        aliases=["SX5E", "EUROSTOXX50", "^STOXX50E"]),

    "NIKKEI": IndexSpec(
        code="NIKKEI", name="Nikkei 225", currency="JPY", ccy_symbol="JPY",
        yahoo="^N225", option_root="NK225", exchange="Osaka Exchange (JPX)",
        multiplier=1000.0, exercise="european", settlement="cash",
        tick_size=1.0, typical_div_yield=0.019,
        session_close="15:15", tz="Asia/Tokyo",
        notes="1 000 JPY par point d'indice : une prime de 200 points vaut "
              "200 000 JPY. Les primes sont cotees en yens entiers.",
        aliases=["N225", "^N225", "NIKKEI225"]),

    "FTSE100": IndexSpec(
        code="FTSE100", name="FTSE 100", currency="GBP", ccy_symbol="GBP",
        yahoo="^FTSE", option_root="Z", exchange="ICE Futures Europe",
        multiplier=10.0, exercise="european", settlement="cash",
        tick_size=0.5, typical_div_yield=0.037,
        session_close="16:30", tz="Europe/London",
        notes="Options europeennes (Z) et americaines (ESX) coexistent.",
        aliases=["UKX", "^FTSE"]),

    "SMI": IndexSpec(
        code="SMI", name="Swiss Market Index", currency="CHF", ccy_symbol="CHF",
        yahoo="^SSMI", option_root="OSMI", exchange="Eurex",
        multiplier=10.0, exercise="european", settlement="cash",
        tick_size=0.1, typical_div_yield=0.029,
        session_close="17:30", tz="Europe/Zurich", aliases=["^SSMI"]),

    "IBEX": IndexSpec(
        code="IBEX", name="IBEX 35", currency="EUR", ccy_symbol="EUR",
        yahoo="^IBEX", option_root="MIBEX", exchange="MEFF",
        multiplier=1.0, exercise="european", settlement="cash",
        tick_size=1.0, typical_div_yield=0.041,
        session_close="17:35", tz="Europe/Madrid", aliases=["^IBEX"]),

    "AEX": IndexSpec(
        code="AEX", name="AEX", currency="EUR", ccy_symbol="EUR",
        yahoo="^AEX", option_root="AEX", exchange="Euronext Amsterdam",
        multiplier=100.0, exercise="european", settlement="cash",
        tick_size=0.05, typical_div_yield=0.026,
        session_close="17:30", tz="Europe/Amsterdam", aliases=["^AEX"]),

    "HSI": IndexSpec(
        code="HSI", name="Hang Seng", currency="HKD", ccy_symbol="HKD",
        yahoo="^HSI", option_root="HSI", exchange="HKEX",
        multiplier=50.0, exercise="european", settlement="cash",
        tick_size=1.0, typical_div_yield=0.038,
        session_close="16:00", tz="Asia/Hong_Kong", aliases=["^HSI"]),

    "KOSPI200": IndexSpec(
        code="KOSPI200", name="KOSPI 200", currency="KRW", ccy_symbol="KRW",
        yahoo="^KS200", option_root="K200", exchange="KRX",
        multiplier=250000.0, exercise="european", settlement="cash",
        tick_size=0.01, typical_div_yield=0.021,
        session_close="15:45", tz="Asia/Seoul", aliases=["^KS200"]),

    "SPY": IndexSpec(
        code="SPY", name="SPDR S&P 500 ETF", currency="USD", ccy_symbol="$",
        yahoo="SPY", option_root="SPY", exchange="Cboe",
        multiplier=100.0, exercise="american", settlement="physical",
        tick_size=0.01, typical_div_yield=0.013,
        session_close="16:00", tz="America/New_York",
        optionsdx_symbol="SPY",
        notes="ETF a dividendes DISCRETS et exercice AMERICAIN : "
              "l'arbre binomial est ici le modele de reference, pas Black-Scholes.",
        aliases=["SPDR"]),

    "QQQ": IndexSpec(
        code="QQQ", name="Invesco QQQ Trust", currency="USD", ccy_symbol="$",
        yahoo="QQQ", option_root="QQQ", exchange="Nasdaq",
        multiplier=100.0, exercise="american", settlement="physical",
        tick_size=0.01, typical_div_yield=0.006,
        session_close="16:00", tz="America/New_York",
        optionsdx_symbol="QQQ", aliases=[]),
}

# Taux sans risque par defaut, par devise (base continue, court terme).
# Ce sont des valeurs de demarrage : l'outil prefere toujours le taux
# implicite extrait de la parite call-put quand la chaine le permet.
DEFAULT_RATES: Dict[str, float] = {
    "USD": 0.0400,
    "EUR": 0.0215,
    "GBP": 0.0400,
    "JPY": 0.0075,
    "CHF": 0.0025,
    "HKD": 0.0395,
    "KRW": 0.0265,
}

_ALIAS: Dict[str, str] = {}
for _code, _spec in INDICES.items():
    _ALIAS[_code.upper()] = _code
    _ALIAS[_spec.yahoo.upper()] = _code
    _ALIAS[_spec.name.upper()] = _code
    for _a in _spec.aliases:
        _ALIAS[_a.upper()] = _code


def get_index(code: str) -> IndexSpec:
    key = str(code).strip().upper()
    if key in _ALIAS:
        return INDICES[_ALIAS[key]]
    raise KeyError(f"Indice inconnu : {code}. Connus : {', '.join(INDICES)}")


def list_indices() -> List[dict]:
    return [s.to_dict() for s in INDICES.values()]


def default_rate(currency: str) -> float:
    return DEFAULT_RATES.get(str(currency).upper(), 0.03)
