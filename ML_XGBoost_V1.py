# ML_XGBoost 



# ======================================================================
# ML_XGBoost_V1.py
# ======================================================================
#
# Classical Machine Learning
#
# XGBoost Distributional Regression
# Structured Seven-Number Likelihood
# Conditional Historical Interactions
# Exact Forward-Backward Normalization
# Exact Dynamic Programming MAP
#
# Loto 7/39
#
# Python 3.11.13
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# XGBoost uci zajednicku raspodelu sedam razlicitih brojeva.
#
# Za svako naredno kolo formiram 47 regresionih izlaza:
#
# 39 individualnih potencijala brojeva.
# 8 potencijala moguceg broja ponavljanja iz prethodnog kola.
#
# Model koristi:
#
# - istorijske aktivnosti brojeva
# - vremensku udaljenost od prethodnih pojavljivanja
# - promene aktivnosti
# - uslovne prelaze izmedju brojeva
# - zajednicka pojavljivanja
# - zavisnosti prethodnih kola
# - distribuciju broja ponavljanja
#
# Funkcija greske koristi verovatnocu cele sedmorke.
#
# Gradijent se racuna iz tacnih marginalnih verovatnoca
# zajednicke raspodele.
#
# XGBoost regresiona stabla koriguju prethodne greske.
#
# Zavrsni NEXT dobija se egzaktnim dinamickim programiranjem.
#
# ======================================================================

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math

from pathlib import Path
from itertools import combinations
from dataclasses import dataclass

import numpy as np

try:

    import xgboost as xgb

except ImportError as error:

    raise ImportError(
        "Nedostaje paket xgboost. "
        "Instalacija: python3 -m pip install xgboost"
    ) from error


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV FAJLOVI
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

OVERLAP_STATES = K + 1

OUTPUTS = N + OVERLAP_STATES

TOTAL_COMBINATIONS = math.comb(
    N,
    K
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

MAX_CONSECUTIVE = 4

THREADS = 4

DETAILS = False

EPS = 1.0e-14


# ======================================================================
# PARAMETRI HRONOLOSKE VALIDACIJE
# ======================================================================

TREE_DEPTHS = (
    3,
    5,
)

BOOSTING_ROUNDS = (
    16,
    40,
    80,
)

PREDICTION_SCALES = (
    0.10,
    0.25,
    0.50,
    1.00,
)

LEARNING_RATE = 0.35

MAX_DELTA_STEP = 0.25

WINDOWS = (
    8,
    16,
    32,
    64,
    128,
    256,
)

DECAY_PERIODS = (
    8.0,
    32.0,
    128.0,
)


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    depth: int
    rounds: int
    scale: float


@dataclass
class Dataset:

    draws: np.ndarray
    membership: np.ndarray

    features: np.ndarray
    previous: np.ndarray

    targets: np.ndarray
    target_overlap: np.ndarray

    next_features: np.ndarray
    next_previous: np.ndarray


@dataclass
class Distribution:

    individual: np.ndarray
    overlap: np.ndarray

    log_partition: float

    marginal_numbers: np.ndarray
    marginal_overlap: np.ndarray


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray

    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    individual: np.ndarray
    overlap: np.ndarray

    marginal_numbers: np.ndarray
    marginal_overlap: np.ndarray


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je 7 brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int16
    )

    if len(draws) < 300:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# BINARNA REPREZENTACIJA KOLA
# ======================================================================

def membership_matrix(draws):

    membership = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    membership[
        np.arange(len(draws))[:, None],
        draws
    ] = 1.0

    if not np.all(
        membership.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravna reprezentacija istorijskih kola."
        )

    return membership


# ======================================================================
# BEZBEDNO DELJENJE
# ======================================================================

def safe_divide(numerator, denominator):

    numerator = np.asarray(
        numerator,
        dtype=np.float64
    )

    denominator = np.asarray(
        denominator,
        dtype=np.float64
    )

    shape = np.broadcast_shapes(
        numerator.shape,
        denominator.shape
    )

    return np.divide(
        numerator,
        denominator,
        out=np.zeros(
            shape,
            dtype=np.float64
        ),
        where=np.abs(denominator) > EPS
    )


# ======================================================================
# ISTORIJSKO STANJE MODELA
#
# U svakom trenutku stanje sadrzi samo poznata kola.
#
# Gradim karakteristike za svih 39 pojedinacnih brojeva
# i osam mogucih vrednosti ponavljanja.
# ======================================================================

class HistoricalState:

    def __init__(self):

        self.count = 0

        self.last = np.full(
            N,
            -1,
            dtype=np.int32
        )

        self.before_last = np.full(
            N,
            -1,
            dtype=np.int32
        )

        self.occurrences = np.zeros(
            N,
            dtype=np.float64
        )

        self.interval_sum = np.zeros(
            N,
            dtype=np.float64
        )

        self.interval_squared = np.zeros(
            N,
            dtype=np.float64
        )

        self.interval_count = np.zeros(
            N,
            dtype=np.float64
        )

        self.transitions = np.zeros(
            (N, N),
            dtype=np.float64
        )

        self.cooccurrence = np.zeros(
            (N, N),
            dtype=np.float64
        )

        self.previous_sources = np.zeros(
            N,
            dtype=np.float64
        )

        self.repeat_success = np.zeros(
            N,
            dtype=np.float64
        )

        self.overlap_counts = np.zeros(
            OVERLAP_STATES,
            dtype=np.float64
        )

        self.overlap_transitions = np.zeros(
            (
                OVERLAP_STATES,
                OVERLAP_STATES
            ),
            dtype=np.float64
        )

        self.overlap_history = []

        self.last_overlap = None

        self.ewma = {

            period: np.zeros(
                N,
                dtype=np.float64
            )

            for period in DECAY_PERIODS
        }

        self.ewma_mass = {

            period: 0.0

            for period in DECAY_PERIODS
        }

        self.previous = None

    def observe(self, current):

        index = self.count

        active = np.flatnonzero(
            current > 0.0
        )

        # ----------------------------------------------------------
        # Istorijski intervali pojedinacnih brojeva.
        # ----------------------------------------------------------

        known = active[
            self.last[active] >= 0
        ]

        intervals = (
            index - self.last[known]
        ).astype(np.float64)

        self.interval_sum[known] += intervals

        self.interval_squared[known] += (
            intervals ** 2
        )

        self.interval_count[known] += 1.0

        self.before_last[active] = (
            self.last[active]
        )

        self.last[active] = index

        self.occurrences += current

        # ----------------------------------------------------------
        # Zajednicka pojavljivanja.
        # ----------------------------------------------------------

        self.cooccurrence[
            np.ix_(
                active,
                active
            )
        ] += 1.0

        # ----------------------------------------------------------
        # Hronoloski prelazi.
        # ----------------------------------------------------------

        if self.previous is not None:

            previous_active = np.flatnonzero(
                self.previous > 0.0
            )

            self.transitions[
                np.ix_(
                    previous_active,
                    active
                )
            ] += 1.0

            self.previous_sources += (
                self.previous
            )

            self.repeat_success += (
                self.previous
                * current
            )

            overlap = int(
                np.dot(
                    self.previous,
                    current
                )
            )

            self.overlap_counts[
                overlap
            ] += 1.0

            if self.last_overlap is not None:

                self.overlap_transitions[
                    self.last_overlap,
                    overlap
                ] += 1.0

            self.last_overlap = overlap

            self.overlap_history.append(
                overlap
            )

        # ----------------------------------------------------------
        # Eksponencijalno ponderisane istorijske aktivnosti.
        # ----------------------------------------------------------

        for period in DECAY_PERIODS:

            decay = math.exp(
                -1.0 / period
            )

            self.ewma[period] *= decay
            self.ewma[period] += current

            self.ewma_mass[period] = (
                decay * self.ewma_mass[period]
                + 1.0
            )

        self.previous = current.copy()

        self.count += 1

    def number_features(
        self,
        membership,
        prefix
    ):

        t = self.count

        previous = self.previous

        previous_indices = np.flatnonzero(
            previous > 0.0
        )

        features = []

        # ----------------------------------------------------------
        # Aktivnost kroz celu poznatu istoriju.
        # ----------------------------------------------------------

        global_rate = (
            self.occurrences / t
        )

        features.append(
            global_rate
        )

        features.append(
            np.log1p(
                self.occurrences
            )
        )

        # ----------------------------------------------------------
        # Prethodna kola.
        # ----------------------------------------------------------

        for lag in (
            1,
            2,
            3,
            4,
            5,
            7,
            10,
            14
        ):

            if t >= lag:

                features.append(
                    membership[t - lag]
                )

            else:

                features.append(
                    np.zeros(
                        N,
                        dtype=np.float64
                    )
                )

        # ----------------------------------------------------------
        # Aktivnosti u razlicitim vremenskim prozorima.
        # ----------------------------------------------------------

        window_rates = {}

        for window in WINDOWS:

            start = max(
                0,
                t - window
            )

            length = t - start

            counts = (
                prefix[t]
                - prefix[start]
            )

            rate = counts / length

            window_rates[window] = rate

            features.append(
                rate
            )

            features.append(
                rate - global_rate
            )

        # ----------------------------------------------------------
        # Promene aktivnosti.
        # ----------------------------------------------------------

        for short, long in (
            (8, 32),
            (16, 64),
            (32, 128),
            (64, 256)
        ):

            features.append(
                window_rates[short]
                - window_rates[long]
            )

        # ----------------------------------------------------------
        # Eksponencijalno ponderisana aktivnost.
        # ----------------------------------------------------------

        exponential_rates = {}

        for period in DECAY_PERIODS:

            rate = (
                self.ewma[period]
                / self.ewma_mass[period]
            )

            exponential_rates[period] = rate

            features.append(
                rate
            )

            features.append(
                rate - global_rate
            )

        features.append(
            exponential_rates[8.0]
            - exponential_rates[32.0]
        )

        features.append(
            exponential_rates[32.0]
            - exponential_rates[128.0]
        )

        # ----------------------------------------------------------
        # Vreme od poslednjeg pojavljivanja.
        # ----------------------------------------------------------

        age = np.where(
            self.last >= 0,
            t - 1 - self.last,
            t
        ).astype(np.float64)

        previous_interval = np.where(
            self.before_last >= 0,
            self.last - self.before_last,
            0
        ).astype(np.float64)

        mean_interval = safe_divide(
            self.interval_sum,
            self.interval_count
        )

        second_moment = safe_divide(
            self.interval_squared,
            self.interval_count
        )

        interval_variance = np.maximum(
            second_moment
            - mean_interval ** 2,
            0.0
        )

        interval_deviation = np.sqrt(
            interval_variance
        )

        features.append(
            np.log1p(age)
        )

        features.append(
            np.log1p(previous_interval)
        )

        features.append(
            mean_interval
        )

        features.append(
            interval_deviation
        )

        features.append(
            safe_divide(
                age,
                mean_interval
            )
        )

        features.append(
            safe_divide(
                age - mean_interval,
                interval_deviation
            )
        )

        features.append(
            previous_interval - mean_interval
        )

        # ----------------------------------------------------------
        # Uslovna dinamika iz prethodnog kola.
        #
        # Za svaki kandidat gledam kako se ponasao
        # nakon svakog broja iz poslednjeg poznatog kola.
        # ----------------------------------------------------------

        transition_rates = safe_divide(
            self.transitions[
                previous_indices
            ],
            self.previous_sources[
                previous_indices,
                None
            ]
        )

        transition_lift = (
            transition_rates
            - global_rate[None, :]
        )

        features.append(
            transition_rates.mean(axis=0)
        )

        features.append(
            transition_rates.max(axis=0)
        )

        features.append(
            transition_rates.min(axis=0)
        )

        features.append(
            transition_rates.std(axis=0)
        )

        features.append(
            transition_lift.mean(axis=0)
        )

        features.append(
            transition_lift.max(axis=0)
        )

        features.append(
            transition_lift.min(axis=0)
        )

        features.append(
            np.mean(
                transition_lift ** 2,
                axis=0
            )
        )

        # ----------------------------------------------------------
        # Prelazi iz pretposlednjeg kola.
        # ----------------------------------------------------------

        if t >= 2:

            older_indices = np.flatnonzero(
                membership[t - 2] > 0.0
            )

            older_rates = safe_divide(
                self.transitions[
                    older_indices
                ],
                self.previous_sources[
                    older_indices,
                    None
                ]
            )

            features.append(
                older_rates.mean(axis=0)
            )

            features.append(
                transition_rates.mean(axis=0)
                - older_rates.mean(axis=0)
            )

        else:

            features.extend(
                [
                    np.zeros(N),
                    np.zeros(N)
                ]
            )

        # ----------------------------------------------------------
        # Istorijske veze sa prethodnom sedmorkom.
        #
        # Dijagonalni clanovi se izuzimaju.
        # ----------------------------------------------------------

        joint = self.cooccurrence[
            previous_indices
        ].copy()

        valid = (
            previous_indices[:, None]
            != np.arange(N)[None, :]
        )

        co_rates = safe_divide(
            joint,
            self.occurrences[
                previous_indices,
                None
            ]
        )

        co_rates = np.where(
            valid,
            co_rates,
            0.0
        )

        valid_count = valid.sum(
            axis=0
        )

        co_mean = safe_divide(
            co_rates.sum(axis=0),
            valid_count
        )

        features.append(
            co_mean
        )

        features.append(
            co_rates.max(axis=0)
        )

        features.append(
            co_mean - global_rate
        )

        # ----------------------------------------------------------
        # Ponavljanje pojedinacnih brojeva.
        # ----------------------------------------------------------

        repeat_rate = safe_divide(
            self.repeat_success,
            self.previous_sources
        )

        features.append(
            repeat_rate
        )

        features.append(
            repeat_rate - global_rate
        )

        features.append(
            previous * repeat_rate
        )

        # ----------------------------------------------------------
        # Kontekst poslednjih preklapanja.
        # ----------------------------------------------------------

        last_overlap = (
            0
            if self.last_overlap is None
            else self.last_overlap
        )

        features.append(
            np.full(
                N,
                last_overlap,
                dtype=np.float64
            )
        )

        features.append(
            previous * last_overlap
        )

        matrix = np.column_stack(
            features
        )

        return matrix

    def overlap_features(self):

        candidates = np.arange(
            OVERLAP_STATES,
            dtype=np.float64
        )

        features = []

        historical_count = len(
            self.overlap_history
        )

        historical_rate = safe_divide(
            self.overlap_counts,
            max(historical_count, 1)
        )

        features.append(
            candidates
        )

        features.append(
            historical_rate
        )

        features.append(
            np.log1p(
                self.overlap_counts
            )
        )

        previous_overlap = (
            0
            if self.last_overlap is None
            else self.last_overlap
        )

        features.append(
            np.full(
                OVERLAP_STATES,
                previous_overlap,
                dtype=np.float64
            )
        )

        features.append(
            np.abs(
                candidates - previous_overlap
            )
        )

        features.append(
            (
                candidates == previous_overlap
            ).astype(np.float64)
        )

        # ----------------------------------------------------------
        # Istorijski prelazi izmedju brojeva ponavljanja.
        # ----------------------------------------------------------

        transition_row = (
            self.overlap_transitions[
                previous_overlap
            ]
        )

        transition_rate = safe_divide(
            transition_row,
            transition_row.sum()
        )

        features.append(
            transition_rate
        )

        features.append(
            transition_rate - historical_rate
        )

        # ----------------------------------------------------------
        # Nedavna dinamika preklapanja.
        # ----------------------------------------------------------

        for window in (
            8,
            32,
            128
        ):

            recent = np.asarray(
                self.overlap_history[-window:],
                dtype=np.int32
            )

            if recent.size > 0:

                counts = np.bincount(
                    recent,
                    minlength=OVERLAP_STATES
                ).astype(np.float64)

                rates = (
                    counts / len(recent)
                )

                average = float(
                    recent.mean()
                )

            else:

                rates = np.zeros(
                    OVERLAP_STATES,
                    dtype=np.float64
                )

                average = 0.0

            features.append(
                rates
            )

            features.append(
                rates - historical_rate
            )

            features.append(
                candidates - average
            )

        # ----------------------------------------------------------
        # Istorijska aktivnost poslednje sedmorke.
        # ----------------------------------------------------------

        active = np.flatnonzero(
            self.previous > 0.0
        )

        repeat_probability = safe_divide(
            self.repeat_success[active],
            self.previous_sources[active]
        )

        expected_repeat = float(
            repeat_probability.sum()
        )

        features.append(
            np.full(
                OVERLAP_STATES,
                expected_repeat,
                dtype=np.float64
            )
        )

        features.append(
            candidates - expected_repeat
        )

        return np.column_stack(
            features
        )

    def features(
        self,
        membership,
        prefix
    ):

        if self.count == 0:

            raise RuntimeError(
                "Nema prethodnog poznatog kola."
            )

        numbers = self.number_features(
            membership,
            prefix
        )

        overlaps = self.overlap_features()

        number_size = numbers.shape[1]
        overlap_size = overlaps.shape[1]

        width = (
            1
            + number_size
            + overlap_size
        )

        # Odvojeni skupovi karakteristika za brojeve
        # i za potencijale broja ponavljanja.
        #
        # XGBoost podrzava nedostajuce karakteristike.

        matrix = np.full(
            (OUTPUTS, width),
            np.nan,
            dtype=np.float32
        )

        matrix[:N, 0] = 0.0
        matrix[N:, 0] = 1.0

        matrix[
            :N,
            1:1 + number_size
        ] = numbers.astype(np.float32)

        matrix[
            N:,
            1 + number_size:
        ] = overlaps.astype(np.float32)

        if np.any(
            np.isinf(matrix)
        ):

            raise RuntimeError(
                "Beskonacna vrednost karakteristike."
            )

        return matrix


# ======================================================================
# HRONOLOSKO FORMIRANJE PODATAKA
#
# Primer indeksa t koristi iskljucivo kola 0,...,t-1.
#
# Cilj je kolo t.
#
# Poslednji ulaz koristi sva raspoloziva kola
# i namenjen je NEXT predikciji.
#
# Zavrsni trening dobija svih n-1 istorijskih prelaza.
# ======================================================================

def prepare_dataset(draws):

    membership = membership_matrix(
        draws
    )

    n = len(draws)

    prefix = np.vstack(
        (
            np.zeros(
                (1, N),
                dtype=np.float64
            ),
            np.cumsum(
                membership,
                axis=0
            )
        )
    )

    state = HistoricalState()

    state.observe(
        membership[0]
    )

    initial_features = state.features(
        membership,
        prefix
    )

    width = initial_features.shape[1]

    features = np.empty(
        (
            n - 1,
            OUTPUTS,
            width
        ),
        dtype=np.float32
    )

    for target in range(
        1,
        n
    ):

        # Karakteristike nastaju pre posmatranja cilja.

        features[target - 1] = state.features(
            membership,
            prefix
        )

        # Cilj postaje deo istorije tek nakon toga.

        state.observe(
            membership[target]
        )

    next_features = state.features(
        membership,
        prefix
    )

    previous = membership[
        :-1
    ].copy()

    targets = membership[
        1:
    ].copy()

    target_overlap = np.sum(
        previous * targets,
        axis=1
    ).astype(np.int32)

    if state.count != n:

        raise RuntimeError(
            "Nepotpuna istorijska obrada."
        )

    if len(features) != n - 1:

        raise RuntimeError(
            "Pogresan broj istorijskih prelaza."
        )

    return Dataset(
        draws=draws,
        membership=membership,
        features=features,
        previous=previous,
        targets=targets,
        target_overlap=target_overlap,
        next_features=next_features,
        next_previous=membership[-1].copy()
    )


# ======================================================================
# ZAJEDNICKA EKSPONENCIJALNA RASPODELA
#
# Za sedmorku S:
#
# u_i = nauceni potencijal broja i
#
# v_r = nauceni potencijal broja ponavljanja r
#
# r(S) = broj zajednickih brojeva sa prethodnim kolom
#
# score(S) = suma_{i u S} u_i + v_r(S)
#
# P(S) = exp(score(S)) / Z
#
# Z = suma preko svih sedmorki exp(score(S))
#
# Tacnu normalizaciju dobijam pomocu dinamickog
# programiranja nad elementarnim simetricnim polinomima.
# ======================================================================

def prepare_order(previous):

    previous = np.asarray(
        previous,
        dtype=np.float64
    )

    if previous.ndim != 2:

        raise ValueError(
            "Pogresna dimenzija prethodnih kola."
        )

    if not np.all(
        previous.sum(axis=1) == K
    ):

        raise ValueError(
            "Prethodno kolo mora imati sedam brojeva."
        )

    # Prvih sedam pozicija pripada prethodnom kolu.
    # Preostalih 32 ne pripada prethodnom kolu.

    return np.argsort(
        -previous,
        axis=1,
        kind="stable"
    )


# ======================================================================
# EXACT FORWARD-BACKWARD
#
# Forward:
#
# F_i(k) predstavlja ukupnu tezinu izbora k brojeva
# iz prvih i obradjenih pozicija.
#
# Nakon prvih 7 pozicija primenjujem potencijal
# broja ponavljanja.
#
# Backward:
#
# Izvodi partition funkcije daju tacne marginalne
# verovatnoce svakog broja i svakog broja ponavljanja.
# ======================================================================

def exact_distribution_batch(
    raw_scores,
    order,
    need_marginals=True
):

    raw_scores = np.asarray(
        raw_scores,
        dtype=np.float64
    )

    batch = len(raw_scores)

    n = order.shape[1]

    if raw_scores.shape != (
        batch,
        n + OVERLAP_STATES
    ):

        raise ValueError(
            "Pogresna dimenzija regresionih potencijala."
        )

    if not np.all(
        np.isfinite(raw_scores)
    ):

        raise RuntimeError(
            "Neispravni regresioni potencijali."
        )

    individual = raw_scores[
        :,
        :n
    ]

    overlap = raw_scores[
        :,
        n:
    ]

    # --------------------------------------------------------------
    # Numericki stabilno centriranje.
    #
    # Svaka sedmorka ima tacno sedam brojeva
    # i tacno jedan potencijal ponavljanja.
    #
    # Zajednicki pomeraji ne menjaju raspodelu.
    # --------------------------------------------------------------

    individual_offset = individual.max(
        axis=1
    )

    overlap_offset = overlap.max(
        axis=1
    )

    centered_individual = (
        individual
        - individual_offset[:, None]
    )

    centered_overlap = (
        overlap
        - overlap_offset[:, None]
    )

    ordered = np.take_along_axis(
        centered_individual,
        order,
        axis=1
    )

    weights = np.exp(
        ordered
    )

    overlap_weights = np.exp(
        centered_overlap
    )

    # --------------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------------

    forward = np.zeros(
        (
            n + 1,
            batch,
            K + 1
        ),
        dtype=np.float64
    )

    forward[0, :, 0] = 1.0

    for index in range(n):

        previous_state = forward[index]
        current_state = forward[index + 1]

        current_state[:] = previous_state

        current_state[:, 1:] += (
            weights[:, index, None]
            * previous_state[:, :-1]
        )

        if index + 1 == K:

            current_state *= overlap_weights

    partition = forward[
        n,
        :,
        K
    ].copy()

    if np.any(partition <= 0.0):

        raise RuntimeError(
            "Nulta partition funkcija."
        )

    if not np.all(
        np.isfinite(partition)
    ):

        raise RuntimeError(
            "Neispravna partition funkcija."
        )

    log_partition = (
        np.log(partition)
        + K * individual_offset
        + overlap_offset
    )

    if not need_marginals:

        return log_partition, None, None

    # --------------------------------------------------------------
    # BACKWARD
    # --------------------------------------------------------------

    backward = np.zeros(
        (batch, K + 1),
        dtype=np.float64
    )

    backward[:, K] = 1.0

    ordered_marginals = np.zeros(
        (batch, n),
        dtype=np.float64
    )

    overlap_marginals = np.zeros(
        (batch, K + 1),
        dtype=np.float64
    )

    for index in range(
        n - 1,
        -1,
        -1
    ):

        # ----------------------------------------------------------
        # Povratak kroz potencijal broja ponavljanja.
        # ----------------------------------------------------------

        if index + 1 == K:

            overlap_marginals = (
                forward[K]
                * backward
                / partition[:, None]
            )

            backward = (
                backward
                * overlap_weights
            )

        # ----------------------------------------------------------
        # Marginalna verovatnoca izbora trenutnog broja.
        # ----------------------------------------------------------

        selected_mass = (
            forward[index, :, :-1]
            * backward[:, 1:]
        ).sum(
            axis=1
        )

        ordered_marginals[:, index] = (
            weights[:, index]
            * selected_mass
            / partition
        )

        # ----------------------------------------------------------
        # Povratna rekurzija.
        # ----------------------------------------------------------

        previous_backward = backward.copy()

        previous_backward[:, :-1] += (
            weights[:, index, None]
            * backward[:, 1:]
        )

        backward = previous_backward

    # --------------------------------------------------------------
    # Povratak na prirodnu indeksaciju brojeva.
    # --------------------------------------------------------------

    number_marginals = np.empty_like(
        ordered_marginals
    )

    np.put_along_axis(
        number_marginals,
        order,
        ordered_marginals,
        axis=1
    )

    return (
        log_partition,
        number_marginals,
        overlap_marginals
    )


# ======================================================================
# PROVERA MARGINALNIH VEROVATNOCA
#
# Zbog tacno sedam izabranih brojeva:
#
# suma_i P(i pripada S) = 7
#
# Za broj ponavljanja:
#
# suma_r P(r) = 1
# ======================================================================

def verify_marginals(
    number_marginals,
    overlap_marginals
):

    if not np.all(
        np.isfinite(number_marginals)
    ):

        raise RuntimeError(
            "Neispravne marginalne verovatnoce brojeva."
        )

    if not np.all(
        np.isfinite(overlap_marginals)
    ):

        raise RuntimeError(
            "Neispravne marginalne verovatnoce ponavljanja."
        )

    if np.any(
        number_marginals < -1.0e-10
    ) or np.any(
        number_marginals > 1.0 + 1.0e-10
    ):

        raise RuntimeError(
            "Marginalne verovatnoce brojeva van intervala."
        )

    if np.any(
        overlap_marginals < -1.0e-10
    ) or np.any(
        overlap_marginals > 1.0 + 1.0e-10
    ):

        raise RuntimeError(
            "Marginalne verovatnoce ponavljanja van intervala."
        )

    if not np.allclose(
        number_marginals.sum(axis=1),
        K,
        atol=1.0e-9,
        rtol=0.0
    ):

        raise RuntimeError(
            "Zbir marginalnih verovatnoca nije sedam."
        )

    if not np.allclose(
        overlap_marginals.sum(axis=1),
        1.0,
        atol=1.0e-9,
        rtol=0.0
    ):

        raise RuntimeError(
            "Raspodela ponavljanja nije normalizovana."
        )


# ======================================================================
# FUNKCIJA GRESKE CELE SEDMORKE
#
# NLL = log(Z) - suma_i y_i*u_i - v_r
#
# Tacan gradijent po individualnom potencijalu:
#
# dNLL/du_i = P(i pripada S) - y_i
#
# Tacan gradijent po potencijalu ponavljanja:
#
# dNLL/dv_r = P(R=r) - indikator(R=r)
#
# Koristim konstantnu pozitivnu dijagonalnu aproksimaciju
# zakrivljenosti za boosting korak.
#
# Puni Hesijan ima medjusobno zavisne elemente.
#
# XGBoost dobija tacan gradijent grupisane funkcije greske
# i stabilnu dijagonalnu aproksimaciju drugog reda.
#
# Ne koristi se klasifikator.
# ======================================================================

class StructuredObjective:

    def __init__(
        self,
        previous,
        targets,
        target_overlap
    ):

        self.order = prepare_order(
            previous
        )

        self.batch = len(targets)

        self.targets = targets.astype(
            np.float64
        )

        self.overlap_targets = np.zeros(
            (
                self.batch,
                OVERLAP_STATES
            ),
            dtype=np.float64
        )

        self.overlap_targets[
            np.arange(self.batch),
            target_overlap
        ] = 1.0

        self.hessian = np.full(
            self.batch * OUTPUTS,
            0.25,
            dtype=np.float32
        )

        self.calls = 0

    def __call__(
        self,
        prediction,
        training_matrix
    ):

        values = np.asarray(
            prediction,
            dtype=np.float64
        ).reshape(
            self.batch,
            OUTPUTS
        )

        (
            _,
            number_marginals,
            overlap_marginals
        ) = exact_distribution_batch(
            values,
            self.order,
            need_marginals=True
        )

        if self.calls == 0:

            verify_marginals(
                number_marginals,
                overlap_marginals
            )

        gradient = np.empty(
            (
                self.batch,
                OUTPUTS
            ),
            dtype=np.float32
        )

        gradient[:, :N] = (
            number_marginals
            - self.targets
        )

        gradient[:, N:] = (
            overlap_marginals
            - self.overlap_targets
        )

        if not np.all(
            np.isfinite(gradient)
        ):

            raise RuntimeError(
                "Neispravan XGBoost gradijent."
            )

        self.calls += 1

        return (
            gradient.reshape(-1),
            self.hessian
        )


# ======================================================================
# XGBOOST REGRESIJA
#
# Nema slucajnog izbora redova.
# Nema slucajnog izbora karakteristika.
# Nema mesanja hronologije.
#
# Svi podaci se koriste za svako stablo.
#
# Histogram tree method smanjuje memorijsko opterecenje.
# ======================================================================

def xgboost_parameters(depth):

    return {

        "booster": "gbtree",

        "objective": "reg:squarederror",

        "tree_method": "hist",

        "max_depth": int(depth),

        "eta": LEARNING_RATE,

        "max_delta_step": MAX_DELTA_STEP,

        "min_child_weight": 12.0,

        "gamma": 0.0,

        "lambda": 3.0,

        "alpha": 0.0,

        "subsample": 1.0,

        "colsample_bytree": 1.0,

        "colsample_bylevel": 1.0,

        "colsample_bynode": 1.0,

        "max_bin": 128,

        "base_score": 0.0,

        "seed": 39,

        "nthread": THREADS,

        "verbosity": 0,

        "disable_default_eval_metric": 1,

    }


def make_training_matrix(
    dataset,
    end
):

    features = dataset.features[
        :end
    ]

    flat_features = features.reshape(
        -1,
        features.shape[-1]
    )

    # Stvarni ciljevi grupisane funkcije greske
    # nalaze se u StructuredObjective.

    labels = np.zeros(
        len(flat_features),
        dtype=np.float32
    )

    return xgb.DMatrix(
        flat_features,
        label=labels,
        missing=np.nan,
        nthread=THREADS
    )


def make_prediction_matrix(features):

    flat_features = features.reshape(
        -1,
        features.shape[-1]
    )

    return xgb.DMatrix(
        flat_features,
        missing=np.nan,
        nthread=THREADS
    )


def train_booster(
    dataset,
    end,
    depth,
    rounds,
    training_matrix=None
):

    if training_matrix is None:

        training_matrix = make_training_matrix(
            dataset,
            end
        )

    objective = StructuredObjective(
        dataset.previous[:end],
        dataset.targets[:end],
        dataset.target_overlap[:end]
    )

    booster = xgb.train(
        params=xgboost_parameters(
            depth
        ),
        dtrain=training_matrix,
        num_boost_round=int(rounds),
        obj=objective,
        verbose_eval=False
    )

    if objective.calls != rounds:

        raise RuntimeError(
            "Nepotpun broj XGBoost iteracija."
        )

    return booster


def predict_scores(
    booster,
    matrix,
    rounds
):

    prediction = booster.predict(
        matrix,
        output_margin=True,
        iteration_range=(
            0,
            int(rounds)
        )
    )

    prediction = np.asarray(
        prediction,
        dtype=np.float64
    ).reshape(
        -1,
        OUTPUTS
    )

    if not np.all(
        np.isfinite(prediction)
    ):

        raise RuntimeError(
            "Neispravan XGBoost izlaz."
        )

    return prediction


# ======================================================================
# NLL CELE SEDMORKE
# ======================================================================

def evaluate_nll(
    scores,
    order,
    targets,
    target_overlap
):

    (
        log_partition,
        _,
        _
    ) = exact_distribution_batch(
        scores,
        order,
        need_marginals=False
    )

    number_scores = (
        scores[:, :N]
        * targets
    ).sum(
        axis=1
    )

    overlap_scores = scores[
        np.arange(len(scores)),
        N + target_overlap
    ]

    losses = (
        log_partition
        - number_scores
        - overlap_scores
    )

    if not np.all(
        np.isfinite(losses)
    ):

        raise RuntimeError(
            "Neispravan NLL modela."
        )

    if np.any(losses < -1.0e-10):

        raise RuntimeError(
            "Negativan NLL cele sedmorke."
        )

    return float(
        losses.mean()
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Prvih 70 posto istorijskih prelaza koristi se za trening.
#
# Sledecih 15 posto koristi se za izbor:
#
# - dubine regresionih stabala
# - broja boosting iteracija
# - intenziteta izlazne raspodele
#
# Model je fiksiran tokom validacionog bloka.
#
# Karakteristike svakog kola koriste samo tada poznatu istoriju.
# ======================================================================

def select_parameters(
    dataset,
    train_end,
    validation_end
):

    training_matrix = make_training_matrix(
        dataset,
        train_end
    )

    validation_matrix = make_prediction_matrix(
        dataset.features[
            train_end:validation_end
        ]
    )

    previous = dataset.previous[
        train_end:validation_end
    ]

    order = prepare_order(
        previous
    )

    targets = dataset.targets[
        train_end:validation_end
    ]

    overlaps = dataset.target_overlap[
        train_end:validation_end
    ]

    best_loss = np.inf
    best_parameters = None

    maximum_rounds = max(
        BOOSTING_ROUNDS
    )

    for depth in TREE_DEPTHS:

        booster = train_booster(
            dataset,
            train_end,
            depth,
            maximum_rounds,
            training_matrix=training_matrix
        )

        for rounds in BOOSTING_ROUNDS:

            raw_scores = predict_scores(
                booster,
                validation_matrix,
                rounds
            )

            for scale in PREDICTION_SCALES:

                scores = (
                    scale * raw_scores
                )

                loss = evaluate_nll(
                    scores,
                    order,
                    targets,
                    overlaps
                )

                if loss < best_loss:

                    best_loss = loss

                    best_parameters = Parameters(
                        depth=depth,
                        rounds=rounds,
                        scale=scale
                    )

        del booster

    if best_parameters is None:

        raise RuntimeError(
            "Nije pronadjen validan XGBoost model."
        )

    return (
        best_parameters,
        float(best_loss)
    )


# ======================================================================
# NEZAVISNI TEST
#
# Nakon izbora parametara model se ponovo obucava
# na treningu i validaciji.
#
# Poslednjih 15 posto istorijskih prelaza ostaje za test.
#
# Test se ne koristi za izbor parametara.
# ======================================================================

def evaluate_test(
    dataset,
    validation_end,
    parameters
):

    booster = train_booster(
        dataset,
        validation_end,
        parameters.depth,
        parameters.rounds
    )

    test_matrix = make_prediction_matrix(
        dataset.features[
            validation_end:
        ]
    )

    scores = predict_scores(
        booster,
        test_matrix,
        parameters.rounds
    )

    scores *= parameters.scale

    order = prepare_order(
        dataset.previous[
            validation_end:
        ]
    )

    loss = evaluate_nll(
        scores,
        order,
        dataset.targets[
            validation_end:
        ],
        dataset.target_overlap[
            validation_end:
        ]
    )

    del booster

    return loss


# ======================================================================
# ZAVRSNO UCENJE
#
# Koristim sve raspolozive istorijske prelaze.
#
# Poslednje poznato kolo je ulaz za NEXT predikciju.
# ======================================================================

def fit_final_distribution(
    dataset,
    parameters
):

    full_size = len(
        dataset.features
    )

    if full_size != len(dataset.draws) - 1:

        raise RuntimeError(
            "Nepotpuna istorija zavrsnog treninga."
        )

    booster = train_booster(
        dataset,
        full_size,
        parameters.depth,
        parameters.rounds
    )

    next_matrix = make_prediction_matrix(
        dataset.next_features
    )

    scores = predict_scores(
        booster,
        next_matrix,
        parameters.rounds
    )

    scores *= parameters.scale

    order = prepare_order(
        dataset.next_previous[
            None,
            :
        ]
    )

    (
        log_partition,
        marginal_numbers,
        marginal_overlap
    ) = exact_distribution_batch(
        scores,
        order,
        need_marginals=True
    )

    verify_marginals(
        marginal_numbers,
        marginal_overlap
    )

    individual = scores[
        0,
        :N
    ].copy()

    overlap = scores[
        0,
        N:
    ].copy()

    del booster

    return Distribution(
        individual=individual,
        overlap=overlap,
        log_partition=float(
            log_partition[0]
        ),
        marginal_numbers=(
            marginal_numbers[0].copy()
        ),
        marginal_overlap=(
            marginal_overlap[0].copy()
        )
    )


# ======================================================================
# VEROVATNOCA JEDNE KOMBINACIJE
# ======================================================================

def combination_log_probability(
    distribution,
    previous,
    numbers
):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Kombinacija sadrzi duplikate."
        )

    repetitions = int(
        previous[indices].sum()
    )

    score = (
        distribution.individual[
            indices
        ].sum()
        + distribution.overlap[
            repetitions
        ]
    )

    return float(
        score
        - distribution.log_partition
    )


# ======================================================================
# DOZVOLJENA NEXT KOMBINACIJA
# ======================================================================

def valid_next_numbers(
    numbers,
    n=N
):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    if len(values) != K:

        return False

    if len(set(values)) != K:

        return False

    if min(values) < 0 or max(values) >= n:

        return False

    for index in range(
        K - MAX_CONSECUTIVE
    ):

        if (
            values[index + MAX_CONSECUTIVE]
            - values[index]
            == MAX_CONSECUTIVE
        ):

            return False

    return True


# ======================================================================
# EXACT DYNAMIC PROGRAMMING MAP
#
# Stanje:
#
# (k, r, c)
#
# k = broj izabranih brojeva
# r = broj ponavljanja iz prethodnog kola
# c = duzina trenutnog uzastopnog niza
#
# Za svaki broj postoje dve odluke:
#
# 1. Preskakanje.
# 2. Izbor.
#
# Cuvam najbolji individualni skor za svako stanje.
#
# Nakon obrade svih brojeva dodajem nauceni potencijal
# odgovarajuceg broja ponavljanja.
#
# Broj ponavljanja nije unapred propisan.
#
# Dodatno pratim broj jednako optimalnih putanja.
# ======================================================================

def exact_dynamic_map(
    distribution,
    previous,
    max_run=MAX_CONSECUTIVE
):

    n = len(
        distribution.individual
    )

    # state -> (score, tuple, broj optimalnih putanja)

    states = {
        (0, 0, 0): (
            0.0,
            (),
            1
        )
    }

    def update_state(
        container,
        key,
        score,
        path,
        count
    ):

        current = container.get(
            key
        )

        if current is None:

            container[key] = (
                score,
                path,
                count
            )

            return

        old_score, old_path, old_count = current

        if score > old_score:

            container[key] = (
                score,
                path,
                count
            )

        elif score == old_score:

            # Potpuno jednaki skorovi.
            #
            # Zadrzavamo deterministicku reprezentaciju
            # i evidentiramo sve jednako optimalne putanje.

            container[key] = (
                old_score,
                min(old_path, path),
                old_count + count
            )

    for index in range(n):

        next_states = {}

        potential = float(
            distribution.individual[index]
        )

        repeated = int(
            previous[index]
        )

        remaining = (
            n - index - 1
        )

        for key, value in states.items():

            selected, overlap, run = key

            score, path, count = value

            # ------------------------------------------------------
            # ODLUKA 1
            #
            # Preskoci trenutni broj.
            # ------------------------------------------------------

            if selected + remaining >= K:

                update_state(
                    next_states,
                    (
                        selected,
                        overlap,
                        0
                    ),
                    score,
                    path,
                    count
                )

            # ------------------------------------------------------
            # ODLUKA 2
            #
            # Izaberi trenutni broj.
            # ------------------------------------------------------

            if (
                selected < K
                and run < max_run
                and selected + 1 + remaining >= K
            ):

                update_state(
                    next_states,
                    (
                        selected + 1,
                        overlap + repeated,
                        run + 1
                    ),
                    score + potential,
                    path + (index,),
                    count
                )

        states = next_states

    best_score = -np.inf

    best_path = None

    optimal_paths = 0

    for key, value in states.items():

        selected, overlap, run = key

        if selected != K:
            continue

        score, path, count = value

        total = (
            score
            + float(
                distribution.overlap[overlap]
            )
        )

        if total > best_score:

            best_score = total
            best_path = path
            optimal_paths = count

        elif total == best_score:

            best_path = min(
                best_path,
                path
            )

            optimal_paths += count

    if best_path is None:

        raise RuntimeError(
            "Nije pronadjena dozvoljena NEXT kombinacija."
        )

    if max_run == MAX_CONSECUTIVE:

        if not valid_next_numbers(
            best_path,
            n=n
        ):

            raise RuntimeError(
                "Neispravna MAP kombinacija."
            )

    direct_log_probability = (
        combination_log_probability(
            distribution,
            previous,
            best_path
        )
    )

    calculated_log_probability = (
        best_score
        - distribution.log_partition
    )

    if not np.isclose(
        direct_log_probability,
        calculated_log_probability,
        atol=1.0e-11,
        rtol=1.0e-11
    ):

        raise RuntimeError(
            "Direktna i dinamicka MAP verovatnoca "
            "nisu saglasne."
        )

    probability = math.exp(
        calculated_log_probability
    )

    return (
        best_path,
        probability,
        optimal_paths
    )


# ======================================================================
# NEZAVISNA PROVERA RASPODELE
#
# Mali deterministicki prostor od 12 brojeva.
#
# Direktna enumeracija svih sedmorki proverava:
#
# - partition funkciju
# - marginalne verovatnoce brojeva
# - marginalne verovatnoce ponavljanja
# - dozvoljeni MAP maksimum
# ======================================================================

def verify_exact_distribution():

    n = 12

    previous = np.zeros(
        n,
        dtype=np.float64
    )

    previous[
        [0, 2, 3, 5, 7, 9, 11]
    ] = 1.0

    individual = (
        0.35
        * np.sin(
            np.arange(
                1,
                n + 1,
                dtype=np.float64
            ) * 0.73
        )
    )

    overlap = (
        0.20
        * np.cos(
            np.arange(
                OVERLAP_STATES,
                dtype=np.float64
            ) * 0.91
        )
    )

    scores = np.concatenate(
        (
            individual,
            overlap
        )
    )[None, :]

    order = prepare_order(
        previous[None, :]
    )

    (
        log_partition,
        marginal_numbers,
        marginal_overlap
    ) = exact_distribution_batch(
        scores,
        order,
        need_marginals=True
    )

    verify_marginals(
        marginal_numbers,
        marginal_overlap
    )

    distribution = Distribution(
        individual=individual,
        overlap=overlap,
        log_partition=float(
            log_partition[0]
        ),
        marginal_numbers=marginal_numbers[0],
        marginal_overlap=marginal_overlap[0]
    )

    direct_mass = 0.0

    direct_numbers = np.zeros(
        n,
        dtype=np.float64
    )

    direct_overlap = np.zeros(
        OVERLAP_STATES,
        dtype=np.float64
    )

    direct_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        indices = np.asarray(
            subset,
            dtype=np.intp
        )

        probability = math.exp(
            combination_log_probability(
                distribution,
                previous,
                subset
            )
        )

        direct_mass += probability

        direct_numbers[
            indices
        ] += probability

        repeated = int(
            previous[indices].sum()
        )

        direct_overlap[
            repeated
        ] += probability

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Kontrolna raspodela nije normalizovana."
        )

    if not np.allclose(
        direct_numbers,
        marginal_numbers[0],
        atol=1.0e-11,
        rtol=1.0e-11
    ):

        raise RuntimeError(
            "Neispravne marginalne verovatnoce brojeva."
        )

    if not np.allclose(
        direct_overlap,
        marginal_overlap[0],
        atol=1.0e-11,
        rtol=1.0e-11
    ):

        raise RuntimeError(
            "Neispravna raspodela ponavljanja."
        )

    (
        _,
        optimized_probability,
        _
    ) = exact_dynamic_map(
        distribution,
        previous
    )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Dinamicki MAP nije pronasao globalni maksimum."
        )


# ======================================================================
# NUMERICKA PROVERA GRADIJENTA
#
# Poredim analiticki gradijent grupisanog NLL
# sa centralnim konacnim razlikama.
# ======================================================================

def verify_gradient():

    n = 12

    previous = np.zeros(
        (1, n),
        dtype=np.float64
    )

    previous[
        0,
        [0, 2, 3, 5, 7, 9, 11]
    ] = 1.0

    target = np.zeros(
        (1, n),
        dtype=np.float64
    )

    target[
        0,
        [1, 2, 4, 5, 6, 8, 11]
    ] = 1.0

    actual_overlap = int(
        np.sum(
            previous * target
        )
    )

    scores = (
        0.25
        * np.sin(
            np.arange(
                n + OVERLAP_STATES,
                dtype=np.float64
            ) * 0.61
        )
    )[None, :]

    order = prepare_order(
        previous
    )

    (
        _,
        marginal_numbers,
        marginal_overlap
    ) = exact_distribution_batch(
        scores,
        order,
        need_marginals=True
    )

    overlap_target = np.zeros(
        OVERLAP_STATES,
        dtype=np.float64
    )

    overlap_target[
        actual_overlap
    ] = 1.0

    analytical = np.concatenate(
        (
            marginal_numbers[0]
            - target[0],
            marginal_overlap[0]
            - overlap_target
        )
    )

    def loss(values):

        log_partition, _, _ = (
            exact_distribution_batch(
                values,
                order,
                need_marginals=False
            )
        )

        selected_score = float(
            np.dot(
                values[0, :n],
                target[0]
            )
        )

        return (
            float(log_partition[0])
            - selected_score
            - float(
                values[
                    0,
                    n + actual_overlap
                ]
            )
        )

    step = 1.0e-5

    numerical = np.zeros_like(
        analytical
    )

    for index in range(
        len(analytical)
    ):

        positive = scores.copy()
        negative = scores.copy()

        positive[0, index] += step
        negative[0, index] -= step

        numerical[index] = (
            loss(positive)
            - loss(negative)
        ) / (2.0 * step)

    if not np.allclose(
        analytical,
        numerical,
        atol=1.0e-7,
        rtol=1.0e-6
    ):

        raise RuntimeError(
            "Analiticki gradijent nije saglasan "
            "sa numerickom proverom."
        )


# ======================================================================
# PROVERA GRANCNOG SLUCAJA
#
# Kada su svi regresioni potencijali nula,
# partition funkcija mora odgovarati broju sedmorki.
#
# Ovo sluzi samo za matematicku kontrolu.
# ======================================================================

def verify_zero_potentials():

    previous = np.zeros(
        (1, N),
        dtype=np.float64
    )

    previous[
        0,
        :K
    ] = 1.0

    scores = np.zeros(
        (1, OUTPUTS),
        dtype=np.float64
    )

    order = prepare_order(
        previous
    )

    (
        log_partition,
        marginal_numbers,
        marginal_overlap
    ) = exact_distribution_batch(
        scores,
        order,
        need_marginals=True
    )

    expected_log_partition = math.log(
        TOTAL_COMBINATIONS
    )

    if not np.isclose(
        log_partition[0],
        expected_log_partition,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna kontrola nultih potencijala."
        )

    if not np.allclose(
        marginal_numbers,
        K / N,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravne kontrolne marginalne verovatnoce."
        )

    expected_overlap = np.asarray(
        [
            (
                math.comb(K, repeated)
                * math.comb(N - K, K - repeated)
                / TOTAL_COMBINATIONS
            )
            for repeated in range(
                OVERLAP_STATES
            )
        ],
        dtype=np.float64
    )

    if not np.allclose(
        marginal_overlap[0],
        expected_overlap,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna kontrola raspodele ponavljanja."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(path):

    draws = load_csv(
        path
    )

    dataset = prepare_dataset(
        draws
    )

    size = len(
        dataset.features
    )

    train_end = int(
        size * TRAIN_RATIO
    )

    validation_end = int(
        size
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        0 < train_end
        < validation_end
        < size
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        dataset,
        train_end,
        validation_end
    )

    # --------------------------------------------------------------
    # NEZAVISNI TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        dataset,
        validation_end,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNI XGBOOST MODEL
    # --------------------------------------------------------------

    distribution = fit_final_distribution(
        dataset,
        parameters
    )

    # --------------------------------------------------------------
    # PROVERA DEGENERACIJE
    # --------------------------------------------------------------

    number_spread = float(
        np.ptp(
            distribution.individual
        )
    )

    overlap_spread = float(
        np.ptp(
            distribution.overlap
        )
    )

    if (
        number_spread <= EPS
        and overlap_spread <= EPS
    ):

        raise RuntimeError(
            "XGBoost je proizveo degenerisanu raspodelu."
        )

    # --------------------------------------------------------------
    # EXACT NEXT MAP
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        optimal_paths
    ) = exact_dynamic_map(
        distribution,
        dataset.next_previous
    )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    # --------------------------------------------------------------
    # NEOGRANICENI MAKSIMUM ZA KONTROLU
    # --------------------------------------------------------------

    (
        unrestricted,
        unrestricted_probability,
        _
    ) = exact_dynamic_map(
        distribution,
        dataset.next_previous,
        max_run=K
    )

    if best_probability > (
        unrestricted_probability
        * (1.0 + 1.0e-10)
    ):

        raise RuntimeError(
            "Ograniceni maksimum je veci "
            "od neogranicenog maksimuma."
        )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    if optimal_paths > 1:

        print(
            f"JEDNAKI MAP MAKSIMUMI | {optimal_paths}"
        )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {len(draws)}"
        )

        print(
            f"PRELAZI    | {size}"
        )

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | {validation_end - train_end}"
        )

        print(
            f"TEST       | {size - validation_end}"
        )

        print(
            f"DEPTH      | {parameters.depth}"
        )

        print(
            f"ROUNDS     | {parameters.rounds}"
        )

        print(
            f"SCALE      | {parameters.scale:.6f}"
        )

        print(
            f"FEATURES   | {dataset.features.shape[-1]}"
        )

        print(
            f"LOG Z      | {distribution.log_partition:.10f}"
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"MARG SUM   | "
            f"{distribution.marginal_numbers.sum():.12f}"
        )

        print(
            f"OVL SUM    | "
            f"{distribution.marginal_overlap.sum():.12f}"
        )

        print(
            f"U RASPON   | {number_spread:.10f}"
        )

        print(
            f"V RASPON   | {overlap_spread:.10f}"
        )

        if unrestricted != best_combination:

            raw_numbers = tuple(
                int(value) + 1
                for value in unrestricted
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {unrestricted_probability:.14e}"
            )

    print()

    result = ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        individual=distribution.individual.copy(),
        overlap=distribution.overlap.copy(),
        marginal_numbers=(
            distribution.marginal_numbers.copy()
        ),
        marginal_overlap=(
            distribution.marginal_overlap.copy()
        )
    )

    del dataset

    return result


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Proveravam:
#
# - ulazne istorije
# - naucene individualne potencijale
# - naucene potencijale ponavljanja
# - marginalne verovatnoce
#
# Jednake NEXT kombinacije ne menjam proizvoljno.
# ======================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        same_numbers = np.allclose(
            first.marginal_numbers,
            second.marginal_numbers,
            atol=1.0e-12,
            rtol=1.0e-10
        )

        same_overlap = np.allclose(
            first.marginal_overlap,
            second.marginal_overlap,
            atol=1.0e-12,
            rtol=1.0e-10
        )

        same_parameters = (
            first.parameters
            == second.parameters
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif same_numbers and same_overlap:

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "iste marginalne raspodele."
            )

        else:

            print(
                "Razlicite naucene raspodele imaju "
                "isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            number_distance = float(
                np.linalg.norm(
                    first.marginal_numbers
                    - second.marginal_numbers
                )
            )

            overlap_distance = 0.5 * float(
                np.abs(
                    first.marginal_overlap
                    - second.marginal_overlap
                ).sum()
            )

            print(
                f"PARAMETRI  | {same_parameters}"
            )

            print(
                f"BROJEVI    | {number_distance:.12f}"
            )

            print(
                f"OVERLAP    | {overlap_distance:.12f}"
            )

            print(
                f"P1         | {first.next_probability:.14e}"
            )

            print(
                f"P2         | {second.next_probability:.14e}"
            )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 66)
    print("ML XGBoost V1")
    print("Distributional Regression | Structured Seven-Number NLL")
    print("Exact Forward-Backward | Dynamic Programming MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # Nezavisne deterministicke matematicke provere.
    # --------------------------------------------------------------

    verify_zero_potentials()

    verify_exact_distribution()

    verify_gradient()

    if DETAILS:

        print(
            f"XGBOOST    | {xgb.__version__}"
        )

        print(
            f"THREADS    | {THREADS}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        print()

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
ML XGBoost V1
Distributional Regression | Structured Seven-Number NLL
Exact Forward-Backward | Dynamic Programming MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54886990
TEST       | NLL 16.54874353
NEXT       | 02 09 10 13 15 16 19

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54915805
TEST       | NLL 16.54928842
NEXT       | 04 06 15 23 26 33 39

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54769302
TEST       | NLL 16.55123971
NEXT       | 04 13 17 18 19 26 39

==================================================================
"""



"""
Classical Machine Learning 
XGBoost Regression

- Uči složene nelinearne zavisnosti između istorijskih kola.
- Otkriva interakcije između velikog broja karakteristika.
- Svakim narednim stablom koriguje prethodne greške.
- Omogućava kontrolu prekomernog prilagođavanja podacima.
- Pogodan je za veličinu moja tri CSV-a i M1 sa 16 GB RAM-a.

Za NEXT primena kroz regresiju zajedničke raspodele sedam brojeva, uz hronološku validaciju i egzaktnu optimizaciju kombinacije.

- XGBoost regresija sa posebno konstruisanom funkcijom greške za Loto 7/39.
- Učenje individualnih i međusobnih zavisnosti brojeva.
- Adaptivno učenje broja ponavljanja iz prethodnog kola.
- Egzaktna normalizacija zajedničke raspodele.
- Hronološki izbor dubine stabala, broja iteracija i intenziteta predikcije.
- Egzaktni NEXT maksimum dinamičkim programiranjem.

XGBoost dobija gradijent negativne logaritamske verovatnoće stvarne sedmorke. 
Tako svako naredno stablo koriguje grešku zajedničke prediktivne raspodele.

Za drugi izvod koristim konstantnu dijagonalnu aproksimaciju, u skladu sa mogućnošću prilagođavanja funkcije greške u XGBoost dokumentaciji.

Matematički sam pregledao normalizaciju, gradijent, hronologiju i MAP dekoder. 
Ugrađene su nezavisne numeričke provere gradijenta, marginalnih verovatnoća i maksimuma.
"""
