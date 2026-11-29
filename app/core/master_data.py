"""Domain master data: standard ingredients, aliases, unit conversions, and reference prices."""

from typing import Dict

KNOWN_INGREDIENTS: list[str] = [
    "Tepung terigu",
    "Gula halus",
    "Telur",
    "Blue Band",
    "Wijen",
    "Vanili",
    "Baking powder",
    "Garam",
    "Minyak goreng",
    "Packaging pouch",
]

KNOWN_INGREDIENTS_SET: frozenset[str] = frozenset(KNOWN_INGREDIENTS)

INGREDIENT_ALIASES: Dict[str, list[str]] = {
    "Tepung terigu": [
        "terigu", "trigu", "segitiga biru", "cakra kembar", "kunci biru",
        "bogasari", "bola merah", "tepung protein sedang", "tepung protein tinggi",
    ],
    "Gula halus": [
        "gula alus", "gula bubuk", "gula tepung", "gula salju",
        "claris", "rose brand gula halus",
    ],
    "Telur": [
        "telor", "telur ayam", "telur ayam negeri", "telur ras",
    ],
    "Blue Band": [
        "blueband", "bluband", "mentega", "margarin", "palmia",
        "royal palmia", "forvita", "anchor", "wijsman", "butter", "filma margarin",
    ],
    "Wijen": [
        "wijen putih", "biji wijen", "wijen sangrai",
    ],
    "Vanili": [
        "vanila", "vanilli", "vanili bubuk", "vanili botol",
        "perisa vanili", "koepoe-koepoe vanili", "kupu-kupu vanili",
    ],
    "Baking powder": [
        "baking pwd", "pengembang", "pengembang kue",
        "koepoe-koepoe baking powder",
    ],
    "Garam": [
        "garem", "garam dapur", "garam halus", "garam meja", "dolphin",
    ],
    "Minyak goreng": [
        "minyak", "migor", "minyak sawit", "minyak curah",
        "bimoli", "sania", "tropical", "fortune", "sunco", "minyakita",
        "filma minyak",
    ],
    "Packaging pouch": [
        "packaging", "pouch", "plastik pouch", "kemasan", "plastik kemasan",
    ],
}

STANDARD_UNIT: Dict[str, str] = {
    "Tepung terigu": "gram",
    "Gula halus": "gram",
    "Telur": "butir",
    "Blue Band": "gram",
    "Wijen": "gram",
    "Vanili": "gram",
    "Baking powder": "gram",
    "Garam": "sdt",
    "Minyak goreng": "liter",
    "Packaging pouch": "pouch",
}

# Unit conversion multipliers to each ingredient's standard unit
UNIT_CONVERSION: Dict[str, Dict[str, float]] = {
    "_umum_gram": {
        "kg": 1000.0,
        "kilo": 1000.0,
        "kilogram": 1000.0,
        "ons": 100.0,
        "gr": 1.0,
        "g": 1.0,
        "gram": 1.0,
        "karung": 25000.0,
    },
    "_umum_liter": {
        "liter": 1.0,
        "lt": 1.0,
        "ltr": 1.0,
        "l": 1.0,
        "ml": 0.001,
        "mililiter": 0.001,
        "jerigen": 5.0,
    },
    "Telur": {
        "butir": 1.0,
        "biji": 1.0,
        "btr": 1.0,
        "kg": 16.0,
        "kilo": 16.0,
        "kilogram": 16.0,
    },
    "Blue Band": {
        "gram": 1.0,
        "gr": 1.0,
        "g": 1.0,
        "kg": 1000.0,
        "kilo": 1000.0,
        "kilogram": 1000.0,
        "bungkus": 200.0,
        "bks": 200.0,
        "sachet": 200.0,
        "pak": 500.0,
    },
    "Vanili": {
        "gram": 1.0,
        "gr": 1.0,
        "g": 1.0,
        "botol": 20.0,
        "btl": 20.0,
    },
    "Baking powder": {
        "gram": 1.0,
        "gr": 1.0,
        "g": 1.0,
        "botol": 45.0,
        "btl": 45.0,
    },
    "Garam": {
        "sdt": 1.0,
        "sendok teh": 1.0,
        "gram": 0.166,
        "gr": 0.166,
        "g": 0.166,
    },
    "Packaging pouch": {
        "pouch": 1.0,
        "pcs": 1.0,
        "buah": 1.0,
        "pak": 10.0,  # 1 pak = 10 pouches
        "pack": 10.0,
    },
}

# Reference price in IDR per 1 standard unit (Resep_Okt2026)
REFERENCE_PRICES: Dict[str, float] = {
    "Tepung terigu": 13.0,
    "Gula halus": 32.0,
    "Telur": 1875.0,
    "Blue Band": 36.0,
    "Wijen": 55.0,
    "Vanili": 350.0,
    "Baking powder": 177.78,
    "Garam": 132.53,
    "Minyak goreng": 24000.0,
    "Packaging pouch": 2800.0,
}

WHISPER_INITIAL_PROMPT: str = (
    "Catatan belanja bahan kue Dapoer Cia: "
    "Tepung terigu Segitiga Biru, Cakra Kembar, Bogasari, "
    "Gula halus Claris, Rose Brand, "
    "Telur ayam negeri, "
    "Blue Band, Palmia, Forvita, Filma, "
    "Wijen putih, "
    "Vanili Koepoe-Koepoe, "
    "Baking powder, "
    "Garam Dolphin, "
    "Minyak goreng Bimoli, Sania, Tropical, Sunco, Minyakita, "
    "Packaging pouch. "
    "Satuan: kilogram, kilo, gram, ons, liter, mililiter, "
    "butir, bungkus, botol, pak, karung, jerigen, sendok teh, "
    "rupiah, ribu, juta."
)

PRICE_ANOMALY_THRESHOLD_PCT: float = 15.0
