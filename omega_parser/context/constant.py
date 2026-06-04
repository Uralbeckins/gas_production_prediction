"""Constans used by ContextManager"""

SECTIONS_PROCESSING_ORDER = [
    "RUNSPEC",
    "GRID",
    "REGIONS",
    "PROPS",
    "SOLUTION",
]

SCHEDULE_KEYWORDS_PROCESSING_ORDER = [
    "WELSPECS",
    "WCONPROD",
    "WCONHIST",
    "WDFAC",
    "COMPDAT",
    "COMPLUMP",
    "WPIMULT",
]


KEYWORDS_FOR_GRID_SPECS_DF = [
    "SWATINIT",
    "SWL",
    "SWCR",
    "SWU",
    "KRW",
    "KRWR",
    "SGL",
    "SGCR",
    "SGU",
    "KRG",
    "KRGR",
    "SATNUM",
    "ROCKNUM",
    "EQLNUM",
    "NTG",
    "OPERNUM",
    "PVTNUM",
    "ACTNUM",
    "PERMX",
    "PERMY",
    "PERMZ",
    "PORO",
]


# KEYWORDS_FOR_GRID_SPECS_DF = {
#     "SWATINIT",
#     "SWL",
#     "SWCR",
#     "SWU",
#     "KRW",
#     "KRWR",
#     "SGL",
#     "SGCR",
#     "SGU",
#     "KRG",
#     "KRGR",
#     "SATNUM",
#     "ROCKNUM",
#     "EQLNUM",
#     "NTG",
#     "OPERNUM",
#     "PVTNUM",
#     "ACTNUM",
#     "PERMX",
#     "PERMY",
#     "PERMZ",
#     "PORO",
# }

SIMPLE_NON_SCHEDULE_KEYWORDS_TO_ADD = [
    "EQUIL",
    "GRAVITY",
    "PVDG",
    "PVTW",
    "ROCKTAB",
    "SWFN",
    "SGFN",
]


COLUMNS_TO_ADD = [
    # "PVTNUM",
    # "EQLNUM",
    # "OPERNUM",
    # "SATNUM",
    # "ROCKNUM",
    "ACTNUM",
    # "SWATINIT",
    # "NTG",
    # "PERMX",
    # "PERMY",
    # "PERMZ",
    # "PORO",
    # "VOLUME",
    # "SWL",
    # "SWU",
    # "SGL",
    # "SGU",
    # "SWCR",
    # "SGCR",
    # "KRG",
    # "KRGR",
    # "KRW",
    # "KRWR",
    # "X",
    # "Y",
    # "Z",
    # "X_init",
    # "Y_init",
]  # + [f"{k}{v}" for v in range(1, 9) for k in ["x", "y", "z"]]
