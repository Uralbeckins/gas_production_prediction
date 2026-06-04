"""Constans used by utility functions"""

import re

import numpy as np

from ..data.simple import DatafileGroups, DataLevel

βC = {
    "METRIC": 0.00852702,
    "FIELD": 0.00112712,
}

SPLIT_PATTERN = re.compile(r"((?:>=|<=|==|!=|\+|-|\*|/|&|\||^|%|[()]|\!|\^|,))")
SPLIT_PATTERN2 = re.compile(r"[(),)]")
SPLIT_PATTERN3 = re.compile(r"(?<![!<=>])=(?!=)")

FUNCTIONS = {
    3: {
        "IF": lambda a, b, c: np.where(a, b, c),
    },
    2: {
        "MIN": np.minimum,
        "MAX": np.maximum,
        "POW": lambda a, b: a**b,
    },
    1: {
        "LOG": np.log,
        "LOG10": np.log10,
        "EXP": np.exp,
        "SIN": np.sin,
        "COS": np.cos,
        "TAN": np.tan,
        "SQRT": np.sqrt,
        "ABS": np.abs,
        "ROUND": np.round,
        "SUM": np.sum,
        "AVG": np.mean,
    },
    0: {
        "RAND": np.random.uniform,
    },
    -1: ["RND"],
}

OPERATORS = {
    2: {
        "^": lambda a, b: a**b,
        "%": lambda a, b: np.mod(a, b),
        "*": lambda a, b: a * b,
        "/": lambda a, b: a / b,
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "&": lambda a, b: a & b,
        "|": lambda a, b: a | b,
        ">": lambda a, b: a > b,
        "<": lambda a, b: a < b,
        ">=": lambda a, b: a >= b,
        "<=": lambda a, b: a <= b,
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a > b,
    },
    1: {
        "!": lambda a: np.where(a != 0, 0, 1),
    },
}

PRIORITY = {
    "^": 0,
    "%": 1,
    "*": 2,
    "/": 2,
    "+": 3,
    "-": 3,
    "!": 3,
    "&": 3,
    "|": 3,
    ">": 4,
    "<": 4,
    ">=": 4,
    "<=": 4,
    "==": 4,
    "!=": 4,
}


MAPPER = {
    "x1": {
        "xA": "x000",
        "yA": "y000",
        "zA": "z000",
        "xB": "x001",
        "yB": "y001",
        "zB": "z001",
    },
    "y1": {
        "xA": "x000",
        "yA": "y000",
        "zA": "z000",
        "xB": "x001",
        "yB": "y001",
        "zB": "z001",
    },
    "x5": {
        "xA": "x000",
        "yA": "y000",
        "zA": "z000",
        "xB": "x001",
        "yB": "y001",
        "zB": "z001",
    },
    "y5": {
        "xA": "x000",
        "yA": "y000",
        "zA": "z000",
        "xB": "x001",
        "yB": "y001",
        "zB": "z001",
    },
    "x2": {
        "xA": "x100",
        "yA": "y100",
        "zA": "z100",
        "xB": "x101",
        "yB": "y101",
        "zB": "z101",
    },
    "y2": {
        "xA": "x100",
        "yA": "y100",
        "zA": "z100",
        "xB": "x101",
        "yB": "y101",
        "zB": "z101",
    },
    "x6": {
        "xA": "x100",
        "yA": "y100",
        "zA": "z100",
        "xB": "x101",
        "yB": "y101",
        "zB": "z101",
    },
    "y6": {
        "xA": "x100",
        "yA": "y100",
        "zA": "z100",
        "xB": "x101",
        "yB": "y101",
        "zB": "z101",
    },
    "x3": {
        "xA": "x010",
        "yA": "y010",
        "zA": "z010",
        "xB": "x011",
        "yB": "y011",
        "zB": "z011",
    },
    "y3": {
        "xA": "x010",
        "yA": "y010",
        "zA": "z010",
        "xB": "x011",
        "yB": "y011",
        "zB": "z011",
    },
    "x7": {
        "xA": "x010",
        "yA": "y010",
        "zA": "z010",
        "xB": "x011",
        "yB": "y011",
        "zB": "z011",
    },
    "y7": {
        "xA": "x010",
        "yA": "y010",
        "zA": "z010",
        "xB": "x011",
        "yB": "y011",
        "zB": "z011",
    },
    "x4": {
        "xA": "x110",
        "yA": "y110",
        "zA": "z110",
        "xB": "x111",
        "yB": "y111",
        "zB": "z111",
    },
    "y4": {
        "xA": "x110",
        "yA": "y110",
        "zA": "z110",
        "xB": "x111",
        "yB": "y111",
        "zB": "z111",
    },
    "x8": {
        "xA": "x110",
        "yA": "y110",
        "zA": "z110",
        "xB": "x111",
        "yB": "y111",
        "zB": "z111",
    },
    "y8": {
        "xA": "x110",
        "yA": "y110",
        "zA": "z110",
        "xB": "x111",
        "yB": "y111",
        "zB": "z111",
    },
}


DEFAULT_MNEMONICS = [
    "DATE",
]

GROUP_MNEMONICS = [
    "GOPR",
    "GOMR",
    "GOVPR",
    "GOPRT",
    "GIOPR",
    "GECONOPR",
    "GOPGR",
    "GIVFO",
    "GOPT",
    "GOMT",
    "GOVPT",
    "GWPR",
    "GWMR",
    "GWVPR",
    "GWPRT",
    "GIWPR",
    "GIVFW",
    "GWPT",
    "GWMT",
    "GWVPT",
    "GWPTT",
    "GGPR",
    "GGMR",
    "GGPRT",
    "GGPIT",
    "GIGPR",
    "GIVFG",
    "GGVPR",
    "GGPRA",
    "GGPRB",
    "GFGR",
    "GGIMR",
    "GGSR",
    "GEGR",
    "GGCR",
    "GAMR",
    "GGPT",
    "GGMT",
    "GGVPT",
    "GGPTA",
    "GGPTB",
    "GFGT",
    "GGIMT",
    "GGST",
    "GGCT",
    "GAMT",
    "GPMPR",
    "GPMPTR",
    "GWCT",
    "GECONWCT",
    "GOWR",
    "GOGR",
    "GWOR",
    "GWGR",
    "GGOR",
    "GECONGOR",
    "GGWR",
    "GEFF",
    "GALQ",
    "GBOB",
    "GMWPT",
    "GMWPRT",
    "GMWPR",
    "GMWPP",
    "GMWPU",
    "GMWPA",
    "GMWWT",
    "GMWWO",
    "GMWN",
    "GMWSPP",
    "GMWSKP",
    "GMCTP",
    "GMCP",
    "GCWW",
    "GCTYPE",
    "GOPRNB",
    "GWPRNB",
    "GGPRNB",
    "GPRB",
    "GPR",
    "GPRDC",
    "GNNPR",
    "GNNPRGDC",
]


WELL_MNEMONICS = [
    # General
    "WSTAT",  # status
    "WTHT",  # bottom temperature
    "WBP",  # reservoir pressure
    "WBHP",  # bottom pressure
    "WTHP",  # top pressure
    "WALQ",  # ALQ
    "WGDN",  # gas density in standard conditions
    "WBHPT",
    "WBHPL",
    "WTHPT",
    "WTHPL",
    "WDRAW",
    "WODRAW",
    "WWDRAW",
    "WGDRAW",
    "WDRAWT",
    "WBULKP",
    "WTEMP",
    "WEFF",
    "WEFFCS",
    "WSKTBHP",
    "WSKTVAL",
    "WSKTMUL",
    "WPIMULT",
    "WPHASEPI",
    "WMVFPF",
    "WMVFP",
    "WALQ",
    "WIRD",
    "WBHRD",
    "WVFPDPBD",
    "WTPLSF",
    "WAVGXIB",
    "WADEN",
    "WAVGXI",
    "WEWORKH",
    "WSTPLNG",
    "WODN",
    "WMVARP",
    "WMCTL",
    "WCYCST",
    "WMCON",
    "WPWE1",
    "WPWE2",
    "WPWE7",
    "WPW",
    "WTST",
    "WNBHP",
    "WNTHP",
    # GAS
    "WGMR",  # mass production
    "WGMT",  # cumulative mass production
    "WGPR",  # production
    "WGPT",  # cumulative production
    "WGVPR",  # production in reservoir conditions
    "WGVPT",  # cumulative production in reservoir conditions
    "WGPTCS",  # Current cumulative production
    "WGVPTCS",  # Current cumulative production in reservoir conditions
    "WGPRA",
    "WGPRB",
    "WGDN",
    "WGPTA",
    "WGPTB",
    # WATER
    "WWMR",  # mass production
    "WWMT",  # cumulative mass production
    "WWPR",  # production
    "WWPT",  # cumulative production
    "WWVPR",  # production in reservoir conditions
    "WWVPT",  # cumulative production in reservoir conditions
    "WWPTCS",  # Current cumulative production
    "WWVPTCS",  # Current cumulative production in reservoir conditions
    # OIL
    "WOPR",
    "WOMR",
    "WOVPR",
    "WOPT",
    "WOMT",
    "WOPTCS",
    "WOVPT",
    "WOVPTCS",
    # Multiple phases
    "WWGR",  # water-gas rate
    "WWCT",
    "WMAXWCUT",
    "WEWCUTH",
    "WECONWCT",
    "WWCTTCS",
    "WOWR",
    "WOWRTCS",
    "WOGR",
    "WOGRTCS",
    "WWOR",
    "WWORTCS",
    "WECONWGR",
    "WWGRTCS",
    "WEWWGRH",
    "WGOR",
    "WGORTCS",
    "WEGORH",
    "WEGORT",
    "WGWR",
    "WGWRTCS",
    "WBGHR",
    # GAS constraints
    "WECONG",  # Economical WGPR constraint
    "WECONGPR",  # Minimal economical WGPR constraint
    "WGPRT",  # Calculated minimal WGPR constraint
    "WGPRHT",  # Stated minimal WGPR constraint
    # WATER constraints
    "WWPRT",  # Calculated minimal WWPR constraint
    "WWPRHT",  # Stated minimal WWPR constraint
    # OIL constraints
    "WECONO",
    "WECONOPR",
    "WCLRD",
    "WOPRT",
    "WOPRHT",
]

PERF_MNEMONICS = [
    "COVPT",
    "COMT",
    "COPT",
    "CEORL",
    "COPR",
    "COVPR",
    "COMR",
    "CGPR",
    "CGPT",
    "CWMR",
    "CWPR",
    "CWPT",
    "CWVPR",
    "CWVPT",
    "CGVPR",
    "CGVPT",
    "CBP",
    "CWMT",
    "CGMR",
    "CEGRL",
    "CGMT",
    "CDRD",
    "CPR",
    "CBP",
    "CPHTPREV",
    "CPHT",
    "CWCT",
    "CEWCL",
    "COWR",
    "COGR",
    "CWOR",
    "CWGR",
    "CEWGRL",
    "CGOR",
    "CEGORL",
    "CGWR",
    "CECONLF",
    "CTSKIN",
    "CFSKIN",
    "CSKIN",
    "CDFAC",
    "CDBF",
    "CPIMULT",
    "CPIMT",
    "CPIOAMUL",
    "CDSF",
    "CTFACWI",
    "CITFAC",
    "CTFAC",
    "CEKH",
    "CEFR",
    "CCDEN",
    "CDIAM",
    "CWBHR",
    "CWBHPERM",
    "CTFACROC",
    "CRTMULT",
    "CIRP",
    "CRPO",
    "CRPW",
    "CRPG",
    "CCIRP",
    "CSO",
    "CSW",
    "CSG",
    "CMORV",
    "CMWRV",
    "CMGRV",
    "CMF",
    "CMRM",
    "CMRMO",
    "CMRMW",
    "CMRMG",
    "CVM",
    "CMOBO",
    "CMOBW",
    "CMOBG",
    "CBLCKNUM",
]

BLOCK_MNEMONICS = [
    "BSOIL",
    "BVOIL",
    "BSWAT",
    "BSGAS",
    "BWDEN",
    "BGDEN",
    "BKRW",
    "BKRG",
    "BKRO",
    "BGMCW",
    "BVWAT",
    "BVGAS",
    "BWVIS",
    "BGVIS",
    "BRV",
    "BRS",
    "BPSOWCR",
    "BTEMP",
    "BODEN",
    "BDENO",
    "BDENW",
    "BDENG",
    "BKROG",
    "BKROW",
    "BKRWO",
    "BKRWG",
    "BKRGO",
    "BKRGW",
    "BGMRV",
    "BPR",
    "BOVIS",
    "BWVIS",
    "BSOM",
    "BGTRP",
]

ODD_PATTERNS = [
    "/*/*/*/*/*/* /",
    "*/*/*/*/* /",
]

DATAFILE_GROUPS_IDENTIFIERS = {
    DatafileGroups.edge: ["child_id", "parent_id", "dt"],
    DatafileGroups.group: ["group_id", "dt"],
    DatafileGroups.well: ["well_id", "dt"],
    DatafileGroups.perforation: ["I", "J", "K", "well_id", "well_IJK", "dt"],
}

IDENTIFIERS = [
    "dt",
    "region_id",
    "child_id",
    "parent_id",
    "group_id",
    "well_id",
    "well_IJK",
    "block_id",
    "I",
    "J",
    "K",
]


LEVEL_TO_COLS_TO_MERGE_ON = {
    DataLevel.block: ["dt", "I", "J", "K"],
    DataLevel.perforation: ["dt", "well_IJK"],
    DataLevel.well: ["dt", "well_id"],
    DataLevel.group: ["dt", "group_id"],
}


NAMING_COLS = [
    "child_id",
    "parent_id",
    "group_id",
    "well_id",
    "well_parent",
]

MERGING_COLS_PIPELINE1 = {
    "perforation": ["well_IJK"],
    "well": ["well_id"],
    "group": ["group_id"],
    "edge": ["parent_id", "child_id"],
}
