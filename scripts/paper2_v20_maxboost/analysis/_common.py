# scripts/analysis/_common.py
import re
import math
from collections import Counter, defaultdict
from typing import Iterable, List, Tuple, Dict, Set

STR_SEP = ";"

def split_multi(s: str) -> List[str]:
    if s is None:
        return []
    return [t.strip() for t in str(s).split(STR_SEP) if str(t).strip()]

def norm_token(x: str) -> str:
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    # harmonize common aliases you used in eval
    x = x.replace("IU Xray","IU X-ray").replace("IU-Xray","IU X-ray")
    x = x.replace("MIMIC CXR","MIMIC-CXR")
    return x

def multi_to_list(s: str) -> List[str]:
    return [norm_token(t) for t in split_multi(s)]

def cooc_edges(rows: Iterable[Iterable[str]]) -> Counter:
    """
    Build undirected co-occurrence counts from lists of concepts per paper.
    """
    edges = Counter()
    for row in rows:
        items = sorted(set([norm_token(x) for x in row if x]))
        for i in range(len(items)):
            for j in range(i+1, len(items)):
                edges[(items[i], items[j])] += 1
    return edges

def top_k(counter: Counter, k: int) -> List[Tuple[str,int]]:
    return counter.most_common(k)

def radial_positions(n: int, r: float = 1.0, phase: float = 0.0):
    """ Equiangular points on a circle. """
    import numpy as np
    angles = np.linspace(0, 2*math.pi, n, endpoint=False) + phase
    return [(r*math.cos(a), r*math.sin(a)) for a in angles], angles
