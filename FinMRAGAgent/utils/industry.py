"""Industry selection helpers for building and loading corpus subsets.

Kept free of heavy imports (torch, llama_index) so it can be unit-tested and
reused by the subset script, the search engine and the page renderer.
"""
import ast
from pathlib import Path


def load_industry_map(stock_map_path):
    """Read ``industry_to_dict`` from auto_synthesis/stock_map.py without importing it.

    Returns {industry_key: {ticker: company_name}}. The industry keys are the
    ones the search service accepts, e.g. "AerospaceDefense", "Bank".
    """
    tree = ast.parse(Path(stock_map_path).read_text(encoding="utf-8"))
    constants = {}
    industry_names = None
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name == "industry_to_dict":
            # {"Semiconductors": ticker_to_name_semiconductors, ...}
            industry_names = {ast.literal_eval(k): v.id for k, v in zip(node.value.keys, node.value.values)}
            continue
        try:
            constants[name] = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            pass
    if industry_names is None:
        raise ValueError(f"industry_to_dict not found in {stock_map_path}")
    return {industry: constants[var] for industry, var in industry_names.items()}


def parse_industries(value, industry_map=None):
    """Normalise an industry selection to a list of keys, or None for "all".

    Accepts None, "None", "", a single key, a comma-separated string
    ("Bank,Apparel") or a list/tuple of keys. Unknown keys raise ValueError
    when ``industry_map`` is given.
    """
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip() in ("", "None", "none", "all"):
            return None
        items = [part.strip() for part in value.split(",")]
    else:
        items = [str(part).strip() for part in value]
    items = [item for item in items if item]
    seen, result = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    if not result:
        return None
    if industry_map is not None:
        unknown = [item for item in result if item not in industry_map]
        if unknown:
            raise ValueError(f"Unknown industry {unknown}; valid keys: {sorted(industry_map)}")
    return result


def tickers_for(industries, industry_map):
    """Set of tickers belonging to the selected industries."""
    tickers = set()
    for industry in industries:
        tickers.update(industry_map[industry].keys())
    return tickers


def ticker_of(filename):
    """Ticker of a corpus file name such as "BA_10K_2023.pdf", "BAC_10K_2023_12.jpg"
    or "BAC_10K_2023_12.node". Returns None if the name has no "_10K_" part."""
    name = Path(filename).name
    if "_10K_" not in name:
        return None
    return name.split("_10K_", 1)[0]


def filter_by_tickers(filenames, tickers):
    """Keep only files whose ticker is in ``tickers`` (exact match, so BA != BAC)."""
    return [f for f in filenames if ticker_of(f) in tickers]
