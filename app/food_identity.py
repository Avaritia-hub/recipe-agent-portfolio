"""Auditable food identity, deliberately separate from allergen families."""
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_data = json.loads((Path(__file__).resolve().parent.parent / 'data/food_identities.json').read_text(encoding='utf-8'))
FOOD_IDENTITY_VERSION = _data['version']
FOOD_RECORDS = _data['foods']
CATEGORY_RECORDS = _data['categories']


def _surface(value):
    return re.sub(r'\s+', '', value.lower()).strip('：:，,；;')


@lru_cache(maxsize=512)
def category_ancestors(category: str, trail=()) -> frozenset[str]:
    if category not in CATEGORY_RECORDS or category in trail:
        raise ValueError('Unknown/cyclic food category: ' + category)
    return frozenset({category}).union(*(category_ancestors(p, (*trail, category)) for p in CATEGORY_RECORDS[category]['parents']))


CATEGORY_ALIASES = {}
for _name, _node in CATEGORY_RECORDS.items():
    category_ancestors(_name)
    for _alias in [_name, *_node['aliases']]:
        _alias = _surface(_alias)
        if _alias in CATEGORY_ALIASES and CATEGORY_ALIASES[_alias] != _name:
            raise ValueError('Conflicting category alias: ' + _alias)
        CATEGORY_ALIASES[_alias] = _name

_RECORD_BY_ID = {r['canonical_name']: r for r in FOOD_RECORDS}
_CATEGORY_BY_ID = {}
for _row in FOOD_RECORDS:
    _relations = _row.get('category_relations', [])
    if {r['category'] for r in _relations} != set(_row['allergen_categories']):
        raise ValueError('Unattributed food category: ' + _row['canonical_name'])
    if any(r['relation'] not in {'is_a', 'contains'} or not r['sources'] for r in _relations):
        raise ValueError('Untrusted food relationship: ' + _row['canonical_name'])
    _CATEGORY_BY_ID[_row['canonical_name']] = frozenset().union(*(category_ancestors(r['category']) for r in _relations))
IDENTITY_ALIASES = {}
for record in FOOD_RECORDS:
    for name in [record['canonical_name'], *record['aliases']]:
        name = _surface(name)
        if name in IDENTITY_ALIASES and IDENTITY_ALIASES[name] != record['canonical_name']:
            raise ValueError('Conflicting food identity: ' + name)
        IDENTITY_ALIASES[name] = record['canonical_name']


@lru_cache(maxsize=16384)
def food_identity(value: str) -> str:
    value = _surface(value)
    value = re.sub(r'^[a-h]料[：:]|^(?:主料|辅料)[：:]', '', value)
    value = re.split(r'[（(]', value, maxsplit=1)[0]
    value = re.sub(r'\d+(?:\.\d+)?(?:克|千克|g|kg|毫升|ml|个|只|颗|片|勺).*$', '', value)
    if value in IDENTITY_ALIASES:
        return IDENTITY_ALIASES[value]
    # Cut/preparation forms preserve identity. Derivative products (milk vs
    # cheese, pine nuts vs walnuts, lobster vs shrimp) never share an identity.
    stripped = re.sub(r'^(?:去皮|去骨|洗净|切好的|净)', '', value)
    if stripped in IDENTITY_ALIASES:
        return IDENTITY_ALIASES[stripped]
    for suffix in ('碎末', '切片', '切丝', '切块', '碎', '末', '片', '丝', '丁', '块'):
        if stripped.endswith(suffix) and stripped[:-len(suffix)] in IDENTITY_ALIASES:
            return IDENTITY_ALIASES[stripped[:-len(suffix)]]
    return value


@lru_cache(maxsize=32768)
def food_matches(required: str, actual: str) -> bool:
    """Strict task ingredient matching; NOT an allergy predicate."""
    left, right = food_identity(required), food_identity(actual)
    return bool(left and right and left == right)


def available_food_matches(available: str, actual: str) -> bool:
    """A declared whole-egg inventory category can supply a specified egg.

    This is one-way inventory compatibility, never proof that an unspecified
    raw egg satisfies a required chicken egg. Processed eggs stay separate.
    """
    if food_identity(available) == '蛋':
        return food_identity(actual) in {'蛋', '鸡蛋', '鸭蛋', '鹅蛋', '鹌鹑蛋'}
    return food_matches(available, actual)


def allergen_identity_terms(category: str) -> set[str]:
    category = CATEGORY_ALIASES.get(_surface(category), category)
    return {name for row in FOOD_RECORDS if category in _CATEGORY_BY_ID[row['canonical_name']]
            for name in [row['canonical_name'], *row['aliases']]}


@lru_cache(maxsize=16384)
def food_categories(value: str) -> frozenset[str]:
    canonical = food_identity(value)
    return _CATEGORY_BY_ID.get(canonical, frozenset())


# Longest whole food names are recognized before shorter family words. This
# distinguishes 牛肝菌 from 牛肝, and never lets the former hide later 牛肉.
FOOD_TOKEN_PATTERN = re.compile('|'.join(re.escape(n) for n in sorted(IDENTITY_ALIASES, key=len, reverse=True) if len(n) >= 2))


@dataclass(frozen=True)
class AllergenScope:
    requested: str
    target: str | None
    coverage: str
    categories: frozenset[str] = frozenset()
    exact_food: str | None = None


@lru_cache(maxsize=4096)
def resolve_allergen(value: str) -> AllergenScope:
    name = _surface(value)
    # Preparation words are not new allergen classes, but never turn an
    # unknown category into a guessed supported one.
    for prefix in ('熟', '生', '烤', '炒', '干'):
        if name.startswith(prefix) and food_identity(name) not in _RECORD_BY_ID:
            name = name[len(prefix):]
            break
    if name in CATEGORY_ALIASES:
        target = CATEGORY_ALIASES[name]
        return AllergenScope(value, target, CATEGORY_RECORDS[target]['coverage'], frozenset({target}))
    canonical = food_identity(name)
    if canonical in _RECORD_BY_ID:
        row = _RECORD_BY_ID[canonical]
        cats = frozenset(row['allergen_categories'])
        # Broaden to the closest supported safety group, rather than a broad
        # parent such as seafood/meat. Never use this for required ingredients.
        nearest = frozenset(c for c in cats if not any(c != other and c in category_ancestors(other) for other in cats))
        coverage = 'supported' if row.get('composition_known', True) else 'partial'
        return AllergenScope(value, canonical, coverage, nearest, canonical)
    return AllergenScope(value, None, 'unknown')


_DESCRIPTORS = set(_data.get('non_food_descriptors', []))
_LEXER = re.compile('|'.join(re.escape(n) for n in sorted(set(IDENTITY_ALIASES) | set(CATEGORY_ALIASES) | _DESCRIPTORS, key=lambda s: (-len(s), s))))


@lru_cache(maxsize=32768)
def food_evidence(text: str) -> tuple[dict, ...]:
    records = []
    for match in _LEXER.finditer(_surface(text)):
        term = match.group()
        if term in _DESCRIPTORS:
            continue
        if term in IDENTITY_ALIASES:
            canonical = IDENTITY_ALIASES[term];row = _RECORD_BY_ID[canonical]
            records.append({'surface': term, 'canonical_food': canonical, 'kind': 'food',
                'categories': sorted(food_categories(canonical)), 'relations': row['category_relations'],
                'uncertain_categories': row.get('uncertain_categories', []),
                'composition_known': row.get('composition_known', True)})
        else:
            category = CATEGORY_ALIASES[term]
            records.append({'surface': term, 'canonical_food': None, 'kind': 'category',
                'categories': sorted(category_ancestors(category)), 'category': category,
                'relations': [{'category': category, 'relation': 'declared_group', 'sources': CATEGORY_RECORDS[category]['sources']}],
                'composition_known': True})
    return tuple(records)


def assess_allergen(value: str, text: str, *, ingredient=False) -> dict:
    scope = resolve_allergen(value)
    matched=[];uncertain=[]
    for fact in food_evidence(text):
        if scope.categories.intersection(fact['categories']) or scope.exact_food and scope.exact_food == fact['canonical_food']:
            matched.append(fact)
        elif not fact['composition_known'] or any(scope.categories.intersection(category_ancestors(c)) or any(c in category_ancestors(t) for t in scope.categories) for c in fact.get('uncertain_categories', [])) or ingredient and fact['kind'] == 'category' and any(fact['category'] in category_ancestors(c) for c in scope.categories):
            uncertain.append(fact)
    return {'requested': value, 'target': scope.target, 'coverage': scope.coverage,
        'status': 'violated' if matched else 'unknown' if scope.coverage != 'supported' or uncertain else 'not_detected',
        'matches': matched, 'uncertain': uncertain, 'food_identity_version': FOOD_IDENTITY_VERSION}


def match_allergen(value: str, text: str) -> bool:
    return bool(assess_allergen(value, text)['matches'])
