"""High-confidence recipe quality rules used by metadata generation."""

from __future__ import annotations

import re

from app.models import Recipe


PROCESS_ONLY_NAMES = {
    "高温快煮",
    "乳化",
    "68℃慢煮",
    "59℃慢煮",
    "颠勺",
    "停刀烧煮",
    "果蔬清洗",
    "蛋白打发",
    "奶油打发",
    "气电灶测试菜谱",
}

COMPONENT_ONLY_NAMES = {
    "冰糖粉",
    "酸奶发酵",
    "面包面团（发酵）",
    "馒头面团（发酵）",
    "蔬菜碎",
    "绞肉",
    "蒜泥",
    "蓝莓酱",
}

# High-confidence standalone components.  Match the end of the recipe name so
# complete dishes such as “酱烧排骨” and “番茄酱焖鱼” remain recommendable.
# “……配鱼子酱” is also a complete plated dish rather than a sauce recipe.
_COMPONENT_NAME_SUFFIX_RE = re.compile(
    r"(?:酱|酱汁|蘸料|馅|馅料|面团(?:（发酵）)?|糖霜)$"
)
_COMPONENT_JUICE_NAMES = {
    "万能凉拌汁",
    "照烧汁",
}

BLOCKING_QUALITY_FLAGS = frozenset(
    {
        "process_only",
        "component_only",
        "placeholder_ingredient",
        "composite_menu",
        "classification_unverified",
    }
)


_CHINESE_OR_ARABIC_NUMBER = r"[一二两三四五六七八九十百两\d]+"
_COMPOSITE_NAME_PATTERNS = (
    re.compile(rf"{_CHINESE_OR_ARABIC_NUMBER}\s*菜\s*{_CHINESE_OR_ARABIC_NUMBER}\s*汤"),
    re.compile(r"(?:套餐|组合餐|一周菜单|周菜单)"),
    re.compile(r"(?:合辑|同出)"),
)
_INGREDIENT_SECTION_RE = re.compile(r"^\s*([A-Ha-h])料\s*[：:]")
_MULTI_DISH_STEP_RE = re.compile(r"(?:将|把)?\s*\d+\s*道菜")


def is_composite_menu(recipe: Recipe) -> bool:
    """Return True for high-confidence multi-dish bundles stored as one record.

    These records are useful as meal-plan references, but treating one as a
    single dish corrupts dish counts, roles, nutrition totals, and replacement
    behavior. Keep this deliberately conservative so ordinary named dishes are
    not removed from the catalog.
    """
    compact_name = re.sub(r"\s+", "", recipe.name)
    if '同烹' in compact_name or re.search(r'[＆&＋+]', compact_name):
        return True
    if any(pattern.search(compact_name) for pattern in _COMPOSITE_NAME_PATTERNS):
        return True

    section_labels = {
        match.group(1).upper()
        for ingredient in recipe.ingredients
        if ingredient.raw_text
        for match in [_INGREDIENT_SECTION_RE.match(ingredient.raw_text)]
        if match
    }
    step_text = " ".join(recipe.steps)
    named_outputs = {
        match.group(1).strip()
        for match in re.finditer(r"第\d+步[：:]\s*([^：:]{2,16})[：:]", step_text)
        if any(t in match.group(1) for t in ('布朗尼', '布蕾', '糯米糍', '糖水', '奶茶', '水果茶', '蛋糕', '汤', '排骨', '烤鱼', '炒', '饭'))
        and not match.group(1).startswith(('准备', '制作'))
    }
    if len(named_outputs) >= 3:
        return True
    return len(section_labels) >= 3 and bool(_MULTI_DISH_STEP_RE.search(step_text))


def quality_flags(recipe: Recipe) -> list[str]:
    """Return conservative, high-confidence flags for non-meal records."""
    flags: list[str] = []
    if recipe.classification_version and not recipe.role_evidence_sufficient:
        flags.append('classification_unverified')
    if recipe.name in PROCESS_ONLY_NAMES:
        flags.append("process_only")
    compact_name = re.sub(r"\s+", "", recipe.name)
    generic_component = (
        bool(_COMPONENT_NAME_SUFFIX_RE.search(compact_name))
        and "配" not in compact_name
    ) or compact_name in _COMPONENT_JUICE_NAMES
    if recipe.name in COMPONENT_ONLY_NAMES or generic_component:
        flags.append("component_only")
    if not recipe.steps:
        flags.append("missing_steps")
    ingredient_text = " ".join(item.name for item in recipe.ingredients)
    if "自定义少于" in ingredient_text or "自定义小于" in ingredient_text:
        flags.append("placeholder_ingredient")
    if is_composite_menu(recipe):
        flags.append("composite_menu")
    return flags


def cleaning_reason(flags: list[str]) -> str | None:
    labels = {
        "process_only": "工序或设备能力条目，不是可独立上桌的菜品",
        "component_only": "半成品或基础组件，不适合作为独立菜品推荐",
        "missing_steps": "缺少烹饪步骤",
        "placeholder_ingredient": "食材字段含设备测试占位值",
        "composite_menu": "多道菜组合套餐，不可作为一道独立菜品推荐",
        "classification_unverified": "菜品角色或成品用途证据不足，待复核后恢复推荐，不用于证明菜型配额",
    }
    reasons = [labels[item] for item in flags if item in labels]
    return "；".join(reasons) or None
