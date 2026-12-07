"""Shared names used by the form, parser, and safety engine."""
from app.models import AllergenCategory
from app.intent import DISEASES


def constraint_options():
    return {
        "version": "dietary-options-v2",
        "allergens": [c.value for c in AllergenCategory if c != AllergenCategory.MOLLUSC] + ["海鲜"],
        "diseases": list(DISEASES),
        "avoid_ingredients": ["辣椒", "香菜", "葱", "蒜", "牛肉", "羊肉"],
        "scope": "未指定成员时应用于全桌共同安全集；自定义食材按原料名称匹配",
    }
