"""Build curated multi-label meal_types sidecar for all recipes in data/recipes.csv."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.catalog import RecipeCatalog
from app.config import get_settings
from app.models import CourseRole, Recipe

MEAL_ORDER = ("早餐", "午餐", "晚餐", "下午茶", "夜宵")

HEAVY_OR_SPICY_RE = re.compile(
    r"麻辣|香辣|水煮|火锅|锅底|毛血旺|干锅|酸菜鱼|烤鱼|小龙虾|龙虾|啤酒|红酒|黄酒|花雕|"
    r"老干妈|剁椒|辣子|藤椒|花椒|泡椒|红油|红烧|糖醋|卤|熏|炸鸡|鸡排|牛排|猪蹄|羊排|羊蝎子|"
    r"肥肠|牛腩|排骨(?!粥)|烤肉|烧烤|串烤|锡纸|盐焗|生蚝|鲍鱼|海蛎|蛏子|花甲|螃蟹|梭子蟹|"
    r"龙骨|筒骨|老火|乌鸡|猪骨|鸡汤(?!面)|奶油打发|烧烤酱|鸡精|重口|蒜香|蒜蓉|豆豉|泡菜|"
    r"肥牛|脆片|阿胶|官燕|薯条|麻婆"
)
BREAKFAST_STAPLE_RE = re.compile(
    r"粥|米糊|豆浆|燕麦|麦片|包子|馒头|花卷|烧麦|煎饼|鸡蛋灌饼|手抓饼|葱油饼|馅饼|发糕|窝头|"
    r"面包|吐司|三明治|贝果|松饼|饭团|水饺|蒸饺|煎饺|素饺|馄饨|抄手|云吞|汤圆|元宵|肠粉|"
    r"米粉|米线|汤面|阳春面|清汤面|拌面|肉夹馍|香烤玉米|蒸玉米|烤玉米|紫薯|红薯(?!米饭)"
)
BREAKFAST_EGG_RE = re.compile(
    r"蒸蛋|蒸鸡蛋|蛋羹|水煮蛋|茶叶蛋|卤蛋|荷包蛋|太阳蛋|鸡蛋饼|滑蛋|芙蓉蛋|炒蛋|"
    r"番茄炒蛋|西红柿炒蛋|鸡蛋炒|蛋卷|欧姆蛋|厚蛋烧"
)
BREAKFAST_SOUP_RE = re.compile(
    r"蛋花汤|鸡蛋汤|紫菜|味噌|味增|豆腐汤|豆腐羹|西红柿豆腐|番茄豆腐|蔬菜汤|"
    r"冬瓜.*汤|丝瓜.*汤|青菜.*汤|小白菜.*汤|菠菜.*汤|菌菇汤|银耳羹|酒酿|醪糟|米汤"
)
BREAKFAST_DRINK_RE = re.compile(r"豆浆|五谷浆|奶昔|绿拿铁|牛奶|米浆|核桃露|黑芝麻糊")
BREAKFAST_VEG_RE = re.compile(
    r"白灼|清蒸|凉拌|清炒|白水|燕麦|南瓜泥|蒸.*南瓜|蒸.*山药|萝卜条|"
    r"蚝油生菜|白灼芥蓝|醋溜白菜|清炒芥蓝|西芹炒百合|三色百合"
)
NO_BREAKFAST_RE = re.compile(
    r"披萨|意面|意大利面|意大利饭|焗饭|煲仔饭|石锅拌饭|辣酱|月饼|蛋糕|蛋挞|饼干|"
    r"提拉米苏|奶盖|冻奶茶|气泡水|冰茶|咖啡|拿铁|冰淇淋|雪媚娘|大福|冰棍"
)
LATE_NIGHT_RE = re.compile(
    r"粥|馄饨|抄手|云吞|拌面|汤面|烤串|串烤|烤肉|小龙虾|烤生蚝|花甲|炒面|煎饺|水饺|蒸饺|米线|米粉"
)


def classify_meal_types(recipe: Recipe) -> tuple[list[str], list[str]]:
    tags = set(recipe.meal_types)
    reasons: list[str] = []
    if tags:
        reasons.append(f"csv_label:{'/'.join(sorted(tags))}")
    role = recipe.course_role
    name = recipe.name

    if not tags:
        if role in {CourseRole.DESSERT, CourseRole.BEVERAGE}:
            tags.add("下午茶")
            reasons.append("empty_dessert_or_beverage->下午茶")
        elif role == CourseRole.SNACK:
            if any(token in name for token in ("能量棒", "面包")):
                tags.update(["早餐", "下午茶"])
                reasons.append("empty_breakfast_snack->早餐/下午茶")
            else:
                tags.add("下午茶")
                reasons.append("empty_snack->下午茶")
        elif any(token in name for token in ("三明治", "吐司", "面包")):
            tags.update(["早餐", "下午茶"])
            if "三明治" in name:
                tags.add("午餐")
            reasons.append("empty_bakery_or_sandwich->早餐/下午茶")
        else:
            tags.update(["午餐", "晚餐"])
            reasons.append("empty_regular_dish->午餐/晚餐")

    if tags == {"晚餐"} and role in {
        CourseRole.MEAT_MAIN,
        CourseRole.VEGETABLE,
        CourseRole.SOUP,
        CourseRole.STAPLE,
        CourseRole.COLD_DISH,
    }:
        tags.add("午餐")
        reasons.append("dinner_only_savory->+午餐")

    if "早餐" not in tags and not NO_BREAKFAST_RE.search(name) and not HEAVY_OR_SPICY_RE.search(name):
        if role == CourseRole.BEVERAGE and BREAKFAST_DRINK_RE.search(name):
            tags.add("早餐")
            reasons.append("breakfast_beverage->+早餐")
        elif BREAKFAST_STAPLE_RE.search(name) and (
            role in {CourseRole.STAPLE, CourseRole.SNACK, CourseRole.SOUP}
            or any(token in name for token in ("三明治", "吐司", "贝果", "煎饼", "鸡蛋饼"))
        ):
            tags.add("早餐")
            reasons.append("breakfast_staple->+早餐")
            if any(token in name for token in ("饺", "馄饨", "抄手", "云吞", "面", "粥", "米线", "米粉", "饭团", "肉夹馍")):
                tags.update(["午餐", "晚餐"])
        elif BREAKFAST_EGG_RE.search(name) and role in {
            CourseRole.MEAT_MAIN,
            CourseRole.SOUP,
            CourseRole.STAPLE,
            CourseRole.VEGETABLE,
            CourseRole.COLD_DISH,
        }:
            tags.update(["早餐", "午餐", "晚餐"])
            reasons.append("breakfast_egg->+早餐/午餐/晚餐")
        elif BREAKFAST_SOUP_RE.search(name) and role == CourseRole.SOUP:
            tags.update(["早餐", "午餐", "晚餐"])
            reasons.append("breakfast_light_soup->+早餐/午餐/晚餐")
        elif role == CourseRole.VEGETABLE and BREAKFAST_VEG_RE.search(name) and "辣" not in recipe.tags and "麻辣" not in recipe.tags:
            tags.update(["早餐", "午餐", "晚餐"])
            reasons.append("breakfast_light_veg->+早餐/午餐/晚餐")

    if role in {CourseRole.STAPLE, CourseRole.SOUP, CourseRole.MEAT_MAIN, CourseRole.SNACK} and LATE_NIGHT_RE.search(name):
        if not any(token in name for token in ("面包", "麦片", "燕麦", "酸奶", "牛奶")):
            tags.add("夜宵")
            reasons.append("late_night_match->+夜宵")

    ordered = [meal for meal in MEAL_ORDER if meal in tags]
    return ordered, reasons


def build() -> Path:
    settings = get_settings()
    catalog = RecipeCatalog.from_path(settings.recipe_data_path, settings.recipe_metadata_path)
    records: dict[str, dict] = {}
    counts: Counter[str] = Counter()
    for recipe in catalog.all():
        meals, reasons = classify_meal_types(recipe)
        records[recipe.id] = {
            "recipe_name": recipe.name,
            "meal_types": meals,
            "evidence": reasons,
        }
        if recipe.recommendable:
            for m in meals:
                counts[m] += 1
    out_path = settings.recipe_metadata_path.parent / "recipe_meal_types_v1.json"
    out_path.write_text(
        json.dumps(
            {
                "version": "meal-types-v1",
                "recipe_count": len(records),
                "recommendable_meal_counts": dict(counts),
                "recipes": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_path} ({len(records)} recipes), recommendable counts={dict(counts)}")
    return out_path


if __name__ == "__main__":
    build()
