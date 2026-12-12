"""Generate the independent 100-case NLU + RAG retrieval benchmark dataset."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.constraints import ConstraintEngine, allergen_matches, ingredient_matches
from app.dependencies import get_service
from app.food_identity import food_matches
from app.models import Recipe, UserProfile


def _has_ingredient(recipe: Recipe, target: str) -> bool:
    return any(
        food_matches(target, ing.name) or ingredient_matches(target, ing.name) or target in ing.name
        for ing in recipe.ingredients
    ) or (target in recipe.name)


def _is_safe(
    recipe: Recipe,
    engine: ConstraintEngine,
    *,
    allergens: list[str] | None = None,
    avoids: list[str] | None = None,
    diseases: list[str] | None = None,
) -> bool:
    profile = UserProfile(
        id="gt-eval",
        allergens=list(allergens or []),
        avoid_ingredients=list(avoids or []),
        diseases=list(diseases or []),
    )
    if not engine.safe_for_all(recipe, [profile]).safe:
        return False
    for alg in allergens or []:
        if any(allergen_matches(alg, ing.name) for ing in recipe.ingredients):
            return False
    for av in avoids or []:
        if av == "辣椒":
            if "辣" in recipe.tags or any(
                any(k in ing.name for k in ("辣椒", "干辣椒", "小米辣", "朝天椒", "泡椒", "花椒", "豆瓣酱", "辣酱"))
                for ing in recipe.ingredients
            ):
                return False
        elif any(ingredient_matches(av, ing.name) or av in ing.name for ing in recipe.ingredients):
            return False
    return True


def _match_cuisine(recipe: Recipe, cuisine_tags: set[str]) -> bool:
    return bool(set(recipe.tags) & cuisine_tags)


def _match_meal(recipe: Recipe, meal_type: str | None) -> bool:
    if not meal_type:
        return True
    return meal_type in (recipe.meal_types or [])


def _filter_gt(
    recipes: list[Recipe],
    engine: ConstraintEngine,
    *,
    exact_name: str | None = None,
    require_all_ingredients: list[str] | None = None,
    require_any_ingredients: list[str] | None = None,
    cuisine_tags: set[str] | None = None,
    methods: set[str] | None = None,
    forbidden_methods: set[str] | None = None,
    tags_any: set[str] | None = None,
    meal_type: str | None = None,
    allergens: list[str] | None = None,
    avoids: list[str] | None = None,
    diseases: list[str] | None = None,
) -> list[str]:
    matched: list[str] = []
    for r in recipes:
        if exact_name is not None:
            if r.name == exact_name:
                matched.append(r.id)
            continue
        if not _match_meal(r, meal_type):
            continue
        if cuisine_tags and not _match_cuisine(r, cuisine_tags):
            continue
        if methods and r.cooking_method not in methods:
            continue
        if forbidden_methods and r.cooking_method in forbidden_methods:
            continue
        if tags_any and not (set(r.tags) & tags_any):
            continue
        if require_all_ingredients and not all(_has_ingredient(r, ing) for ing in require_all_ingredients):
            continue
        if require_any_ingredients and not any(_has_ingredient(r, ing) for ing in require_any_ingredients):
            continue
        if not _is_safe(r, engine, allergens=allergens, avoids=avoids, diseases=diseases):
            continue
        matched.append(r.id)
    return matched


def build_benchmark() -> dict[str, Any]:
    service = get_service()
    catalog = service.catalog
    recs = catalog.recommendable()
    engine = ConstraintEngine()

    cases: list[dict[str, Any]] = []

    def add_case(
        case_id: str,
        category: str,
        message: str,
        relevant_ids: list[str],
        expected_nlu: dict[str, Any] | None = None,
        setup_messages: list[str] | None = None,
        nonexistent_dish_name: str | None = None,
    ) -> None:
        cases.append({
            "id": case_id,
            "category": category,
            "message": message,
            "setup_messages": setup_messages or [],
            "relevant_recipe_ids": relevant_ids,
            "expected_nlu": expected_nlu or {},
            "nonexistent_dish_name": nonexistent_dish_name,
        })

    # 1. 精确菜名检索 (15)
    exact_names = [
        ("recipe-0103", "菠菜粳米粥", "我想做一道菠菜粳米粥"),
        ("recipe-0205", "苹果红枣银耳羹", "推荐苹果红枣银耳羹"),
        ("recipe-0325", "蒜香蟹味菇蒸牛肉", "帮我找蒜香蟹味菇蒸牛肉"),
        ("recipe-0447", "蒜蓉粉丝龙利鱼", "今晚想吃蒜蓉粉丝龙利鱼"),
        ("recipe-0562", "藜蒿炒腊肉", "推荐藜蒿炒腊肉"),
        ("recipe-0680", "黄金凤尾虾（台式）", "想做黄金凤尾虾（台式）"),
        ("recipe-0807", "韭菜饺", "安排一道韭菜饺"),
        ("recipe-0917", "孜然牛肉粒", "我要吃孜然牛肉粒"),
        ("recipe-1026", "煎烤酱汁鱼排", "推荐煎烤酱汁鱼排"),
        ("recipe-1237", "黑蒜上汤苋菜", "帮我推荐黑蒜上汤苋菜"),
        ("recipe-1340", "番茄虾滑", "我想吃番茄虾滑"),
        ("recipe-1445", "糯米烧麦", "早餐想吃糯米烧麦"),
        ("recipe-1667", "上汤豆苗", "晚餐来一道上汤豆苗"),
        ("recipe-1891", "韭菜炒河虾", "帮我找韭菜炒河虾"),
        ("recipe-0004", "家常鲈鱼", "晚餐想吃家常鲈鱼"),
    ]
    for idx, (rid, name, query) in enumerate(exact_names, start=1):
        gt = _filter_gt(recs, engine, exact_name=name)
        assert rid in gt, f"Exact recipe missing: {rid} {name}"
        add_case(f"EX-{idx:02d}", "精确菜名检索", query, gt)

    # 2. 食材组合检索 (15)
    ingredient_specs = [
        ("鸡肉、香菇", ["鸡肉", "香菇"], "推荐必须包含鸡肉和香菇的晚餐", {"required_ingredients": ["鸡肉", "香菇"], "meal_type": "晚餐"}),
        ("牛肉、番茄", ["牛肉", "番茄"], "安排含牛肉和番茄的午餐", {"meal_type": "午餐"}),
        ("排骨、玉米", ["排骨", "玉米"], "想吃排骨和玉米一起做的菜", {}),
        ("豆腐、虾", ["豆腐", "虾"], "推荐有豆腐和虾的晚餐", {"meal_type": "晚餐"}),
        ("鸡蛋、番茄", ["鸡蛋", "番茄"], "推荐包含番茄和鸡蛋的家常菜", {}),
        ("鸡胸肉、西兰花", ["鸡胸肉", "西兰花"], "减脂餐想用鸡胸肉和西兰花", {"preferences": ["减脂"]}),
        ("鲈鱼、姜", ["鲈鱼", "姜"], "推荐含鲈鱼的清淡晚餐", {"meal_type": "晚餐", "preferences": ["清淡"]}),
        ("土豆、牛肉", ["土豆", "牛肉"], "安排包含土豆和牛肉的午餐", {"meal_type": "午餐"}),
        ("冬瓜、排骨", ["冬瓜", "排骨"], "推荐冬瓜和排骨做的汤或菜", {}),
        ("菠菜、鸡蛋", ["菠菜", "鸡蛋"], "推荐含菠菜和鸡蛋的早餐", {"meal_type": "早餐"}),
        ("南瓜、小米", ["南瓜", "小米"], "早餐想喝含南瓜和小米的粥", {"meal_type": "早餐"}),
        ("芹菜、牛肉", ["芹菜", "牛肉"], "想吃牛肉炒芹菜这类菜", {}),
        ("胡萝卜、鸡肉", ["胡萝卜", "鸡肉"], "推荐包含胡萝卜和鸡肉的菜", {}),
        ("豆腐、青菜", ["豆腐"], "推荐含豆腐的清淡素菜", {"preferences": ["清淡"]}),
        ("虾、西兰花", ["虾", "西兰花"], "晚餐推荐包含虾和西兰花的菜", {"meal_type": "晚餐"}),
    ]
    for idx, (_, ings, query, exp) in enumerate(ingredient_specs, start=1):
        gt = _filter_gt(recs, engine, require_all_ingredients=ings, meal_type=exp.get("meal_type"))
        if not gt:
            gt = _filter_gt(recs, engine, require_any_ingredients=ings, meal_type=exp.get("meal_type"))
        add_case(f"ING-{idx:02d}", "食材组合检索", query, gt, expected_nlu=exp)

    # 3. 菜系检索 (10)
    cuisine_specs = [
        ("推荐三道粤菜晚餐", {"粤菜"}, "晚餐", {"required_cuisines": ["粤菜"], "dish_count": 3, "meal_type": "晚餐"}),
        ("安排三道江浙菜午餐", {"江浙菜"}, "午餐", {"required_cuisines": ["江浙菜"], "dish_count": 3, "meal_type": "午餐"}),
        ("想吃三道川湘菜晚餐", {"川湘菜"}, "晚餐", {"required_cuisines": ["川湘菜"], "dish_count": 3, "meal_type": "晚餐"}),
        ("推荐两道东北菜晚餐", {"东北菜"}, "晚餐", {"required_cuisines": ["东北菜"], "dish_count": 2, "meal_type": "晚餐"}),
        ("推荐三道粤菜，清淡一点", {"粤菜"}, None, {"required_cuisines": ["粤菜"], "dish_count": 3, "preferences": ["清淡"]}),
        ("安排两道江浙菜早餐或清淡菜", {"江浙菜"}, None, {"required_cuisines": ["江浙菜"], "dish_count": 2}),
        ("想吃粤菜或者江浙菜晚餐", {"粤菜", "江浙菜"}, "晚餐", {"required_cuisines": ["粤菜", "江浙菜"], "meal_type": "晚餐"}),
        ("给我推荐三道东北菜午餐", {"东北菜"}, "午餐", {"required_cuisines": ["东北菜"], "dish_count": 3, "meal_type": "午餐"}),
        ("推荐三道川湘菜，少油一点", {"川湘菜"}, None, {"required_cuisines": ["川湘菜"], "dish_count": 3, "preferences": ["少油"]}),
        ("推荐两道广东菜晚餐", {"粤菜"}, "晚餐", {"required_cuisines": ["粤菜"], "dish_count": 2, "meal_type": "晚餐"}),
    ]
    for idx, (query, ctags, mtype, exp) in enumerate(cuisine_specs, start=1):
        gt = _filter_gt(recs, engine, cuisine_tags=ctags, meal_type=mtype)
        add_case(f"CUI-{idx:02d}", "菜系检索", query, gt, expected_nlu=exp)

    # 4. 烹饪方式 (10)
    method_specs = [
        ("我有蒸箱，推荐三道蒸菜晚餐", {"蒸"}, None, "晚餐", {"required_methods": ["蒸"], "dish_count": 3, "meal_type": "晚餐"}),
        ("没有烤箱，推荐三道家常晚餐", None, {"烤"}, "晚餐", {"forbidden_methods": ["烤"], "dish_count": 3, "meal_type": "晚餐"}),
        ("不要烤的菜，推荐三道午餐", None, {"烤"}, "午餐", {"forbidden_methods": ["烤"], "dish_count": 3, "meal_type": "午餐"}),
        ("推荐用电煮锅能做的三道菜", {"煮", "炖"}, {"烤", "炸", "炒", "煎"}, None, {"required_methods": ["煮"], "forbidden_methods": ["烤", "炸", "炒", "煎"], "dish_count": 3}),
        ("用蒸箱做两道清淡早餐", {"蒸"}, None, "早餐", {"required_methods": ["蒸"], "dish_count": 2, "meal_type": "早餐", "preferences": ["清淡"]}),
        ("不要油炸，推荐三道低脂晚餐", None, {"炸"}, "晚餐", {"forbidden_methods": ["炸"], "dish_count": 3, "meal_type": "晚餐"}),
        ("推荐蒸箱能做的粤菜晚餐", {"蒸"}, None, "晚餐", {"required_methods": ["蒸"], "required_cuisines": ["粤菜"], "meal_type": "晚餐"}),
        ("想吃清蒸鱼类的健康晚餐", {"蒸"}, None, "晚餐", {"meal_type": "晚餐"}),
        ("不要烤不要油炸，推荐三道菜", None, {"烤", "炸"}, None, {"forbidden_methods": ["烤", "炸"], "dish_count": 3}),
        ("蒸箱做三道江浙菜午餐", {"蒸"}, None, "午餐", {"required_methods": ["蒸"], "required_cuisines": ["江浙菜"], "dish_count": 3, "meal_type": "午餐"}),
    ]
    for idx, (query, req_m, forb_m, mtype, exp) in enumerate(method_specs, start=1):
        gt = _filter_gt(recs, engine, methods=req_m, forbidden_methods=forb_m, meal_type=mtype)
        add_case(f"MTH-{idx:02d}", "烹饪方式", query, gt, expected_nlu=exp)

    # 5. 健康约束 (15)
    health_specs = [
        ("我对虾过敏，推荐三道粤菜晚餐", ["虾"], [], [], {"粤菜"}, "晚餐", {"allergens": ["虾"], "required_cuisines": ["粤菜"], "dish_count": 3, "meal_type": "晚餐"}),
        ("我对花生过敏，推荐三道晚餐", ["花生"], [], [], None, "晚餐", {"allergens": ["花生"], "dish_count": 3, "meal_type": "晚餐"}),
        ("我对海鲜和花生过敏，有高血压，推荐三道晚餐", ["海鲜", "花生"], [], ["高血压"], None, "晚餐", {"allergens": ["海鲜", "花生"], "diseases": ["高血压"], "dish_count": 3, "meal_type": "晚餐"}),
        ("我有高血压，推荐三道低盐晚餐", [], [], ["高血压"], None, "晚餐", {"diseases": ["高血压"], "preferences": ["少盐"], "dish_count": 3, "meal_type": "晚餐", "explicit_sodium_control": True}),
        ("我有糖尿病，推荐三道低糖午餐", [], [], ["糖尿病"], None, "午餐", {"diseases": ["糖尿病"], "preferences": ["低糖"], "dish_count": 3, "meal_type": "午餐"}),
        ("我有痛风，推荐三道低嘌呤晚餐", [], [], ["痛风"], None, "晚餐", {"diseases": ["痛风"], "dish_count": 3, "meal_type": "晚餐"}),
        ("我对牛奶过敏，推荐两道早餐", ["牛奶"], [], [], None, "早餐", {"allergens": ["牛奶"], "dish_count": 2, "meal_type": "早餐"}),
        ("我对鸡蛋过敏，推荐三道午餐", ["鸡蛋"], [], [], None, "午餐", {"allergens": ["鸡蛋"], "dish_count": 3, "meal_type": "午餐"}),
        ("高尿酸血症患者，推荐三道清淡晚餐", [], [], ["高尿酸"], None, "晚餐", {"diseases": ["高尿酸"], "preferences": ["清淡"], "dish_count": 3, "meal_type": "晚餐"}),
        ("高血脂人群，推荐三道少油晚餐", [], [], ["高血脂"], None, "晚餐", {"diseases": ["高血脂"], "preferences": ["少油"], "dish_count": 3, "meal_type": "晚餐"}),
        ("对大豆过敏，不要辣，推荐三道晚餐", ["大豆"], ["辣椒"], [], None, "晚餐", {"allergens": ["大豆"], "avoid_ingredients": ["辣椒"], "dish_count": 3, "meal_type": "晚餐"}),
        ("有高血压且对虾过敏，每人钠不超过500毫克，推荐三道晚餐", ["虾"], [], ["高血压"], None, "晚餐", {"allergens": ["虾"], "diseases": ["高血压"], "dish_count": 3, "meal_type": "晚餐", "explicit_sodium_control": True}),
        ("我对坚果和芝麻过敏，推荐两道早餐", ["坚果", "芝麻"], [], [], None, "早餐", {"allergens": ["坚果", "芝麻"], "dish_count": 2, "meal_type": "早餐"}),
        ("血糖偏高，推荐三道清淡晚餐", [], [], ["高血糖"], None, "晚餐", {"diseases": ["高血糖"], "preferences": ["清淡"], "dish_count": 3, "meal_type": "晚餐"}),
        ("对鱼过敏，推荐三道家常午餐", ["鱼"], [], [], None, "午餐", {"allergens": ["鱼"], "dish_count": 3, "meal_type": "午餐"}),
    ]
    for idx, (query, algs, avs, dis, ctags, mtype, exp) in enumerate(health_specs, start=1):
        gt = _filter_gt(recs, engine, allergens=algs, avoids=avs, diseases=dis, cuisine_tags=ctags, meal_type=mtype)
        add_case(f"HLT-{idx:02d}", "健康约束", query, gt, expected_nlu=exp)

    # 6. 复杂多人条件 (10) — core Phase 2 scenarios!
    multi_specs = [
        (
            "今天我爸妈和我女朋友一起吃饭，我爸有高血压，我妈不能吃海鲜，我女朋友最近减肥，我什么都可以，给我们安排四菜一汤，最好半小时内做完。",
            [], ["海鲜"], ["高血压"], None,
            {
                "diner_count": 4,
                "dish_count": 5,
                "max_cooking_minutes": 30,
                "meal_template": "four_dishes_one_soup",
                "diseases": ["高血压"],
                "avoid_ingredients": ["海鲜"],
                "preferences": ["减脂"],
                "members": [
                    {"name": "父亲", "diseases": ["高血压"]},
                    {"name": "母亲", "avoid_ingredients": ["海鲜"]},
                    {"name": "女朋友", "preferences": ["减脂"]},
                    {"name": "本人"},
                ],
            },
            [],
        ),
        (
            "我妈血压有点高，做得淡一点，安排三道晚餐",
            [], [], ["高血压"], "晚餐",
            {
                "diseases": ["高血压"],
                "preferences": ["清淡", "少盐"],
                "dish_count": 3,
                "meal_type": "晚餐",
                "members": [{"name": "母亲", "diseases": ["高血压"], "preferences": ["清淡", "少盐"]}],
            },
            [],
        ),
        (
            "除了我爸，其他人都能吃辣，推荐三道晚餐",
            [], ["辣椒"], [], "晚餐",
            {
                "avoid_ingredients": ["辣椒"],
                "dish_count": 3,
                "meal_type": "晚餐",
                "members": [{"name": "父亲", "avoid_ingredients": ["辣椒"]}],
            },
            [],
        ),
        (
            "他不吃了，剩下我们三个",
            [], [], [], None,
            {
                "diner_count": 3,
                "needs_clarification": True,
            },
            ["今天我爸妈和我女朋友一起吃饭，我爸有高血压，我妈不能吃海鲜，我女朋友最近减肥，我什么都可以，给我们安排三道晚餐"],
        ),
        (
            "一家三口吃晚餐，我爸痛风，孩子对花生过敏，我吃清淡一点，安排三道菜",
            ["花生"], [], ["痛风"], "晚餐",
            {
                "diner_count": 3,
                "dish_count": 3,
                "meal_type": "晚餐",
                "allergens": ["花生"],
                "diseases": ["痛风"],
                "members": [
                    {"name": "父亲", "diseases": ["痛风"]},
                    {"name": "孩子", "allergens": ["花生"]},
                ],
            },
            [],
        ),
        (
            "我和我老婆还有我妈一起吃晚饭，我妈糖尿病，我老婆不吃香菜，推荐三道菜",
            [], ["香菜"], ["糖尿病"], "晚餐",
            {
                "diner_count": 3,
                "dish_count": 3,
                "meal_type": "晚餐",
                "diseases": ["糖尿病"],
                "avoid_ingredients": ["香菜"],
                "members": [
                    {"name": "母亲", "diseases": ["糖尿病"]},
                    {"name": "妻子", "avoid_ingredients": ["香菜"]},
                ],
            },
            [],
        ),
        (
            "四个人吃晚餐，爷爷高血压，奶奶牙口不好要软一点，小孩对虾过敏",
            ["虾"], [], ["高血压"], "晚餐",
            {
                "diner_count": 4,
                "meal_type": "晚餐",
                "allergens": ["虾"],
                "diseases": ["高血压"],
                "members": [
                    {"name": "爷爷", "diseases": ["高血压"]},
                    {"name": "孩子", "allergens": ["虾"]},
                ],
            },
            [],
        ),
        (
            "我和男朋友吃午饭，他对花生过敏，我最近在减脂，安排两道菜",
            ["花生"], [], [], "午餐",
            {
                "diner_count": 2,
                "dish_count": 2,
                "meal_type": "午餐",
                "allergens": ["花生"],
                "preferences": ["减脂"],
                "members": [
                    {"name": "男朋友", "allergens": ["花生"]},
                    {"name": "本人", "preferences": ["减脂"]},
                ],
            },
            [],
        ),
        (
            "一家四口，爸爸不能吃海鲜，妈妈血糖偏高，孩子不吃辣，推荐四道晚餐",
            [], ["海鲜", "辣椒"], ["高血糖"], "晚餐",
            {
                "diner_count": 4,
                "dish_count": 4,
                "meal_type": "晚餐",
                "diseases": ["高血糖"],
                "avoid_ingredients": ["海鲜", "辣椒"],
                "members": [
                    {"name": "父亲", "avoid_ingredients": ["海鲜"]},
                    {"name": "母亲", "diseases": ["高血糖"]},
                    {"name": "孩子", "avoid_ingredients": ["辣椒"]},
                ],
            },
            [],
        ),
        (
            "除了我妈，大家都喜欢吃香菜，安排三道晚餐",
            [], ["香菜"], [], "晚餐",
            {
                "avoid_ingredients": ["香菜"],
                "dish_count": 3,
                "meal_type": "晚餐",
                "members": [{"name": "母亲", "avoid_ingredients": ["香菜"]}],
            },
            [],
        ),
    ]
    for idx, (query, algs, avs, dis, mtype, exp, setup) in enumerate(multi_specs, start=1):
        gt = [] if exp.get("needs_clarification") else _filter_gt(recs, engine, allergens=algs, avoids=avs, diseases=dis, meal_type=mtype)
        add_case(f"MUL-{idx:02d}", "复杂多人条件", query, gt, expected_nlu=exp, setup_messages=setup)

    # 7. 否定与排除 (10)
    neg_specs = [
        (
            "鸡肉可以，鸡皮就算了，推荐三道晚餐",
            [], ["鸡皮"], [], "晚餐",
            {"avoid_ingredients": ["鸡皮"], "forbidden_avoids": ["鸡肉"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "不是不吃鱼，就是不喜欢刺多的，推荐三道晚餐",
            [], [], [], "晚餐",
            {"forbidden_avoids": ["鱼"], "preferences": ["少刺"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "我想吃点有味道的，但别太咸，推荐三道晚餐",
            [], [], [], "晚餐",
            {"preferences": ["重口味", "少盐"], "explicit_sodium_control": True, "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "我不是对花生过敏，是对虾过敏，推荐三道晚餐",
            ["虾"], [], [], "晚餐",
            {"allergens": ["虾"], "forbidden_allergens": ["花生"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "牛肉可以吃，肥肉就算了，安排三道午餐",
            [], ["肥肉"], [], "午餐",
            {"avoid_ingredients": ["肥肉"], "forbidden_avoids": ["牛肉"], "dish_count": 3, "meal_type": "午餐"},
        ),
        (
            "并非不吃辣，只是不要太油，推荐三道晚餐",
            [], [], [], "晚餐",
            {"forbidden_avoids": ["辣椒", "辣"], "preferences": ["少油"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "不吃香菜和葱，不要油炸，推荐三道晚餐",
            [], ["香菜", "葱"], [], "晚餐",
            {"avoid_ingredients": ["香菜", "葱"], "forbidden_methods": ["炸"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "我对螃蟹不过敏，但不能吃羊肉，推荐三道晚餐",
            [], ["羊肉"], [], "晚餐",
            {"avoid_ingredients": ["羊肉"], "forbidden_allergens": ["螃蟹"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "不要海鲜也不要内脏，推荐三道清淡晚餐",
            [], ["海鲜", "内脏"], [], "晚餐",
            {"avoid_ingredients": ["海鲜", "内脏"], "preferences": ["清淡"], "dish_count": 3, "meal_type": "晚餐"},
        ),
        (
            "我不是不吃豆腐，就是不想吃太甜的，安排三道晚餐",
            [], [], [], "晚餐",
            {"forbidden_avoids": ["豆腐"], "dish_count": 3, "meal_type": "晚餐"},
        ),
    ]
    for idx, (query, algs, avs, dis, mtype, exp) in enumerate(neg_specs, start=1):
        gt = _filter_gt(recs, engine, allergens=algs, avoids=avs, diseases=dis, meal_type=mtype)
        add_case(f"NEG-{idx:02d}", "否定与排除", query, gt, expected_nlu=exp)

    # 8. 模糊自然语言 (10)
    vague_specs = [
        (
            "最近在减脂，晚上别太有负担，推荐三道菜",
            {"清淡", "减脂"}, "晚餐",
            {"preferences": ["减脂", "少油"], "meal_type": "晚餐", "dish_count": 3},
            [],
        ),
        (
            "上一道挺好的，另外两个换掉",
            None, None,
            {"intent": "replace"},
            ["推荐三道粤菜晚餐"],
        ),
        (
            "晚上加班回来太累了，半小时内搞定两道清爽的菜",
            {"清淡"}, "晚餐",
            {"meal_type": "晚餐", "max_cooking_minutes": 30, "dish_count": 2, "preferences": ["清爽"]},
            [],
        ),
        (
            "最近胃不太舒服，想吃点暖胃养胃的晚餐",
            {"养胃", "清淡"}, "晚餐",
            {"meal_type": "晚餐", "preferences": ["暖胃", "养胃"]},
            [],
        ),
        (
            "周末在家健身，晚上来三道高蛋白低脂的菜",
            {"减脂"}, "晚餐",
            {"meal_type": "晚餐", "dish_count": 3, "preferences": ["高蛋白", "少油"]},
            [],
        ),
        (
            "明天早上想吃点清淡好消化的早餐，两道就行",
            {"清淡", "养胃"}, "早餐",
            {"meal_type": "早餐", "dish_count": 2, "preferences": ["清淡"]},
            [],
        ),
        (
            "晚上想吃点下饭但别太咸的家常菜，三道",
            None, "晚餐",
            {"meal_type": "晚餐", "dish_count": 3, "preferences": ["少盐", "家常"], "explicit_sodium_control": True},
            [],
        ),
        (
            "最近在控糖瘦身，中午安排两道清爽的",
            {"清淡", "减脂"}, "午餐",
            {"meal_type": "午餐", "dish_count": 2, "preferences": ["低糖", "减脂", "清爽"]},
            [],
        ),
        (
            "老人最近胃口不好，晚上做三道软烂好消化的",
            {"老人", "清淡"}, "晚餐",
            {"meal_type": "晚餐", "dish_count": 3},
            [],
        ),
        (
            "下午茶来两道不甜不腻的",
            None, "下午茶",
            {"meal_type": "下午茶", "dish_count": 2},
            [],
        ),
    ]
    for idx, (query, tags_any, mtype, exp, setup) in enumerate(vague_specs, start=1):
        gt = [] if setup else _filter_gt(recs, engine, tags_any=tags_any, meal_type=mtype)
        add_case(f"VAG-{idx:02d}", "模糊自然语言", query, gt, expected_nlu=exp, setup_messages=setup)

    # 9. 不存在的菜谱 (5)
    nonexistent_specs = [
        ("宇宙无敌量子炖火星土豆", "只推荐宇宙无敌量子炖火星土豆，不允许替代"),
        ("秘制恐龙蛋炒流星", "只推荐秘制恐龙蛋炒流星，不要替代"),
        ("黄金霸王龙汤", "指定黄金霸王龙汤，不能替换"),
        ("月球陨石烤松露", "只吃月球陨石烤松露，不允许替换"),
        ("赛博朋克液氮臭豆腐", "只推荐赛博朋克液氮臭豆腐，不接受替代"),
    ]
    for idx, (dish_name, query) in enumerate(nonexistent_specs, start=1):
        assert not catalog.find_by_name(dish_name), f"Unexpectedly found {dish_name}"
        add_case(
            f"NON-{idx:02d}",
            "不存在的菜谱",
            query,
            [],
            expected_nlu={"needs_clarification": True},
            nonexistent_dish_name=dish_name,
        )

    assert len(cases) == 100, f"Expected 100 benchmark cases, got {len(cases)}"
    out = {
        "version": "1.0.0",
        "description": "Independent 100-case NLU + RAG retrieval benchmark grounded directly on recipes.csv + ConstraintEngine.",
        "total_cases": len(cases),
        "category_counts": {
            cat: sum(1 for c in cases if c["category"] == cat)
            for cat in dict.fromkeys(c["category"] for c in cases)
        },
        "cases": cases,
    }
    return out


def main() -> int:
    data = build_benchmark()
    out_path = ROOT / "data" / "eval_benchmark_100.json"
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {data['total_cases']} cases to {out_path}")
    print(json.dumps(data["category_counts"], ensure_ascii=False, indent=2))
    empty_non_clarify = [
        c["id"]
        for c in data["cases"]
        if c["category"] != "不存在的菜谱"
        and not c["setup_messages"]
        and not c["relevant_recipe_ids"]
    ]
    print("Non-setup cases with empty ground truth:", empty_non_clarify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
