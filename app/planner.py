from __future__ import annotations

import random
import re
from collections import Counter
from unicodedata import normalize

from app.food_identity import food_matches as ingredient_matches, food_identity as normalize_term, available_food_matches
from app.models import CourseRole, Cuisine, Nutrition, NutritionSummary, Recipe, TableBalance, TaskConstraints, UserProfile
from app.nutrition import NutritionCalculator
from app.intent import CUISINE_ALIASES, CUISINE_LABELS
from app.sodium import SodiumBudget, complete_demo_macros


def menu_name_key(name: str) -> str:
    return "".join(normalize("NFKC", name).split())


def fits_menu_overlap(recipes: list[Recipe], previous_menu_names: frozenset[str]) -> bool:
    return not previous_menu_names or sum(menu_name_key(r.name) in previous_menu_names for r in recipes) <= 1


class MealPlanner:
    FLAVOR_ALIASES = {
        "重口味": ("辣", "咸", "麻", "咸香", "蒜香", "豉香", "浓香"),
        "偏辣": ("辣",), "辣味": ("辣",), "辛辣": ("辣",),
        "酸辣": ("酸", "辣"), "酸甜": ("酸", "甜"),
        "偏咸": ("咸",), "偏甜": ("甜",), "甜食": ("甜",),
        "偏酸": ("酸",), "酸味": ("酸",), "清淡": ("清淡",),
    }
    MEAT_TOKENS = (
        "鸡", "鸭", "鹅", "猪", "牛", "羊", "鱼", "虾", "蟹", "肉", "蛋", "排骨",
        "带子", "鲍鱼", "花蛤", "鱿鱼", "章鱼", "贝", "牡蛎", "海螺", "响螺",
    )
    STAPLE_TOKENS = ("饭", "粥", "面", "粉", "饼", "馒头", "包子", "馄饨", "饺子", "米线")
    VEGETABLE_TOKENS = ("菜", "瓜", "笋", "菌", "菇", "豆腐", "茄", "萝卜", "番茄", "西红柿")
    DESSERT_NAME_TOKENS = (
        "蛋糕", "布丁", "甜品", "甜点", "冰淇淋", "慕斯", "果冻", "奶冻", "双皮奶",
        "曲奇", "饼干", "糖水", "甜汤", "马卡龙", "泡芙", "雪媚娘", "月饼",
        "冰皮", "豆沙", "糯米糍", "麻薯", "青团",
    )
    SWEET_SAUCE_TOKENS = ("蓝莓酱", "蓝莓果酱", "草莓酱", "草莓果酱", "菠萝酱", "果酱", "焦糖酱", "巧克力酱")
    SEASONINGS = {"水", "清水", "盐", "糖", "白糖", "油", "食用油", "生抽", "老抽", "酱油", "料酒", "蚝油", "葱", "姜", "蒜", "葱花", "姜片", "蒜末", "胡椒粉", "鸡精", "鸡粉"}
    METHOD_MINUTES = {"凉拌": 10, "拌": 10, "蒸": 25, "炒": 20, "煎": 25, "烤": 40, "焖": 45, "炖": 75, "煮": 30, "烧": 40, "炸": 35}
    PANTRY_EXEMPTIONS = {"水", "清水", "盐", "食用油", "油"}
    WHOLE_GRAIN_TOKENS = ("燕麦", "荞麦", "藜麦", "糙米", "小米", "玉米", "杂粮", "全麦", "薏仁")
    SWEET_STAPLE_TOKENS = (
        "红枣", "桂圆", "蜜", "糖", "甜", "果酱", "巧克力", "月饼",
        "冰皮", "豆沙", "糯米糍", "麻薯", "青团",
    )

    def __init__(
        self,
        mode: str = "optimized",
        beam_width: int = 8,
        calories_weight: float = 1.0,
        sodium_weight: float = 1.5,
        sodium_budget_multiplier: float = 1.0,
        sodium_hypertension_multiplier: float = 1.2,
    ):
        self.mode = mode
        self.beam_width = max(4, min(beam_width, 128))
        self.calories_weight = calories_weight
        self.sodium_weight = sodium_weight
        self.sodium_budget_multiplier = sodium_budget_multiplier
        self.sodium_hypertension_multiplier = sodium_hypertension_multiplier

    def sodium_budget(self, profiles, task, allocations=None):
        return SodiumBudget(profiles, task, allocations, self.sodium_budget_multiplier,
                            self.sodium_hypertension_multiplier)

    @classmethod
    def role(cls, recipe: Recipe) -> str:
        from app.classification import RULE_VERSION, classify
        if recipe.classification_version == RULE_VERSION and recipe.course_role:
            return recipe.course_role.value
        return classify(recipe)["course_role"]

    @classmethod
    def estimated_minutes(cls, recipe: Recipe) -> int:
        values: list[int] = []
        for number, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(分钟|小时)", " ".join(recipe.steps)):
            value = float(number) * (60 if unit == "小时" else 1)
            if 0 < value <= 360:
                values.append(round(value))
        if values:
            return max(5, min(sum(values) + 10, 360))
        method = recipe.cooking_method or ""
        for token, minutes in cls.METHOD_MINUTES.items():
            if token in method or token in recipe.name:
                return minutes
        return 30

    DIVERSITY_FAMILIES = {
        "鸡蛋": "蛋类", "土鸡蛋": "蛋类", "柴鸡蛋": "蛋类", "鹌鹑蛋": "蛋类",
        "鸭蛋": "蛋类", "鹅蛋": "蛋类", "皮蛋": "蛋类", "咸蛋": "蛋类",
        "鸡蛋清": "蛋类", "鸡蛋黄": "蛋类", "蛋清": "蛋类", "蛋黄": "蛋类",
        "鸡肉": "鸡肉", "鸡胸肉": "鸡肉", "鸡腿": "鸡肉", "鸡翅": "鸡肉",
        "乌鸡": "鸡肉", "三黄鸡": "鸡肉", "鸡胗": "鸡肉", "鸡爪": "鸡肉",
        "猪肉": "猪肉", "五花肉": "猪肉", "排骨": "猪肉", "猪蹄": "猪肉",
        "猪肝": "猪肉", "瘦肉": "猪肉", "肉末": "猪肉", "肉丝": "猪肉",
        "培根": "猪肉", "火腿": "猪肉", "腊肉": "猪肉",
        "牛肉": "牛肉", "牛腩": "牛肉", "肥牛": "牛肉", "牛排": "牛肉", "牛筋": "牛肉",
        "豆腐": "豆制品", "嫩豆腐": "豆制品", "老豆腐": "豆制品", "内酯豆腐": "豆制品",
        "千页豆腐": "豆制品", "豆皮": "豆制品", "腐竹": "豆制品",
    }

    @classmethod
    def _main_ingredients(cls, recipe: Recipe) -> set[str]:
        result = set()
        for ingredient in recipe.ingredients:
            name = ingredient.name.strip()
            if name and name not in cls.SEASONINGS and not any(item in name for item in cls.SEASONINGS if len(item) > 1):
                result.add(name)
        return result

    @classmethod
    def _diversity_ingredients(cls, recipe: Recipe) -> set[str]:
        result = set()
        for ingredient in recipe.ingredients:
            name = ingredient.name.strip()
            if not name or name in cls.SEASONINGS or any(item in name for item in cls.SEASONINGS if len(item) > 1):
                continue
            normalized = normalize_term(name)
            result.add(cls.DIVERSITY_FAMILIES.get(name) or cls.DIVERSITY_FAMILIES.get(normalized) or normalized)
            if len(result) >= 3:
                break
        return result

    @staticmethod
    def _target_roles(dish_count: int, task: TaskConstraints | None = None) -> Counter[str]:
        task = task or TaskConstraints()
        if task.meal_type == "早餐" and task.meal_template not in {"dishes_one_soup", "four_dishes_one_soup", "banquet"}:
            if dish_count == 1:
                return Counter({CourseRole.STAPLE.value: 1})
            if dish_count == 2:
                targets = Counter({CourseRole.STAPLE.value: 1, CourseRole.BEVERAGE.value: 1})
            elif dish_count == 3:
                targets = Counter({CourseRole.STAPLE.value: 1, CourseRole.MEAT_MAIN.value: 1, CourseRole.BEVERAGE.value: 1})
            else:
                soup = 1
                staple = 1
                remaining = dish_count - soup - staple
                meat = max(1, round(remaining * 0.45))
                targets = Counter({CourseRole.MEAT_MAIN.value: meat, CourseRole.VEGETABLE.value: remaining - meat, CourseRole.SOUP.value: soup, CourseRole.STAPLE.value: staple})
        elif dish_count == 1:
            return Counter({CourseRole.STAPLE.value: 1})
        elif dish_count == 2:
            return Counter({CourseRole.MEAT_MAIN.value: 1, CourseRole.VEGETABLE.value: 1})
        elif task.meal_template in {"dishes_one_soup", "four_dishes_one_soup"}:
            soup = 1
            remaining = dish_count - soup
            meat = max(1, round(remaining * 0.45))
            return Counter({
                CourseRole.MEAT_MAIN.value: meat,
                CourseRole.VEGETABLE.value: remaining - meat,
                CourseRole.SOUP.value: soup,
            })
        elif dish_count == 3:
            targets = Counter({CourseRole.MEAT_MAIN.value: 1, CourseRole.VEGETABLE.value: 1, CourseRole.STAPLE.value: 1})
        else:
            soup = 1
            staple = 1
            remaining = dish_count - soup - staple
            meat = max(1, round(remaining * 0.45))
            targets = Counter({CourseRole.MEAT_MAIN.value: meat, CourseRole.VEGETABLE.value: remaining - meat, CourseRole.SOUP.value: soup, CourseRole.STAPLE.value: staple})
        forbidden = {r.value for r in task.forbidden_roles} | {
            r.value for r, m in task.max_role_counts.items() if m <= 0
        }
        removed = sum(targets.pop(role, 0) for role in forbidden if role in targets)
        if removed:
            fallbacks = (
                (CourseRole.SOUP.value, CourseRole.MEAT_MAIN.value, CourseRole.VEGETABLE.value)
                if task.meal_type == "早餐"
                else (CourseRole.VEGETABLE.value, CourseRole.MEAT_MAIN.value, CourseRole.SOUP.value)
            )
            for fallback in fallbacks:
                if fallback not in forbidden:
                    targets[fallback] += removed
                    break
        return targets

    def _matches_flavor_preference(self, recipe: Recipe, preference: str) -> bool:
        tags = [tag.lower() for tag in recipe.tags]
        if preference == "清淡":
            conflicts = ("辣", "麻", "咸菜", "香辣", "重口")
            return "清淡" in tags and not any(
                conflict in tag for conflict in conflicts for tag in tags
            )
        if preference == "重口味":
            strong_terms = ("辣", "麻辣", "咸香", "蒜香", "豉香", "浓香")
            has_strong_flavor = any(term in tag for term in strong_terms for tag in tags)
            is_savory_not_light = "咸" in tags and "清淡" not in tags
            return has_strong_flavor or is_savory_not_light
        terms = self.FLAVOR_ALIASES.get(preference, ())
        return any(term.lower() in tag for term in terms for tag in tags)

    def _preference_score(self, recipe: Recipe, profiles: list[UserProfile]) -> float:
        text = " ".join([recipe.name, *recipe.tags, *(item.name for item in recipe.ingredients)]).lower()

        def matches(preference: str) -> bool:
            if recipe.nutrition_evidence is not None and preference in {'高蛋白','低脂','减脂'}:
                return False  # Numeric preferences use allocated nutrient records.
            if preference in self.FLAVOR_ALIASES:
                return self._matches_flavor_preference(recipe, preference)
            return preference.lower() in text

        tags = {t.removeprefix("菜系:").strip() for t in recipe.tags}
        return (sum(4.0 for profile in profiles if any(matches(item) for item in profile.preferences))
                + sum(12.0 for profile in profiles if any(tags & CUISINE_LABELS.get(item, set())
                                                          for item in profile.preferences)))

    @classmethod
    def _health_score(cls, recipe: Recipe, profiles: list[UserProfile]) -> float:
        """Adjust clinical/physiological nutrition quality signals (sugar, heavy fats, elderly spice)."""
        text = " ".join([recipe.name, *recipe.tags, *(item.name for item in recipe.ingredients)])
        score = 0.0
        has_glucose = any({"高血糖", "糖尿病"}.intersection(profile.diseases) for profile in profiles)
        has_bp = any("高血压" in profile.diseases for profile in profiles)
        is_elderly = any((profile.age is not None and profile.age >= 65) or "老人" in profile.special_populations or {"软烂", "清淡"} & set(profile.preferences) for profile in profiles)
        if has_glucose:
            if cls.role(recipe) == CourseRole.STAPLE.value and any(token in text for token in cls.WHOLE_GRAIN_TOKENS):
                score += 8.0
            if any(token in text for token in cls.SWEET_STAPLE_TOKENS):
                score -= 10.0
        if has_glucose or has_bp:
            if any(token in text for token in ("奶油", "淡奶油", "黄油", "奶油奶酪", "炼乳", "肥肉", "五花肉")):
                score -= 16.0
        if is_elderly:
            if any(token in text for token in ("辣", "麻辣", "香辣", "辣子鸡", "花椒", "小米辣", "干辣椒")):
                score -= 16.0
        return score

    def _matches_requested_flavor(self, recipe: Recipe, profiles: list[UserProfile]) -> bool:
        return any(
            self._matches_flavor_preference(recipe, preference)
            for profile in profiles
            for preference in profile.preferences
            if preference in self.FLAVOR_ALIASES
        )

    def _choose_legacy(self, candidates: list[Recipe], profiles: list[UserProfile], dish_count: int, confirmed: list[Recipe], max_cooking_minutes: int | None = None, prefer_shared_ingredients: bool = False, sodium_budget: SodiumBudget | None = None, previous_menu_names: frozenset[str] = frozenset()) -> list[Recipe]:
        selected: list[Recipe] = []
        seen: set[str] = set()
        for recipe in confirmed:
            if recipe.id not in seen:
                selected.append(recipe)
                seen.add(recipe.id)
        method_counts = Counter(item.cooking_method or "未知" for item in selected)
        temperature_counts = Counter(item.temperature or "热" for item in selected)
        tag_counts = Counter(tag for item in selected for tag in item.tags)
        role_counts = Counter(self.role(item) for item in selected)
        ingredient_counts = Counter(ingredient for item in selected for ingredient in self._main_ingredients(item))
        targets = self._target_roles(dish_count)
        calculator = NutritionCalculator()
        nutrition_summaries = {recipe.id: calculator.planning(recipe) for recipe in candidates}
        preferences = {item for profile in profiles for item in profile.preferences}
        wants_low_oil = bool(preferences & {"少油", "减脂"})
        wants_light = "清淡" in preferences

        while len(selected) < dish_count:
            available = [item for item in candidates if item.id not in seen
                         and fits_menu_overlap([*selected, item], previous_menu_names)]
            if max_cooking_minutes:
                available = [item for item in available if self.estimated_minutes(item) <= max_cooking_minutes]
            if not available:
                break

            # Explicit flavor requests should affect the actual dishes, not only
            # the explanation chip. Prefer a flavor-matching recipe for the next
            # still-missing menu role (meat / vegetable / soup) when one exists.
            flavor_matches = [item for item in available if self._matches_requested_flavor(item, profiles)]
            if flavor_matches:
                available = flavor_matches

            if wants_low_oil:
                lean_matches = []
                for item in available:
                    summary = nutrition_summaries[item.id]
                    servings = max(1, calculator.estimated_servings(item))
                    fat_per_serving = (summary.fat_g or 0) / servings
                    fried = "炸" in (item.cooking_method or "") or "炸" in item.name
                    if summary.fat_g is not None and calculator.field_usable(summary,'fat_g') and fat_per_serving <= 12 and not fried:
                        lean_matches.append(item)
                if lean_matches:
                    available = lean_matches

            role_matches = [
                item for item in available
                if targets[self.role(item)] - role_counts[self.role(item)] > 0
            ]
            if role_matches:
                available = role_matches

            def score(recipe: Recipe) -> float:
                method = recipe.cooking_method or "未知"
                temperature = recipe.temperature or "热"
                role = self.role(recipe)
                value = self._preference_score(recipe, profiles)
                value += 1.4 if method_counts[method] == 0 else -0.25 * method_counts[method]
                value += 0.8 if temperature_counts[temperature] == 0 else 0
                value += sum(0.25 for tag in recipe.tags if tag_counts[tag] == 0)
                value += 3.5 if targets[role] - role_counts[role] > 0 else -1.5
                if role == CourseRole.VEGETABLE.value and any(token in recipe.name for token in self.VEGETABLE_TOKENS):
                    value += 0.6
                if prefer_shared_ingredients and ingredient_counts:
                    overlap = sum(1 for item in self._main_ingredients(recipe) if ingredient_counts[item])
                    value += min(overlap, 2) * 1.1
                if recipe.nutrition.protein_g is not None:
                    value += min(recipe.nutrition.protein_g / 20, 1)
                summary = nutrition_summaries[recipe.id]
                value += summary.coverage * 1.25
                if sodium_budget:
                    value -= sum(sodium_budget.excess(sodium_budget.totals([*selected, recipe]))) * max(8, self.sodium_weight * 2)
                if wants_low_oil and nutrition_summaries[recipe.id].fat_g is not None:
                    servings = max(1, calculator.estimated_servings(recipe))
                    fat_per_serving = (summary.fat_g or 0) / servings
                    value += 4.0 if fat_per_serving <= 12 else -min(14.0, (fat_per_serving - 12) * 0.7)
                    if "炸" in (recipe.cooking_method or "") or "炸" in recipe.name:
                        value -= 8.0
                if wants_light and any(
                    token in " ".join([recipe.name, *recipe.tags])
                    for token in ("麻辣", "香辣", "重口", "咸菜")
                ):
                    value -= 8.0
                return value

            ranked = sorted(available, key=score, reverse=True)
            chosen = random.choice(ranked[:min(3, len(ranked))])
            selected.append(chosen)
            seen.add(chosen.id)
            method_counts[chosen.cooking_method or "未知"] += 1
            temperature_counts[chosen.temperature or "热"] += 1
            tag_counts.update(chosen.tags)
            role_counts[self.role(chosen)] += 1
            ingredient_counts.update(self._main_ingredients(chosen))
        return selected[:dish_count]

    @classmethod
    def is_staple_type(cls, recipe: Recipe, staple_type: str) -> bool:
        if cls.role(recipe) != CourseRole.STAPLE.value:
            return False
        # A specific finished dish cannot be satisfied by any noodle subtype.
        if staple_type == '拌面':
            return '拌面' in recipe.name
        if recipe.staple_type:
            return staple_type == recipe.staple_type
        text = recipe.name + " " + " ".join(item.name for item in recipe.ingredients)
        if staple_type == "面":
            return any(token in text for token in ("面条", "挂面", "意面", "拉面", "拌面", "汤面", "焖面", "炒面", "冷面"))
        return staple_type in text

    @staticmethod
    def recipe_cuisines(recipe: Recipe) -> list[Cuisine]:
        labels = (normalize("NFKC", tag).strip().removeprefix("菜系:").strip() for tag in recipe.tags)
        return list(dict.fromkeys(CUISINE_ALIASES[label] for label in labels if label in CUISINE_ALIASES))

    @classmethod
    def matches_cuisine(cls, recipe: Recipe, task: TaskConstraints) -> bool:
        return not task.required_cuisines or any(label in task.required_cuisines for label in cls.recipe_cuisines(recipe))

    @classmethod
    def recipe_allowed(cls, recipe: Recipe, task: TaskConstraints) -> bool:
        if not cls.matches_cuisine(recipe, task):
            return False
        if (task.required_roles or task.required_role_counts or task.required_staple_types) and not recipe.role_evidence_sufficient:
            return False
        if any(ingredient_matches(v, i.name) for v in task.unavailable_ingredients for i in recipe.ingredients):
            return False
        if task.max_sodium_per_person_mg is not None or task.max_sodium_total_mg is not None:
            cured_terms = ("咸肉", "腊肉", "咸鱼", "榨菜", "咸菜", "酱菜", "火腿", "香肠", "培根", "午餐肉")
            requested = {normalize_term(v) for v in task.required_ingredients}
            if any(term in i.name and normalize_term(i.name) not in requested for term in cured_terms for i in recipe.ingredients):
                return False
        role = cls.role(recipe)
        if role in {r.value for r in task.forbidden_roles}:
            return False
        text = " ".join([recipe.name, recipe.cooking_method or "", *recipe.steps])
        if any(term in text for term in task.forbidden_methods):
            return False
        expected_meal = "下午茶" if task.meal_type == "加餐" else task.meal_type
        if expected_meal and expected_meal not in recipe.meal_types:
            return False
        if task.meal_type == "早餐":
            optional_course_roles = {
                CourseRole.DESSERT.value,
                CourseRole.SNACK.value,
            }
        elif task.meal_type in {"下午茶", "加餐"}:
            optional_course_roles = set()
        else:
            optional_course_roles = {
                CourseRole.DESSERT.value,
                CourseRole.SNACK.value,
                CourseRole.BEVERAGE.value,
            }
        explicitly_requested_roles = {item.value for item in task.required_roles}
        if role in optional_course_roles and role not in explicitly_requested_roles:
            return False
        if not task.only_use_available:
            return True
        allowed = [normalize_term(item) for item in task.available_ingredients]
        for ingredient in recipe.ingredients:
            normalized = normalize_term(ingredient.name)
            if normalized in cls.PANTRY_EXEMPTIONS:
                continue
            if not any(available_food_matches(item, normalized) for item in allowed):
                return False
        return True

    @staticmethod
    def main_option_matches(option: str, recipe: Recipe) -> bool:
        option = normalize_term(option)
        for ingredient in recipe.ingredients:
            raw = ingredient.name
            normalized = normalize_term(raw)
            if option == "鱼":
                if "鱼" in raw and not any(token in raw for token in ("鱼露", "蒸鱼豉油", "鱼酱")):
                    return True
            elif option in normalized or normalized == option:
                return True
        return False

    @classmethod
    def menu_hard_failures(cls, recipes: list[Recipe], task: TaskConstraints) -> list[str]:
        failures: list[str] = []
        roles = Counter(cls.role(item) for item in recipes)
        if any(not cls.matches_cuisine(item, task) for item in recipes):
            failures.append("存在不属于指定菜系的菜品")
        if any(not cls.recipe_allowed(item, task) for item in recipes):
            failures.append("存在违反限定食材、餐次、禁用菜型或烹调方式的菜品")
        for ingredient in task.required_ingredients:
            if not any(ingredient_matches(ingredient, item.name) for recipe in recipes for item in recipe.ingredients):
                failures.append(f"缺少指定食材{ingredient}")
        if task.required_methods and not any(
            term in " ".join([item.name, item.cooking_method or "", *item.steps])
            for item in recipes for term in task.required_methods
        ):
            failures.append("缺少指定烹调方式" + "或".join(task.required_methods))
        if task.dish_count is not None and len(recipes) != task.dish_count:
            failures.append(f"菜数应为{task.dish_count}道")
        if task.max_cooking_minutes is not None and any(cls.estimated_minutes(item) > task.max_cooking_minutes for item in recipes):
            failures.append(f"存在超过{task.max_cooking_minutes}分钟的菜品")
        for role in task.required_roles:
            if roles[role.value] < 1:
                failures.append(f"缺少{role.value}")
        for role, count in task.required_role_counts.items():
            if roles[role.value] < count:
                failures.append(f"{role.value}应至少有{count}道")
        for role, count in task.max_role_counts.items():
            if roles[role.value] > count:
                failures.append(f'{role.value}应至多有{count}道')
        if CourseRole.STAPLE in task.max_role_counts:
            from app.menu_structure import menu_structure
            structure = menu_structure(recipes)
            if len(structure['substantial_staple_ids']) > task.max_role_counts[CourseRole.STAPLE]:
                failures.append(f'实质主食应至多有{task.max_role_counts[CourseRole.STAPLE]}道')
            elif len(structure['substantial_staple_ids']) + len(structure['uncertain_staple_ids']) > task.max_role_counts[CourseRole.STAPLE]:
                failures.append('含淀粉类菜品用量不足，实质主食上限尚未核验')
        for staple_type in task.required_staple_types:
            if not any(cls.is_staple_type(item, staple_type) for item in recipes):
                failures.append(f"缺少{staple_type}类主食")
        if task.main_course_options:
            mains = [item for item in recipes if cls.role(item) == CourseRole.MEAT_MAIN.value]
            if not any(cls.main_option_matches(option, recipe) for recipe in mains for option in task.main_course_options):
                failures.append("主菜未命中" + "或".join(task.main_course_options))
        if task.meal_template == "four_dishes_one_soup":
            if len(recipes) != 5 or roles[CourseRole.SOUP.value] != 1:
                failures.append("未形成四菜一汤")
            if roles[CourseRole.MEAT_MAIN.value] < 1 or roles[CourseRole.VEGETABLE.value] < 2:
                failures.append("四菜一汤缺少一荤两素")
        if task.meal_template == "dishes_one_soup" and roles[CourseRole.SOUP.value] != 1:
            failures.append("未形成一汤搭配")
        if task.meal_template == "banquet":
            requirements = {
                CourseRole.MEAT_MAIN.value: 2,
                CourseRole.VEGETABLE.value: 2,
                CourseRole.COLD_DISH.value: 1,
                CourseRole.SOUP.value: 1,
                CourseRole.STAPLE.value: 1,
            }
            for role, count in requirements.items():
                if roles[role] < count:
                    failures.append(f"宴请菜单{role}不足{count}道")
        if task.texture_preferences:
            text = " ".join(item.name + " ".join(item.steps) for item in recipes)
            if not any(token in text for token in ("炖", "煮", "蒸", "羹", "粥", "软")):
                failures.append("缺少软烂菜品")
        if task.complexity == "简单" and any(cls.estimated_minutes(item) > 45 for item in recipes):
            failures.append("存在复杂或耗时菜品")
        return failures

    def _combo_score(
        self,
        recipes: tuple[Recipe, ...],
        profiles: list[UserProfile],
        task: TaskConstraints,
        prefer_shared_ingredients: bool,
        meal_type: str | None,
        nutrition_summaries: dict[str, NutritionSummary],
        exposure_counts: dict[str, int] | None = None,
    ) -> float:
        score = sum(
            self._preference_score(item, profiles) + self._health_score(item, profiles)
            for item in recipes
        )
        score -= sum(min((exposure_counts or {}).get(r.id, 0), 5) * 3.5 for r in recipes)
        roles = Counter(self.role(item) for item in recipes)
        targets = self._target_roles(len(recipes), task)
        score += sum(min(roles[role], count) * 8.0 for role, count in targets.items())
        score -= sum(
            max(0, roles[role] - max(1, targets.get(role, 0))) * 8.0
            for role in (
                CourseRole.MEAT_MAIN.value,
                CourseRole.VEGETABLE.value,
                CourseRole.STAPLE.value,
                CourseRole.SOUP.value,
                CourseRole.DESSERT.value,
                CourseRole.BEVERAGE.value,
            )
        )
        score += len({item.cooking_method for item in recipes if item.cooking_method}) * 0.5
        score += len({item.temperature for item in recipes if item.temperature}) * 0.3
        # Discourage repeating the same main food across several slots while
        # keeping ingredient reuse available when it was explicitly preferred.
        if not prefer_shared_ingredients:
            requested_items = {
                self.DIVERSITY_FAMILIES.get(normalize_term(v), normalize_term(v))
                for v in task.required_ingredients
            }
            diverse_counts = Counter(v for recipe in recipes for v in self._diversity_ingredients(recipe))
            for key, count in diverse_counts.items():
                if count > 1 and key not in requested_items:
                    penalty = 20.0 if key == "蛋类" else 14.0
                    score -= (count - 1) * penalty
        if prefer_shared_ingredients:
            ingredients = Counter(value for item in recipes for value in self._main_ingredients(item))
            score += sum(min(count - 1, 2) for count in ingredients.values() if count > 1) * 12.0
        if task.texture_preferences and any(
            token in (item.name + "".join(item.steps))
            for item in recipes for token in ("炖", "煮", "蒸", "羹", "粥", "软")
        ):
            score += 5
        if task.complexity == "简单":
            score -= sum(max(0, self.estimated_minutes(item) - 30) / 5 for item in recipes)

        for profile in profiles:
            factor = self._portion_factor(profile)
            # Reuse the precomputed dish records inside the combinatorial loop.
            # Runtime per-person output performs the same arithmetic and adds
            # the larger provenance ledger only for the selected final menu.
            versioned=any(r.nutrition_evidence is not None for r in recipes)
            fields={}
            for field in Nutrition.model_fields:
                values=[getattr(nutrition_summaries[r.id],field)/NutritionCalculator.estimated_servings(r) for r in recipes if getattr(nutrition_summaries[r.id],field) is not None]
                required=versioned
                fields[field]=sum(values)*factor if values and (not required or len(values)==len(recipes)) else None
            actual=NutritionSummary(**fields,coverage=sum(nutrition_summaries[r.id].coverage for r in recipes)/max(1,len(recipes)),
                data_version='nutrition-evidence-v1' if versioned else None,
                field_coverage={f:sum(nutrition_summaries[r.id].field_coverage.get(f,0) for r in recipes)/max(1,len(recipes)) for f in Nutrition.model_fields},
                clinical_eligible_fields=[f for f in Nutrition.model_fields if all(f in nutrition_summaries[r.id].clinical_eligible_fields for r in recipes)])
            target = NutritionCalculator.target(profile, meal_type)
            if any(r.nutrition_evidence is not None for r in recipes):
                for preference in profile.preferences:
                    if preference in {'高蛋白','低脂','减脂'}:
                        check=NutritionCalculator.preference_check(actual,preference)
                        if check['status']=='estimated_met':score+=5
                        elif check['status']=='estimated_unmet':score-=5
            if actual.coverage:
                score += actual.coverage * 3
            glucose_sensitive = bool({"高血糖", "糖尿病"}.intersection(profile.diseases))
            for field, weight in (("calories_kcal", self.calories_weight), ("protein_g", 0.5), ("fat_g", 0.35), ("carbohydrate_g", 2.0), ("sodium_mg", self.sodium_weight), ("sugar_g", 5.0 if glucose_sensitive else 0.35)):
                value, goal = getattr(actual, field), getattr(target, field)
                if value is not None and goal and (actual.data_version!='nutrition-evidence-v1' or NutritionCalculator.field_usable(actual,field)):
                    score -= min(abs(value - goal) / goal, 3) * weight
            if actual.data_version == 'nutrition-evidence-v1':
                if actual.calories_kcal is None:
                    score -= 4.0
                elif target.calories_kcal and actual.calories_kcal > target.calories_kcal * 1.2:
                    score -= 12.0 + ((actual.calories_kcal - target.calories_kcal * 1.2) / target.calories_kcal) * 14.0
                if actual.sodium_mg is None:
                    score -= 4.0
                elif target.sodium_mg and actual.sodium_mg > target.sodium_mg:
                    score -= 18.0 + ((actual.sodium_mg - target.sodium_mg) / target.sodium_mg) * 20.0
            if "高血压" in profile.diseases and actual.sodium_mg and target.sodium_mg and actual.sodium_mg > target.sodium_mg * 1.2:
                score -= 20
        score -= len(self.menu_hard_failures(list(recipes), task)) * 50
        return score

    @staticmethod
    def _portion_factor(profile: UserProfile) -> float:
        if profile.age is not None and profile.age <= 12:
            return 0.65
        if profile.age is not None and profile.age >= 70:
            return 0.85
        return 1.0

    def choose(
        self,
        candidates: list[Recipe],
        profiles: list[UserProfile],
        dish_count: int,
        confirmed: list[Recipe],
        max_cooking_minutes: int | None = None,
        prefer_shared_ingredients: bool = False,
        task_constraints: TaskConstraints | None = None,
        meal_type: str | None = None,
        _balance_attempt: bool = True,
        exposure_counts: dict[str, int] | None = None,
        _nutrition_attempt: bool = True,
        candidate_priority: dict[str, float] | None = None,
        portion_allocations: dict | None = None,
        _complete_attempt: bool = True,
        previous_menu_names: frozenset[str] = frozenset(),
        _budget_attempt: bool = True,
    ) -> list[Recipe]:
        task = task_constraints or TaskConstraints()
        candidate_priority = candidate_priority or {}
        budget = self.sodium_budget(profiles, task, portion_allocations)
        hard_sodium_limit = budget.has_hard_limit
        budget_enabled = any(item.nutrition_evidence is not None for item in candidates)
        macro_ready = {item.id for item in candidates if complete_demo_macros(item)}
        def combo_score(combo):
            score = self._combo_score(combo, profiles, task, prefer_shared_ingredients, meal_type, nutrition_summaries, exposure_counts)
            if budget_enabled:
                score -= sum(budget.excess(budget.totals(combo))) * max(8, self.sodium_weight * 2)
            if macro_ready:
                score += 5 * sum(r.id in macro_ready for r in combo)
            return score + 1.5 * sum(candidate_priority.get(r.id, 0) for r in combo)
        sodium_sensitive = any('高血压' in p.diseases or {'少盐', '低盐'}.intersection(p.preferences) for p in profiles)
        candidates = [item for item in candidates if self.recipe_allowed(item, task)]
        if max_cooking_minutes:
            candidates = [item for item in candidates if self.estimated_minutes(item) <= max_cooking_minutes]
        if previous_menu_names and dish_count == 1:
            if any(menu_name_key(item.name) in previous_menu_names for item in confirmed):
                return []
            candidates = [item for item in candidates if menu_name_key(item.name) not in previous_menu_names]
        if hard_sodium_limit:
            candidates = [item for item in candidates if budget.meets_hard_limit([item])]
            if any(item not in candidates for item in confirmed):
                return []
        confirmed = [item for item in confirmed if item in candidates]
        if not fits_menu_overlap(confirmed, previous_menu_names):
            return []
        if len({item.id for item in confirmed}) > dish_count:
            return []  # The caller must resolve explicit confirmation/count conflicts.
        if self.mode == "legacy":
            selected = self._choose_legacy(candidates, profiles, dish_count, confirmed, max_cooking_minutes,
                                           prefer_shared_ingredients, budget if budget_enabled else None, previous_menu_names)
            return [] if self.menu_hard_failures(selected, task) or not budget.meets_hard_limit(selected) else selected

        # In the demo ledger a complete plate is needed before offering macro
        # proportions. Try the quantified subset as a preference, retaining
        # the requested structure and falling back to the full safe pool.
        nutrition_requested = any({"少油", "低脂", "减脂"} & set(p.preferences) for p in profiles)
        prioritize_health = any(p.diseases or "少盐" in p.preferences for p in profiles)
        if _complete_attempt and macro_ready and nutrition_requested and not prioritize_health:
            quantified = [r for r in candidates if r.id in macro_ready and budget.dose(r)[1] == "complete"]
            roles = Counter(self.role(r) for r in quantified)
            goals = self._target_roles(dish_count, task)
            use_default_roles = not (task.required_roles or task.required_role_counts or task.only_use_available)
            if (len(quantified) >= dish_count and all(r in quantified for r in confirmed)
                    and (not use_default_roles or all(roles[role] >= count for role, count in goals.items()))):
                quantified_task = task.model_copy(update={
                    "required_role_counts": {CourseRole(role): count for role, count in goals.items()}
                }) if use_default_roles else task
                complete = self.choose(
                    quantified, profiles, dish_count, confirmed, max_cooking_minutes, prefer_shared_ingredients,
                    quantified_task, meal_type, _balance_attempt=False, exposure_counts=exposure_counts,
                    _nutrition_attempt=False, candidate_priority=candidate_priority,
                    portion_allocations=portion_allocations, _complete_attempt=False, previous_menu_names=previous_menu_names,
                )
                if len(complete) == dish_count and not self.menu_hard_failures(complete, task):
                    return complete

        seed_items: list[Recipe] = []
        seed_ids: set[str] = set()
        for item in confirmed:
            if item.id not in seed_ids:
                seed_ids.add(item.id)
                seed_items.append(item)
        seed = tuple(seed_items)
        beams: list[tuple[Recipe, ...]] = [seed]
        desired_roles = set(role.value for role in task.required_roles)
        if task.meal_template == "banquet":
            desired_roles.update(role.value for role in CourseRole)
        calculator = NutritionCalculator()
        nutrition_summaries = {item.id: calculator.planning(item) for item in candidates}
        ranked = sorted(
            candidates,
            key=lambda item: self._preference_score(item, profiles)
            + self._health_score(item, profiles)
            + nutrition_summaries[item.id].coverage
            - min((exposure_counts or {}).get(item.id, 0), 5) * 3.5
            + (2.0 if (nutrition_summaries[item.id].calories_kcal is not None and (nutrition_summaries[item.id].calories_kcal / max(1, calculator.estimated_servings(item))) <= 380) else -2.0 if nutrition_summaries[item.id].calories_kcal is not None and (nutrition_summaries[item.id].calories_kcal / max(1, calculator.estimated_servings(item))) > 550 else 0.0)
            + (4 if self.role(item) in desired_roles else 0)
            + (6 if any(self.is_staple_type(item, value) for value in task.required_staple_types) else 0)
            + (6 if any(ingredient_matches(value, ingredient.name) for value in task.main_course_options for ingredient in item.ingredients) else 0),
            reverse=True,
        )
        def nutrition_fit(item: Recipe) -> float:
            summary = nutrition_summaries[item.id]
            servings = max(1, calculator.estimated_servings(item))
            values: list[float] = []
            for profile in profiles:
                target = calculator.target(profile, meal_type)
                expected_calories = (target.calories_kcal or 600) / max(dish_count, 1)
                expected_sodium = (target.sodium_mg or 600) / max(dish_count, 1)
                if summary.calories_kcal is not None:
                    values.append(abs(summary.calories_kcal / servings - expected_calories) / expected_calories * self.calories_weight)
                if summary.sodium_mg is not None:
                    values.append(abs(summary.sodium_mg / servings - expected_sodium) / expected_sodium * self.sodium_weight)
                if (
                    summary.sugar_g is not None
                    and {"高血糖", "糖尿病"}.intersection(profile.diseases)
                ):
                    expected_sugar = (target.sugar_g or 7.5) / max(dish_count, 1)
                    values.append(max(0.0, summary.sugar_g / servings - expected_sugar) / expected_sugar * 5.0)
            if not values:
                return 100.0
            return sum(values) / len(values) + (1 - summary.coverage) * 30
        ranked.sort(
            key=lambda item: nutrition_fit(item)
            - self._preference_score(item, profiles) * 0.5
            - (5 if item.id in macro_ready else 0)
            - self._health_score(item, profiles)
            - 1.5 * candidate_priority.get(item.id, 0)
        )
        priority: list[Recipe] = []
        if hard_sodium_limit:
            low_sodium = sorted(ranked, key=lambda item: sum(budget.dose(item)[0]))
            for role in sorted({self.role(item) for item in low_sodium}):
                priority.extend([item for item in low_sodium if self.role(item) == role][:max(8, dish_count)])
        if macro_ready:
            for role in self._target_roles(dish_count, task):
                priority.extend([item for item in ranked if item.id in macro_ready and self.role(item) == role][:4])
        if sodium_sensitive:
            priority.extend([item for item in ranked if nutrition_summaries[item.id].sodium_mg is not None and nutrition_summaries[item.id].coverage >= 0.6][:24])
        for role, count in task.required_role_counts.items():
            priority.extend([item for item in ranked if self.role(item) == role.value][:max(count + 4, 8)])
        for role in task.required_roles:
            priority.extend([item for item in ranked if self.role(item) == role.value][:8])
        for ingredient in task.required_ingredients:
            priority.extend([item for item in ranked if any(ingredient_matches(ingredient, i.name) for i in item.ingredients)][:8])
        if task.required_methods:
            priority.extend([item for item in ranked if any(t in ' '.join([item.name, item.cooking_method or '', *item.steps]) for t in task.required_methods)][:8])
        for role in self._target_roles(dish_count, task):
            priority.extend([item for item in ranked if self.role(item) == role][:8])
        if task.required_staple_types:
            priority.extend([
                item for item in ranked
                if any(self.is_staple_type(item, value) for value in task.required_staple_types)
            ][:8])
        if task.main_course_options:
            priority.extend([
                item for item in ranked
                if self.role(item) == CourseRole.MEAT_MAIN.value
                and any(self.main_option_matches(value, item) for value in task.main_course_options)
            ][:8])
        if prefer_shared_ingredients:
            frequency = Counter(v for r in ranked for v in self._main_ingredients(r))
            for ingredient, _ in frequency.most_common(10):
                matches = [r for r in ranked if ingredient in self._main_ingredients(r)]
                # Retain complementary roles for common ingredients, rather than
                # filling the window with variants of the same meat dish.
                for role in {self.role(r) for r in matches}:
                    priority.extend([r for r in matches if self.role(r) == role][:3])
        if task.meal_template in {"banquet", "four_dishes_one_soup", "dishes_one_soup"}:
            template_roles = (
                CourseRole.MEAT_MAIN.value, CourseRole.VEGETABLE.value,
                CourseRole.COLD_DISH.value, CourseRole.SOUP.value, CourseRole.STAPLE.value,
            )
            for role in template_roles:
                priority.extend([item for item in ranked if self.role(item) == role][:6])
        previous_ids = {item.id for item in ranked if previous_menu_names and menu_name_key(item.name) in previous_menu_names}
        if previous_ids:
            for role in self._target_roles(dish_count, task):
                priority.extend([item for item in ranked if item.id not in previous_ids and self.role(item) == role][:8])
        expansion_pool: list[Recipe] = []
        pool_ids: set[str] = set()
        for item in [*priority, *ranked]:
            if item.id not in pool_ids:
                pool_ids.add(item.id)
                expansion_pool.append(item)
            if len(expansion_pool) >= max(96, dish_count * 12, len(priority)):
                break
        while beams and len(beams[0]) < dish_count:
            expanded: list[tuple[Recipe, ...]] = []
            for combo in beams:
                ids = {item.id for item in combo}
                names = {item.name for item in combo}
                already_retained = bool(ids & previous_ids)
                for item in expansion_pool:
                    if item.id in ids or item.name in names or (already_retained and item.id in previous_ids):
                        continue
                    proposal = combo + (item,)
                    if (not hard_sodium_limit or budget.meets_hard_limit(proposal)) and self._can_complete(proposal, expansion_pool, dish_count, task):
                        expanded.append(proposal)
            if not expanded:
                break
            expanded.sort(
                key=combo_score,
                reverse=True,
            )
            unique: list[tuple[Recipe, ...]] = []
            seen_sets: set[tuple[str, ...]] = set()
            for combo in expanded:
                key = tuple(sorted(item.id for item in combo))
                if key not in seen_sets:
                    seen_sets.add(key)
                    unique.append(combo)
                if len(unique) >= self.beam_width:
                    break
            beams = unique
        feasible = [combo for combo in beams if len(combo) == dish_count
                    and not self.menu_hard_failures(list(combo), task) and budget.meets_hard_limit(combo)]
        if not feasible:
            # The role-based fallback does not preserve sodium quantities.
            return [] if hard_sodium_limit else self._find_feasible(ranked, seed_items, dish_count, task, previous_menu_names)
        prefer_complete_meal = (
            dish_count >= 3
            and task.meal_template not in {"dishes_one_soup", "four_dishes_one_soup", "banquet"}
            and not task.only_use_available
            and not task.required_roles
            and any(self.role(item) == CourseRole.STAPLE.value for item in candidates)
        )
        if prefer_complete_meal:
            target_roles = self._target_roles(dish_count, task)
            balanced = [
                combo
                for combo in feasible
                if all(
                    Counter(self.role(item) for item in combo)[role] >= count
                    for role, count in target_roles.items()
                )
            ]
            if balanced and not sodium_sensitive:
                feasible = balanced
        def sodium_verified(combo):
            if any(item.nutrition_evidence is not None and 'sodium_mg' not in nutrition_summaries[item.id].clinical_eligible_fields for item in combo):return False
            return all(nutrition_summaries[item.id].coverage >= 0.6 and nutrition_summaries[item.id].sodium_mg is not None for item in combo) and all(
                sum((nutrition_summaries[item.id].sodium_mg or 0) / NutritionCalculator.estimated_servings(item) for item in combo)
                * self._portion_factor(profile) <= (NutritionCalculator.target(profile, meal_type).sodium_mg or 450)
                for profile in profiles if "高血压" in profile.diseases or {'少盐', '低盐'}.intersection(profile.preferences)
            )
        sodium_balanced = [combo for combo in feasible if sodium_verified(combo)]
        if sodium_balanced:
            feasible = sodium_balanced
        carbohydrate_balanced = []
        for combo in feasible:
            if any(item.nutrition_evidence is not None and not calculator.field_usable(nutrition_summaries[item.id],'carbohydrate_g') for item in combo):continue
            coverage = sum(nutrition_summaries[item.id].coverage for item in combo) / len(combo)
            if coverage < 0.6:
                continue
            fits_all = True
            for profile in profiles:
                actual = sum(
                    (nutrition_summaries[item.id].carbohydrate_g or 0)
                    / max(1, NutritionCalculator.estimated_servings(item))
                    for item in combo
                ) * self._portion_factor(profile)
                target = NutritionCalculator.target(profile, meal_type).carbohydrate_g or 0
                if not target or not (target * 0.7 <= actual <= target * 1.3):
                    fits_all = False
                    break
            if fits_all:
                carbohydrate_balanced.append(combo)
        if carbohydrate_balanced:
            feasible = carbohydrate_balanced
        ranked_feasible = sorted(feasible, key=combo_score, reverse=True)
        def _within_soft_budget(combo: tuple[Recipe, ...]) -> bool:
            if not budget_enabled or any(budget.excess(budget.totals(combo))):
                return False
            if any(budget.dose(item)[1] != "complete" for item in combo):
                return False
            for profile in profiles:
                cal_goal = NutritionCalculator.target(profile, meal_type).calories_kcal or 600
                cals = [nutrition_summaries[item.id].calories_kcal for item in combo]
                if any(c is None for c in cals):
                    return False
                meal_cal = sum(c / max(1, NutritionCalculator.estimated_servings(item)) for c, item in zip(cals, combo)) * self._portion_factor(profile)
                if meal_cal > cal_goal * 1.25:
                    return False
            return True
        pick_pool = [combo for combo in ranked_feasible if _within_soft_budget(combo)] or ranked_feasible
        # Randomness is applied only after all hard constraints and nutrition
        # filters have produced feasible combinations. Confirmed recipes are
        # present in every feasible combination and therefore remain locked.
        best = list(random.choice(pick_pool[:min(6, len(pick_pool))]))
        if _budget_attempt and not hard_sodium_limit and budget_enabled and dish_count >= 2 and not task.only_use_available and not _within_soft_budget(tuple(best)):
            max_per_dish_sod = min(budget.targets) if budget.targets else 600.0
            cal_goals = [NutritionCalculator.target(p, meal_type).calories_kcal or 600.0 for p in profiles]
            max_per_dish_cal = max(420.0, min(cal_goals) * 0.9)
            confirmed_ids = {r.id for r in confirmed}
            bounded_pool = [
                r for r in candidates
                if r.id in confirmed_ids or (
                    budget.dose(r)[1] == "complete"
                    and max(budget.dose(r)[0]) <= max_per_dish_sod
                    and nutrition_summaries[r.id].calories_kcal is not None
                    and (nutrition_summaries[r.id].calories_kcal / max(1, NutritionCalculator.estimated_servings(r))) <= max_per_dish_cal
                )
            ]
            if len(bounded_pool) >= dish_count and confirmed_ids.issubset({r.id for r in bounded_pool}):
                bounded = self.choose(
                    bounded_pool, profiles, dish_count, confirmed, max_cooking_minutes, prefer_shared_ingredients,
                    task, meal_type, _balance_attempt=_balance_attempt, exposure_counts=exposure_counts,
                    _nutrition_attempt=_nutrition_attempt, candidate_priority=candidate_priority,
                    portion_allocations=portion_allocations, _complete_attempt=False,
                    previous_menu_names=previous_menu_names, _budget_attempt=False,
                )
                if bounded and len(bounded) == dish_count and _within_soft_budget(tuple(bounded)):
                    return bounded
        # The scored beam may lose every fully quantified combination early.
        # Search the stricter measured-field subset separately before accepting
        # an unquantifiable sodium result. All original hard constraints remain.
        if _nutrition_attempt and sodium_sensitive and not sodium_verified(best):
            quantified = [r for r in candidates if nutrition_summaries[r.id].sodium_mg is not None and nutrition_summaries[r.id].coverage >= 0.6]
            if len(quantified) >= dish_count and {r.id for r in confirmed}.issubset(r.id for r in quantified):
                verified = self.choose(quantified, profiles, dish_count, confirmed, max_cooking_minutes, prefer_shared_ingredients,
                    task, meal_type, _balance_attempt=_balance_attempt, exposure_counts=exposure_counts, _nutrition_attempt=False, candidate_priority=candidate_priority, portion_allocations=portion_allocations, _complete_attempt=False, previous_menu_names=previous_menu_names, _budget_attempt=_budget_attempt)
                if verified and sodium_verified(verified):
                    return verified
        if _balance_attempt and dish_count >= 3 and not task.only_use_available and (not sodium_sensitive or all(nutrition_summaries[r.id].sodium_mg is not None for r in best)):
            goals = self._target_roles(dish_count, task)
            if CourseRole.SOUP in task.required_roles and CourseRole.STAPLE not in task.required_roles and dish_count == 3:
                goals = Counter({'荤主菜': 1, '素菜': 1, '汤羹': 1})
            for role, count in task.required_role_counts.items():
                goals[role.value] = max(goals[role.value], count)
            for role in task.required_roles:
                goals[role.value] = max(goals[role.value], 1)
            actual = Counter(self.role(r) for r in best)
            if sum(goals.values()) <= dish_count and any(actual[r] < n for r, n in goals.items()) and all(sum(self.role(r) == role for r in candidates) >= n for role, n in goals.items()):
                balanced_task = task.model_copy(deep=True)
                balanced_task.required_role_counts = {CourseRole(r): n for r, n in goals.items()}
                balanced = self.choose(candidates, profiles, dish_count, confirmed, max_cooking_minutes, prefer_shared_ingredients, balanced_task, meal_type, _balance_attempt=False, exposure_counts=exposure_counts, _nutrition_attempt=_nutrition_attempt, candidate_priority=candidate_priority, portion_allocations=portion_allocations, _complete_attempt=False, previous_menu_names=previous_menu_names, _budget_attempt=_budget_attempt)
                if balanced and (not sodium_sensitive or not sodium_verified(best) or sodium_verified(balanced)):
                    return balanced
        return best

    @classmethod
    def _find_feasible(cls, candidates, confirmed, count: int, task: TaskConstraints,
                       previous_menu_names: frozenset[str] = frozenset()) -> list[Recipe]:
        """Complete hard-constraint search after scored search fails.

        Food/role feature signatures preserve every hard distinction. Keeping
        count distinct names per signature is sufficient for a count-slot menu:
        at most count-1 names can be occupied elsewhere. Nutrition and reuse
        scores never decide feasibility here.
        """
        predicates = []
        for value in task.required_ingredients:
            predicates.append(lambda r, value=value: any(ingredient_matches(value, i.name) for i in r.ingredients))
        for value in task.required_staple_types:
            predicates.append(lambda r, value=value: cls.is_staple_type(r, value))
        if task.required_methods:
            predicates.append(lambda r: any(v in ' '.join([r.name, r.cooking_method or '', *r.steps]) for v in task.required_methods))
        if task.main_course_options:
            predicates.append(lambda r: cls.role(r) == CourseRole.MEAT_MAIN.value and any(cls.main_option_matches(v, r) for v in task.main_course_options))
        if task.texture_preferences:
            predicates.append(lambda r: any(v in r.name + ' '.join(r.steps) for v in ('炖', '煮', '蒸', '羹', '粥', '软')))
        masks = {r.id: sum(1 << i for i, p in enumerate(predicates) if p(r)) for r in candidates}
        previous_ids = {r.id for r in candidates if previous_menu_names and menu_name_key(r.name) in previous_menu_names}
        groups = {}
        seed_names = {r.name for r in confirmed}
        for recipe in candidates:
            if recipe.name in seed_names:
                continue
            signature = (cls.role(recipe), masks[recipe.id], recipe.id in previous_ids)
            group = groups.setdefault(signature, [])
            if len(group) < count and recipe.name not in {r.name for r in group}:
                group.append(recipe)
        pool = [*confirmed, *(r for group in groups.values() for r in group)]
        wanted = (1 << len(predicates)) - 1
        visited = set()

        def search(combo, covered):
            if len(combo) == count:
                return combo if covered == wanted and not cls.menu_hard_failures(combo, task) else None
            names = {r.name for r in combo}
            roles = Counter(cls.role(r) for r in combo)
            state = (tuple(sorted(roles.items())), covered, frozenset(names))
            if state in visited:
                return None
            visited.add(state)
            already_retained = any(r.id in previous_ids for r in combo)
            available = [r for r in pool if r.name not in names
                         and (not already_retained or r.id not in previous_ids)
                         and roles[cls.role(r)] < task.max_role_counts.get(CourseRole(cls.role(r)), count)]
            if len({r.name for r in available}) < count - len(combo) or not cls._can_complete(combo, available, count, task):
                return None
            possible = covered
            for r in available:
                possible |= masks[r.id]
            if possible != wanted:
                return None
            needs = dict(task.required_role_counts)
            for role in task.required_roles:
                needs[role] = max(needs.get(role, 0), 1)
            if task.meal_template == 'four_dishes_one_soup':
                for role, n in {CourseRole.MEAT_MAIN: 1, CourseRole.VEGETABLE: 2, CourseRole.SOUP: 1}.items():
                    needs[role] = max(needs.get(role, 0), n)
            if task.meal_template == 'dishes_one_soup':
                needs[CourseRole.SOUP] = max(needs.get(CourseRole.SOUP, 0), 1)
            if task.meal_template == 'banquet':
                for role, n in {CourseRole.MEAT_MAIN: 2, CourseRole.VEGETABLE: 2, CourseRole.COLD_DISH: 1, CourseRole.SOUP: 1, CourseRole.STAPLE: 1}.items():
                    needs[role] = max(needs.get(role, 0), n)
            choices = [[r for r in available if cls.role(r) == role.value] for role, n in needs.items() if roles[role.value] < n]
            choices += [[r for r in available if masks[r.id] & (1 << i)] for i in range(len(predicates)) if not covered & (1 << i)]
            options = min(choices, key=len) if choices else available
            options = list(options)
            random.shuffle(options)
            for recipe in options:
                found = search([*combo, recipe], covered | masks[recipe.id])
                if found:
                    return found
            return None

        covered = 0
        for r in confirmed:
            covered |= masks[r.id]
        return search(list(confirmed), covered) or []

    @classmethod
    def _can_complete(cls, combo, pool, count: int, task: TaskConstraints) -> bool:
        """Prune only provably impossible prefixes; preserve quota slots in beam search."""
        remaining = count - len(combo)
        roles = Counter(cls.role(r) for r in combo)
        if any(roles[role.value] > maximum for role, maximum in task.max_role_counts.items()):
            return False
        needs = Counter({r.value: n for r, n in task.required_role_counts.items()})
        for role in task.required_roles:
            needs[role.value] = max(needs[role.value], 1)
        if task.meal_template == "four_dishes_one_soup":
            needs.update({})
            for r, n in {"荤主菜": 1, "素菜": 2, "汤羹": 1}.items():
                needs[r] = max(needs[r], n)
        if task.meal_template == "banquet":
            for r, n in {"荤主菜": 2, "素菜": 2, "凉菜": 1, "汤羹": 1, "主食": 1}.items():
                needs[r] = max(needs[r], n)
        if task.meal_template in {"four_dishes_one_soup", "dishes_one_soup"} and roles["汤羹"] > 1:
            return False
        if sum(max(0, n - roles[r]) for r, n in needs.items()) > remaining:
            return False
        ids = {r.id for r in combo}
        available = [r for r in pool if r.id not in ids]
        for role, n in needs.items():
            if roles[role] + len({r.name for r in available if cls.role(r) == role}) < n:
                return False
        if not remaining:
            return not cls.menu_hard_failures(list(combo), task)
        for ingredient in task.required_ingredients:
            if not any(ingredient_matches(ingredient, i.name) for r in [*combo, *available] for i in r.ingredients):
                return False
        return True

    def table_balance(self, recipes: list[Recipe], diner_count: int) -> TableBalance:
        roles = Counter(self.role(recipe) for recipe in recipes)
        temperatures = Counter(recipe.temperature or "热" for recipe in recipes)
        ingredients = Counter(ingredient for recipe in recipes for ingredient in self._main_ingredients(recipe))
        times = [self.estimated_minutes(recipe) for recipe in recipes]
        return TableBalance(
            diner_count=diner_count,
            dish_count=len(recipes),
            meat_count=roles[CourseRole.MEAT_MAIN.value],
            vegetable_count=roles[CourseRole.VEGETABLE.value],
            staple_count=roles[CourseRole.STAPLE.value],
            soup_count=roles[CourseRole.SOUP.value],
            hot_count=sum(count for key, count in temperatures.items() if "冷" not in key and "凉" not in key),
            cold_count=sum(count for key, count in temperatures.items() if "冷" in key or "凉" in key),
            cooking_methods=list(dict.fromkeys(recipe.cooking_method or "未知" for recipe in recipes)),
            shared_ingredients=[name for name, count in ingredients.most_common() if count >= 2][:8],
            estimated_total_minutes=max(times) if times else None,
            role_counts=dict(roles),
        )
