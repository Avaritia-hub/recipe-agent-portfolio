from __future__ import annotations

import json
import hashlib
from functools import lru_cache
from pathlib import Path

from app.models import Ingredient, Nutrition, NutritionSummary, Recipe, RecipeNutritionRecord, UserProfile


# Values are extracted from a pinned official USDA archive; see build_food_composition.py.
FOOD_COMPOSITION: dict[str, dict[str, float]] = {}
COMPOSITION_RECORDS: dict[str, dict] = {}
ALIASES = {
    "糖": "白糖",
    "花菜": "菜花",
    "熟米饭": "米饭", "米": "大米", "鸡胸": "鸡胸肉", "虾仁": "虾", "大虾": "虾",
    "纯牛奶": "牛奶", "西红柿": "番茄", "植物油": "食用油", "色拉油": "食用油",
    "橄榄油": "食用油", "芝麻油": "食用油", "香油": "食用油", "玉米油": "食用油",
    "猪油": "食用油", "油": "食用油", "白砂糖": "白糖", "细砂糖": "白糖", "冰糖": "白糖",
    "红糖": "白糖", "糖粉": "白糖", "生抽": "酱油", "老抽": "酱油", "蒸鱼豉油": "酱油",
    "低筋面粉": "面粉", "中筋面粉": "面粉", "高筋面粉": "面粉", "糯米粉": "糯米",
    "玉米淀粉": "淀粉", "生粉": "淀粉", "水淀粉": "淀粉", "全蛋液": "鸡蛋",
    "蛋黄": "鸡蛋", "蛋清": "鸡蛋", "清水": "水", "开水": "水", "温水": "水",
    "挂面": "面条", "意面": "面条", "面": "面条", "卷心菜": "包菜", "圆白菜": "包菜",
    "娃娃菜": "白菜", "上海青": "白菜", "油菜": "白菜", "西芹": "芹菜", "彩椒": "青椒",
    "红椒": "青椒", "尖椒": "青椒", "白玉菇": "白玉菇", "平菇": "白玉菇", "金针菇": "白玉菇",
    "黑木耳": "木耳", "四季豆": "豆角", "扁豆": "豆角", "长豆角": "豆角",
    "鸡翅中": "鸡翅", "鸡全腿": "鸡腿", "猪里脊": "里脊", "肉末": "猪肉",
    "香醋": "醋", "陈醋": "醋", "米醋": "醋", "奶酪": "芝士",
}
GRAM_UNITS = {"克": 1.0, "g": 1.0, "G": 1.0, "千克": 1000.0, "公斤": 1000.0, "kg": 1000.0, "KG": 1000.0, "毫升": 1.0, "ml": 1.0, "mL": 1.0}
WATER_NAMES = {"水", "清水", "开水", "温水", "矿泉水", "纯净水"}


def _load_offline_composition() -> str:
    """Merge the pinned, auditable FDC snapshot without requiring network access."""
    path = Path(__file__).resolve().parent.parent / "data" / "food_composition_usda_fdc_v2.json"
    if not path.exists():
        return "unavailable"
    payload = json.loads(path.read_text(encoding="utf-8"))
    COMPOSITION_RECORDS.update(payload.get("foods", {}))
    for name, record in payload.get("foods", {}).items():
        values = record.get("nutrients", record)
        FOOD_COMPOSITION[name] = {
            field: float(value)
            for field, value in values.items()
            if field in Nutrition.model_fields and value is not None
        }
    ALIASES.update({"面粉": "小麦面粉", "鸡肉": "鸡胸肉", "鸡脯肉": "鸡胸肉", "鸡里脊": "鸡胸肉", "北豆腐": "豆腐", "南豆腐": "豆腐", "嫩豆腐": "豆腐", "老豆腐": "豆腐", "花椰菜": "菜花"})
    ALIASES.pop("蛋黄", None)
    ALIASES.pop("蛋清", None)
    return str(payload.get("version", "usda_fdc_snapshot")) + '+' + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


COMPOSITION_SOURCE = _load_offline_composition()


class NutritionCalculator:
    @staticmethod
    def preference_check(summary: NutritionSummary, preference: str) -> dict:
        policy=json.loads((Path(__file__).resolve().parent.parent/'data/nutrition_engineering_targets_v1.json').read_text(encoding='utf8'))
        rule=policy.get(preference)
        if not isinstance(rule,dict):return {'status':'not_requested'}
        value=getattr(summary,rule['field'])
        usable=NutritionCalculator.field_usable(summary,rule['field'])
        met=usable and (value>=rule['value'] if rule['comparison']=='at_least' else value<=rule['value'])
        return {'status':'unknown' if not usable else 'estimated_met' if met else 'estimated_unmet','value':value,
            'threshold':rule['value'],'field':rule['field'],'basis':rule['basis'],'policy_version':policy['version'],
            'note':'按分配份数的工程估算，包含假设时只用于偏好排序；非标准营养声称或疾病目标'}
    @staticmethod
    def unknown_sodium_ingredients(recipe: Recipe) -> list[str]:
        sodium_terms = ("盐", "酱油", "生抽", "老抽", "豉油", "黄豆酱", "豆瓣酱", "蚝油", "鸡精", "鸡粉", "味精", "火腿", "培根", "午餐肉", "香肠", "照烧汁", "烧烤汁", "烧烤粉", "烤肉酱", "海鲜酱", "鲍汁", "调味酱", "酱料", "调味料")
        missing = []
        for item in recipe.ingredients:
            if not any(term in item.name.replace("无盐", "") for term in sodium_terms):
                continue
            match = NutritionCalculator._match(item.name)
            if NutritionCalculator.ingredient_grams(item) is None or not match or "sodium_mg" not in match[1]:
                missing.append(item.name)
        return list(dict.fromkeys(missing))

    @staticmethod
    def ingredient_grams(ingredient: Ingredient) -> float | None:
        if ingredient.amount is None:
            return None
        if ingredient.amount < 0:
            return None
        if ingredient.unit in {"毫升", "ml", "mL", "升", "L"}:
            return ingredient.amount * (1000 if ingredient.unit in {"升", "L"} else 1) if ingredient.name in WATER_NAMES else None
        if ingredient.unit in GRAM_UNITS:
            return ingredient.amount * GRAM_UNITS[ingredient.unit]
        match = NutritionCalculator._match(ingredient.name)
        if not match:
            return None
        record = COMPOSITION_RECORDS.get(match[0], {})
        portions = record.get('household_portions', [])
        modifier = None
        if ingredient.unit in {'个', '只', '枚', '根'}:
            modifier = {'鸡蛋': 'large', '番茄': 'medium whole (2-3/5" dia)',
                        '土豆': 'Potato medium (2-1/4" to 3-1/4" dia)', '胡萝卜': 'medium',
                        '黄瓜': 'cucumber (8-1/4")'}.get(match[0])
        elif ingredient.unit in {'茶匙', '小勺'}:
            modifier = 'tsp'
        elif ingredient.unit in {'汤匙', '大勺'}:
            modifier = 'tbsp'
        if modifier:
            portion = next((p for p in portions if p.get('modifier') == modifier and float(p.get('amount') or 0) > 0), None)
            if portion:
                return ingredient.amount * float(portion['gram_weight']) / float(portion['amount'])
            if modifier == 'tbsp':
                teaspoon = next((p for p in portions if p.get('modifier') == 'tsp' and float(p.get('amount') or 0) > 0), None)
                if teaspoon:
                    return ingredient.amount * 3 * float(teaspoon['gram_weight']) / float(teaspoon['amount'])
        return None

    @staticmethod
    def _match(name: str) -> tuple[str, dict[str, float]] | None:
        normalized = ALIASES.get(name.strip(), name.strip())
        if normalized in FOOD_COMPOSITION:
            return normalized, FOOD_COMPOSITION[normalized]
        return None

    @staticmethod
    def fingerprint(recipe: Recipe) -> str:
        payload = {"id": recipe.id, "name": recipe.name, "ingredients": [i.model_dump() for i in recipe.ingredients], "nutrition": recipe.nutrition.model_dump()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def recipe(self, recipe: Recipe, *, legacy_published_view: bool = False) -> NutritionSummary:
        if recipe.nutrition_evidence is not None and not legacy_published_view:
            from app.nutrition_evidence import valid_record,summary,VERSION
            if valid_record(recipe,recipe.nutrition_evidence):
                return summary(recipe.nutrition_evidence)
            return NutritionSummary(data_version=VERSION,field_status={f:'unknown' for f in Nutrition.model_fields},limitations=['逐菜记录缺失或版本失效，未回退为旧350g份量'],value_status='insufficient')
        stored = recipe.nutrition_record
        if stored and stored.data_version == 'recipe-nutrition-v4' and stored.composition_version == COMPOSITION_SOURCE and stored.recipe_fingerprint == self.fingerprint(recipe):
            summary = stored.recipe_total.model_copy(deep=True)
        else:
            summary = self.record(recipe).recipe_total.model_copy(deep=True)
        # Published pre-existing RAGFlow documents are immutable until the
        # next explicit release/index migration. Runtime calls use masked values.
        if legacy_published_view:
            return summary
        # A zero from only the known subset is not proof that the whole dish
        # contains zero nutrient. Keep incomplete totals unknown in runtime API.
        for field in Nutrition.model_fields:
            if getattr(summary, field) == 0 and summary.field_coverage.get(field, 0) < 1:
                setattr(summary, field, None)
        return summary

    def serving(self, recipe: Recipe) -> NutritionSummary:
        if recipe.nutrition_evidence is None:
            return self.recipe(recipe)
        result=self.recipe(recipe)
        record=recipe.nutrition_evidence
        servings=record.get('servings',{}).get('value')
        valid=result.data_version and result.portion_details and servings
        result.basis='per_serving'
        if not valid:
            for f in Nutrition.model_fields:setattr(result,f,None)
            result.field_status={f:'unknown_portion' for f in Nutrition.model_fields}
            result.field_coverage={f:0 for f in Nutrition.model_fields}
            result.field_missing_ingredients={f:list(dict.fromkeys([*result.field_missing_ingredients.get(f,[]),'原配方可做份数未知'])) for f in Nutrition.model_fields}
            result.known_subtotals={f:None for f in Nutrition.model_fields}
            result.coverage=0
            result.clinical_eligible_fields=[];result.servings=None
            result.limitations.append('原配方可做份数未知，不能计算单份摄入')
            return result
        from app.nutrition_evidence import summary
        result=summary(record,'per_serving',1/servings)
        result.servings=servings
        result.portion_details[0]['per_serving_values']={f:getattr(result,f) for f in Nutrition.model_fields}
        result.portion_details[0]['per_serving_known_subtotals']=dict(result.known_subtotals)
        return result

    def planning(self, recipe: Recipe) -> NutritionSummary:
        result=self.recipe(recipe)
        if recipe.nutrition_evidence is not None and not recipe.nutrition_evidence.get('servings',{}).get('value'):
            for f in Nutrition.model_fields:setattr(result,f,None)
            result.field_status={f:'unknown_portion' for f in Nutrition.model_fields}
            result.clinical_eligible_fields=[]
        return result

    def display(self, recipe: Recipe) -> NutritionSummary:
        return self.serving(recipe) if recipe.nutrition_evidence is not None else self.recipe(recipe)

    def per_100g(self, recipe: Recipe) -> NutritionSummary | None:
        from app.nutrition_evidence import valid_record,summary
        record=recipe.nutrition_evidence
        if record and valid_record(recipe,record) and record.get('finished_weight_g',{}).get('value'):
            return summary(record,'per_100g_finished',100/record['finished_weight_g']['value'])
        return None

    def per_100g_raw_input(self, recipe: Recipe) -> NutritionSummary | None:
        from app.nutrition_evidence import valid_record, summary
        record = recipe.nutrition_evidence
        if record and valid_record(recipe, record):
            rows = record.get('ingredients', [])
            if rows and all(row.get('grams') is not None for row in rows):
                total_mass = sum(row['grams'] for row in rows)
                if total_mass > 0:
                    return summary(record, 'per_100g_raw_input', 100 / total_mass)
            return None
        return self.record(recipe).per_100g if recipe.nutrition_record is not None else None

    @staticmethod
    def field_usable(summary: NutritionSummary, field: str, *, clinical=False) -> bool:
        if getattr(summary,field) is None:return False
        if summary.data_version=='nutrition-evidence-v1':
            return (field in summary.clinical_eligible_fields if clinical else summary.field_coverage.get(field,0)>=1 or summary.field_status.get(field) in {'engineering_estimate','assumption_estimate'})
        return summary.value_status!='unverified' and summary.field_coverage.get(field,summary.coverage)>=.6

    @staticmethod
    def recipe_scale(recipe: Recipe, portions: float) -> float | None:
        if recipe.nutrition_evidence is not None:
            n=recipe.nutrition_evidence.get('servings',{}).get('value')
            return portions/n if n else None
        return portions/NutritionCalculator.estimated_servings(recipe)

    def record(self, recipe: Recipe) -> RecipeNutritionRecord:
        key = self.fingerprint(recipe)
        return _cached_record(key, recipe.model_dump_json(exclude={"nutrition_record"})).model_copy(deep=True)

    def _calculate_record(self, recipe: Recipe) -> RecipeNutritionRecord:
        fields = list(Nutrition.model_fields)
        totals = {f: 0.0 for f in fields}
        sources = {f: [] for f in fields}
        covered = {f: 0 for f in fields}
        missing = []
        audit = []
        foods = [i for i in recipe.ingredients if i.name not in WATER_NAMES]
        weighted_total = 0.0
        weighted_known = 0.0
        all_weights = True
        total_weight = 0.0
        for ingredient in recipe.ingredients:
            grams = self.ingredient_grams(ingredient)
            match = self._match(ingredient.name)
            water = ingredient.name in WATER_NAMES
            row = {"ingredient": ingredient.name, "raw_text": ingredient.raw_text, "grams": grams, "matched_food": match[0] if match else None,
                "quantity_method": "declared_mass" if ingredient.unit in {"克", "g", "G", "千克", "kg", "KG", "公斤"} and grams is not None else "USDA_household_portion_assumption" if grams is not None else "missing",
                "missing_reason": "unquantified" if grams is None else "no_reviewed_composition_mapping" if match is None else None}
            if grams is None:
                all_weights = False
            else:
                total_weight += grams
                if not water:
                    weighted_total += grams
            if not match or grams is None:
                if not water:
                    missing.append(ingredient.name)
                audit.append(row)
                continue
            food_name, values = match
            source = COMPOSITION_RECORDS[food_name]["source_url"]
            row.update({"source_url": source, "fdc_id": COMPOSITION_RECORDS[food_name]['fdc_id'], "food_description": COMPOSITION_RECORDS[food_name]['description'], "quantity_assumption": "FDC large egg/medium vegetable or exact tsp/tbsp; 1 tbsp=3 tsp fallback" if row["quantity_method"] == "USDA_household_portion_assumption" else None})
            if not water:
                weighted_known += grams
            for field in fields:
                if field in values:
                    totals[field] += values[field] * grams / 100
                    if not water:
                        covered[field] += 1
                    sources[field].append(source)
            audit.append(row)
        declared = recipe.nutrition.model_dump()
        has_declared = any(v is not None for v in declared.values())
        field_coverage = {f: covered[f] / len(foods) if foods else float(any(i.name in WATER_NAMES for i in recipe.ingredients)) for f in fields}
        # Unknown quantities count in the denominator; water never masks missing food.
        quantified_coverage = weighted_known / weighted_total if weighted_total else 0
        item_coverage = sum(1 for row in audit if row['grams'] is not None and row['matched_food'] and row['ingredient'] not in WATER_NAMES) / max(1, len(foods))
        coverage = min(quantified_coverage, item_coverage)
        values = {f: round(totals[f], 2) if sources[f] and (covered[f] or not foods) else None for f in fields}
        if not foods and recipe.ingredients and all_weights:
            coverage = 1.0
        # Partial macro sums are explicitly estimates; sodium/sugar/purine totals
        # require every non-water ingredient to have that measured field.
        for field in ('sodium_mg', 'sugar_g', 'purine_mg'):
            if field_coverage[field] < 1:
                values[field] = None
        for field in fields:
            if values[field] == 0 and field_coverage[field] < 1:
                values[field] = None
        source = COMPOSITION_SOURCE
        if has_declared:
            values = declared
            coverage = 1.0
            sources = {f: [f"declared:{recipe.source}"] if v is not None else [] for f, v in declared.items()}
            field_coverage = {f: float(v is not None) for f, v in declared.items()}
            source = "recipe_database"
            missing = []
        servings = 1.0 if has_declared else None
        summary = NutritionSummary(**values, coverage=round(coverage, 3), source=source,
            confidence="medium" if coverage >= 0.6 else "low", missing_ingredients=list(dict.fromkeys(missing)),
            field_coverage={f: round(v, 3) for f, v in field_coverage.items()}, field_sources={f: sorted(set(v)) for f, v in sources.items()},
            value_status="unverified" if has_declared else "estimated" if coverage >= 0.6 else "insufficient", data_version="recipe-nutrition-v4",
            basis="recipe_total", servings=servings, serving_method="declared_recipe_one_serving_unverified" if has_declared else "unknown_source_yield")
        def scaled(factor, basis):
            return summary.model_copy(update={**{f: round(v * factor, 2) if v is not None else None for f, v in values.items()}, "basis": basis})
        return RecipeNutritionRecord(recipe_id=recipe.id, recipe_fingerprint=self.fingerprint(recipe), data_version="recipe-nutrition-v4",
            composition_version=COMPOSITION_SOURCE, calculation_method="sum(quantity_g/100 * USDA_field); no yield/retention correction; missing remains null",
            servings=servings, serving_method=summary.serving_method, total_weight_g=round(total_weight, 3) if all_weights else None,
            recipe_total=summary, per_serving=scaled(1 / servings, "per_serving") if servings else None,
            per_100g=scaled(100 / total_weight, "per_100g_raw_ingredients") if all_weights and total_weight else None, ingredient_audit=audit)

    @staticmethod
    def estimated_servings(recipe: Recipe) -> float:
        if recipe.nutrition_evidence is not None:
            # Missing servings are hidden by planning()/serving(), never guessed.
            return recipe.nutrition_evidence.get('servings',{}).get('value') or 1.0
        if any(value is not None for value in recipe.nutrition.model_dump().values()):
            return 1
        edible_grams = 0.0
        for ingredient in recipe.ingredients:
            if ingredient.name in {"水", "清水", "开水", "温水"}:
                continue
            edible_grams += NutritionCalculator.ingredient_grams(ingredient) or 0
        return max(1, min(12, round(edible_grams / 350)))

    def per_person(self, recipes: list[Recipe], portion_factor: float = 1.0, allocations: dict[str,float] | None = None) -> NutritionSummary:
        if any(r.nutrition_evidence is not None for r in recipes):
            from app.nutrition_evidence import meal_summary
            return meal_summary(recipes,portion_factor,self,allocations)
        summaries = [self.recipe(recipe) for recipe in recipes]
        fields = {}
        for field in Nutrition.model_fields:
            values = [
                getattr(summary, field) / self.estimated_servings(recipe)
                for recipe, summary in zip(recipes, summaries)
                if getattr(summary, field) is not None
            ]
            complete_required = field in {"sodium_mg", "sugar_g", "purine_mg"}
            fields[field] = round(sum(values) * portion_factor, 2) if values and (not complete_required or len(values) == len(summaries)) else None
        coverage = sum(item.coverage for item in summaries) / len(summaries) if summaries else 0
        return NutritionSummary(
            **fields,
            coverage=round(coverage, 3),
            source="mixed_recipe_and_standard_composition",
            confidence="medium" if coverage >= 0.6 else "low",
            missing_ingredients=list(dict.fromkeys(name for item in summaries for name in item.missing_ingredients)),
            basis="per_person_planning_portion", serving_method="assumed 350g non-water recipe yield; age factor applied; not measured intake",
            value_status="unverified" if any(s.value_status == "unverified" for s in summaries) else "estimated" if coverage >= 0.6 else "insufficient", data_version="recipe-nutrition-v4",
            field_coverage={f: round(sum(i.field_coverage.get(f, 0) for i in summaries) / max(1, len(summaries)), 3) for f in Nutrition.model_fields},
            field_sources={f: sorted({v for i in summaries for v in i.field_sources.get(f, [])}) for f in Nutrition.model_fields},
        )

    @staticmethod
    def target(profile: UserProfile, meal_type: str | None = None) -> Nutrition:
        """Estimate a per-meal planning target; this is not a diagnosis or prescribed diet."""
        fractions = {"早餐": 0.25, "午餐": 0.35, "晚餐": 0.30, "加餐": 0.10, "夜宵": 0.10}
        fraction = fractions.get(meal_type or "", 0.30)
        if all(value is not None for value in (profile.age, profile.height_cm, profile.weight_kg)):
            sex_adjustment = 5 if str(profile.sex).lower() in {"男", "male", "m"} else -161
            bmr = 10 * profile.weight_kg + 6.25 * profile.height_cm - 5 * profile.age + sex_adjustment
            daily_calories = max(1200, bmr * 1.35)
        else:
            daily_calories = 2000
        weight = profile.weight_kg or 60
        daily_protein = max(45, weight * (1.0 if profile.age and profile.age >= 65 else 0.8))
        sodium = min(600.0, 2000 * fraction)
        if any(item in {"高血压", "冠心病", "慢性肾病"} for item in profile.diseases):
            sodium = min(600.0, 1500 * fraction)
        return Nutrition(
            calories_kcal=round(daily_calories * fraction, 1),
            protein_g=round(daily_protein * fraction, 1),
            fat_g=round(daily_calories * 0.25 / 9 * fraction, 1),
            carbohydrate_g=round(daily_calories * 0.55 / 4 * fraction, 1),
            sodium_mg=round(sodium, 1),
            sugar_g=None,  # Total sugar measurements cannot be compared to a free-sugar guideline.
        )

    @staticmethod
    def deviation(actual: NutritionSummary, target: Nutrition) -> dict[str, float]:
        result: dict[str, float] = {}
        for field in Nutrition.model_fields:
            actual_value = getattr(actual, field)
            target_value = getattr(target, field)
            if actual_value is not None and target_value:
                result[field] = round((actual_value - target_value) / target_value * 100, 1)
        return result


@lru_cache(maxsize=8192)
def _cached_record(fingerprint: str, payload: str) -> RecipeNutritionRecord:
    return NutritionCalculator()._calculate_record(Recipe.model_validate_json(payload))
