from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

from app.models import AllergenCategory, ConstraintViolation, Recipe, UserProfile
from app.nutrition import NutritionCalculator
from app.ingredients import FOOD_ALIASES
from app.food_identity import allergen_identity_terms, FOOD_IDENTITY_VERSION, FOOD_RECORDS, FOOD_TOKEN_PATTERN, food_categories, food_identity, CATEGORY_RECORDS, CATEGORY_ALIASES, resolve_allergen, assess_allergen, match_allergen


ALIASES = {
    **FOOD_ALIASES,
    "花生米": "花生",
    "花生酱": "花生",
    "虾仁": "虾",
    "虾米": "虾",
    "大虾": "虾",
    "螃蟹": "蟹",
    "蟹肉": "蟹",
    "鸡蛋": "蛋",
    "鸭蛋": "蛋",
    "牛乳": "奶",
    "牛奶": "奶",
    "海蛎子": "牡蛎",
    "花甲": "花蛤",
    "海鲜酱": "海鲜",
    "虾酱": "虾",
    "鱼露": "鱼",
    "鲍汁": "鲍鱼",
    "蒸鱼豉油": "鱼",
    "大豆": "大豆",
    "黄豆": "大豆",
    "青豆": "大豆",
    "毛豆": "大豆",
    "豆腐干": "豆干",
    "香干": "豆干",
    "千张": "豆皮",
    "百叶": "豆皮",
    "腐乳": "豆腐乳",
    "小麦粉": "面粉",
    "低筋面粉": "面粉",
    "中筋面粉": "面粉",
    "高筋面粉": "面粉",
    "全麦粉": "面粉",
    "挂面": "面条",
    "意大利面": "面条",
    "意面": "面条",
    "方便面": "面条",
    "吐司": "面包",
    "乳制品": "奶类",
    "奶制品": "奶类",
    "蛋类": "蛋类",
    "甲壳类": "甲壳类",
    "坚果类": "树坚果",
    "坚果": "树坚果",
}

ALIASES.update({'蛋': '蛋', '奶': '奶'})
# Resolve chains once so normalization is idempotent, including full egg
# liquid -> chicken egg -> egg. Food identity retains chicken/duck separately.
for _alias in list(ALIASES):
    _target = ALIASES[_alias]
    _seen = {_alias}
    while _target in ALIASES and ALIASES[_target] != _target:
        if _target in _seen:
            raise ValueError('Cyclic safety alias: ' + _alias)
        _seen.add(_target)
        _target = ALIASES[_target]
    ALIASES[_alias] = _target
for _canonical in list(ALIASES.values()):
    ALIASES.setdefault(_canonical, _canonical)
_ALIAS_PATTERN = re.compile('|'.join(re.escape(a) for a in sorted(ALIASES, key=len, reverse=True) if len(a) >= 2))

# Compatibility exports are derived from the single attributed category DAG.
ALLERGEN_ONTOLOGY = {c: allergen_identity_terms(c.value) | {c.value} for c in AllergenCategory}
ALLERGEN_CATEGORY_ALIASES = {alias: AllergenCategory(name) for alias, name in CATEGORY_ALIASES.items() if name in {c.value for c in AllergenCategory}}
ALLERGEN_GROUPS = {alias: allergen_identity_terms(name) | {name} for alias, name in CATEGORY_ALIASES.items()}

DISEASE_AVOID = {
    "高尿酸": {"啤酒", "猪肝", "鸡肝", "鸭肝", "动物内脏", "浓汤", "肉汤", "小鱼干", "沙丁鱼", "凤尾鱼"},
    "痛风": {"啤酒", "猪肝", "鸡肝", "鸭肝", "动物内脏", "浓汤", "肉汤", "小鱼干", "沙丁鱼", "凤尾鱼"},
    "高血压": {"咸肉", "腊肉", "咸鱼", "榨菜", "咸菜", "酱菜"},
    "高血糖": {"白砂糖", "冰糖", "红糖", "蜂蜜", "糖浆"},
    "糖尿病": {"白砂糖", "冰糖", "红糖", "蜂蜜", "糖浆"},
}
DISEASE_RULE_SOURCES = {
    "高尿酸": {
        "title": "国家卫健委《成人高尿酸血症与痛风食养指南（2024年版）》",
        "source_url": "https://www.nhc.gov.cn/sps/s7887k/202402/4a82f053aa78455888b03e6d68f494f2.shtml",
        "basis": "限制高嘌呤动物内脏、浓汤、部分海产及酒类",
    },
    "痛风": {
        "title": "国家卫健委《成人高尿酸血症与痛风食养指南（2024年版）》",
        "source_url": "https://www.nhc.gov.cn/sps/s7887k/202402/4a82f053aa78455888b03e6d68f494f2.shtml",
        "basis": "限制高嘌呤动物内脏、浓汤、部分海产及酒类",
    },
    "高血压": {
        "title": "国家卫健委《成人高血压食养指南（2023年版）》",
        "source_url": "https://www.nhc.gov.cn/sps/s7887k/202301/0e55a01df50c47d9a4a43db026e3afc3.shtml",
        "basis": "限制高盐腌腊制品与腌渍酱菜；整餐总钠另按营养账本核验",
    },
    "高血糖": {
        "title": "国家卫健委《成人糖尿病食养指南（2023年版）》",
        "source_url": "https://www.nhc.gov.cn/sps/s7887k/202301/0e55a01df50c47d9a4a43db026e3afc3.shtml",
        "basis": "限制添加糖与游离糖；天然谷物/薯类不视作添加糖禁忌",
    },
    "糖尿病": {
        "title": "国家卫健委《成人糖尿病食养指南（2023年版）》",
        "source_url": "https://www.nhc.gov.cn/sps/s7887k/202301/0e55a01df50c47d9a4a43db026e3afc3.shtml",
        "basis": "限制添加糖与游离糖；天然谷物/薯类不视作添加糖禁忌",
    },
}


@lru_cache(maxsize=8192)
def normalize_term(value: str) -> str:
    value = re.sub(r"\s+", "", value.lower())
    if re.fullmatch(r'树+坚果', value):
        return '树坚果'  # Repair earlier repeated replacement of 坚果 inside 树坚果.
    if value in ALIASES:
        return ALIASES[value]
    return _ALIAS_PATTERN.sub(lambda match: ALIASES[match.group()], value)


@lru_cache(maxsize=4096)
def allergen_category(value: str) -> AllergenCategory | None:
    scope = resolve_allergen(value)
    if scope.coverage != 'supported':
        return None
    targets = scope.categories
    return next((c for c in AllergenCategory if c.value in targets), None)


@lru_cache(maxsize=16384)
def _term_in_ingredient(term: str, ingredient: str) -> bool:
    """Conservative component matching without the old reverse substring rule."""
    term = normalize_term(term)
    ingredient = normalize_term(ingredient)
    if not term or not ingredient:
        return False
    if term == ingredient:
        return True
    if len(term) == 1:
        if term == "肉" and "肉桂" in ingredient:
            return False
        return term in ingredient
    # Ingredient fields often contain preparation suffixes or compound condiment names.
    return len(term) >= 2 and term in ingredient


@lru_cache(maxsize=32768)
def allergen_matches(needle: str, ingredient: str) -> bool:
    """Compatibility bool; safety callers must also check scope coverage."""
    return match_allergen(needle, ingredient)


@lru_cache(maxsize=32768)
def ingredient_matches(needle: str, ingredient: str) -> bool:
    """An ordinary restriction expands only an explicitly named food group.

    Avoiding pork covers its cuts; avoiding pork liver does not forbid every
    pork dish. Required ingredients use food_matches, a third, strict predicate.
    """
    if needle in CATEGORY_ALIASES:
        return allergen_matches(needle, ingredient)
    canonical = food_identity(needle)
    end = 0
    remainder = []
    for match in FOOD_TOKEN_PATTERN.finditer(ingredient):
        remainder.append(ingredient[end:match.start()])
        end = match.end()
        if canonical == food_identity(match.group()):
            return True
    remainder.append(ingredient[end:])
    return bool(canonical and canonical in ''.join(remainder))


@dataclass(frozen=True)
class ConstraintResult:
    safe: bool
    violations: list[ConstraintViolation]


_CALCULATOR = NutritionCalculator()


class ConstraintEngine:
    """Deterministic safety checks; health advice is only enforced when data labels it."""

    def __init__(self) -> None:
        self._evidence_cache: OrderedDict[tuple, tuple[tuple[str, ...], frozenset[str], tuple[str, ...], bool]] = OrderedDict()
        self._eval_cache: OrderedDict[tuple, tuple[bool, list[ConstraintViolation]]] = OrderedDict()

    def _recipe_evidence(self, recipe: Recipe) -> tuple[tuple[str, ...], frozenset[str], tuple[str, ...], bool]:
        key = (recipe.id, recipe.name, len(recipe.ingredients), len(recipe.steps))
        cached = self._evidence_cache.get(key)
        if cached is not None:
            self._evidence_cache.move_to_end(key)
            return cached
        ingredients = tuple(dict.fromkeys(
            value for item in recipe.ingredients for value in (item.name, item.raw_text) if value
        ))
        ingredient_set = frozenset(ingredients)
        safety_evidence = (*ingredients, recipe.name, *recipe.steps)
        missing_evidence = not recipe.ingredients or any(
            item.name.strip() in {"食材", "调料", "调味料", "调味品", "酱料", "配料", "适量", "未知"}
            or any(token in item.name for token in ('半成品', '预拌粉', '自定义', '配方不详'))
            for item in recipe.ingredients
        )
        while len(self._evidence_cache) >= 8192:
            self._evidence_cache.popitem(last=False)
        cached = (ingredients, ingredient_set, safety_evidence, missing_evidence)
        self._evidence_cache[key] = cached
        return cached

    def evaluate(self, recipe: Recipe, profile: UserProfile) -> ConstraintResult:
        cache_key = (
            recipe.id,
            recipe.name,
            len(recipe.ingredients),
            len(recipe.steps),
            tuple(profile.allergens),
            tuple(profile.avoid_ingredients),
            tuple(profile.diseases),
            tuple(profile.preferences),
            profile.age,
        )
        if recipe.source != "ragflow_knowledge_graph_generated":
            cached = self._eval_cache.get(cache_key)
            if cached is not None:
                self._eval_cache.move_to_end(cache_key)
                safe, template_violations = cached
                return ConstraintResult(
                    safe=safe,
                    violations=[v.model_copy(update={"profile_id": profile.id}) for v in template_violations],
                )
        result = self._evaluate_uncached(recipe, profile)
        if recipe.source != "ragflow_knowledge_graph_generated":
            while len(self._eval_cache) >= 65536:
                self._eval_cache.popitem(last=False)
            self._eval_cache[cache_key] = (result.safe, result.violations)
        return result

    def _evaluate_uncached(self, recipe: Recipe, profile: UserProfile) -> ConstraintResult:
        violations: list[ConstraintViolation] = []
        ingredients, ingredient_set, safety_evidence, missing_evidence = self._recipe_evidence(recipe)
        unknown = [v for v in profile.allergens if resolve_allergen(v).coverage != 'supported']
        for value in unknown:
            violations.append(ConstraintViolation(profile_id=profile.id, recipe_id=recipe.id,
                kind='allergen_unknown', detail=f'过敏条件{value}的类别未知或覆盖不足，尚未核验；请明确具体过敏食材'))
        if '素食' in profile.preferences:
            # The project's vegetarian policy permits egg/dairy. Meat, seafood
            # and animal condiments remain excluded even when their ordinary
            # food family differs from a shorthand list such as "鱼、虾、蟹".
            vegetarian_evidence = [s.replace('鱼香', '').replace('素肉', '').replace('素鸡', '').replace('素鸭', '') for s in [*ingredients, *recipe.steps]]
            if (recipe.course_role and recipe.course_role.value == '荤主菜') or any(
                allergen_matches(family, item)
                for family in ('猪肉', '牛肉', '羊肉', '鸡肉', '鸭', '鹅', '海鲜')
                for item in vegetarian_evidence
            ):
                violations.append(ConstraintViolation(profile_id=profile.id, recipe_id=recipe.id,
                    kind='avoid_ingredient', detail='素食要求排除已披露的肉类、海鲜及动物性调料（蛋奶另按过敏/忌口检查）'))
        if profile.allergens and missing_evidence:
            violations.append(ConstraintViolation(
                profile_id=profile.id, recipe_id=recipe.id, kind="ingredient_evidence",
                detail="过敏核验所需食材证据不足，不能推断为安全",
            ))

        # Profiles supplied directly to /recommendations must enforce this too,
        # rather than relying on a chat-only translation to "avoid 辣椒".
        no_spicy = "不辣" in profile.preferences or any(
            value in {"辣", "辣椒", "辛辣"} for value in profile.avoid_ingredients
        )
        if no_spicy and (
            any(ingredient_matches("辣椒", item) for item in ingredients)
            or "辣" in recipe.name.replace("不辣", "")
            or any("辣" in tag.replace("不辣", "") for tag in recipe.tags)
        ):
            violations.append(ConstraintViolation(
                profile_id=profile.id, recipe_id=recipe.id, kind="avoid_ingredient",
                detail="不辣要求与菜名、口味标签或辣味原料冲突",
            ))

        for restricted in [*profile.allergens, *profile.avoid_ingredients]:
            is_allergen = restricted in profile.allergens
            if no_spicy and not is_allergen and restricted in {"辣", "辣椒", "辛辣"}:
                continue  # Already checked above, excluding negated "不辣" labels.
            # A conflicting food identity in the title or original ingredient
            # text cannot be erased by a shortened/generated ingredient list.
            searchable = safety_evidence if is_allergen else [*safety_evidence, *recipe.tags]
            assessments = [(item, assess_allergen(restricted, item, ingredient=item in ingredient_set)) for item in searchable] if is_allergen else []
            matched = next((item for item, assessment in assessments if assessment['matches']), None) if is_allergen else next((item for item in searchable if ingredient_matches(restricted, item)), None)
            unverified = [(item,a) for item,a in assessments if a['status']=='unknown']
            if unverified and restricted not in unknown:
                violations.append(ConstraintViolation(profile_id=profile.id, recipe_id=recipe.id,
                    kind='allergen_evidence_unknown', detail=f'{restricted}所需成分证据不完整，不能判定安全',
                    food_evidence=[{'declared':item,**a}for item,a in unverified]))
            if matched:
                kind = "allergen" if is_allergen else "avoid_ingredient"
                violations.append(
                    ConstraintViolation(
                        profile_id=profile.id,
                        recipe_id=recipe.id,
                        kind=kind,
                        detail=f"{restricted} 命中食材 {matched}",
                        food_evidence=[{'declared':item,**a}for item,a in assessments if a['matches']],
                    )
                )

        normalized_diseases = {normalize_term(item) for item in profile.diseases}
        if "高血压" in normalized_diseases and recipe.nutrition_evidence is None:
            unknown_sodium = NutritionCalculator.unknown_sodium_ingredients(recipe)
            if unknown_sodium:
                violations.append(ConstraintViolation(
                    profile_id=profile.id, recipe_id=recipe.id, kind="nutrition_data",
                    detail="含钠原料用量或成分数据不足，无法完成控钠核验：" + "、".join(unknown_sodium),
                ))
            summary = NutritionCalculator().recipe(recipe)
            known_sodium = sum((match[1].get('sodium_mg', 0) * grams / 100)
                for item in recipe.ingredients
                if (grams := NutritionCalculator.ingredient_grams(item)) is not None and (match := NutritionCalculator._match(item.name)))
            sodium = (summary.sodium_mg if summary.sodium_mg is not None else known_sodium) / NutritionCalculator.estimated_servings(recipe)
            limit = NutritionCalculator.target(profile).sodium_mg or 450
            # Even a partial estimate is enough to reject a known excess.
            if sodium > limit:
                violations.append(ConstraintViolation(
                    profile_id=profile.id, recipe_id=recipe.id, kind="nutrition_target",
                    detail=f"原配方单菜每人钠估算{round(sodium)}mg，超过本餐规划目标{round(limit)}mg",
                ))
        elif '高血压' in normalized_diseases:
            actual=_CALCULATOR.per_person([recipe],.65 if profile.age is not None and profile.age<=12 else .85 if profile.age is not None and profile.age>=70 else 1)
            if _CALCULATOR.field_usable(actual,'sodium_mg',clinical=True) and actual.sodium_mg>(_CALCULATOR.target(profile).sodium_mg or 450):
                violations.append(ConstraintViolation(profile_id=profile.id,recipe_id=recipe.id,kind='nutrition_target',detail='有依据的单份钠估算超过本餐工程参考目标'))
        for disease in normalized_diseases:
            for restricted in DISEASE_AVOID.get(disease, set()):
                matched = next((item for item in ingredients if ingredient_matches(restricted, item)), None)
                if matched:
                    violations.append(
                        ConstraintViolation(
                            profile_id=profile.id,
                            recipe_id=recipe.id,
                            kind="disease_rule",
                            detail=f"{disease} 规则排除食材 {matched}",
                        )
                    )
        for label in recipe.contraindications:
            if normalize_term(label) in normalized_diseases:
                violations.append(
                    ConstraintViolation(
                        profile_id=profile.id,
                        recipe_id=recipe.id,
                        kind="contraindication",
                        detail=f"菜谱标记不适合 {label}",
                    )
                )
        return ConstraintResult(safe=not violations, violations=violations)

    @staticmethod
    def unknown_allergens(profiles: list[UserProfile]) -> list[str]:
        return sorted({f'过敏:{value}' for p in profiles for value in p.allergens if resolve_allergen(value).coverage != 'supported'})

    def allergen_checks(self, recipes: list[Recipe], profiles: list[UserProfile]) -> dict[str, list[dict]]:
        checks = {}
        for p in profiles:
            entries=[]
            for value in p.allergens:
                scope=resolve_allergen(value);evidence=[];uncertain=[]
                for recipe in recipes:
                    sources=[('ingredient', value) for i in recipe.ingredients for value in dict.fromkeys([i.name, i.raw_text or i.name])]+[('name',recipe.name)]+[('step',s)for s in recipe.steps]
                    for source,text in sources:
                        a=assess_allergen(value,text,ingredient=source=='ingredient')
                        if a['matches']:evidence.append({'recipe_id':recipe.id,'source':source,'declared':text,**a})
                        if a['uncertain']:uncertain.append({'recipe_id':recipe.id,'source':source,'declared':text,**a})
                status='unknown' if scope.coverage!='supported' or uncertain or not recipes else 'violated' if evidence else 'verified_ingredients'
                entries.append({'requested':value,'target':scope.target,'coverage':scope.coverage,'status':status,'evidence':evidence,'uncertain_evidence':uncertain,'basis':'登记菜名/原料/步骤与有来源类别关系；不证明交叉接触或未标示配料安全'})
            if entries:checks[p.id]=entries
        return checks

    def safe_for_all(self, recipe: Recipe, profiles: list[UserProfile]) -> ConstraintResult:
        violations: list[ConstraintViolation] = []
        for profile in profiles:
            violations.extend(self.evaluate(recipe, profile).violations)
        return ConstraintResult(safe=not violations, violations=violations)

    def disease_checks(self, recipes: list[Recipe], profiles: list[UserProfile], meal_type: str | None = None, allocations: dict | None = None) -> dict[str, dict]:
        checks = {}
        calculator = _CALCULATOR
        for profile in profiles:
            if not profile.diseases:
                continue
            supported = all(normalize_term(d) in DISEASE_AVOID for d in profile.diseases)
            factor = 0.65 if profile.age is not None and profile.age <= 12 else 0.85 if profile.age is not None and profile.age >= 70 else 1.0
            actual = calculator.per_person(recipes, factor,{rid:row[profile.id] for rid,row in (allocations or {}).items() if profile.id in row})
            if any(r.nutrition_evidence is not None for r in recipes):
                from app.models import Nutrition
                target=calculator.target(profile,meal_type)
                required=[]
                if '高血压' in profile.diseases:required.append('sodium_mg')
                if {'糖尿病','高血糖'} & set(profile.diseases):required.extend(['carbohydrate_g','sugar_g'])
                if {'痛风','高尿酸'} & set(profile.diseases):required.append('purine_mg')
                field_checks={}
                for f in Nutrition.model_fields:
                    value=getattr(actual,f);limit=getattr(target,f)
                    usable=calculator.field_usable(actual,f,clinical=f in required)
                    field_checks[f]={'value':value,'target':limit,'coverage':actual.field_coverage.get(f,0),
                        'evidence_coverage':actual.field_evidence_coverage.get(f,0),'value_status':actual.field_status.get(f,'unknown'),
                        'status':'unknown' if not usable or limit is None else 'estimated_above_reference' if value>limit else 'estimated_within_reference',
                        'missing_ingredients':actual.field_missing_ingredients.get(f,[]),
                        'reason':'总糖不能与添加糖或游离糖目标比较' if f=='sugar_g' else '缺少有来源的嘌呤成分/目标' if f=='purine_mg' else 'AI或份量假设不用于核验疾病目标' if f in required and not usable else '工程参考，不是处方'}
                statuses=[field_checks[f]['status'] for f in required]
                # Missing evidence must not conceal a known exceeded field.
                if 'estimated_above_reference' in statuses:
                    status = 'violated'
                elif not recipes or not supported or not required or 'unknown' in statuses:
                    status = 'unknown'
                else:
                    status = 'verified_estimate'
                checks[profile.id]={'diseases':profile.diseases,'ingredient_restrictions_checked':supported,
                    'ingredient_restrictions_passed':bool(recipes) and supported and all(not any(v.kind not in {'nutrition_data','nutrition_target'} for v in self.evaluate(r,profile).violations) for r in recipes),
                    'nutrition_targets_status':status,'required_fields':list(dict.fromkeys(required)),'field_checks':field_checks,
                    'missing_recipe_ids':[r.id for r in recipes if any(not calculator.field_usable(calculator.per_person([r],factor),f,clinical=True) for f in required)],
                    'rule_sources': [DISEASE_RULE_SOURCES[normalize_term(d)] for d in profile.diseases if normalize_term(d) in DISEASE_RULE_SOURCES],
                    'basis':'actual_allocated_servings','note':'有依据的估算通过/超出目标/数据不足分别报告；AI补值不自动通过，食材检查独立'}
                continue
            sodium_requested = '高血压' in profile.diseases
            missing = [r.id for r in recipes if calculator.recipe(r).sodium_mg is None or calculator.recipe(r).value_status == 'unverified'] if sodium_requested else []
            status = 'not_requested'
            if sodium_requested:
                status = 'unknown' if not recipes or missing or actual.sodium_mg is None else 'verified_estimate' if actual.sodium_mg <= (calculator.target(profile, meal_type).sodium_mg or 450) else 'violated'
            checks[profile.id] = {
                'diseases': profile.diseases,
                'ingredient_restrictions_checked': supported,
                'ingredient_restrictions_passed': bool(recipes) and supported and all(
                    not any(v.kind not in {'nutrition_data', 'nutrition_target'} for v in self.evaluate(r, profile).violations)
                    for r in recipes),
                'nutrition_targets_status': status,
                'required_fields': ['sodium_mg'] if sodium_requested else [],
                'missing_recipe_ids': missing,
                'rule_sources': [DISEASE_RULE_SOURCES[normalize_term(d)] for d in profile.diseases if normalize_term(d) in DISEASE_RULE_SOURCES],
                'basis': 'per_person_planning_portion',
                'note': '食材禁忌筛查与疾病营养目标核验分开；仅为工程膳食估算，不是临床适用性或诊断结论',
            }
        return checks

    def applied_constraints(self, profiles: list[UserProfile]) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for profile in profiles:
            result[profile.id] = list(
                dict.fromkeys(
                    [
                        *(f"过敏:{item}" for item in profile.allergens),
                        *(f"忌口:{item}" for item in profile.avoid_ingredients),
                        *(["忌口:辣椒"] if "不辣" in profile.preferences else []),
                        *(f"疾病:{item}" for item in profile.diseases),
                        *(f"特殊人群:{item}" for item in profile.special_populations),
                    ]
                )
            )
        return result
