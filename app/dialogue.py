"""Deterministic dialogue state operations; no retrieval or menu selection here."""
from __future__ import annotations

import re
from app.constraints import allergen_matches, ingredient_matches
from app.food_identity import food_matches, available_food_matches
from app.intent import IntentParser, REPLACEMENT_TARGET_SEPARATOR, SOFT_PREFERENCE_DIMENSIONS, chinese_number, cuisine_release_action
from app.models import ConditionUpdate, CourseRole, SessionState, TaskConstraints
from app.nlu import canonical_member_roles

READ_ONLY = {"ask_menu", "explain_recipe", "explain_nutrition"}
PROFILE_FIELDS = ("allergens", "avoid_ingredients", "diseases", "preferences")
OWNER_ALIASES = {
    "爸爸": "父亲", "我爸": "父亲", "妈妈": "母亲", "我妈": "母亲",
    "我女朋友": "女朋友", "女友": "女朋友", "我男朋友": "男朋友", "男友": "男朋友",
    "老婆": "妻子", "我老婆": "妻子", "老公": "丈夫", "我老公": "丈夫",
    "小孩": "孩子", "儿子": "孩子", "女儿": "孩子", "本人": "我", "自己": "我",
}


def revocation_is_not_an_instruction(text: str) -> bool:
    action = r'(?:撤销|取消|解除)'
    return bool(re.search(r'(?:不是|并非|不要|别|不能|不想|没有要求|如果|假设)[^，。；;]{0,12}' + action, text)
                or re.search(r'(?:为什么|为何|是否|能否|要不要|可不可以|哪些|哪项)[^，。；;]{0,16}' + action, text)
                or re.search(action + r'[^，。；;]{0,20}(?:吗|是什么意思|[？?])', text))


def references(text: str, state: SessionState, catalog, planner, *, for_replacement: bool = False) -> tuple[list[str], str | None]:
    if for_replacement:
        text = REPLACEMENT_TARGET_SEPARATOR.split(text, maxsplit=1)[0]
    recipes = {r.id: r for r in [*catalog.existing(state.last_recipe_ids), *state.generated_recipes]}
    ids = [rid for rid in state.last_recipe_ids if rid in recipes and recipes[rid].name in text]
    ordinal = re.search(r"第([一二两三四五六七八九十\d]+)(?:道|个|份|盘)(?:菜)?", text)
    if ordinal:
        n = chinese_number(ordinal.group(1)) or 0
        if not 1 <= n <= len(state.last_recipe_ids):
            return [], f"当前菜单共{len(state.last_recipe_ids)}道，请说明有效的序号或菜名。"
        ids.append(state.last_recipe_ids[n - 1])
    if not ids and re.search(r"这道汤|那道汤|把汤|汤换|汤品", text):
        ids = [rid for rid in state.last_recipe_ids if rid in recipes and planner.role(recipes[rid]) == CourseRole.SOUP.value]
        if len(ids) != 1:
            return [], "请说明是哪一道汤的菜名或序号。"
    if not ids and re.search(r"(?:鱼类|鱼肉|鱼菜)", text):
        ids = [rid for rid in state.last_recipe_ids if rid in recipes and any(
            ingredient_matches("鱼类", item.name) or ingredient_matches("鱼肉", item.name)
            for item in recipes[rid].ingredients
        )]
        if len(ids) > 1:
            ids = ids[:1]
        if not ids:
            ids = [rid for rid in state.last_recipe_ids if rid in recipes and planner.role(recipes[rid]) not in {CourseRole.STAPLE.value, CourseRole.SOUP.value}][:1]
    if not ids and re.search(r"其中一道|一道菜|一盘菜|随便一道", text):
        ids = [rid for rid in state.last_recipe_ids if rid in recipes and planner.role(recipes[rid]) not in {CourseRole.STAPLE.value, CourseRole.SOUP.value}][:1]
    if not ids and re.search(r"这道|那道|它", text):
        ids = [rid for rid in state.last_referenced_recipe_ids if rid in recipes]
        if len(ids) != 1:
            return [], "请说明指的是当前菜单中的哪道菜（菜名或序号）。"
    if not ids and for_replacement:
        return [], "请说明要替换的菜名或第几道菜，我会只修改指定菜品。"
    return list(dict.fromkeys(ids)), None


def owner_ids(text: str, state: SessionState, explicit: str | None = None) -> tuple[list[str], str | None]:
    if explicit:
        if explicit not in {p.id for p in state.profiles}:
            return [], "未找到这个用餐者，请提供当前档案中的成员 ID。"
        return [explicit], None
    names = {p.name: p.id for p in state.profiles if p.name}
    found = []
    for name, pid in names.items():
        if name in text:
            found.append(pid)
    for alias, canonical in OWNER_ALIASES.items():
        if alias in text:
            found.extend(
                p.id for p in state.profiles
                if p.name in {alias, canonical} or (p.name and canonical in canonical_member_roles(p.name))
            )
    if found:
        return list(dict.fromkeys(found)), None
    if len(state.profiles) > 1 and re.search(r"(?:我|他|她)(?:对|有|患|不吃|不能吃|不想吃)", text):
        if state.user_id and any(p.id == state.user_id for p in state.profiles):
            return [state.user_id], None
        return [], "这项条件属于哪位用餐者？请提供姓名或成员 ID。"
    return [p.id for p in state.profiles], None


def natural_updates(text: str, state: SessionState, parser: IntentParser, intent: str) -> tuple[list[ConditionUpdate], str | None]:
    updates: list[ConditionUpdate] = []
    if intent == "remove_condition":
        # A revocation only owns its clause. An allergy in the next clause
        # must never become a removal merely because its name appears later.
        parts = [part.strip() for part in re.split(
            r"[，,。；;！!]|(?:但是|同时|另外|并且|但)(?=(?:我)?(?:还|也)?对)|(?=我(?:还|也)对)", text
        ) if part.strip()]
        if len(parts) > 1:
            for part in parts:
                operation = parser.dialogue_intent(part)
                if operation in READ_ONLY or revocation_is_not_an_instruction(part):
                    continue
                changes, error = natural_updates(part, state, parser, operation)
                if error:
                    return [], error
                updates.extend(changes)
            return updates, None
        # Keep a positive allergen declaration out of the removal set even
        # when there is no punctuation between the two requests.
        positive = re.search(r"(?:我)?(?:还|也)?对[^，,。；;]{1,20}(?<!不)过敏", text)
        if positive and positive.start() and not re.search(
            r"(?:取消|撤销|解除)(?:我)?$", text[:positive.start()]
        ):
            first, error = natural_updates(text[:positive.start()], state, parser, intent)
            if error:
                return [], error
            second, error = natural_updates(text[positive.start():], state, parser, "update_conditions")
            return first + second, error
        profiles = state.profiles
        owners, error = owner_ids(text, state)
        if error:
            return [], error
        for p in profiles:
            if p.id not in owners:
                continue
            for field in PROFILE_FIELDS:
                for value in getattr(p, field):
                    if value in text or (field == "avoid_ingredients" and re.search(r"取消(?:全部)?忌口|不再忌口", text)):
                        updates.append(ConditionUpdate(operation="remove", field=field, values=[value], owner_profile_id=p.id))
        return updates, None
    # Named members are parsed independently. Global task prose does not become
    # a second person's illness or allergen.
    for name, segment in parser.named_profile_segments(text) or [("", text)]:
        inferred = parser.profile(segment)
        replacing, removed = parser.preference_revision(segment)
        if not removed and not any(getattr(inferred, f) for f in PROFILE_FIELDS):
            continue
        owners, error = owner_ids(name or text, state)
        if error:
            return [], error
        # Only natural-language soft preferences in the same dimension are
        # revised. Other preferences and all safety/task fields are retained.
        superseded = removed | {value for group in SOFT_PREFERENCE_DIMENSIONS if group & replacing for value in group}
        superseded.difference_update(inferred.preferences)
        for profile in state.profiles:
            if profile.id in owners:
                old_values = [value for value in profile.preferences if value in superseded]
                if old_values:
                    updates.append(ConditionUpdate(operation="remove", field="preferences", values=old_values, owner_profile_id=profile.id))
        for field in PROFILE_FIELDS:
            values = getattr(inferred, field)
            if values:
                for pid in owners:
                    updates.append(ConditionUpdate(field=field, values=values, owner_profile_id=pid))
    return updates, None


def apply_update(state: SessionState, update: ConditionUpdate, *, source: str = "dialogue") -> str | None:
    if update.field == "required_ingredients":
        current = state.task_constraints.required_ingredients
        state.task_constraints.required_ingredients = merge_values(current, update.values, update.operation)
        return None
    owners, error = owner_ids("", state, update.owner_profile_id)
    if error:
        return error
    if update.target_recipe_id:
        if update.field != "avoid_ingredients" or update.target_recipe_id not in state.last_recipe_ids:
            return "仅支持给当前指定菜品设置禁用食材；过敏和疾病条件须属于用餐者。"
        index = state.last_recipe_ids.index(update.target_recipe_id)
        key = str(index)
        current = state.dish_avoid_ingredients.get(key, [])
        state.dish_avoid_ingredients[key] = merge_values(current, update.values, update.operation)
        return None
    for p in state.profiles:
        if p.id not in owners:
            continue
        current = list(getattr(p, update.field))
        for value in current:
            state.condition_sources.setdefault(f"{p.id}:{update.field}:{value}", ["profile"])
        # Track input ownership so clearing a form selection cannot erase an
        # independently stated natural-language allergy.
        removing = set(current if update.operation == "set" else update.values) if update.operation != "add" else set()
        for value in removing:
            key = f"{p.id}:{update.field}:{value}"
            sources = state.condition_sources.get(key, ["unknown"])
            sources = [s for s in sources if s != source] if source.startswith("structured") else []
            state.condition_sources[key] = sources
            if not sources and value in current:
                current.remove(value)
                state.condition_turns.pop(key, None)
        if update.operation != "remove":
            for value in update.values:
                if value not in current:
                    current.append(value)
                key = f"{p.id}:{update.field}:{value}"
                state.condition_turns.setdefault(key, state.turn_index)
                prior = state.condition_sources.get(key, [])
                state.condition_sources[key] = list(dict.fromkeys([*prior, source]))
        setattr(p, update.field, current)
    return None


def merge_values(current, values, operation):
    if operation == "set":
        return list(dict.fromkeys(values))
    if operation == "remove":
        return [v for v in current if v not in values]
    return list(dict.fromkeys([*current, *values]))


def revoke_task(text: str, task: TaskConstraints) -> list[str]:
    removed = []
    if cuisine_release_action(text):
        task.required_cuisines = []
        removed.append("required_cuisines")
    mapping = {"时间": ["max_cooking_minutes"], "用时": ["max_cooking_minutes"], "食材限制": ["only_use_available", "available_ingredients"],
               "库存限制": ["only_use_available", "available_ingredients"], "总菜数": ["dish_count"], "菜单道数": ["dish_count"], "主食": ["required_staple_types"],
               "主菜候选": ["main_course_options"], "软烂": ["texture_preferences"], "模板": ["meal_template"], "指定食材": ["required_ingredients"],
               "钠上限": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "钠限制": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "控钠": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "控盐": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "低钠": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "低盐": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "少盐": ["max_sodium_per_person_mg", "max_sodium_total_mg"],
               "餐次": ["meal_type"], "早午晚餐": ["meal_type"]}
    if re.search(r"餐次|早午晚餐|不限(?:制)?餐次|不分餐次|(?:取消|撤销|解除|不限|不要)[^，。；;]{0,6}(?:早餐|早饭|午餐|午饭|晚餐|晚饭|夜宵|加餐|下午茶)", text):
        task.meal_type = None
        removed.append("meal_type")
    default = TaskConstraints()
    for label, fields in mapping.items():
        if label in text:
            for field in fields:
                setattr(task, field, getattr(default, field))
                removed.append(field)
    for role in CourseRole:
        aliases = {role.value}
        if role == CourseRole.SOUP:
            aliases.add("汤")
        if any(alias in text for alias in aliases):
            task.required_roles = [r for r in task.required_roles if r != role]
            task.required_role_counts.pop(role, None)
            task.max_role_counts.pop(role, None)
            task.forbidden_roles = [r for r in task.forbidden_roles if r != role]
            if role == CourseRole.STAPLE:
                task.required_staple_types = []
            if role in {CourseRole.SOUP, CourseRole.VEGETABLE, CourseRole.MEAT_MAIN}:
                task.meal_template = None
            removed.append(role.value)
    return removed


def task_conflicts(task: TaskConstraints, profiles) -> list[str]:
    errors = []
    required = dict(task.required_role_counts)
    for role in task.required_roles:
        required[role] = max(required.get(role, 0), 1)
    if task.dish_count and sum(required.values()) > task.dish_count:
        errors.append(f"菜型配额共{sum(required.values())}道，超过总菜数{task.dish_count}道")
    for role in required:
        if role in task.forbidden_roles:
            errors.append(f"{role.value}同时被要求和禁用")
        if role in task.max_role_counts and required[role] > task.max_role_counts[role]:
            errors.append(f'{role.value}最低数量超过最高数量')
    for ingredient in task.required_ingredients:
        if any(allergen_matches(value, ingredient) for p in profiles for value in p.allergens) or any(ingredient_matches(value, ingredient) for p in profiles for value in p.avoid_ingredients):
            errors.append(f"指定食材{ingredient}与过敏/忌口硬约束冲突")
        if task.only_use_available and not any(available_food_matches(value, ingredient) for value in task.available_ingredients):
            errors.append(f"指定食材{ingredient}不在可用食材集合中")
    return errors
