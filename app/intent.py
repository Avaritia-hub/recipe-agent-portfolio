from __future__ import annotations

import json
import math
import re
import uuid
from functools import lru_cache
from pathlib import Path

from app.models import CourseRole, Cuisine, HealthMetrics, TaskConstraints, UserProfile
from app.constraints import ALIASES, normalize_term
from app.food_identity import CATEGORY_ALIASES, IDENTITY_ALIASES, food_identity
from app.nlu import (
    EXPANDED_PROFILE_MARKERS,
    detect_relative_replace,
    extract_exception_avoids,
    extract_extra_avoids,
    extract_implicit_diseases,
    extract_implicit_preferences,
    extract_meal_type,
    extract_structured_members,
    extract_time_limit,
    strip_double_negations,
    strip_exception_clauses,
    strip_negated_allergens,
)

_NON_FOOD_AVOID_RE = re.compile(
    r"^(?:太|过|偏|太过|比较)?(?:油|油腻|腻|咸|甜|淡|辣|重口|重口味|清淡|复杂|麻烦|耗时|久)(?:了|的)?$"
)


@lru_cache(maxsize=1)
def _known_food_vocab() -> frozenset[str]:
    vocab: set[str] = {
        *IDENTITY_ALIASES.keys(),
        *IDENTITY_ALIASES.values(),
        *CATEGORY_ALIASES.keys(),
        *CATEGORY_ALIASES.values(),
        *ALIASES.keys(),
        *ALIASES.values(),
        "辣", "辣椒", "辛辣", "海鲜", "肉", "肉类", "肥肉", "动物内脏", "内脏",
        "鸡皮", "猪皮", "鸭皮", "鱼皮", "香菜",
        "豆制品", "坚果", "奶类", "蛋类", "菌菇", "蘑菇", "香菇", "葱", "姜", "蒜",
    }
    root = Path(__file__).resolve().parent.parent / "data"
    for filename in ("food_composition_usda_fdc_v2.json", "food_composition_extension_v1.json"):
        path = root / filename
        if path.exists():
            foods = json.loads(path.read_text(encoding="utf-8")).get("foods", {})
            vocab.update(foods.keys())
    return frozenset(vocab)


DISEASES = ("糖尿病", "高血糖", "高血压", "低血压", "高血脂", "痛风", "高尿酸", "脂肪肝", "肾病")
PREFERENCES = (
    "清淡", "少油", "重油", "少盐", "偏咸", "低糖", "少糖", "无糖",
    "减脂", "增肌", "高蛋白", "家常", "不辣", "偏辣", "辣味", "辛辣",
    "酸辣", "酸甜", "偏甜", "甜食", "偏酸", "酸味", "重口味", "素食",
    "暖胃", "清爽", "简单",
)

FLAVOR_PREFERENCES = (
    "清淡", "清爽", "不辣", "偏辣", "辣味", "辛辣", "酸辣", "酸甜",
    "偏甜", "偏酸", "酸味", "重口味", "少盐", "偏咸", "少油", "重油",
)
CUISINE_TASTES = {
    "川菜": "偏辣", "湘菜": "偏辣", "粤菜": "清淡", "江浙菜": "清淡",
    "鲁菜": "偏咸", "东北菜": "重口味", "本帮菜": "偏甜",
}
CUISINE_LABELS = {
    "川菜": {"川菜", "川湘菜", "川菜风味"}, "湘菜": {"湘菜", "川湘菜", "湘菜风味"},
    "粤菜": {"粤菜", "粤菜风味"}, "江浙菜": {"江浙菜", "苏菜", "浙菜"},
    "鲁菜": {"鲁菜", "山东菜"}, "东北菜": {"东北菜", "东北风味"},
    "本帮菜": {"本帮菜", "上海菜", "江浙菜"},
}
CUISINE_ALIASES = {
    **{item.value: item for item in Cuisine},
    "四川菜": Cuisine.SICHUAN, "湖南菜": Cuisine.HUNAN, "广东菜": Cuisine.CANTONESE,
    "山东菜": Cuisine.SHANDONG, "上海菜": Cuisine.SHANGHAI, "江苏菜": Cuisine.JIANGSU,
    "浙江菜": Cuisine.ZHEJIANG, "福建菜": Cuisine.FUJIAN, "安徽菜": Cuisine.ANHUI,
    "江西菜": Cuisine.JIANGXI, "湖北菜": Cuisine.HUBEI, "云南菜": Cuisine.YUNNAN,
    "贵州菜": Cuisine.GUIZHOU, "陕西菜": Cuisine.SHAANXI, "北京菜": Cuisine.BEIJING,
}
_CUISINE_NAMES = "|".join(re.escape(label) for label in sorted(CUISINE_ALIASES, key=len, reverse=True))
CUISINE_MENTION = re.compile(rf"(?:{_CUISINE_NAMES})(?!花)")
CUISINE_RELEASE = re.compile(
    rf"(?:取消|撤销|解除|去掉)(?:这个|当前的|所有)?(?:菜系(?:限制|要求)?|(?:{_CUISINE_NAMES})(?:的)?(?:限制|要求))"
    r"|不(?:再)?限(?:制)?菜系|菜系不限|菜系随意|(?:什么|其他|其它)菜系都(?:行|可以)"
    r"|(?:允许|接受|可以用)(?:其他|其它)菜系"
)
CUISINE_QUESTION = re.compile(
    r"(?:什么|哪个|哪种|哪类|哪些)菜系|(?:属于|是|算不算|是不是).{0,10}菜[吗呢]"
    r"|(?:菜系|菜).{0,3}(?:的特点|有什么特点|是什么|有什么区别|什么意思|怎么做|如何做|怎么炒|的做法|有哪些食材)"
)


def cuisine_release_action(text: str) -> re.Match[str] | None:
    for match in CUISINE_RELEASE.finditer(text):
        prefix = re.split(r"[，,。；;！!？?]", text[:match.start()])[-1]
        if not re.search(r"(?:不要|别|不想|并非|不是|如果|假设|是否|能否).{0,12}$", prefix):
            return match
    return None
# 不辣 and 素食 participate in the existing hard safety checks.
SOFT_PREFERENCE_DIMENSIONS = (
    frozenset(("清淡", "清爽", "偏辣", "辣味", "辛辣", "酸辣", "酸甜", "偏甜", "偏酸", "酸味", "重口味")),
    frozenset(("少油", "重油")),
    frozenset(("少盐", "偏咸")),
    frozenset(("低糖", "少糖", "无糖")),
    frozenset(CUISINE_TASTES),
)
HARD_PREFERENCES = {"不辣", "素食"}
PREFERENCE_PATTERNS = (
    *((value, re.escape(value)) for value in PREFERENCES),
    ("偏辣", r"微辣|(?<![不酸香麻])辣(?:一?点儿?|些)|(?<![不酸香麻])辣的"),
    ("偏辣", r"重辣|特辣"),
    ("重口味", r"重口(?!味)|(?:太|过于)?清淡(?:了|，|,)?(?:想|要|改|增加)?(?:一点)?口味|增加(?:一点|一些)?口味"),
    *((name, pattern) for name, pattern in {
        "川菜": r"(?:四川菜|川菜|川味)(?!花)", "湘菜": r"湘菜|湘味",
        "粤菜": r"粤菜|广东菜", "江浙菜": r"江浙菜|江浙风味|苏菜|浙菜",
        "鲁菜": r"鲁菜|山东菜", "东北菜": r"东北菜|东北风味", "本帮菜": r"本帮菜|上海菜",
    }.items()),
    ("少油", r"少(?:放|加)(?:一?点儿?|些)?油|油少放(?:一?点儿?|些)?"),
    ("少盐", r"低盐|少(?:放|加)(?:一?点儿?|些)?盐"),
    ("少糖", r"少(?:放|加)(?:一?点儿?|些)?糖"),
    ("清淡", r"淡(?:一?点儿?|些)|口味淡"),
    ("偏甜", r"(?<![不酸])甜(?:一?点儿?|些)|(?<![不酸])甜的"),
    ("偏酸", r"(?<!不)酸(?:一?点儿?|些)|(?<!不)酸的"),
    ("偏咸", r"(?<!不)咸(?:一?点儿?|些)"),
)
PREFERENCE_NEGATION = re.compile(r"(?:不要(?:吃)?|不想(?:吃)?|不再|不用|不必|别(?:太|做)?|无需|取消|撤销)(?:那么|这么|太|过于|很)?\s*$")
PREFERENCE_ADDITION = re.compile(r"还(?:要|想)|再加|也(?:要|想)|另外")
PREFERENCE_COMPARISON = re.compile(r"微辣|重辣|特辣|(?:辣|淡|重口味?|简单|清爽|酸|甜|咸)(?:一?点儿?|些)|少(?:放|加)|油少放")
DIRECTION_CHANGE = re.compile(
    r"换成|换为|改成|改为|改用|改做|改吃|(?:^|[，,；;。])\s*(?:改(?!变)|那就|那来(?:个|点)?|就按)"
    r"|(?:换|改)(?:个|种|一下)?(?:口味|风味|方向|风格|菜系|做法|烹饪方式)"
    r"|(?:口味|风味|菜系|风格|做法|烹饪方式)(?:换|改|调整)"
)
DISH_REFERENCE = re.compile(r"第[一二两三四五六七八九十\d]+(?:道|个|份|盘)|这道|那道|(?:把|换掉)(?:汤|主食)|它")
REPLACEMENT_TARGET_SEPARATOR = re.compile(r"换成|换为|改成|改为")
PROFILE_MARKERS = EXPANDED_PROFILE_MARKERS
GENERIC_ALLERGY_WORDS = {
    "容易", "严重", "高度", "食物", "东西", "过敏原", "过敏信息",
    "皮肤", "季节性", "不知道", "不清楚",
}


class IntentParser:
    """Deterministic Chinese profile parser; an LLM parser can be added behind the same API."""

    @staticmethod
    def requested_cuisines(text: str) -> list[Cuisine]:
        values = []
        for clause in re.split(r"[，,。；;！!？?]", text):
            if CUISINE_QUESTION.search(clause) or re.search(
                r"(?:比如|例如|参照|类似|偏向|风味像|都不要|都不吃)|(?:对|吃了).{0,35}过敏", clause
            ):
                continue
            released = cuisine_release_action(clause)
            if released:
                clause = clause[released.end():]
            elif CUISINE_RELEASE.search(clause):
                continue
            # A preference for style alone does not establish catalog identity.
            for match in CUISINE_MENTION.finditer(clause):
                prefix = clause[:match.start()]
                if re.search(r"(?:不要|不想吃|不吃|不喜欢|不做|排除|除了|不是|不选|别选|别做)(?:任何|一道)?\s*$", prefix):
                    break
                if re.match(r"(?:风味|风格|特色的味道)", clause[match.end():]):
                    continue
                values.append(CUISINE_ALIASES[match.group()])
        return list(dict.fromkeys(values))

    @staticmethod
    def _items(pattern: str, text: str) -> list[str]:
        vocab = _known_food_vocab()
        results: list[str] = []
        for match in re.finditer(pattern, text):
            value = re.split(r"[，。,.；;]|(?:并且|另外|但是)", match.group(1))[0]
            for raw in re.split(r"[、/和与及]", value):
                item = raw.strip()
                if not item or _NON_FOOD_AVOID_RE.fullmatch(item):
                    continue
                if item in vocab or food_identity(item) in vocab or normalize_term(item) in vocab:
                    results.append(item)
        return list(dict.fromkeys(results))

    @classmethod
    def _allergens(cls, text: str) -> list[str]:
        """Extract explicit food allergens without treating meta allergy text as food."""
        result: list[str] = []
        # A negative declaration must not erase an adjacent positive one.
        text = strip_negated_allergens(text)
        direct_pattern = r"(?:(?:我|用户|本人|一个人|一位用餐者|有人|有个小孩|小孩)\s*)?对\s*([^，。,.；;：:\n]{1,30}?)\s*过敏"
        for match in re.finditer(direct_pattern, text):
            result.extend(
                item.strip()
                for item in re.split(r"[、/和与及]", match.group(1))
                if item.strip()
            )

        # Family descriptions commonly omit “对”, for example “孩子花生过敏”.
        # Parse one clause at a time so the owner label and previous family
        # members' health conditions cannot leak into the allergen value.
        for clause in re.split(r"[，。,.；;：:\n]", text):
            value = clause.strip()
            # Remove discourse and subject syntax, never food-name substrings.
            # Without this boundary, “刚想起来有人花生过敏” becomes an invented
            # allergen called “刚想起来有人花生”. Unknown food clauses still stay
            # unknown and go through the clarification gate.
            value = re.sub(r'^(?:(?:(?:刚|才|忽然|突然)?(?:想起来|想起|记起来|记得|发现)|补充一下|提醒一下|另外|还有|其实)[了\s]*)+', '', value)
            value = re.sub(r'^(?:我们家|这次)?(?:有一位用餐者|有个用餐者|有人|一个人|一位用餐者|有个小孩|小孩)\s*', '', value)
            value = re.sub(rf"^{PROFILE_MARKERS}\s*", "", value)
            value = re.sub(r"^(?:我|用户|本人)\s*", "", value)
            value = re.sub(r"^(?:有|患有)\s*", "", value)
            # “对 X 过敏” is already handled by the explicit pattern above.
            if re.search(direct_pattern, value):
                continue
            match = re.fullmatch(
                r"(?:严重|高度)?\s*([^，。,.；;：:\n]{1,30}?)\s*(?:严重|高度)?过敏(?:史|反应)?",
                value,
            )
            if not match:
                continue
            for item in re.split(r"[、/和与及]", match.group(1)):
                item = item.strip()
                if (
                    item
                    and item not in GENERIC_ALLERGY_WORDS
                    and not any(token in item for token in ("以前说", "信息", "情况", "体质"))
                ):
                    result.append(item)
        return list(dict.fromkeys(result))

    @staticmethod
    def _preference_mentions(text: str):
        for value, pattern in PREFERENCE_PATTERNS:
            for match in re.finditer(pattern, text):
                yield value, bool(PREFERENCE_NEGATION.search(text[max(0, match.start() - 12):match.start()]))

    @classmethod
    def preferences(cls, text: str) -> list[str]:
        mentions = list(dict.fromkeys(value for value, negated in cls._preference_mentions(text) if not negated))
        explicit_taste = set(mentions) & set(FLAVOR_PREFERENCES) - {"少油", "重油", "少盐"}
        if explicit_taste:
            return mentions
        return list(dict.fromkeys([*mentions, *(CUISINE_TASTES[v] for v in mentions if v in CUISINE_TASTES)]))

    @classmethod
    def preference_revision(cls, text: str) -> tuple[set[str], set[str]]:
        """Return preferences used for a switch and explicitly dropped soft preferences."""
        replacing, removed = set(), set()
        for clause in re.split(r"[，,。；;！？!?\n]", text):
            for value, negated in cls._preference_mentions(clause):
                if negated:
                    removed.add(value)
                elif not PREFERENCE_ADDITION.search(clause) and (
                    DIRECTION_CHANGE.search(text) or PREFERENCE_COMPARISON.search(clause)
                    or clause.strip().startswith(("换", "改")) or value in CUISINE_TASTES
                    or (value in FLAVOR_PREFERENCES and clause.strip() == value)
                    or re.fullmatch(r"(?:我)?(?:想|要)(?:吃|来)(?:点|个)?辣的", clause.strip())
                ):
                    replacing.add(value)
            if replacing & set(CUISINE_TASTES) & set(cls.preferences(clause)):
                replacing.update(cls.preferences(clause))
        return replacing, removed - HARD_PREFERENCES

    @classmethod
    def direction_request(cls, text: str) -> bool:
        replacing, removed = cls.preference_revision(text)
        return bool(DIRECTION_CHANGE.search(text) or replacing or removed)

    @staticmethod
    def joining_member(text: str) -> str | None:
        match = re.search(
            rf"({PROFILE_MARKERS})\s*(?:也(?:要|想|会)?\s*(?:一起)?(?:来)?吃|(?:要|想|会)?一起(?:来)?吃|(?:要|会)参加)"
            rf"|(?:加上|算上)\s*({PROFILE_MARKERS})|把\s*({PROFILE_MARKERS})\s*(?:也)?(?:算上|加进来)",
            text,
        )
        return next(value for value in match.groups() if value) if match else None

    def profile(self, text: str, profile_id: str | None = None) -> UserProfile:
        age = re.search(r"(\d{1,3})\s*岁", text)
        height = re.search(r"(?:身高)?\s*(\d{3}(?:\.\d+)?)\s*(?:cm|厘米)", text, re.I)
        weight = re.search(r"(?:体重)?\s*(\d{2,3}(?:\.\d+)?)\s*(?:kg|公斤|千克)", text, re.I)
        glucose = re.search(r"(?:血糖)\s*(\d+(?:\.\d+)?)", text)
        uric = re.search(r"(?:尿酸)\s*(\d+(?:\.\d+)?)", text)
        bp = re.search(r"(?:血压)?\s*(\d{2,3})\s*[/／]\s*(\d{2,3})", text)
        # Accept both “对花生过敏” and the common shorthand “花生过敏”, while
        # excluding meta phrases such as “按以前的过敏信息推荐”.
        allergens = self._allergens(text)
        cleaned_text, protected_foods = strip_double_negations(text)
        cleaned_text = strip_exception_clauses(cleaned_text)
        protected_norm = {normalize_term(x) for x in protected_foods}
        raw_avoids = self._items(r"(?:不想吃|不能吃|不要吃|忌口|忌食|禁食|不吃|避免|避开|不放|不要放)([^，。,.；;？?！!]{1,30})", cleaned_text)
        extra_avoids = extract_extra_avoids(cleaned_text)
        avoids = [
            item for item in dict.fromkeys([*raw_avoids, *extra_avoids])
            if normalize_term(item) not in protected_norm and item not in protected_foods
        ]
        explicit_diseases = [
            item for item in DISEASES
            if any(not re.search(r'(?:没有|不是|无|否认|不患|取消|撤销)\s*$', text[max(0, m.start() - 8):m.start()]) for m in re.finditer(re.escape(item), text))
        ]
        diseases = list(dict.fromkeys([*explicit_diseases, *extract_implicit_diseases(text)]))
        prefs = list(dict.fromkeys([*self.preferences(cleaned_text), *extract_implicit_preferences(cleaned_text)]))
        sex = "女" if any(item in text for item in ("女性", "女士", "女，", "女。")) else "男" if any(item in text for item in ("男性", "男士", "男，", "男。")) else None
        bmi = None
        if height and weight and float(height.group(1)) > 0:
            bmi = round(float(weight.group(1)) / (float(height.group(1)) / 100) ** 2, 2)
        return UserProfile(
            id=profile_id or f"nl-{uuid.uuid4().hex[:8]}",
            age=int(age.group(1)) if age else None,
            sex=sex,
            height_cm=float(height.group(1)) if height else None,
            weight_kg=float(weight.group(1)) if weight else None,
            health_metrics=HealthMetrics(
                bmi=bmi,
                blood_glucose=float(glucose.group(1)) if glucose else None,
                systolic_bp=float(bp.group(1)) if bp else None,
                diastolic_bp=float(bp.group(2)) if bp else None,
                uric_acid=float(uric.group(1)) if uric else None,
            ),
            diseases=diseases,
            allergens=allergens,
            avoid_ingredients=avoids,
            preferences=prefs,
        )

    @staticmethod
    def unsupported_request(text: str, catalog) -> str | None:
        amount = r"[0-9一二两三四五六七八九十百]+"
        limit = rf"预算(?:约|为|是|最多|不超过|控制在|只有|不高于|在|[:： ])*{amount}|{amount}\s*(?:元|块钱)(?:以内|之内|以下|预算)"
        if not re.search(r"(?:取消|撤销|不限|不设)预算", text) and re.search(limit, text):
            return "目前没有食材价格，无法核算预算。可以先不限制价格吗？请再次附上人数和饮食限制。"
        exact = re.search(
            r"(?:只推荐|只要|只吃|指定|推荐)(?:一|1)?(?:道)?[《「“]?([^，,。；;》」”]{2,50})[》」”]?[，,。；; ]*(?:不允许替代|不允许替换|不能替换|不要替代|不要换菜|不接受替代)",
            text,
        )
        if exact:
            name = exact.group(1).strip()
            if not catalog.find_by_name(name):
                return f"本地菜谱库未找到「{name}」，已按要求停止替代。请核对菜名或允许替换，并重申饮食限制。"
            return f"找到「{name}」。当前自动组餐无法保证只选这一道，是否允许其他合规菜品？请同时提供饮食限制。"
        return None

    def named_profile_segments(self, text: str) -> list[tuple[str, str]]:
        markers = list(re.finditer(PROFILE_MARKERS, text))
        if not markers:
            return []
        segments: list[tuple[str, str]] = []
        prefix = text[: markers[0].start()].strip(" ，。；;")
        if self.has_profile_signal(prefix):
            segments.append(("我", prefix))
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            label = marker.group(0)
            segments.append((label, text[marker.end():end].strip(" ，。；;")))
        return segments

    @staticmethod
    def anonymous_segments(text: str) -> list[str]:
        """Keep conditions for a single diner together, without preset diagnoses."""
        markers = list(re.finditer(
            r"(?:^|[，,。；;、]\s*)(?:其中|还有|另外|另)?(?:一|1)(?:个人|位)(?=有|对|不|没|患|忌|无|[^，,。；;]{1,12}过敏)",
            text,
        ))
        if not markers or re.search(PROFILE_MARKERS, text):
            return []
        if IntentParser.has_profile_signal(text[:markers[0].start()]):
            return []
        return [text[marker.end():markers[i+1].start() if i+1 < len(markers) else len(text)]
                for i, marker in enumerate(markers)]

    def profiles(self, text: str) -> list[UserProfile]:
        anonymous = self.anonymous_segments(text)
        if anonymous:
            profiles = []
            for index, segment in enumerate(anonymous, 1):
                item = self.profile(segment, f"member-{index}")
                item.name = f"成员{index}"
                profiles.append(item)
            return profiles
        structured_profiles, _ = extract_structured_members(text, self.profile)
        return structured_profiles or [self.profile(text)]

    @staticmethod
    def _ingredient_list(value: str) -> list[str]:
        from app.food_identity import food_identity
        value = re.split(r'(?:做|制作|安排|推荐)\s*[一二两三四五六七八九十\d]+\s*道|(?:来|做)一餐', value, maxsplit=1)[0]
        value = re.sub(r"(?:这些|这几样|食材|东西)$", "", value.strip())
        names = []
        lexicon = sorted({*IDENTITY_ALIASES, '水', '盐', '油'}, key=lambda v: (-len(v), v))
        tokens = re.compile('|'.join(re.escape(v) for v in lexicon))
        for item in re.split(r"[、,/，和与及]|还有|以及", value):
            item = item.strip().strip("的 ")
            if not item:
                continue
            matched = list(tokens.finditer(item))
            # Split only an exact complete concatenation of known food names;
            # an unrecognized composite remains explicit, never silently lost.
            if len(matched) > 1 and ''.join(m.group() for m in matched) == item:
                names.extend(food_identity(m.group()) for m in matched)
            else:
                names.append(food_identity(item))
        return list(dict.fromkeys(names))

    def task_constraints(self, text: str, source_turn: int = 0) -> TaskConstraints:
        """Parse meal-task requirements separately from persistent health facts."""
        result = TaskConstraints(source_turn=source_turn)
        result.required_cuisines = self.requested_cuisines(text)
        if cuisine_release_action(text):
            result.clear_fields.append("required_cuisines")
        available = re.search(
            r"(?:(?:家里(?:现在)?|冰箱里(?:现在)?)(?:就|只)?(?:剩(?:下)?|有)|(?:就|只)?剩(?:下)?)\s*([^。；;，,]{2,50}?)(?:了|$|[，,])",
            text,
        )
        only_use = re.search(r"(?:只用|只能用)\s*([^。；;，,]{2,50})", text)
        if only_use and result.required_cuisines and CUISINE_MENTION.match(only_use.group(1)):
            only_use = None
        matched = only_use or available
        if only_use and re.match(r"这些|以上|现有", only_use.group(1)):
            matched = available
        if matched:
            result.available_ingredients = self._ingredient_list(matched.group(1))
            result.only_use_available = bool(result.available_ingredients)

        if re.search(r'(?:要能当|能当|要当|必须当|能作为|作为|当作)正餐', text) and not re.search(r'正餐(?:吗|[？?])', text):
            # An explicit self-contained meal needs a staple; inventory cannot
            # turn three egg dishes into a self-contained meal.
            result.required_roles.append(CourseRole.STAPLE)

        missing = re.search(r'(?:家里|冰箱里|手头)(?:现在)?(?:已)?(?:没有|没了|没)\s*([^，。；;！？?]{1,20})', text)
        if missing:
            result.unavailable_ingredients = self._ingredient_list(missing.group(1))
        if re.search(r'(?:想吃|要吃|想来|要来)(?:一份|一点|点)?拌面', text):
            result.required_roles.append(CourseRole.STAPLE)
            result.required_staple_types.append('拌面')
        if re.search(r"想吃(?:点)?面|吃面|要(?:有|一份)?面食|必须有面", text):
            result.required_roles.append(CourseRole.STAPLE)
            result.required_staple_types.append("面")

        option_tokens = "鱼|鸡翅|鸡肉|牛肉|猪肉|虾|排骨|豆腐"
        options = re.search(rf"({option_tokens})\s*(?:或者|或)\s*({option_tokens})", text)
        if options:
            result.main_course_options = [normalize_term(options.group(1)), normalize_term(options.group(2))]
            result.required_roles.append(CourseRole.MEAT_MAIN)

        dishes_one_soup = re.search(r"([一二两三四五六七八九十\d]+)\s*菜\s*一\s*汤", text)
        if dishes_one_soup:
            dish_number = dishes_one_soup.group(1)
            result.meal_template = "four_dishes_one_soup" if dish_number in {"四", "4"} else "dishes_one_soup"
            result.required_roles.append(CourseRole.SOUP)
            result.required_role_counts[CourseRole.SOUP] = 1
        dessert_mentions = re.finditer(r"甜品|甜点|饭后甜|餐后甜", text)
        if any(
            not re.search(r"(?:不要|不想|不再|不需要|别|无需|取消)\s*$", text[max(0, match.start() - 5):match.start()])
            for match in dessert_mentions
        ):
            result.required_roles.append(CourseRole.DESSERT)
        if any(token in text for token in ("宴请", "请客", "家宴", "一桌菜", "组一桌", "稍微正式", "设计一桌菜")):
            result.occasion = next((token for token in ("宴请", "请客", "正式") if token in text), "宴请")
            result.meal_template = result.meal_template or "banquet"
        if any(token in text for token in ("牙口不好", "不好咬", "老人吃不动", "软一点", "软烂")):
            result.texture_preferences.append("软烂")
        if any(token in text for token in ("简单", "别太复杂", "别太难做", "太麻烦的不行", "好做")):
            result.complexity = "简单"
        # Quantities here describe roles, separately from the total menu size.
        role_terms = {"主食": CourseRole.STAPLE, "荤主菜": CourseRole.MEAT_MAIN, "荤菜": CourseRole.MEAT_MAIN,
                      "素菜": CourseRole.VEGETABLE, "汤羹": CourseRole.SOUP, "汤": CourseRole.SOUP,
                      "凉菜": CourseRole.COLD_DISH, "饮品": CourseRole.BEVERAGE,
                      "甜品": CourseRole.DESSERT, "甜点": CourseRole.DESSERT, "小吃": CourseRole.SNACK}
        for term, role in role_terms.items():
            if re.search(rf"(?:不要|不需要|不吃|禁用|不做){term}", text):
                result.forbidden_roles.append(role)
                continue
            for match in re.finditer(rf"(?<!第)([一二两三四五六七八九十\d]+)\s*(?:道|份|个)?\s*{term}", text):
                n = chinese_number(match.group(1))
                if n and 1 <= n <= 12:
                    prefix = text[max(0, match.start() - 8):match.start()]
                    if re.search(r'(?:不要|别(?:安排|做|来)?|避免)\s*$', prefix):
                        result.max_role_counts[role] = n - 1
                    elif re.search(r'最多|至多|不超过', prefix):
                        result.max_role_counts[role] = n
                    else:
                        result.required_role_counts[role] = n
                        result.required_roles.append(role)
                        if not re.search(r'至少|最少|不少于', prefix):
                            result.max_role_counts[role] = n
            if re.search(rf"(?:必须有|要有|来一道){term}", text):
                result.required_roles.append(role)
            before_quantity = re.search(rf"{term}(?:数量)?(?:改成|改为|要|至少)\s*([一二两三四五六七八九十\d]+)\s*(?:道|份)?", text)
            if before_quantity:
                n = chinese_number(before_quantity.group(1))
                if n and n <= 12:
                    result.required_role_counts[role] = n
                    result.required_roles.append(role)
                    if '至少' not in before_quantity.group(0):
                        result.max_role_counts[role] = n
        if re.search(r'主食(?:不要|别)?重复|别重复(?:安排)?主食', text):
            result.max_role_counts[CourseRole.STAPLE] = 1
        if re.search(r"不(?:太)?甜|不要甜", text):
            result.forbidden_roles.append(CourseRole.DESSERT)
        if "没有烤箱" in text or "不要烤" in text:
            result.forbidden_methods.append("烤")
        if re.search(r"不要油炸|不想油炸|不做油炸|不要炸|不想炸|不做炸", text):
            result.forbidden_methods.append("炸")
        if "蒸箱" in text:
            result.required_methods.append("蒸")
        if "电煮锅" in text:
            result.required_methods.extend(["煮", "炖", "焖", "粥", "汤"])
            result.forbidden_methods.extend(["烤", "炸", "炒", "煎"])
        required_food = r"(?:必须(?:要)?(?:包含|含有|含|使用|用|有|吃|放|加入)|一定(?:要)?(?:包含|含有|使用|用|放|加入)|指定食材[：:]?)"
        for match in re.finditer(required_food + r"\s*([^，,。；;！？?\n]{1,40})", text):
            prefix = text[max(0, match.start()-6):match.start()]
            if re.search(r"(?:不是|不必|无需|不要求)\s*$", prefix) or match[1].rstrip().endswith(("吗","么")):
                continue
            result.required_ingredients.extend(value for value in self._ingredient_list(match[1]) if value not in role_terms)
        for match in re.finditer(r'必须(?!要|包含|含|使用|用|有|吃|放|加入|不)([^，。；;！？?\n]{1,25})', text):
            values = self._ingredient_list(match.group(1))
            if values and all(food_identity(v) in IDENTITY_ALIASES.values() for v in values):
                result.required_ingredients.extend(values)
        for match in re.finditer(r"(?<![不无没别])含(?:有)?([^\s，,。；;！？?\n]{1,16}?)(?:的菜|的早餐|的午餐|的晚餐|的夜宵|的下午茶|菜品|食谱)", text):
            raw_cand = match[1].strip()
            if raw_cand.endswith(("类", "营养", "蛋白", "热量", "钠", "糖", "脂肪", "碳水")):
                continue
            result.required_ingredients.extend(value for value in self._ingredient_list(raw_cand) if value not in role_terms)
        result.required_ingredients = list(dict.fromkeys(result.required_ingredients))
        for clause in re.split(r"[，,。；;！？?\n]", text):
            match = re.search(
                r"(?P<scope>每位用餐者|每个人|每人|人均|单人|整顿饭|整桌|整餐|全桌|全餐|总)?(?:的)?\s*"
                r"钠(?:的)?(?:总含量|含量|摄入量|总量|摄入)?\s*"
                r"(?P<soft>尽量|最好|尽可能|争取|希望|建议|能不能)?\s*"
                r"(?:(?:必须\s*)?(?:(?:不得|不可|不能|不许|不)超过|最高(?:为)?|至多|最多|上限(?:为|是)?[：:]?|≤)"
                r"|(?P<within>必须\s*(?:控制在|限制在)))\s*"
                r"(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>毫克|mg|克|g)(?![A-Za-z])"
                r"(?(within)\s*(?:以内|以下))", clause, re.I
            )
            if not match or match["soft"] or re.search(
                r"(?:尽量|最好|尽可能|争取|希望|建议|能不能)(?:把|让|使)?\s*$", clause[:match.start()]
            ):
                continue
            milligrams = float(match["amount"]) * (1000 if match["unit"].lower() in {"克", "g"} else 1)
            if not math.isfinite(milligrams):
                continue
            field = ("max_sodium_total_mg" if match["scope"] in {"整顿饭","整桌","整餐","全桌","全餐","总"}
                     else "max_sodium_per_person_mg")
            previous = getattr(result, field)
            setattr(result, field, milligrams if previous is None else min(previous, milligrams))
        result.required_roles = list(dict.fromkeys(result.required_roles))
        result.forbidden_roles = list(dict.fromkeys(result.forbidden_roles))
        result.meal_type = extract_meal_type(text)
        result.max_cooking_minutes = extract_time_limit(text)
        return result

    @classmethod
    def dialogue_intent(cls, text: str, recipe_names: tuple[str, ...] = ()) -> str:
        # Questions about registered facts are not declarations of a new
        # allergen, illness or instruction to alter the meal.
        text = re.sub(r"^(?:刚才)?(?:换菜后|换完菜后?|换好菜后)[，,\s]*", "", text)
        explicit_change = re.search(r'推荐|安排|改为|改成|更换|撤销|取消|新增|我对|我患|必须(?:包含|含有)|钠[^，。]{0,12}(?:不得|不可|不能|不)超过', text)
        if not explicit_change and re.search(r'怎么算|如何计算|计算依据|数据来源|营养来源|每100(?:g|克)|每百克|每份.*(?:营养|蛋白|热量|脂肪|碳水|钠|糖|嘌呤)',text,re.I):
            return 'explain_nutrition'
        if not explicit_change and re.search(r'多久|多长时间|几分钟|需要多长|要花多少时间', text):
            return 'ask_menu' if re.search(r'整餐|整桌|这一餐|这顿饭|全部菜|所有菜', text) else 'explain_recipe'
        if not explicit_change and re.search(r'(?:哪些|什么|有啥).*(?:过敏|疾病|忌口|条件|限制)|(?:过敏|疾病|忌口|条件|限制).*(?:哪些|是什么|有啥)', text):
            return 'ask_menu'
        if not explicit_change and not re.search(r'蛋白质|热量|脂肪|碳水|营养|钠|卡路里', text) and re.search(r'(?:这道|那道|第[一二两三四五六七八九十\d]+(?:道|个)).*(?:含不含|有没有|(?<!不)含|(?<!不)有|放了|用了).*(?:吗|[？?])', text):
            return 'explain_recipe'
        if re.search(r"开始新餐|新的一餐|下一餐|重新开始|另开一餐", text):
            return "new_meal"
        if cuisine_release_action(text):
            return "update_conditions" if cls.requested_cuisines(text) else "remove_condition"
        if any(t in text for t in ("都不要", "全部换", "重新推荐", "推翻这个方案", "整餐重做", "整桌重做")):
            return "full_replan"
        if re.search(r"取消|撤销|不再限制|解除|不限(?:制)?餐次|不分餐次|不限早午晚餐|可以吃[^，,。；;]{1,10}了|不过敏|没有高血压|没有糖尿病|没有痛风", text):
            if re.search(r"不限(?:制)?餐次|不分餐次|不限早午晚餐", text) and re.search(r"推荐|安排|设计菜单|必须|不超过", text):
                return "update_conditions"
            if (
                not re.search(r"取消|撤销|不再限制|解除", text)
                and re.search(r"推荐|安排|规划|设计菜单", text)
                and re.search(r"不过敏|不是对[^，,。；;]{1,15}过敏", text)
            ):
                return "update_conditions"
            return "remove_condition"
        if detect_relative_replace(text):
            return "replace"
        if re.search(r"鱼类菜品换成鸡肉|其中一道菜换成鸡肉|把其中一道菜换成鸡肉", text):
            return "replace"
        if re.search(r"换一种做法|改一种做法|不要油炸|不想油炸|不做油炸", text):
            return "update_conditions"
        if re.search(r"减少(?:一点|一些)?主食|主食(?:少|减)一点", text):
            return "update_conditions"
        if re.search(r"(?:最开始|第一轮|最初).*(?:什么|哪道|第一道)", text):
            return "ask_menu"
        if re.search(r"(?:哪道|什么|还有[^，。]{0,8}吗|含不含|有没有)[^，。]{0,16}[？?]?$", text) and not re.search(r"换成|换为|改成|改为|把.+换|重换", text):
            return "ask_menu"
        cleaned_swap_text = re.sub(r"去掉(?:虾壳|虾线|壳|皮|核|籽|骨|刺|根|蒂|头|尾|内脏)", "", text)
        swap = re.search(r"换|不要这|去掉|改成|改为", cleaned_swap_text)
        subject = REPLACEMENT_TARGET_SEPARATOR.split(cleaned_swap_text, maxsplit=1)[0]
        if swap and (DISH_REFERENCE.search(subject) or any(name in subject for name in recipe_names)):
            return "replace"
        if CUISINE_QUESTION.search(text) and not explicit_change and not cls.requested_cuisines(text):
            return "ask_menu"
        if cls.requested_cuisines(text):
            return "update_conditions"
        if cls.direction_request(text) and not re.search(r"是否|什么意思|怎么做|如何做|怎么煮|怎么炒", text):
            return "update_conditions"
        if re.search(r"换|不要这|去掉", cleaned_swap_text) and not re.search(r"推荐|安排|规划|设计菜单", text):
            return "replace"
        if re.search(r'推荐|安排|规划|设计菜单', text) and not re.search(r'怎么做|如何做|有哪些食材|哪些原料', text):
            return 'update_conditions'
        if re.search(r"(?:做法|整体|口味|营养).*(?:一点|一些|改成|改为|调整|要简单)|别太复杂|别太难做|(?:再|更)(?:简单|清淡|少油|少盐)", text):
            return "update_conditions"
        if re.search(r'(?:用|含|有).*(?:哪些|什么).*(?:食材|原料)|(?:哪些|什么)(?:食材|原料)|食材(?:清单|是)|原料(?:清单|是)', text):
            return "explain_recipe"
        if re.search(r"怎么做|如何做|做法|步骤|怎么煮|怎么炒", text):
            return "explain_recipe"
        if not explicit_change and re.search(r'(?:蛋白|热量|脂肪|碳水|钠|糖|嘌呤|营养).*(?:怎么算|如何计算|计算依据|数据来源)|(?:单份|每份).*(?:重量|多重|多少)',text):
            return 'explain_nutrition'
        if re.search(r"为什么|为何|解释.*(?:营养|热量|蛋白|钠)|(?:营养|热量|蛋白|钠).*(?:多少|怎样|如何|[？?])|多少钠|适合.*[？?]|能当正餐[吗？?]|能作为正餐[吗？?]|能不能|能吃吗|可以吃吗", text) and not re.search(r"安排|推荐|做\d+道|改成|增加|减少|我有|我患|我对", text):
            return "explain_nutrition"
        if re.search(r"菜单.*(?:什么|哪些|几道)|当前菜单|(?:现在|当前).*(?:条件|忌口|限制)|(?:刚才|最开始|第一轮|最初).*(?:什么|哪道|第一道)|这道.*[？?]", text):
            return "ask_menu"
        return "update_conditions"

    @classmethod
    def has_profile_signal(cls, text: str) -> bool:
        if re.search(r"\d{1,3}\s*岁|过敏|糖尿病|高血压|痛风|高尿酸|不想吃|不能吃|不要吃|忌口|不吃|身高|体重", text):
            return True
        if extract_implicit_diseases(text) or extract_implicit_preferences(text) or extract_extra_avoids(text) or extract_exception_avoids(text):
            return True
        return any(d in text for d in DISEASES) or bool(cls.preferences(text)) or any(
            not PREFERENCE_NEGATION.search(text[max(0, match.start() - 12):match.start()])
            for match in re.finditer(r"软烂|补气血|养胃|均衡营养", text)
        )


def chinese_number(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    values = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if value in values:
        return values[value]
    if "十" in value:
        left, right = value.split("十", 1)
        return values.get(left, 1) * 10 + values.get(right, 0)
    return None
