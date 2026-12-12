"""Unified semantic NLU module for Chinese multi-turn meal planning.

Combines deterministic clause slicing, member attribution, negation/exception scope,
implicit health/flavor inference, relative dish reference, and departure detection
behind one structured entry point.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from app.constraints import normalize_term
from app.food_identity import food_identity
from app.models import CourseRole, SessionState, TaskConstraints, UserProfile

_DISEASES = ("糖尿病", "高血糖", "高血压", "低血压", "高血脂", "痛风", "高尿酸", "脂肪肝", "肾病")
_PREF_NEGATION = re.compile(r"(?:不要(?:吃)?|不想(?:吃)?|不再|不用|不必|别(?:太|做)?|无需|取消|撤销)(?:那么|这么|太|过于|很)?\s*$")


def _cn_num(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    values = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if value in values:
        return values[value]
    if "十" in value:
        left, right = value.split("十", 1)
        return values.get(left, 1) * 10 + values.get(right, 0)
    return None


# Longest markers first so "我女朋友" / "女朋友" never truncate to "朋友".
CANONICAL_MEMBER_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"我爸妈|爸妈|父母", ("父亲", "母亲")),
    (r"我女朋友|女朋友|女友", ("女朋友",)),
    (r"我男朋友|男朋友|男友", ("男朋友",)),
    (r"我老婆|老婆|妻子|媳妇|太太", ("妻子",)),
    (r"我老公|老公|丈夫|先生", ("丈夫",)),
    (r"我爸|爸爸|父亲", ("父亲",)),
    (r"我妈|妈妈|母亲", ("母亲",)),
    (r"爱人|伴侣", ("爱人",)),
    (r"爷爷", ("爷爷",)),
    (r"奶奶", ("奶奶",)),
    (r"外公|姥爷", ("外公",)),
    (r"外婆|姥姥", ("外婆",)),
    (r"小孩|小朋友|孩子|宝宝|儿子|女儿", ("孩子",)),
    (r"同事", ("同事",)),
    (r"朋友", ("朋友",)),
)

EXPANDED_PROFILE_MARKERS = (
    r"(?:我爸妈|爸妈|父母|我女朋友|女朋友|女友|我男朋友|男朋友|男友|"
    r"我老婆|老婆|妻子|媳妇|太太|我老公|老公|丈夫|先生|"
    r"我爸|爸爸|父亲|我妈|妈妈|母亲|爱人|伴侣|"
    r"爷爷|奶奶|外公|姥爷|外婆|姥姥|"
    r"小孩|小朋友|孩子|宝宝|儿子|女儿|同事|朋友)"
)

EXTRA_FOOD_PARTS = frozenset({
    "鸡皮", "猪皮", "鸭皮", "鱼皮", "肥肉", "五花肉", "内脏", "动物内脏",
    "海鲜", "香菜", "葱", "姜", "蒜", "辣椒", "辣", "羊肉", "牛肉", "猪肉",
    "鸡肉", "鸭肉", "鱼", "鱼肉", "虾", "蟹", "螃蟹", "豆腐", "豆制品",
})

IMPLICIT_DISEASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("高血压", re.compile(r"血压(?:有点|偏|稍微|略|比较|一直|有点儿)?高|血压高")),
    ("高血糖", re.compile(r"血糖(?:有点|偏|稍微|略|比较|一直|有点儿)?高|血糖高")),
    ("高尿酸", re.compile(r"尿酸(?:有点|偏|稍微|略|比较|一直|有点儿)?高|尿酸高")),
    ("高血脂", re.compile(r"血脂(?:有点|偏|稍微|略|比较|一直|有点儿)?高|血脂高")),
)

IMPLICIT_PREFERENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("减脂", re.compile(r"减肥|瘦身|减重|控制体重|减脂")),
    ("少油", re.compile(r"低脂|别太有负担|不要太有负担|没负担|不要太油|别太油|不想吃太油|不油腻|少油")),
    ("低糖", re.compile(r"控糖|低糖|少糖|无糖|别太甜|不要太甜|不想吃太甜")),
    ("少盐", re.compile(r"低盐|少盐|控盐|控钠|低钠|少钠|别太咸|不要太咸|不能太咸|做得淡|淡一点|淡些|口味淡")),
    ("清淡", re.compile(r"清淡|做得淡|淡一点|淡些|口味淡")),
    ("重口味", re.compile(r"有味道|提味|下饭|重口味|重口(?!味)")),
    ("少刺", re.compile(r"(?:不喜欢|不要|讨厌|怕|避开|不爱)刺多|刺少|少刺|无刺")),
    ("养胃", re.compile(r"养胃|好消化|易消化")),
    ("暖胃", re.compile(r"暖胃")),
    ("软烂", re.compile(r"软烂|牙口不好|不好咬|老人吃不动|软一点")),
    ("高蛋白", re.compile(r"高蛋白")),
    ("清爽", re.compile(r"清爽")),
    ("家常", re.compile(r"家常")),
)

MEAL_TYPE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("早餐", ("早餐", "早饭", "早上", "明早", "清晨")),
    ("午餐", ("午餐", "午饭", "中午", "午间")),
    ("晚餐", ("晚餐", "晚饭", "今晚", "晚上", "晚间")),
    ("下午茶", ("下午茶", "茶点")),
    ("夜宵", ("夜宵", "宵夜")),
    ("加餐", ("加餐",)),
)

DOUBLE_NEG_AVOID_RE = re.compile(
    r"(?:不是|并非|并不是|倒不是)\s*(?:不吃|不能吃|不想吃|不要吃|忌口|不碰)\s*([^，,。；;！？!]{1,12})"
)
DOUBLE_NEG_ALLERGEN_RE = re.compile(
    r"(?:(?:我|本人|他|她|大家)?(?:不是|并非|并不是)\s*对\s*[^，,。；;！？!]{1,20}?过敏)"
    r"|(?:[^，,。；;！？!]*(?:不过敏|没有过敏|并非[^，,。；;！？!]*过敏)[^，,。；;！？!]*)"
)
EXCEPTION_SCOPE_RE = re.compile(
    rf"除了\s*(?P<member>{EXPANDED_PROFILE_MARKERS}|我|本人)\s*(?:之外|以外|外)?[，,\s]*"
    r"(?:其他人|别人|大家|其余人|剩下的人|所有人都?)?(?:都)?(?:能|可以|喜欢|爱|会)?\s*"
    r"(?P<action>吃辣|吃[^，,。；;！？!]{1,10})"
)
ALLOW_EXCLUDE_RE = re.compile(
    r"(?P<excluded>[^\s，,。；;！？!的]{1,10}?)\s*(?:就算了|算了吧?|免了吧?|不要了)"
)
STANDALONE_DONT_WANT_RE = re.compile(
    r"(?:也)?不要\s*([^\s，,。；;！？!也]{1,12})"
)
RELATIVE_LOCK_REPLACE_RE = re.compile(
    r"(?P<keep>上一道|前一道|刚才那道|那道|这道|第[一二两三四五六七八九十\d]+道)(?:菜)?[^，,。；;]{0,10}"
    r"(?:挺好|不错|很好|可以|喜欢|满意|保留|留下|别换|不用换)[^，,。；;]*[，,\s]*"
    r"(?:另外|其余|剩下|其他)(?:的)?(?:[一二两三四五六七八九十\d]+(?:道|个)?)?(?:都)?(?:换掉|换了|替换|重换|更换|换一换)"
)
MEMBER_DEPARTURE_RE = re.compile(
    rf"(?P<who>他|她|{EXPANDED_PROFILE_MARKERS})\s*(?:今天|今晚|中午|早上)?(?:也)?(?:不吃了|不来吃了|不来了|走了|不一起吃了|退出了?)"
)
REMAINING_DINERS_RE = re.compile(
    r"(?:剩下|就剩|只剩|还有)(?:我们|咱们)?\s*([一二两三四五六七八九十\d]+)\s*(?:个?人|位|口|个)(?!菜|道)"
)


@dataclass
class SemanticMember:
    canonical_name: str
    raw_labels: list[str] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    avoid_ingredients: list[str] = field(default_factory=list)
    diseases: list[str] = field(default_factory=list)
    preferences: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


@dataclass
class DepartureAction:
    raw_who: str
    canonical_who: str | None  # None if ambiguous pronoun ("他"/"她")
    remaining_diner_count: int | None = None
    ambiguous: bool = False


@dataclass
class RelativeReplaceAction:
    keep_reference: str
    replace_others: bool = True


@dataclass
class ParsedUtterance:
    raw_text: str
    clauses: list[str] = field(default_factory=list)
    members: list[SemanticMember] = field(default_factory=list)
    inferred_diner_count: int | None = None
    meal_type: str | None = None
    max_cooking_minutes: int | None = None
    explicit_sodium_control: bool = False
    double_negated_foods: list[str] = field(default_factory=list)
    departure: DepartureAction | None = None
    relative_replace: RelativeReplaceAction | None = None
    needs_clarification: bool = False
    clarification_prompt: str | None = None


def canonical_member_roles(token: str) -> tuple[str, ...]:
    token = token.strip()
    if token in {"我", "本人", "自己"}:
        return ("本人",)
    for pattern, roles in CANONICAL_MEMBER_PATTERNS:
        if re.fullmatch(pattern, token):
            return roles
    return (token,)


def _is_known_food(term: str) -> bool:
    cleaned = term.strip()
    if not cleaned:
        return False
    if cleaned in EXTRA_FOOD_PARTS:
        return True
    from app.intent import _known_food_vocab
    vocab = _known_food_vocab()
    return (
        cleaned in vocab
        or food_identity(cleaned) in vocab
        or normalize_term(cleaned) in vocab
    )


def strip_double_negations(text: str) -> tuple[str, list[str]]:
    """Remove double-negated food avoidance phrases so they cannot turn into false avoids."""
    protected: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        food = match.group(1).strip()
        if food:
            protected.append(food)
            if "辣" in food:
                protected.append("辣椒")
        return ""

    cleaned = DOUBLE_NEG_AVOID_RE.sub(_repl, text)
    return cleaned, list(dict.fromkeys(protected))


def strip_negated_allergens(text: str) -> str:
    """Remove explicitly negated allergy declarations before positive allergen extraction."""
    # Split adjacent positive/negative allergy clauses even without punctuation.
    cleaned = re.sub(
        r"(?<=过敏)(?:但是|但|却|而|不过|同时|以及|和|也)?(?=[^，,。；;过]{1,30}过敏)",
        "，",
        text,
    )
    cleaned = re.sub(
        r"(?<=不过敏)(?:但是|但|却|而|不过|同时|以及|和|也)?",
        "，",
        cleaned,
    )
    cleaned = re.sub(r"(?:但是|但|却|而)(?=(?:我)?(?:还|也|是)?(?:对)?[^，,。；;]{1,20}过敏)", "，", cleaned)
    parts = [p.strip() for p in re.split(r"[，,。；;！？!\n]", cleaned) if p.strip()]
    kept: list[str] = []
    for part in parts:
        if re.search(r"(?:不是|并非|并不是)\s*(?:对)?[^，,。；;]{0,20}过敏", part):
            continue
        if re.search(r"不过敏|没有过敏", part):
            continue
        kept.append(part)
    return "，".join(kept)


def extract_meal_type(text: str) -> str | None:
    if re.search(r"不限(?:制)?餐次|不分餐次|不限早午晚餐", text):
        return None
    for label, aliases in MEAL_TYPE_ALIASES:
        alias_pat = "|".join(re.escape(a) for a in aliases)
        if any(a in text for a in aliases) and not re.search(
            rf"(?:取消|撤销|解除|不限|不分|不要|去掉)[^，。；;]{{0,6}}(?:{alias_pat})",
            text,
        ):
            return label
    return None


def extract_time_limit(text: str) -> int | None:
    if re.search(r"半(?:个)?小时", text):
        return 30
    if "一刻钟" in text:
        return 15
    match = re.search(r"(\d+)\s*(分钟|小时)", text)
    if match:
        val = int(match.group(1))
        return val * 60 if match.group(2) == "小时" else val
    zh = re.search(r"([一二两三四五六七八九十]+)\s*分钟", text)
    if zh:
        return _cn_num(zh.group(1))
    return None


def extract_implicit_diseases(text: str) -> list[str]:
    found: list[str] = []
    for disease, pattern in IMPLICIT_DISEASE_PATTERNS:
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 6):match.start()]
            if not re.search(r"(?:没有|不是|无|否认|不患|取消|撤销)\s*$", prefix):
                found.append(disease)
                break
    return list(dict.fromkeys(found))


def extract_implicit_preferences(text: str) -> list[str]:
    found: list[str] = []
    for pref, pattern in IMPLICIT_PREFERENCE_PATTERNS:
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 10):match.start()]
            if pref in {"清淡", "清爽", "重口味", "高蛋白", "家常"} and _PREF_NEGATION.search(prefix):
                continue
            found.append(pref)
            break
    # Combined inference: "血压有点高" + "淡一点" => 少盐 + 清淡
    if "高血压" in extract_implicit_diseases(text) and any(t in text for t in ("淡一点", "淡些", "做得淡", "清淡")):
        if "少盐" not in found:
            found.append("少盐")
    return list(dict.fromkeys(found))


def extract_extra_avoids(text: str) -> list[str]:
    """Extract granular allow/exclude ('鸡皮就算了') and standalone '不要海鲜' food avoids."""
    cleaned, _ = strip_double_negations(text)
    avoids: list[str] = []
    # 1. Granular 'X就算了'
    for match in ALLOW_EXCLUDE_RE.finditer(cleaned):
        cand = match.group("excluded").strip()
        cand = re.sub(r"^(?:但是|但|不过|只是|就是|至于|还有|另外)", "", cand).strip()
        if _is_known_food(cand):
            avoids.append(cand)
    # 2. Standalone '不要X' (excluding cooking methods, tastes, roles, demonstratives)
    non_food_dont = re.compile(
        r"^(?:太|很|过于|这么|那么)?(?:油|油腻|咸|甜|辣|淡|烤|炸|油炸|煎|炒|煮|炖|蒸|"
        r"主食|汤|甜品|甜点|凉菜|饮品|小吃|这|那|这个|那个|全部|都|再|放|加|用|吃|做|替代|替换|换)"
    )
    for match in STANDALONE_DONT_WANT_RE.finditer(cleaned):
        raw = match.group(1).strip()
        if not raw or non_food_dont.match(raw):
            continue
        for token in re.split(r"[、/和与及]", raw):
            token = token.strip()
            if token and _is_known_food(token) and token not in {"辣"}:
                avoids.append(token)
    return list(dict.fromkeys(avoids))


def extract_exception_avoids(text: str) -> list[tuple[str, list[str], list[str]]]:
    """Return [(canonical_member, avoids, preferences)] for '除了X，其他人都能吃Y'."""
    results: list[tuple[str, list[str], list[str]]] = []
    for match in EXCEPTION_SCOPE_RE.finditer(text):
        member_raw = match.group("member").strip()
        action = match.group("action").strip()
        roles = canonical_member_roles(member_raw)
        avoids: list[str] = []
        prefs: list[str] = []
        if "辣" in action:
            avoids.append("辣椒")
            prefs.append("不辣")
        elif action.startswith("吃"):
            food = action[1:].strip()
            if _is_known_food(food):
                avoids.append(food)
        if avoids or prefs:
            for role in roles:
                results.append((role, avoids, prefs))
    return results


def strip_exception_clauses(text: str) -> str:
    return EXCEPTION_SCOPE_RE.sub("", text)


def detect_relative_replace(text: str) -> RelativeReplaceAction | None:
    match = RELATIVE_LOCK_REPLACE_RE.search(text)
    if not match:
        return None
    return RelativeReplaceAction(keep_reference=match.group("keep"), replace_others=True)


def detect_departure(text: str) -> DepartureAction | None:
    dep = MEMBER_DEPARTURE_RE.search(text)
    rem = REMAINING_DINERS_RE.search(text)
    if not dep and not rem:
        return None
    remaining = _cn_num(rem.group(1)) if rem else None
    if dep:
        raw_who = dep.group("who").strip()
        if raw_who in {"他", "她"}:
            return DepartureAction(
                raw_who=raw_who,
                canonical_who=None,
                remaining_diner_count=remaining,
                ambiguous=True,
            )
        roles = canonical_member_roles(raw_who)
        return DepartureAction(
            raw_who=raw_who,
            canonical_who=roles[0] if roles else raw_who,
            remaining_diner_count=remaining,
            ambiguous=False,
        )
    return None


def resolve_relative_replace(
    action: RelativeReplaceAction,
    state: SessionState,
) -> tuple[list[str], list[str], str | None]:
    """Return (lock_ids, replace_ids, error) for '上一道挺好的，另外两个换掉'."""
    last_ids = list(state.last_recipe_ids)
    if len(last_ids) < 2:
        return [], [], "当前菜单菜品不足，无法保留一道并替换其余菜品。"
    ref = action.keep_reference
    keep_id: str | None = None
    ordinal = re.search(r"第([一二两三四五六七八九十\d]+)道", ref)
    if ordinal:
        idx = (_cn_num(ordinal.group(1)) or 0) - 1
        if 0 <= idx < len(last_ids):
            keep_id = last_ids[idx]
        else:
            return [], [], f"当前菜单共{len(last_ids)}道，请说明有效的序号。"
    elif ref in {"上一道", "前一道", "刚才那道", "那道", "这道"}:
        referenced = [rid for rid in state.last_referenced_recipe_ids if rid in last_ids]
        if len(referenced) == 1:
            keep_id = referenced[0]
        else:
            # Default to the first dish when the user refers to the top/previous dish on the menu.
            keep_id = last_ids[0]
    if not keep_id:
        return [], [], "请说明要保留哪一道菜（菜名或序号）。"
    replace_ids = [rid for rid in last_ids if rid != keep_id]
    return [keep_id], replace_ids, None


def extract_structured_members(text: str, profile_parser) -> tuple[list[UserProfile], int | None]:
    """Parse multi-person natural language into deduplicated canonical UserProfiles.

    Handles:
    - Opening group introductions ('今天我爸妈和我女朋友一起吃饭', '我和我老婆还有我妈一起吃晚饭', '我和男朋友吃午饭')
    - Repeated member mentions ('我爸妈...我爸有高血压，我妈不能吃海鲜') merged into one profile per person
    - Same-utterance pronoun anaphora ('我和男朋友吃午饭，他对花生过敏，我最近在减脂')
    - Exception scope ('除了我爸，其他人都能吃辣')
    - Self clauses ('我什么都可以', '我最近在减脂', '我吃清淡一点')
    """
    marker_re = re.compile(EXPANDED_PROFILE_MARKERS)
    if not marker_re.search(text):
        return [], None

    members: dict[str, SemanticMember] = {}
    order: list[str] = []

    def ensure_member(canonical: str, raw: str = "") -> SemanticMember:
        if canonical not in members:
            members[canonical] = SemanticMember(canonical_name=canonical)
            order.append(canonical)
        if raw and raw not in members[canonical].raw_labels:
            members[canonical].raw_labels.append(raw)
        return members[canonical]

    # 1. Handle exception scopes first ('除了我爸，其他人都能吃辣')
    for canonical, avoids, prefs in extract_exception_avoids(text):
        m = ensure_member(canonical)
        m.avoid_ingredients = list(dict.fromkeys([*m.avoid_ingredients, *avoids]))
        m.preferences = list(dict.fromkeys([*m.preferences, *prefs]))
        m.evidence.append(text)

    working = strip_exception_clauses(text)
    clauses = [c.strip() for c in re.split(r"[，,。；;！？!\n]", working) if c.strip()]

    # Track the most recent non-self member for same-sentence '他/她' anaphora.
    last_non_self: str | None = None
    intro_self_mentioned = False

    for clause in clauses:
        # Skip purely global task clauses (dish counts, meal template, time limits) when no member marker is present
        markers = list(marker_re.finditer(clause))
        if markers:
            # Check if clause is a group intro like "今天我爸妈和我女朋友一起吃饭" or "我和我老婆还有我妈一起吃晚饭"
            is_intro = bool(re.search(r"一起(?:吃饭|吃晚饭|吃午饭|吃早饭|吃晚餐|吃午餐|吃早餐|聚餐)|吃(?:早|午|晚)?饭|吃(?:早|午|晚)餐", clause)) and not (
                any(d in clause for d in _DISEASES)
                or extract_implicit_diseases(clause)
                or re.search(r"过敏|不吃|不能吃|不想吃|忌口|不要|减肥|减脂|偏高|有点高|牙口|软一点", clause)
            )
            if is_intro:
                if re.search(r"(?:^|今天|今晚|中午|早上)我(?:和|跟|与|爸妈|老婆|老公|女朋友|男朋友)", clause):
                    intro_self_mentioned = True
                for m_match in markers:
                    for role in canonical_member_roles(m_match.group(0)):
                        ensure_member(role, m_match.group(0))
                        last_non_self = role
                if intro_self_mentioned:
                    ensure_member("本人", "我")
                continue

            # Otherwise split clause by markers
            prefix = clause[:markers[0].start()].strip()
            if prefix and re.match(r"^(?:我|本人|自己)", prefix):
                p_prof = profile_parser(prefix)
                if any((p_prof.allergens, p_prof.avoid_ingredients, p_prof.diseases, p_prof.preferences)):
                    m_self = ensure_member("本人", "我")
                    m_self.clauses.append(prefix)
            for idx, m_match in enumerate(markers):
                end = markers[idx + 1].start() if idx + 1 < len(markers) else len(clause)
                seg = clause[m_match.end():end].strip()
                roles = canonical_member_roles(m_match.group(0))
                for role in roles:
                    m_obj = ensure_member(role, m_match.group(0))
                    if seg:
                        m_obj.clauses.append(seg)
                    last_non_self = role
            continue

        # Clause without explicit role marker: check '我...' or '他/她...'
        if re.match(r"^(?:我|本人|自己)(?!们)", clause):
            if re.search(r"什么都可以|都可以|不挑|随意|没忌口|没有忌口", clause):
                ensure_member("本人", "我")
            else:
                p_prof = profile_parser(clause)
                if any((p_prof.allergens, p_prof.avoid_ingredients, p_prof.diseases, p_prof.preferences)):
                    m_self = ensure_member("本人", "我")
                    m_self.clauses.append(clause)
        elif re.match(r"^(?:他|她)(?!们)", clause) and last_non_self:
            m_ref = ensure_member(last_non_self)
            m_ref.clauses.append(clause[1:].strip())
        elif len(order) == 1:
            # Single named member in the utterance (e.g., "我妈血压有点高，做得淡一点")
            # Attach continuation preference/condition clauses that don't start a global task request
            if not re.match(r"^(?:给我们|帮我|请)?(?:推荐|安排|规划|设计|来|做)[一二两三四五六七八九十\d]*道", clause):
                p_prof = profile_parser(clause)
                if any((p_prof.allergens, p_prof.avoid_ingredients, p_prof.diseases, p_prof.preferences)):
                    members[order[0]].clauses.append(clause)

    # Build deduplicated profiles; preserve user's singular label when unambiguous (e.g. "我妈", "我爸").
    plural_tokens = {"我爸妈", "爸妈", "父母"}
    profiles: list[UserProfile] = []
    for idx, canonical in enumerate(order, start=1):
        sem = members[canonical]
        combined_text = "，".join(sem.clauses)
        parsed = profile_parser(combined_text, f"nl-{idx}") if combined_text else UserProfile(id=f"nl-{idx}")
        singular_labels = [lbl for lbl in sem.raw_labels if lbl not in plural_tokens]
        if singular_labels and canonical not in {"本人"}:
            parsed.name = singular_labels[0]
        else:
            parsed.name = canonical
        parsed.allergens = list(dict.fromkeys([*sem.allergens, *parsed.allergens]))
        parsed.avoid_ingredients = list(dict.fromkeys([*sem.avoid_ingredients, *parsed.avoid_ingredients]))
        parsed.diseases = list(dict.fromkeys([*sem.diseases, *parsed.diseases]))
        parsed.preferences = list(dict.fromkeys([*sem.preferences, *parsed.preferences]))
        profiles.append(parsed)

    inferred_diners = len(profiles) if len(profiles) >= 2 else None
    return profiles, inferred_diners


class SemanticParser:
    """Unified semantic entry point wrapping deterministic rules and structured context."""

    def parse(self, text: str, intent_parser, state: SessionState | None = None) -> ParsedUtterance:
        cleaned_text, protected_foods = strip_double_negations(text)
        clauses = [c.strip() for c in re.split(r"[，,。；;！？!\n]", text) if c.strip()]
        meal_type = extract_meal_type(text)
        max_minutes = extract_time_limit(text)
        explicit_sodium = bool(
            re.search(
                r"控钠|控盐|低钠|少钠|无盐|低盐|少盐|别太咸|不要太咸|不能太咸|(?:别|不要|少|不)(?:放|加)(?:太多)?盐",
                text,
            )
            and not re.search(r"(?:不用|不要|别|无需|取消|撤销|解除)\s*(?:控钠|控盐|低钠|少盐|低盐)", text)
        )
        departure = detect_departure(text)
        relative_replace = detect_relative_replace(text)
        profiles, inferred_diners = extract_structured_members(text, intent_parser.profile)

        result = ParsedUtterance(
            raw_text=text,
            clauses=clauses,
            inferred_diner_count=inferred_diners,
            meal_type=meal_type,
            max_cooking_minutes=max_minutes,
            explicit_sodium_control=explicit_sodium,
            double_negated_foods=protected_foods,
            departure=departure,
            relative_replace=relative_replace,
        )
        for p in profiles:
            result.members.append(
                SemanticMember(
                    canonical_name=p.name or p.id,
                    allergens=list(p.allergens),
                    avoid_ingredients=list(p.avoid_ingredients),
                    diseases=list(p.diseases),
                    preferences=list(p.preferences),
                )
            )
        if departure and departure.ambiguous and state and len(state.profiles) > 1:
            names = "、".join(p.name or p.id for p in state.profiles)
            rem_hint = f"并按{departure.remaining_diner_count}人" if departure.remaining_diner_count else ""
            result.needs_clarification = True
            result.clarification_prompt = (
                f"无法仅凭「{departure.raw_who}」确定哪位成员不再用餐（当前成员：{names}）。"
                f"请说明不吃的是哪位成员，确认后我将移除该成员{rem_hint}重新规划，以免误删其他成员的过敏或健康限制。"
            )
        return result
