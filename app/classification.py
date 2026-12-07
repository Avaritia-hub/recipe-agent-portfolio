"""One classification contract for metadata, retrieval documents and planning."""
from __future__ import annotations

import re
from app.models import CourseRole, Recipe
from app.ingredients import ANIMAL_FOOD_TERMS, FOOD_ALIASES
from app.food_identity import food_identity, FOOD_RECORDS

RULE_VERSION = "course-role-and-cleaning-v12"
METADATA_SOURCE = "controlled-" + RULE_VERSION
DESSERT = ("蛋糕", "布丁", "冰淇淋", "慕斯", "果冻", "奶冻", "双皮奶", "曲奇", "饼干", "糖水", "甜汤", "马卡龙", "泡芙", "雪媚娘", "月饼", "冰皮", "豆沙", "糯米糍", "麻薯", "青团", "甜品", "甜点", "蛋挞", "挞", "舒芙蕾", "糯糕", "松糕", "米糕", "年糕甜", "布朗尼")
ANIMAL = ("鸡肉", "鸡腿", "鸡翅", "鸡胸", "鸭", "鹅", "猪", "牛肉", "牛排", "牛腩", "羊", "鱼", "虾", "蟹", "排骨", "带子", "鲍鱼", "花蛤", "鱿鱼", "章鱼", "贝", "牡蛎", "海螺", "响螺", "鸡蛋", "蛋液", "蛋清", "蛋黄")
PLANT_MAINS = set('生菜 白菜 菠菜 青菜 芹菜 菜心 油菜 茼蒿 苋菜 韭菜 蒜苗 青蒜 苔菜 塔菜 芥蓝 空心菜 娃娃菜 西兰花 菜花 花菜 秋葵 茄子 冬瓜 丝瓜 黄瓜 苦瓜 南瓜 土豆 莲藕 藕 藕带 山药 淮山 红薯 紫薯 豆腐 香干 豆皮 腐竹 千张 素鸡 烤麸 豆角 刀豆 四季豆 荷兰豆 蚕豆 豌豆 毛豆 豆芽 黄豆芽 绿豆芽 百合 香菇 蘑菇 口蘑 平菇 金针菇 木耳 银耳 竹笋 笋 笋片 冬笋 春笋 红椒 青椒 甜椒 玉米 玉米粒 胡萝卜 白萝卜 萝卜 豆腐干 芋头 芋艿 慈菇 鸡腿菇 鸡油菌 牛肝菌 鱼腥草 牛蒡 牛油果 牛至 羊肚菌 海带 海带丝 海藻 荠菜 马兰头 豆苗 莴笋 莴苣 芦笋 包菜 芥菜'.split())


PLANT_MAINS.update(row['canonical_name'] for row in FOOD_RECORDS if row.get('role_group') == 'plant_main')
DAIRY_FOODS = {row['canonical_name'] for row in FOOD_RECORDS if row.get('role_group') == 'dairy'}
SWEETENERS = {'白砂糖', '白糖', '砂糖', '细砂糖', '绵白糖', '冰糖', '红糖', '黑糖', '黄糖', '糖粉', '蜂蜜', '麦芽糖', '糖浆', '炼乳', '代糖'}
GRAINS = {'大米', '米', '糯米', '糙米', '小米', '燕麦', '燕麦米', '燕麦片', '薏米', '薏仁', '黑米', '紫米', '藜麦'}


def added_sweetener(name: str) -> bool:
    """A naturally sweet ingredient or tag is not an added sweetener."""
    canonical = food_identity(name)
    return canonical in SWEETENERS or bool(
        re.fullmatch(r'[\u4e00-\u9fff]{0,8}糖(?:粉|浆|醇|霜)?', canonical)
        and not canonical.startswith(('无', '不含', '零添加')))


def plant_main(value):
    value = food_identity(value)
    value = re.sub(r'^(?:未定量|未称量|泡发|水发|新鲜|鲜|去皮|熟|嫩|老|干)', '', value)
    value = re.sub(r'(?:切片|切丝|切块|段|片|丝|丁|块|条)$', '', value)
    if value in PLANT_MAINS:
        return True
    # Botanical variety/provenance qualifiers do not change a whole vegetable
    # into a powder, juice, sweet filling or composite processed product.
    prefix = r'(?:(?:铁棍|淮|广东|上海|本地|有机|荷兰|长|短|大|小|紫|白|绿|青|黄|红|嫩|老|鲜|干))*'
    return any(re.fullmatch(prefix + re.escape(plant), value) for plant in PLANT_MAINS)


def staple_type(name: str) -> str | None:
    # The finished wrapper determines 包子/饺子, regardless of noodle filling.
    if re.search(r'包子|馒头|花卷|饺|馄饨|烧麦|面包|吐司|法棍|窝窝头|发糕', name):
        return '面点'
    if re.search(r'包$|粘豆包|蒸包|三角包', name):
        return '面点'
    if '粽' in name:
        return '米饭'
    if '五谷丰登' in name:
        return '薯杂粮'
    for kind, pattern in (
        ("粥", r"粥"), ("米饭", r"饭|寿司|饭团"),
        ("面", r"面条|挂面|意面|拉面|拌面|汤面|焖面|炒面|冷面|乌冬|面食|面$"),
        ("粉", r"米线|米粉|河粉|粉丝|粉条"),
        ("面点", r"面包|法棍|吐司|馒头|包子|花卷|饺|馄饨|烧麦|饼|馍"),
        ("薯杂粮", r"蒸红薯|烤红薯|(?:蒸|烤)玉米$|杂粮"),
    ):
        if re.search(pattern, name):
            return kind
    return None


def _classify_base(recipe: Recipe, *, use_metadata: bool = True) -> dict:
    if use_metadata and recipe.course_role and recipe.metadata_source == METADATA_SOURCE:
        return {'course_role': recipe.course_role.value, 'staple_type': recipe.staple_type,
                'review_required': recipe.classification_review,
                'review_reasons': [], 'evidence': recipe.classification_evidence,
                'role_evidence_sufficient': recipe.role_evidence_sufficient}
    name = re.sub(r'[（(][^）)]*[）)]', '', recipe.name).strip()
    ingredients = [i.name for i in recipe.ingredients]
    evidence: list[str] = []
    review: list[str] = []
    sufficient = True
    sweet_sauce = any(any(t in i for t in ("蓝莓酱", "草莓酱", "果酱", "焦糖酱", "巧克力酱")) for i in ingredients)
    sweet = "甜" in recipe.tags or any(added_sweetener(i) for i in ingredients)
    def animal_food(value):
        if plant_main(value):
            return False
        value = food_identity(value)
        if value in DAIRY_FOODS or value in {'鱼露', '蒸鱼豉油', '鱼豉油', '虾酱', '鲍汁', '海鲜酱', '鸡精', '鸡粉', '鸡油', '牛奶', '牛乳', '奶油', '牛油', '纯牛奶', '淡奶油'} or re.fullmatch(r'(?:全脂|低脂|脱脂|鲜)?牛奶', value):
            return False
        meat_word = '肉' in value and not re.search(r'肉桂|果肉|(?:梨|苹果|枣|桂圆|椰|木瓜|橙|桃|荔枝|龙眼|杏|莲子)肉', value)
        animal = any(t in value for t in (*ANIMAL, *ANIMAL_FOOD_TERMS)) or any(t in value for t in ('鸡中翅', '鸡爪', '牛', '牛肋', '肋排', '小排', '凤爪', '金钱肚', '毛肚', '海鲜', '田螺', '螺肉', '螺片')) or value in {'蛋白', '皮蛋', '咸蛋', '咸蛋黄', '咸鸭蛋'}
        return bool(meat_word or animal)
    fruit_sweet = sweet and any(t in name for t in ('木瓜', '银耳', '梨', '桃胶', '橙', '苹果', '香蕉', '草莓', '芒果', '菠萝', '柚')) and not any(animal_food(i) for i in ingredients)
    flour_wrap = '卷' in name and any('面粉' in i.name and (i.amount or 0) >= 100 and i.unit in {'g', '克'} for i in recipe.ingredients)
    flour_dough = any(food_identity(i.name) in {'面粉','低筋面粉','高筋面粉','中筋面粉','糯米粉','粘米粉','全麦粉'} and (i.amount or 0) >= 50 and i.unit in {'g','克'} for i in recipe.ingredients) and any(t in ' '.join(recipe.steps) for t in ('面团','发酵','揉匀','揉成','搓成'))
    # Explicit reviewed overrides have priority; old sidecars are rechecked.
    if use_metadata and recipe.metadata_source and recipe.metadata_source.startswith("reviewed-override-") and recipe.course_role:
        return {"course_role": recipe.course_role.value, "staple_type": recipe.staple_type, "review_required": False, "evidence": ["人工覆盖"], "review_reasons": [], 'role_evidence_sufficient': True}
    sweet_soup = any(t in name for t in ("炖银耳", "炖雪梨", "木瓜炖", "桃胶", "红豆沙", "绿豆沙")) and sweet
    traditional_sweet = '阿胶糕' in name or sweet and any(t in name for t in ('燕窝', '官燕'))
    yogurt_mash = '酸奶' in name and ('泥' in name or '盆栽' in name)
    if yogurt_mash:
        review.append('酸奶根茎混合成品的甜品/主食用途待复核，不作为硬性菜型证据')
        sufficient = False
    if traditional_sweet:
        review.append('传统滋补甜品，角色不表示已核验健康适用性')
    if any(t in name for t in ('糖霜花生', '挂霜花生', '怪味花生', '糖炒栗子', '能量棒', '山楂条')):
        role = CourseRole.SNACK
        evidence.append('明确零食成品名称')
    elif any(t in name for t in (*DESSERT, '龟苓膏', '八珍糕', '冰棍', '雪糕', '奶卷', '大福', '芋圆', '驴打滚', '状元糍', '烧仙草', '蛋白糖', '豌豆黄', '西米粽', '甜豆花')) or yogurt_mash or (sweet_sauce and sweet) or sweet_soup or fruit_sweet or traditional_sweet or (sweet and any(t in name for t in ('雪蒸糕', '黄油年糕'))):
        role = CourseRole.DESSERT
        evidence.append("甜点名称或果酱加甜味原料")
    elif any(t in name for t in ("法棍", "吐司", "馒头", "包子", "面包")):
        role = CourseRole.STAPLE
        evidence.append("面包面点名称")
    elif use_metadata and recipe.course_role and not recipe.metadata_source and not recipe.classification_version:
        role = CourseRole.MEAT_MAIN if recipe.course_role == CourseRole.VEGETABLE and any(animal_food(i) for i in ingredients) else recipe.course_role
        evidence.append("已加载旁路分类")
    elif any(t in name for t in ("果汁", "奶昔", "豆浆", "饮", "咖啡", "秋梨膏", "拿铁", "气泡水", '柠檬水', '五谷浆')) or re.search(r"(?:茶|奶茶)$", name):
        role = CourseRole.BEVERAGE
        evidence.append("饮品名称")
    elif (staple_type(name) in {"面", "米饭", "粥", "面点", "薯杂粮"} or flour_wrap or flour_dough) and not any(t in name for t in ("面筋", "面糊", "面酱")):
        role = CourseRole.STAPLE
        evidence.append("主食名称，排除面筋/面酱；粉蒸不视作主食")
    elif any(t in name for t in ("汤", "羹")) or "汤" in recipe.tags:
        role = CourseRole.SOUP
        evidence.append("汤羹名称/标签")
    elif any(t in name for t in ("凉拌", "冷盘", "沙拉", "凉菜", '凉皮', '凉粉')) or recipe.temperature in {"冷", "凉"}:
        role = CourseRole.COLD_DISH
        evidence.append("凉菜名称/温度")
    elif any(t in name for t in ("小吃", "点心", "零食", "薯条", "爆米花", "锅巴", "鸡米花", "炸薯")):
        role = CourseRole.SNACK
        evidence.append("小吃名称")
    elif any(animal_food(i) for i in ingredients):
        role = CourseRole.MEAT_MAIN
        evidence.append("含主要动物性原料")
    elif any(t in name for t in ("鸡", "鱼", "肉", "牛排", "蛋")) and not ingredients:
        role = CourseRole.MEAT_MAIN
        evidence.append("名称动物性原料，未提供食材")
        review.append("缺少食材")
    else:
        role = CourseRole.VEGETABLE
        evidence.append("植物主材证据核验；未知兜底不证明素菜配额")
        if not any(plant_main(i) for i in ingredients):
            review.append("植物菜缺少明确分类证据")
            sufficient = False
        if re.search(r'牛|肉|排骨|凤爪|鸡|鸭|猪|蛋|海鲜', name) and not any(t in name for t in ('素鸭','素鸡','素鹅','素肉','鱼香')):
            review.append('菜名动物性证据与食材列不一致，不能证明素菜')
            sufficient = False
        if any(t in name.replace('无糖','') for t in ('蜜','玫瑰','桂花','甜','糖')) and '糖醋' not in name:
            review.append('甜品/甜菜食用用途未核定，不能证明素菜配额')
            sufficient = False
        if re.search(r'(?:膏|糕|糊|酪|奶|汁)$', name):
            review.append('成品用途或甜品/饮品边界缺少明确证据')
            sufficient = False
    if re.search(r"[&＆＋+]|同烹|三菜一汤|配.+(?:饭|面|汤)$", name):
        review.append("多角色或组合输出")
        sufficient = False
    if any(t in name for t in ("饼", "丸", "球", "糊")) and role not in {CourseRole.DESSERT, CourseRole.SNACK}:
        review.append("主食/甜品/小吃边界需核对食用场景")
        sufficient = False
    if role == CourseRole.STAPLE and sweet:
        review.append("甜味主食与甜品边界")
    if role == CourseRole.SOUP and sweet:
        review.append("甜羹与汤羹边界")
    if role == CourseRole.VEGETABLE and not any(animal_food(i) for i in ingredients):
        if any(re.search(r'高汤|上汤|骨汤|肉汤|鸡汤|鱼汤', i) and not any(t in i for t in ('素高汤', '蔬菜高汤', '菌菇高汤')) for i in ingredients):
            review.append('汤底来源未明确为植物性，不能证明素菜配额')
            sufficient = False
        if any(any(t in i for t in ('糖', '蜂蜜', '红枣', '奶粉', '芝士')) for i in ingredients) and not any(any(t in i for t in ('盐', '酱油', '生抽', '老抽', '醋', '豆酱', '辣椒', '蚝油')) for i in ingredients):
            review.append('甜味根茎/奶制混合成品缺少咸菜用途证据，不能证明素菜配额')
            sufficient = False
        step_text = ' '.join(recipe.steps).replace('素肉末', '').replace('素肉丝', '')
        hidden_animal = re.search(r'猪肉|牛肉|羊肉|鸡肉|鸡腿|肉末|肉馅|肉丝|肥牛|培根|腊肠|香肠|火腿|虾仁|小青龙|龙虾|排骨|肋排|凤爪|鸭肉|鱼肉|鲈鱼|海参|鲍鱼', step_text)
        if hidden_animal:
            review.append('步骤披露食材列未明确的动物性原料：' + hidden_animal.group())
            sufficient = False
    if not ingredients or all(re.search(r'^(?:食材|原料|配料)(?:\d+|[a-z]+)?$|未知|未说明|不详|自定义', i) or i.strip() in {'调料','调味料'} for i in ingredients):
        review.append('缺少可核查的主要食材证据')
        sufficient = False
    return {"course_role": role.value, "staple_type": (staple_type(name) or ('面点' if flour_wrap or flour_dough else None)) if role == CourseRole.STAPLE else None, "review_required": bool(review), "evidence": evidence, "review_reasons": review, 'role_evidence_sufficient': sufficient}


STARCH_FLOURS = {'面粉', '低筋面粉', '中筋面粉', '高筋面粉', '糯米粉', '粘米粉', '全麦粉', '澄粉'}
_COOK = re.compile(r'蒸|炖|煮|煎|烤|炸|开始烹饪|设置[：:]|微波')


def role_features(recipe: Recipe) -> dict:
    """Evidence from ingredients and ordered preparation, independent of role names.

    Equipment reservoir water and blanching water are not the served liquid.
    A dough wrapper/filling is the finished product, even if its name has 汤/粉.
    """
    names = [food_identity(i.name) for i in recipe.ingredients]
    steps = [part for step in recipe.steps for part in re.split(r'[。；]', step) if part.strip()]
    text = ' '.join(steps)
    flour = any(n in STARCH_FLOURS for n in names)
    formed = flour and bool(re.search(r'揉|面团|搓|包上|包入|包馅|擀|收口|馅料', text))
    # Record cooking after flour is introduced, not after an earlier vegetable
    # steaming step. Unknown introduction/cooking remains reviewable.
    flour_add = [k for k, step in enumerate(steps) if re.search(r'加入|倒入|混合|拌入', step) and any(n in step for n in STARCH_FLOURS)]
    uncooked = formed and bool(flour_add) and not any(_COOK.search(s) for s in steps[min(flour_add):])
    liquid_steps = []
    final_methods = []
    for k, step in enumerate(steps):
        # Remove device-water instructions and water used only for cleaning.
        clean = re.sub(r'取出水箱[^，。；]*|水箱[^，。；]*', '', step)
        clean = re.sub(r'(?:灶)?蒸烤(?:烹饪机|盘|箱)|烘焙纸|蒸盘|烤盘', '', clean)
        prep = bool(re.search(r'焯水|焯烫|浸泡|泡发|洗净|洗干净', clean))
        discarded = bool(re.search(r'捞出|沥干|倒掉|洗净主锅|清洗主锅|洗净筒骨', clean))
        if prep and discarded:
            continue
        if re.search(r'翻炒|煸炒|爆炒|煎至|收干|收汁|沥干', clean):
            final_methods.append((k, 'dry'))
        if re.search(r'炖|煮|熬|蒸|开始烹饪|设置[：:]', clean):
            final_methods.append((k, 'cook'))
        if re.search(r'翻炒|煸炒|炒熟|收干|沥干', clean):
            final_methods.append((k, 'dry'))
        if re.search(r'空气炸|气炸|油炸|炸至|烤制|烤熟|烤至|烘烤|烘焙', clean):
            final_methods.append((k, 'dry'))
        liquid = bool(re.search(r'(?:加入|倒入|加|兑入|注入)[^。；]{0,500}(?:水|清水|开水|温水|冷水|矿泉水|高汤|鸡汤|骨汤|调料水|水中|水至|[0-9]+\s*(?:g|克|毫升|ml)\s*水|水[0-9]+)', clean))
        liquid |= bool(re.search(r'(?:清水|开水|温水|高汤|鸡汤|水)[^。；]{0,18}(?:加至|加到|没过|超过|倒入|加入|打匀)', clean))
        if liquid:
            liquid_steps.append(k)
    quantitative_liquid = any(re.search(r'^(?:清|温|冷|热|开|温开)?水|高汤|鸡汤|骨汤', i.name) and (i.amount or 0) >= 80 and i.unit in {'克', 'g', '毫升', 'ml'} for i in recipe.ingredients)
    final_dry = bool(final_methods and final_methods[-1][1] == 'dry')
    # A meaningful cooking/assembly instruction is required in addition to
    # water in the ingredient list; water alone could be a blanching bath.
    liquid_cook = bool(liquid_steps and any(k >= liquid_steps[-1] and m == 'cook' for k, m in final_methods))
    liquid_cook |= quantitative_liquid and bool(final_methods) and not final_dry and not re.search(r'焯水.*(?:捞出|沥干)', text) and bool(re.search(r'打匀|过滤|炖|煮|蒸|开始烹饪', text))
    # Egg custard retains the mixed water even when a separately fried topping follows.
    egg_custard = any('蛋' in i.name for i in recipe.ingredients) and bool(re.search(r'(?:加入|倒入|兑入|兑)[^。；]{0,12}(?:温|清|凉)?水[^。；]{0,14}(?:搅|拌|打)', text)) and bool(re.search(r'蒸|开始烹饪', text))
    return {'formed_starch': formed, 'uncooked_added_flour': uncooked,
            'served_liquid_cooking': bool((liquid_cook and not final_dry) or egg_custard),
            'liquid_step_indexes': liquid_steps, 'final_dry_method': final_dry}


def classify(recipe: Recipe, *, use_metadata: bool = True) -> dict:
    # Current evidence is re-evaluated, including human overrides. A stale
    # sidecar cannot grant confidence to an unsupported hard role quota.
    result = _classify_base(recipe, use_metadata=use_metadata and not bool(recipe.metadata_source and recipe.metadata_source.startswith('controlled-')))
    f = role_features(recipe)
    name = re.sub(r'[（(][^）)]*[）)]', '', recipe.name).strip()
    role = CourseRole(result['course_role'])
    from app.food_identity import food_evidence
    # Eggs and butter are not evidence that a baked batter is a meat main.
    # Identify the finished process rather than maintaining a growing list of
    # foreign pastry names (马芬/达克瓦兹/玛格丽特/瑞士卷...).
    rendered_fats = {'猪油', '熟猪油', '牛油', '鸡油', '黄油'}
    animal_mains = [fact for i in recipe.ingredients if i.name not in rendered_fats
        for fact in food_evidence(i.raw_text or i.name)
        if fact['canonical_food'] not in rendered_fats and '动物性肉类' in fact['categories']
        and any(rel['relation'] == 'is_a' for rel in fact.get('relations', []))]
    names = ' '.join(i.name for i in recipe.ingredients)
    baking = bool(re.search(r'烤箱|烤制|烤熟|烤好|烤至|翻烤|烘烤|烤模式|烘焙|上下火|上火\d|下火\d', ' '.join(recipe.steps)))
    sweet_flour = bool(re.search(r'面粉|筋粉|淀粉', names) and re.search(r'糖|蜂蜜', names))
    savory = bool(re.search(r'酱油|生抽|老抽|蚝油|料酒|豆瓣酱|辣椒|胡椒|孜然', names))
    salted = any(re.fullmatch(r'食?盐', food_identity(i.name)) for i in recipe.ingredients)
    added_sweet = any(added_sweetener(i.name) for i in recipe.ingredients)
    grain_cooking = any(food_identity(i.name) in GRAINS for i in recipe.ingredients) and bool(
        re.search(r'煮|蒸|焖|开始烹饪', ' '.join(recipe.steps)))
    pastry_process = baking or f['formed_starch'] and bool(re.search(r'圆球|小球|酥皮|油酥|饼干', ' '.join(recipe.steps)))
    pastry_proven = role in {CourseRole.MEAT_MAIN, CourseRole.STAPLE, CourseRole.VEGETABLE} and pastry_process and sweet_flour and not animal_mains and not savory and '酵母' not in names
    if pastry_proven:
        role = CourseRole.DESSERT
        result['review_reasons'] = [r for r in result['review_reasons'] if '边界' not in r]
        result['evidence'].append('无动物主材、非酵母发酵；糖/粉/蛋乳脂烘焙或甜点成型过程，不以蛋类证明荤菜或名称证明主食')
    def uncertain(reason):
        result['review_reasons'].append(reason)
        result['role_evidence_sufficient'] = False
    egg_liquid = (any(food_identity(i.name) in {'鸡蛋', '鸡蛋液', '蛋液', '蛋清', '蛋黄'} for i in recipe.ingredients)
                  and f['served_liquid_cooking'] and not f['formed_starch'] and not animal_mains
                  and not grain_cooking and not baking)
    if egg_liquid and added_sweet and not savory and not salted:
        role = CourseRole.DESSERT
        result['evidence'].append('蛋液与甜味料保留液体熟制，没有咸鲜主菜证据；按甜品处理')
    elif egg_liquid and role == CourseRole.DESSERT and not added_sweet and (savory or salted):
        role = CourseRole.SOUP
        result['evidence'].append('蛋液加水熟制且有咸鲜调味；果冻等口感词不证明甜品成品')
    if f['formed_starch'] and role == CourseRole.SOUP:
        sweet_filling = any(re.search(r'豆沙|糖|蜂蜜|果酱', i.name) for i in recipe.ingredients)
        role = CourseRole.DESSERT if sweet_filling else CourseRole.STAPLE
        result['evidence'].append('原料及揉团/包馅过程证明成型淀粉成品，名称中的汤不证明汤羹')
    if f['uncooked_added_flour']:
        uncertain('加入生粉后没有后续熟制步骤；原文不完整，不补造步骤')
    if role == CourseRole.SOUP and '甜羹与汤羹边界' in result['review_reasons']:
        if not animal_mains and not savory and not any(re.fullmatch(r'食?盐', i.name) for i in recipe.ingredients):
            role = CourseRole.DESSERT
            result['review_reasons'].remove('甜羹与汤羹边界')
            result['evidence'].append('甜液体成品没有动物主材或咸鲜调味证据，按甜品处理，不能占正餐汤羹配额')
        elif animal_mains or savory or any(re.fullmatch(r'食?盐', i.name) for i in recipe.ingredients):
            result['review_reasons'].remove('甜羹与汤羹边界')
            result['evidence'].append('原料及咸鲜调味证明正餐汤羹，甜味标签不改变角色')
    if role == CourseRole.SOUP:
        if not f['served_liquid_cooking']:
            uncertain('未找到成品保留液体的烹调证据；名称/标签不能单独证明汤羹')
        else:
            result['evidence'].append('食用液体加入与后续熟制；排除焯水、沥干及水箱加水')
    elif role in {CourseRole.VEGETABLE, CourseRole.MEAT_MAIN} and f['served_liquid_cooking']:
        # No name cue is needed when the process explicitly serves broth.
        if re.search(r'连汤盛出|煮成羹|煮汤|成品.{0,5}汤羹', ' '.join(recipe.steps)):
            role = CourseRole.SOUP
            result['evidence'].append('制作过程保留汤汁/汤盅成品，无需菜名包含汤字')
    # A certified vegetable must have no animal main disclosed in either list
    # or preparation. The common identity graph catches poultry/processed meat.
    if role == CourseRole.VEGETABLE:
        animal = [x for i in recipe.ingredients for x in food_evidence(i.raw_text or i.name)
                  if x['canonical_food'] and any(y['relation'] == 'is_a' for y in x.get('relations', [])) and ('动物性肉类' in x['categories'] or '蛋类' in x['categories'])]
        if animal:
            role = CourseRole.MEAT_MAIN
            if result['review_reasons'] == ['植物菜缺少明确分类证据']:
                result['review_reasons'] = []
                result['role_evidence_sufficient'] = True
            result['evidence'].append('统一食品身份识别动物主材：' + ','.join(sorted({(x['canonical_food'] or x['surface']) for x in animal})))
    if role == CourseRole.VEGETABLE and re.search(r'猪肉|牛肉|羊肉|兔肉|鸡肉|公鸡|母鸡|培根|腊肠|花甲|花蛤', ' '.join(recipe.steps)):
        role = CourseRole.MEAT_MAIN
        uncertain('步骤动物主材与食材清单冲突，标荤并隔离待复核')
    if role == CourseRole.STAPLE and savory and f['formed_starch']:
        result['review_reasons'] = [r for r in result['review_reasons'] if r != '甜味主食与甜品边界']
    if role == CourseRole.STAPLE and grain_cooking and not added_sweet:
        result['review_reasons'] = [r for r in result['review_reasons'] if r != '甜味主食与甜品边界']
        result['evidence'].append('完整谷物的蒸煮成品，无添加甜味料；天然甜味标签不构成甜品边界')
    if any('边界' in r for r in result['review_reasons']):
        result['role_evidence_sufficient'] = False
    result['course_role'] = role.value
    result['staple_type'] = (staple_type(name) or ('面点' if f['formed_starch'] else None)) if role == CourseRole.STAPLE else None
    result['review_required'] = bool(result['review_reasons']) or not result['role_evidence_sufficient']
    result['evidence'].append('过程特征：' + str(f))
    return result
