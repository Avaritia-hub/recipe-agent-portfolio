"""Food identity aliases shared by safety screening and role classification.

Aliases describe food identity, never nutrient equivalence or clinical safety.
"""

FOOD_ALIASES = {
    "小米椒": "辣椒", "小米辣": "辣椒", "朝天椒": "辣椒", "二荆条": "辣椒", "泡椒": "辣椒", "剁椒": "辣椒",
    "杭椒": "辣椒", "美人椒": "辣椒", "青尖椒": "辣椒", "红尖椒": "辣椒",
    "小青龙": "龙虾", "青龙虾": "龙虾", "波士顿龙虾": "龙虾",
    "三黄鸡": "鸡肉", "童子鸡": "鸡肉", "仔鸡": "鸡肉", "整鸡": "鸡肉",
    "乌骨鸡": "鸡肉", "乌鸡": "鸡肉", "鸡翅尖": "鸡翅",
    "花甲": "花蛤", "蛏子": "蛏", "缢蛏": "蛏", "圣子": "蛏",
    "乳鸽": "鸽肉", "鸽子": "鸽肉", "白鳝": "鳝鱼", "黄鳝": "鳝鱼", "鳝丝": "鳝鱼",
}

# One versioned registry supplies strict synonyms to every identity consumer.
# Family membership remains separate (e.g. 小青龙 and 虾仁 are not synonyms).
from app.food_identity import IDENTITY_ALIASES
FOOD_ALIASES.update(IDENTITY_ALIASES)

ANIMAL_FOOD_TERMS = (
    "鸡肉", "三黄鸡", "童子鸡", "鸡翅", "鸡腿", "鸡爪", "鸡胗", "鸡肝",
    "鸡胸", "鸡中翅", "鸭", "鹅", "猪", "牛肉", "牛排", "牛腩", "牛筋",
    "牛腱", "牛肋", "牛蹄筋", "羊", "鱼", "虾", "小青龙", "蟹", "排骨",
    "带子", "鲍鱼", "花蛤", "花甲", "蛏", "鱿鱼", "章鱼", "贝", "牡蛎",
    "海螺", "响螺", "鸡蛋", "蛋液", "蛋清", "蛋黄",
    "鸭蛋", "鹅蛋", "鹌鹑", "鸽", "鹧鸪", "火鸡", "牛蛙", "田鸡", "甲鱼", "鳖",
    "海参", "海蜇", "海胆", "泥鳅", "鳝", "鳗", "牛肚", "猪肚", "肥肠", "猪肠",
    "公鸡", "母鸡", "鸡", "腊肠", "香肠", "培根", "火腿", "腊肉", "咸肉",
    "鲍",
)
