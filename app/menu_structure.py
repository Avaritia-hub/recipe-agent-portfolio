"""Secondary menu structure evidence; never rewrites a recipe's course role."""
from app.food_identity import food_identity
from app.models import CourseRole


STARCHES = set('米 大米 糯米 黑米 糙米 小米 燕麦 燕麦片 藜麦 面粉 低筋面粉 高筋面粉 中筋面粉 全麦粉 糯米粉 米粉 粉条 粉丝 面条 意面 挂面 饺子皮 馄饨皮 土豆 红薯 紫薯 芋头'.split())


def staple_evidence(recipe):
    if recipe.course_role == CourseRole.STAPLE and recipe.role_evidence_sufficient:
        return {'recipe_id': recipe.id, 'basis': 'published_staple_role',
                'evidence': recipe.classification_evidence[:3] or ['主食成品角色已登记']}
    if recipe.course_role in {CourseRole.DESSERT, CourseRole.BEVERAGE, CourseRole.SNACK}:
        return None
    starch_mass = solids = 0.0
    evidence = []
    for item in recipe.ingredients:
        name = food_identity(item.name)
        if name in {'水', '清水', '饮用水', '温开水', '开水'}:
            continue
        if item.amount is None or item.unit not in {'克', 'g', '千克', 'kg'}:
            # A guessed weight cannot prove a starch-dominant composition.
            if name not in {'盐', '油', '食用油', '葱', '姜', '蒜', '胡椒', '黑胡椒'}:
                return None
            continue
        mass = item.amount * (1000 if item.unit in {'千克', 'kg'} else 1)
        solids += mass
        if name in STARCHES:
            starch_mass += mass
            evidence.append(item.raw_text or f'{item.name}{item.amount}{item.unit}')
    if starch_mass >= 80 and solids and starch_mass / solids >= 0.5:
        return {'recipe_id': recipe.id, 'basis': 'quantified_starch_dominance',
                'evidence': evidence, 'starch_mass_g': starch_mass, 'quantified_solid_mass_g': solids}
    return None


def menu_structure(recipes):
    facts = [fact for recipe in recipes if (fact := staple_evidence(recipe))]
    definite = {f['recipe_id'] for f in facts}
    uncertain = [r.id for r in recipes if r.id not in definite
                 and r.course_role not in {CourseRole.DESSERT, CourseRole.BEVERAGE, CourseRole.SNACK}
                 and any(food_identity(i.name) in STARCHES for i in r.ingredients)
                 and any(i.amount is None or i.unit not in {'克', 'g', '千克', 'kg'} for i in r.ingredients
                         if food_identity(i.name) not in {'水', '清水', '饮用水', '温开水', '开水', '盐', '油', '食用油', '葱', '姜', '蒜'})]
    return {'substantial_staple_ids': [f['recipe_id'] for f in facts], 'uncertain_staple_ids': uncertain,
            'evidence': facts, 'issues': ['multiple_staples'] if len(facts) >= 2 else [],
            'basis': 'original quantified ingredients or sufficiently evidenced published role; not a new classification'}
