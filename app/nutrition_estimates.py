"""Optional, auditable recipe estimates; never used as clinical evidence."""
from copy import deepcopy
import hashlib
from pathlib import Path
from app.nutrition_evidence import composition, factor_registry

VERSION='demo-estimates-20261212-v5'
# Representative FDC foods: approximations, not claims of identical composition.
SUBSTITUTES={'生抽':'酱油','老抽':'酱油','蒸鱼豉油':'酱油','细砂糖':'白糖','白砂糖':'白糖','冰糖':'白糖','糖粉':'白糖','糖':'白糖','酵母':'干酵母','食盐':'盐','盐':'盐','耗油':'蚝油','葱花':'小葱','葱段':'小葱','葱':'小葱','芝麻油':'食用油','麻油':'食用油','花生油':'食用油','香油':'食用油','橄榄油':'食用油','色拉油':'食用油','菜籽油':'食用油','玉米油':'食用油','葵花籽油':'食用油','调和油':'食用油','油':'食用油','植物油':'食用油','生粉':'淀粉','玉米淀粉':'淀粉','中筋面粉':'小麦面粉','高筋面粉':'小麦面粉','纯牛奶':'牛奶','白胡椒粉':'黑胡椒粉','胡椒粉':'黑胡椒粉'}
CONDIMENTS={'盐','食盐','生抽','老抽','酱油','蒸鱼豉油','蚝油','耗油','白糖','细砂糖','白砂糖','糖','冰糖','糖粉','醋','姜','蒜','小葱','葱','葱花','葱段','黑胡椒粉','白胡椒粉','胡椒粉','食用油','油','橄榄油','香油','芝麻油','麻油','花生油','色拉油','植物油','菜籽油','玉米油','葵花籽油','调和油'}
OILS={'食用油','油','橄榄油','香油','芝麻油','麻油','花生油','色拉油','植物油','菜籽油','玉米油','葵花籽油','调和油'}
DRY_STAPLE_GRAINS={'大米','小米','黑米','糯米','糙米','红米','意面','意大利面','挂面','荞麦面','燕麦','藜麦','玉米碴','小麦面粉','全麦粉','糯米粉','玉米粉'}
# These are project demonstration portions in grams of ingredient input, not cooked weights.
ROLE_INPUT={'主食':180,'荤主菜':220,'素菜':200,'汤羹':250,'凉菜':150,'饮品':250,'甜品':130,'小吃':130}

SPOON_UNITS = {
    '大勺': ('tbsp', 'tablespoon'), '汤匙': ('tbsp', 'tablespoon'), '大匙': ('tbsp', 'tablespoon'),
    '小勺': ('tsp', 'teaspoon'), '茶匙': ('tsp', 'teaspoon'), '小匙': ('tsp', 'teaspoon'),
}
VOLUME_ML = {'ml': 1, '毫升': 1, 'l': 1000, '升': 1000}
FDC_VOLUME_ML = {'liter': 1000, 'fl oz': 29.5735, 'cup': 236.588}


def sourced_household_mass(quantity, food):
    amount = quantity.get('value', quantity.get('amount'))
    unit = (quantity.get('unit') or '').lower()
    if not amount or amount <= 0:
        return None
    for portion in food.get('household_portions', ()):
        modifier = portion.get('modifier') or ''
        base = modifier.split(',')[0]
        factor = None
        if base in SPOON_UNITS.get(unit, ()) and modifier in {base, base + ', ground'}:
            factor = 1
        elif unit in VOLUME_ML and modifier in FDC_VOLUME_ML:
            factor = VOLUME_ML[unit] / FDC_VOLUME_ML[modifier]
        elif unit == '瓣' and modifier in {'clove', 'cloves'}:
            factor = 1
        elif unit in {'个', '枚'} and modifier == 'large' and food['fdc_id'] in {171287, 172183, 172184}:
            factor = 1
        if factor is not None:
            grams = amount * factor * float(portion['gram_weight']) / float(portion['amount'])
            return grams, f'按 USDA 代表食材 {modifier} 份量换算：{food["source_url"]}'
    cup_portion = next((p for p in food.get('household_portions', ()) if (p.get('modifier') or '').split(',')[0] == 'cup'), None)
    if cup_portion and unit in SPOON_UNITS:
        spoon_factor = 1 / 16 if 'tbsp' in SPOON_UNITS[unit] else 1 / 48
        grams = amount * spoon_factor * float(cup_portion['gram_weight']) / float(cup_portion['amount'])
        return grams, f'按 USDA cup→勺换算（1 cup = 16 tbsp = 48 tsp）：{food["source_url"]}'
    return None


def apply_estimates(record,recipe):
    record=deepcopy(record);foods=composition()[0]['foods'];densities=factor_registry().get('density',{})
    record['strict_fields']=deepcopy(record['fields'])
    rows=record['ingredients'];assumptions=[]
    for row in rows:
        row['pre_estimate']={'grams':row.get('grams'),'origin':row.get('origin'),'composition':row.get('composition')}
        name=row['ingredient']; target=SUBSTITUTES.get(name)
        if name == '耗油' and '蚝油' in foods:
            food = foods['蚝油']
            row['composition']={'name':'蚝油','source_url':food['source_url'],'fdc_id':food['fdc_id'],'description':food['description']}
            row['nutrients']=dict(food.get('nutrients',{}))
            row['assumptions'].append('错别字别名修正：耗油按蚝油估算')
            assumptions.append('耗油:按蚝油估算')
        elif not row.get('composition') and target in foods:
            food=foods[target]
            row['composition']={'name':target,'source_url':food['source_url'],'fdc_id':food['fdc_id'],'description':food['description']}
            row['nutrients']=dict(food.get('nutrients',{}))
            if target != name:
                row['assumptions'].append('同类食材估算：'+name+'参考'+target+'，成分可能不同')
                assumptions.append(name+':参考'+target)
        elif row.get('composition') and target in foods:
            fallback_nutrients = foods[target].get('nutrients', {})
            filled = []
            for key, val in fallback_nutrients.items():
                if row['nutrients'].get(key) is None and val is not None:
                    row['nutrients'][key] = val
                    filled.append(key)
            if filled:
                row['assumptions'].append(f'同类食材补充缺失字段({",".join(filled)})：{name}参考{target}')
                assumptions.append(name+':补齐'+','.join(filled))
        if row.get('grams') is None and row.get('composition') and not row.get('table_variants'):
            explicit = row.get('quantity_step_rows', [])
            quantity = explicit[0] if len(explicit) == 1 else row.get('declared_quantity', {}) if not explicit else {}
            food = foods.get(row['composition']['name'], {})
            converted = sourced_household_mass(quantity, food) if (food and name not in OILS) else None
            if converted:
                row['grams'], why = converted
                row['origin'] = 'engineering_assumption'
                row['assumptions'].append(why)
                assumptions.append(name + ':' + why)
            elif quantity.get('value') and (quantity.get('unit') or '').lower() in SPOON_UNITS and name in densities and densities[name].get('source_url'):
                spoon_ml = 14.7868 if 'tbsp' in SPOON_UNITS[(quantity.get('unit') or '').lower()] else 4.9289
                row['grams'] = float(quantity['value']) * spoon_ml * float(densities[name]['g_per_ml'])
                row['origin'] = 'sourced_unit_conversion'
                why = f'按有来源密度({densities[name]["g_per_ml"]}g/ml)与标准勺容积换算：{densities[name]["source_url"]}'
                row['assumptions'].append(why)
                assumptions.append(name + ':' + why)
        if row.get('grams') is None and name in CONDIMENTS:
            q=row.get('declared_quantity') or {};unit=(q.get('unit') or '').lower();amount=q.get('value')
            if name in OILS and amount and unit in {'ml','毫升'}:
                grams=amount*.92;why='油密度按0.92g/ml工程假设，非实测'
            else:
                grams=10.0 if name in OILS else 5.0;why='缺量按调味品'+str(grams)+'g工程假设，非实测'
            row['grams']=grams;row['origin']='engineering_assumption';row['assumptions'].append(why);assumptions.append(name+':'+why)
    role=recipe.course_role.value if recipe.course_role else ''
    known_mass=sum(r['grams'] for r in rows if r['ingredient']!='水' and r.get('grams') is not None)
    if record['servings']['value'] is None and known_mass>0 and role in ROLE_INPUT:
        dry_grain_mass=sum(r['grams'] for r in rows if r['ingredient'] in DRY_STAPLE_GRAINS and r.get('grams') is not None)
        basis=80 if (role=='主食' and dry_grain_mass>=known_mass*0.5) else ROLE_INPUT[role]
        n=round(max(1,min(12,known_mass/basis)),2)
        note='干粮主食按生重' if basis==80 else f'{role}参考投入'
        record['servings']={'value':n,'origin':'engineering_assumption','evidence':f'非水投入{known_mass:g}g ÷ {note}{basis}g/份；缺量未计入，非成品实测'}
        assumptions.append('按菜型参考投入估计份数，缺失重量未计入')
    for field,strict in record['strict_fields'].items():
        if strict['value'] is not None:continue
        relevant=[r for r in rows if r['ingredient']!='水' or r.get('nutrients',{}).get(field)!=0]
        contributing = [r for r in relevant if r['nutrients'].get(field) == 0 or
                        (r['grams'] is not None and r['nutrients'].get(field) is not None)]
        missing = [r['ingredient'] for r in relevant if r not in contributing]
        retention = {row['ingredient']: row['factor']['value'] for row in strict['retention'] if row['factor']}
        result = round(sum(r['grams'] * r['nutrients'][field] / 100 * retention.get(r['ingredient'], 1)
                           for r in contributing if r['grams'] is not None), 6) if contributing else None
        record['fields'][field].update(
            value=result if not missing else None,
            known_subtotal=result,
            status='engineering_estimate' if result is not None and not missing else 'unknown',
            coverage=round(sum(r['ingredient'] != '水' for r in contributing) /
                           max(1, sum(r['ingredient'] != '水' for r in relevant)), 6),
            missing_ingredients=missing,
            sources=sorted({r['composition']['source_url'] for r in contributing if r.get('composition')}),
        )
    record['engineering_estimate']={'version':VERSION,'assumptions':assumptions,'role_input_g':ROLE_INPUT.get(role),'note':'演示估算，不是实测、食品标签或临床依据；原始证据覆盖率单独保留'}
    record['engineering_rules_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return record
