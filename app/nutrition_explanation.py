"""Local arithmetic explanation from the same allocated-serving ledger as the API."""
LABELS={'protein_g':('蛋白质','g'),'calories_kcal':('热量','kcal'),'fat_g':('脂肪','g'),'carbohydrate_g':('碳水化合物','g'),'sodium_mg':('钠','mg'),'sugar_g':('总糖','g'),'purine_mg':('嘌呤','mg')}

def number(value):
    return format(value,'.6f').rstrip('0').rstrip('.')

def explain(summary,field='protein_g'):
    label,unit=LABELS[field];value=getattr(summary,field)
    lines=[f'{label}：'+('未知；存在缺失量、成分或份数，不能把已知部分和当整餐总量。' if value is None else f'本餐分配摄入估算{number(value)}{unit}，由逐菜单份值×分配份数后相加。')]
    if value is None and summary.known_subtotals.get(field) is not None:
        lines.append(f'已知部分投入估算{number(summary.known_subtotals[field])}{unit}；尚有食材或用量未计入，不能作为整餐总量。')
    terms=[]
    for row in summary.portion_details:
        name=row['recipe_name'];portion=row.get('allocated_servings');per=row.get('per_serving_values',{}).get(field);allocated=row.get('allocated_values',{}).get(field)
        if portion is None or per is None:
            lines.append(f'{name}：单份值或份数未知，未按0计入。')
        else:
            terms.append(f'{name} {number(per)}×{number(portion)}')
            lines.append(f'{name}：单份{number(per)}{unit} × 分配{number(portion)}份 = {number(allocated)}{unit}；原配方估计可分{row.get("recipe_servings")}份，来源类别：{row.get("serving_origin")}；{row.get("serving_evidence") or ""}。')
        for ingredient in row.get('ingredients',[]):
            grams=ingredient.get('grams');nutrient=ingredient.get('nutrients',{}).get(field);source=ingredient.get('composition') or {}
            if grams is not None and nutrient is not None:
                lines.append(f'  {ingredient["ingredient"]}：{number(grams)}g × 成分表{number(nutrient)}{unit}/100g = 原料投入{number(grams*nutrient/100)}{unit}；用量来源{ingredient["origin"]}；证据：'+ '、'.join(ingredient.get('evidence',[]))+'；成分来源：'+source.get('source_url','未知'))
            else:lines.append(f'  {ingredient["ingredient"]}：用量或该营养成分未知。')
    if value is not None:lines.append('整餐：'+' + '.join(terms)+f' = {number(value)}{unit}。')
    lines.extend(summary.limitations)
    return '\n'.join(lines)
