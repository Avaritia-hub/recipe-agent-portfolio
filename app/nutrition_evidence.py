"""Versioned, offline recipe mass and nutrient accounting. Never calls an LLM."""
from __future__ import annotations
import hashlib,json,math,re
from pathlib import Path
from functools import lru_cache
from app.models import Nutrition, NutritionSummary

VERSION='nutrition-evidence-v1'
RULE_VERSION='mass-evidence-20261125-v1'
ROOT=Path(__file__).resolve().parent.parent
FIELDS=list(Nutrition.model_fields)
QUANTITY=re.compile(r'(\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)\s*(千克|公斤|kg|毫克|mg|克|g|毫升|ml|升|L)(?![A-Za-z])',re.I)
WATER={'水','清水','开水','温水','温开水','冷水','纯净水'}
NAMES={'米':'大米','西红柿':'番茄','猪五花肉':'五花肉','蒜蓉':'蒜','蒜末':'蒜','蒜片':'蒜','大蒜':'蒜',
       '姜末':'姜','姜丝':'姜','姜片':'姜','生姜':'姜','面粉':'小麦面粉','全蛋液':'鸡蛋','熟米饭':'米饭'}

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def recipe_digest(recipe):
    return digest({'id':recipe.id,'name':recipe.name,'ingredients':[i.model_dump() for i in recipe.ingredients],'steps':recipe.steps})

@lru_cache(maxsize=1)
def rules_digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

@lru_cache(maxsize=1)
def factor_registry():
    path=ROOT/'data/nutrition_factors_v1.json'
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else {}

@lru_cache(maxsize=1)
def composition():
    path=ROOT/'data/food_composition_usda_fdc_v2.json'
    result=json.loads(path.read_text(encoding='utf8'))
    extension=ROOT/'data/food_composition_extension_v1.json'
    if extension.exists():
        additional = json.loads(extension.read_text(encoding='utf8'))['foods']
        # A supplement may add mappings. Keep each curated record and its
        # unit-conversion data together when a key appears in both registries.
        result['foods'] = {**additional, **result['foods']}
    return result, digest(result)

def canonical(name):
    name=re.sub(r'^[A-Za-z]?料[：:]|^(?:主料|辅料|配料|调料)[：:]','',name).strip()
    name=re.sub(r'[（(].*','',name)
    name=re.sub(r'\d.*$','',name).strip(' /：:')
    return '水' if name in WATER else NAMES.get(name,name)

def mass(amount,unit,name):
    if amount is None or not math.isfinite(float(amount)) or amount<=0:return None
    unit=(unit or '').lower()
    if unit in {'克','g'}:return float(amount)
    if unit in {'千克','公斤','kg'}:return float(amount)*1000
    if unit in {'毫克','mg'}:return float(amount)/1000
    # Volume is not a measured mass, even for water. Use an attributed
    # density entry below; otherwise preserve the original volume as unknown g.
    return None

def explicit_occurrences(text,names):
    """Only adjacent identity + numerical mass/volume, never time/temperature."""
    result=[]
    canonical_names={canonical(name) for name in names}
    contextual={}
    if '白糖' in canonical_names and not canonical_names & {'红糖','冰糖','糖浆'}:contextual['糖']='白糖'
    scallions=canonical_names & {'小葱','大葱','香葱','葱'}
    if len(scallions)==1:contextual.update({alias:next(iter(scallions)) for alias in ('葱段','葱花','葱末')})
    for m in QUANTITY.finditer(text):
        if re.search(r'[\d~～至\-]\s*$',text[max(0,m.start()-2):m.start()]):continue
        matched=[]
        for name in names:
            for alias in {name,canonical(name),*[a for a,b in {**NAMES,**contextual}.items() if b==canonical(name)]}:
                left=text[:m.start()].rstrip();right=text[m.end():].lstrip()
                if (left.endswith(alias) or right.startswith(alias)) and alias:
                    matched.append((len(alias),name,alias))
        if not matched:continue
        _,name,alias=max(matched)
        begin=max(0,m.start()-len(alias)) if text[:m.start()].rstrip().endswith(alias) else m.start()
        end=m.end() if begin<m.start() else m.end()+len(text[m.end():])-len(text[m.end():].lstrip())+len(alias)
        quote=text[begin:end]
        # A per-piece size or a food's dimension is not a recipe input amount.
        if re.search(r'每|/个|/份|剂子|面皮|肉馅',text[max(0,begin-4):min(len(text),end+5)]):continue
        numbers=[float(value.strip()) for value in m[1].split('/')]
        amount=numbers[0] if len(numbers)==1 else numbers[0]/numbers[1] if numbers[1] else None
        if amount is None:continue
        result.append({'ingredient':canonical(name),'amount':amount,'unit':m[2], 'evidence':quote,'grams':mass(amount,m[2],name)})
    return result

def build_record(recipe, ai=None, factors=None):
    comp,comp_hash=composition();foods=comp['foods'];factors=factor_registry() if factors is None else factors;ai=ai or {}
    rows=[];conflicts=[];review=[]
    declared=[]
    for i in recipe.ingredients:
        name=canonical(i.name)
        if not name:continue
        declared.append((name,i))
    duplicates={name:[i.raw_text for n,i in declared if n==name] for name,_ in declared if sum(n==name for n,_ in declared)>1}
    declared=list({name:(name,i) for name,i in reversed(declared)}.values())
    names=[n for n,_ in declared]
    # Water explicitly added in steps is a food input even if omitted in the table.
    step_rows=[{**r,'step_index':n} for n,text in enumerate(recipe.steps) for r in explicit_occurrences(text,[*names,*WATER])
               if not re.search(r'水箱|锅外|水浴',text[max(0,text.find(r['evidence'])-10):text.find(r['evidence'])+len(r['evidence'])+6])]
    if any(r['ingredient']=='水' for r in step_rows) and '水' not in names:
        from app.models import Ingredient
        declared.append(('水',Ingredient(name='水',raw_text='食材表未列，见做法原文')))
    for index,(name,item) in enumerate(declared):
        explicit=[r for r in step_rows if r['ingredient']==name]
        unique={(r['step_index'],r['evidence']):r for r in explicit};explicit=list(unique.values())
        table=mass(item.amount,item.unit,name)
        if re.search(r'\d\s*[~～至-]\s*\d|少许|适量|约',item.raw_text or ''):table=None
        if name in duplicates:
            table=None;review.append(name+':食材表重复或配方拼接，量需复核')
        grams=table;origin='original_explicit' if table is not None else 'unknown';evidence=[item.raw_text or item.name]
        assumptions=[]
        if explicit:
            if all(r['grams'] is not None for r in explicit):
                grams=sum(r['grams'] for r in explicit);origin='original_explicit';evidence=[r['evidence'] for r in explicit]
                if table is not None and abs(grams-table)>max(.01,table*.001):
                    conflicts.append({'ingredient':name,'table_g':table,'step_g':grams,'resolution':'steps_preferred','evidence':evidence})
            else:
                grams=None;origin='unknown';review.append(name+':做法容量缺少该食材可靠密度')
        density=factors.get('density',{}).get(name,{})
        if grams is None and density.get('source_url') and 0.1<=density.get('g_per_ml',0)<=3:
            source_quantity=explicit[0] if len(explicit)==1 else {'amount':item.amount,'unit':item.unit}
            if source_quantity.get('amount') and (source_quantity.get('unit') or '').lower() in {'ml','毫升','l','升'}:
                grams=source_quantity['amount']*density['g_per_ml']*(1000 if source_quantity['unit'].lower() in {'l','升'} else 1)
                origin='sourced_unit_conversion';assumptions.append('有来源密度换算：'+density['source_url'])
        if grams is None and not explicit:
            food=foods.get(name,{})
            if item.amount and item.unit in {'个','枚','只'} and name=='鸡蛋':
                portion=next((p for p in food.get('household_portions',[]) if p.get('modifier')=='large'),None)
                if portion:
                    grams=item.amount*float(portion['gram_weight'])/float(portion['amount']);origin='sourced_unit_conversion'
                    assumptions.append('选择USDA large鸡蛋的可食部重量，原文未注明规格，不是精确称重')
            proposal=next((p for p in ai.get('quantities',[]) if canonical(p.get('ingredient',''))==name),None)
            if grams is None and proposal and (item.amount is None or (item.unit or '').lower() not in {'毫升','ml','升','l','克','g','千克','kg','公斤'}):
                grams=proposal['grams'];origin='ai_assumption';assumptions.append(proposal['rationale'])
            elif grams is None and proposal:
                review.append(name+':已有明确容量，未采用AI按习惯改填克重；缺少有来源密度')
        edible_factor=factors.get('edible_fraction',{}).get(name,{})
        if grams is not None and edible_factor.get('source_url') and 0<edible_factor.get('value',0)<=1:
            grams*=edible_factor['value'];origin='sourced_unit_conversion';assumptions.append('可食部换算：'+edible_factor['source_url'])
        state='cooked' if re.search('熟|水发|泡发',item.name) else 'raw_or_unspecified'
        description=foods.get(name,{}).get('description','')
        if state=='cooked' and 'raw' in description.lower():
            review.append(name+':生熟状态与成分记录不一致');food=None
        else:food=foods.get(name)
        # A mass before peeling/deboning cannot silently become edible mass.
        edible='as_ingredient_edible_assumption'
        if re.search('骨|整鸡|三黄鸡|公鸡|母鸡|带壳|全虾|筒骨',item.name):
            edible='edible_fraction_unknown';food=None
        consumed='uncertain' if any(re.search('焯水|沥干|滤出|倒出|捞出|挤去',s) for s in recipe.steps) else 'assumed_all_inputs_retained'
        if name=='水' and any('水箱' in s for s in recipe.steps):
            # The explicitly listed food water is kept; equipment water is never added.
            pass
        row={'index':index,'ingredient':name,'original_name':item.name,'table_text':item.raw_text,'grams':grams,
             'declared_quantity':{'value':item.amount,'unit':item.unit,'origin':'original_explicit' if item.amount is not None else 'unknown'},
             'origin':origin,'evidence':evidence,'assumptions':assumptions,'weight_basis':state,'edible_basis':edible,
             'consumption_basis':consumed,'composition':{'name':name,'source_url':food['source_url'],'fdc_id':food['fdc_id'],'description':food['description']} if food else None,
             'nutrients':food.get('nutrients',{}) if food else {},'quantity_step_rows':explicit}
        row['table_variants']=duplicates.get(name,[])
        rows.append(row)
    # Qualitative additions in steps missing from the table invalidate completeness.
    for text in recipe.steps:
        for match in re.finditer(r'(?:加入|撒上|淋上|装饰)(?:一点|少许|适量)?(水果|调味料|食用油|盐|白糖|酱油|葱花)',text):
            name=canonical(match[1])
            if name not in {r['ingredient'] for r in rows}:
                rows.append({'index':len(rows),'ingredient':name,'original_name':match[1],'table_text':None,'grams':None,'origin':'unknown','evidence':[match[0]],'assumptions':[], 'weight_basis':'unspecified','edible_basis':'unknown','consumption_basis':'uncertain','composition':None,'nutrients':{},'quantity_step_rows':[]})
    fields={};nonwater=[r for r in rows if r['ingredient']!='水']
    for f in FIELDS:
        # Excluding water from the FOOD coverage denominator must not discard
        # its nonzero nutrients (the pinned water entry has 4mg sodium/100g).
        relevant=[r for r in rows if r['ingredient']!='水' or r['nutrients'].get(f)!=0]
        contributing=[r for r in relevant if r['grams'] is not None and r['nutrients'].get(f) is not None]
        missing=[r['ingredient'] for r in relevant if r not in contributing]
        retention_rows=[]
        total=0.0
        for r in contributing:
            selected=factors.get('retention_by_food_method',{}).get(r['ingredient']+'|'+(recipe.cooking_method or ''),{}).get(f)
            valid=selected and selected.get('source_url') and 0<=selected.get('value',-1)<=1
            total+=r['grams']*r['nutrients'][f]/100*(selected['value'] if valid else 1)
            retention_rows.append({'ingredient':r['ingredient'],'factor':selected if valid else None,'status':'sourced_factor_applied' if valid else 'unknown_unadjusted_input'})
        grounded=[r for r in contributing if r['origin']=='original_explicit' and r['ingredient']!='水']
        coverage=sum(r['ingredient']!='水' for r in contributing)/max(1,len(nonwater))
        complete=bool(nonwater) and not missing
        uncertain=any(r['origin']!='original_explicit' or r['consumption_basis']=='uncertain' for r in contributing)
        fields[f]={'value':round(total,6) if complete else None,'known_subtotal':round(total,6) if contributing else None,
            'coverage':round(coverage,6),'evidence_coverage':round(len(grounded)/max(1,len(nonwater)),6),
            'status':'unknown' if not complete else 'assumption_estimate' if uncertain else 'evidence_estimate',
            'missing_ingredients':missing,'sources':sorted({r['composition']['source_url'] for r in contributing}),
            'retention':retention_rows}
    fulltext='；'.join([recipe.name,*recipe.steps])
    yield_match=re.search(r'(?:成品|煮熟后|烹饪后)(?:总)?(?:净重|重量|重|约为|约)?[：:\s]*(\d+(?:\.\d+)?)\s*(克|g|千克|kg)',fulltext,re.I)
    servings_match=re.search(r'(?:可供|供|可做|可制作|可分|共分|分为|分成)\s*(\d+(?:\.\d+)?)\s*(?:人份|人食用|份)',fulltext)
    finished={'value':mass(float(yield_match[1]),yield_match[2],'成品') if yield_match else None,'origin':'original_explicit' if yield_match else 'unknown','evidence':yield_match[0] if yield_match else None}
    servings={'value':float(servings_match[1]) if servings_match else None,'origin':'original_explicit' if servings_match else 'unknown','evidence':servings_match[0] if servings_match else None}
    yield_units={'value':None,'origin':'unknown','evidence':None}
    if servings_match and (servings_match[0].startswith(('分成','分为')) or re.search(r'面团|面皮|馅|剂子|材料|原料',fulltext[max(0,servings_match.start()-20):servings_match.end()])):
        yield_units=dict(servings)
        servings={'value':None,'origin':'unknown','evidence':servings_match[0]};review.append('原文分份为生制组件，不能证明成品每人份数')
    for key,target in [('finished_weight_g',finished),('servings',servings)]:
        if target['value'] is None and ai.get(key) is not None:
            target.update(value=ai[key],origin='ai_assumption',evidence=ai.get('rationale'))
            target['range']=ai.get('finished_weight_range_g' if key=='finished_weight_g' else 'servings_range')
    reviewed=factors.get('recipe_overrides',{}).get(recipe.id,{})
    if reviewed.get('recipe_fingerprint')==recipe_digest(recipe) and reviewed.get('reviewer') and reviewed.get('source_url'):
        for key,target in [('finished_weight_g',finished),('servings',servings)]:
            if target['origin']!='original_explicit' and reviewed.get(key) is not None:
                target.update(value=reviewed[key],origin='sourced_unit_conversion',evidence=reviewed['source_url'])
    known_mass=sum(r['grams'] for r in rows if r['grams'] is not None)
    yield_factor=factors.get('yield_by_recipe',{}).get(recipe.id,{})
    complete_mass=all(r['grams'] is not None for r in rows)
    # With a complete input mass, cooking cannot create extra edible matter.
    # Reject the hypothesis (including its dependent serving count), not the
    # original source. Keep the raw model proposal in the build cache for review.
    upper=(finished.get('range') or [None,finished['value']])[1]
    if finished['origin']=='ai_assumption' and complete_mass and known_mass and upper and upper>known_mass*1.01:
        review.append('AI成品重量范围超过全部已量化投入量，份量假设退回复核')
        finished={'value':None,'origin':'unknown','evidence':'rejected_ai_mass_range'}
        if servings['origin']=='ai_assumption':servings={'value':None,'origin':'unknown','evidence':'dependent_yield_rejected'}
    if finished['value'] is None and complete_mass and yield_factor.get('recipe_fingerprint')==recipe_digest(recipe) and yield_factor.get('source_url') and .05<=yield_factor.get('value',0)<=5:
        finished.update(value=known_mass*yield_factor['value'],origin='sourced_unit_conversion',evidence=yield_factor['source_url'])
    if finished['value'] and (finished['value']>max(100,known_mass*4) or finished['value']<1):
        review.append('成品重量不满足总量校验');finished={'value':None,'origin':'unknown','evidence':'rejected_total_mass'}
    if servings['value'] and not 0.25<=servings['value']<=100:
        review.append('份数范围不合理');servings={'value':None,'origin':'unknown','evidence':'rejected_servings'}
    weight=finished['value']/servings['value'] if finished['value'] and servings['value'] else None
    if weight and not 10<=weight<=1500:
        review.append('单份重量不合理');servings={'value':None,'origin':'unknown','evidence':'rejected_portion_weight'};weight=None
    return {'version':VERSION,'rules_version':RULE_VERSION,'rules_sha256':rules_digest(),'recipe_id':recipe.id,'recipe_name':recipe.name,'recipe_fingerprint':recipe_digest(recipe),
        'composition_sha256':comp_hash,'fields':fields,'ingredients':rows,'conflicts':conflicts,'review_reasons':review,
        'finished_weight_g':finished,'servings':servings,'yield_units':yield_units,'serving_weight_g':weight,'quantified_input_mass_g':known_mass,
        'input_mass_complete':complete_mass,'yield_factor':{'value':finished['value']/known_mass,'origin':finished['origin'],'basis':'finished_mass/quantified_input_mass'} if complete_mass and known_mass and finished['value'] and not any(r['consumption_basis']=='uncertain' for r in rows) else {'value':None,'status':'unknown_or_discarded_medium'},
        'calculation_method':'sum edible input grams * sourced nutrient per100g /100; unadjusted unless attributed retention supplied; finished mass separate',
        'ai':{'used':bool(ai),'model':ai.get('model'),'status':ai.get('status','not_attempted'),'yield_prompt_version':ai.get('yield_prompt_version')},
        'factors_version':factors.get('version'),'factors_sha256':digest(factors),'review_override':reviewed or None,
        'sugar_definition':'total_sugars_not_added_sugars'}

def valid_record(recipe,record):
    return bool(record and record.get('version')==VERSION and record.get('rules_version')==RULE_VERSION and record.get('rules_sha256')==rules_digest() and record.get('recipe_fingerprint')==recipe_digest(recipe) and record.get('composition_sha256')==composition()[1] and record.get('factors_sha256')==digest(factor_registry()) and (not record.get('engineering_estimate') or record.get('engineering_rules_sha256')==hashlib.sha256((ROOT/'app/nutrition_estimates.py').read_bytes()).hexdigest()))

def summary(record,basis='recipe_total',factor=1.0):
    fields=record['fields']
    values={f:round(fields[f]['value']*factor,6) if fields[f]['value'] is not None else None for f in FIELDS}
    return _summary_values(record,fields,values,basis,factor)

def _summary_values(record,fields,values,basis,factor):
    serving_weight=record.get('serving_weight_g')
    rows=record.get('ingredients',[])
    servings_val=record['servings']['value']
    if rows and all(r.get('grams') is not None for r in rows):
        raw_total=round(sum(r['grams'] for r in rows),2)
        raw_per_serving=round(raw_total/servings_val,1) if raw_total>0 and servings_val and servings_val>0 else None
        raw_status='original_explicit' if record.get('input_mass_complete') else 'engineering_assumption'
    else:
        raw_total=None
        raw_per_serving=None
        raw_status='unknown'
    basis_assumed=(basis=='per_serving' and record['servings']['origin']!='original_explicit') or (basis=='per_100g_finished' and record['finished_weight_g']['origin']!='original_explicit')
    # Keep the original-evidence coverage shown by the UI distinct from how
    # many ingredients were subsequently estimated for a particular field.
    strict = record.get('strict_fields', fields)
    return NutritionSummary(**values,coverage=min((strict[f]['coverage'] for f in ('calories_kcal','protein_g','fat_g','carbohydrate_g')),default=0),
        source='versioned_sourced_composition_input_estimate',confidence='low' if basis_assumed or any(v['status'] in {'assumption_estimate','unknown'} for v in fields.values()) else 'medium',
        basis=basis,data_version=VERSION,servings=servings_val,serving_method=record['servings']['origin'],
        serving_weight_g=serving_weight,weight_status=record['finished_weight_g']['origin'],
        raw_input_total_g=raw_total,raw_input_per_serving_g=raw_per_serving,raw_input_weight_status=raw_status,
        field_coverage={f:fields[f]['coverage'] for f in FIELDS},field_status={f:'engineering_estimate' if fields[f]['status']=='engineering_estimate' else 'assumption_estimate' if values[f] is not None and basis_assumed else fields[f]['status'] for f in FIELDS},
        field_evidence_coverage={f:0 if basis_assumed else fields[f]['evidence_coverage'] for f in FIELDS},
        field_missing_ingredients={f:fields[f]['missing_ingredients'] for f in FIELDS},
        field_sources={f:fields[f]['sources'] for f in FIELDS},
        known_subtotals={f:round(fields[f]['known_subtotal']*factor,6) if fields[f]['known_subtotal'] is not None else None for f in FIELDS},
        missing_ingredients=list(dict.fromkeys(x for f in FIELDS for x in fields[f]['missing_ingredients'])),
        value_status='estimated' if any(v is not None for v in values.values()) else 'insufficient',
        clinical_eligible_fields=[f for f in FIELDS if fields[f]['status']=='evidence_estimate' and record['servings']['origin']=='original_explicit'],
        limitations=['原料投入估算，非熟菜实测；未提供的得率和保留因子保持未知','总糖不等同添加糖',*([record['engineering_estimate']['note']] if record.get('engineering_estimate') else []),*record['review_reasons']],
        portion_details=[{'recipe_id':record['recipe_id'],'recipe_name':record['recipe_name'],'recipe_servings':servings_val,
            'serving_weight_g':serving_weight,'serving_origin':record['servings']['origin'],'finished_weight_origin':record['finished_weight_g']['origin'],
            'raw_input_total_g':raw_total,'raw_input_per_serving_g':raw_per_serving,'raw_input_weight_status':raw_status,
            'serving_evidence':record['servings'].get('evidence'),
            'recipe_servings_range':record['servings'].get('range'),'finished_weight_range_g':record['finished_weight_g'].get('range'),
            'ingredients':record['ingredients'],'factor_from_recipe_total':factor,'record_version':VERSION}])

def meal_summary(recipes,portions,calculator,allocations=None):
    summaries=[calculator.serving(r) if r.nutrition_evidence is not None else calculator.per_person([r]) for r in recipes]
    fields={};details=[]
    for recipe,item in zip(recipes,summaries):
        assigned=(allocations or {}).get(recipe.id,portions)
        detail=(item.portion_details[0] if item.portion_details else {'recipe_id':recipe.id,'recipe_name':recipe.name,'record_version':item.data_version}).copy()
        detail['allocated_servings']=assigned
        detail['allocation_origin']='explicit_allocation' if recipe.id in (allocations or {}) else 'age_factor_engineering_assumption'
        detail['per_serving_values']={f:getattr(item,f) for f in FIELDS}
        detail['allocated_values']={f:round(getattr(item,f)*assigned,6) if getattr(item,f) is not None else None for f in FIELDS}
        detail['allocated_known_subtotals']={f:round(item.known_subtotals[f]*assigned,6) if item.known_subtotals.get(f) is not None else None for f in FIELDS}
        details.append(detail)
    for f in FIELDS:
        values=[d['allocated_values'][f] for d in details]
        fields[f]=round(sum(values),6) if values and all(v is not None for v in values) else None
    return NutritionSummary(**fields,basis='per_person_allocated_servings',source='sum_of_versioned_recipe_servings',data_version=VERSION,
        coverage=sum(s.coverage for s in summaries)/max(1,len(summaries)),
        field_coverage={f:sum(s.field_coverage.get(f,0) for s in summaries)/max(1,len(summaries)) for f in FIELDS},
        field_evidence_coverage={f:sum(s.field_evidence_coverage.get(f,0) for s in summaries)/max(1,len(summaries)) for f in FIELDS},
        field_status={f:'unknown' if fields[f] is None else 'evidence_estimate' if all(f in s.clinical_eligible_fields for s in summaries) else 'assumption_estimate' for f in FIELDS},
        field_missing_ingredients={f:list(dict.fromkeys(v for s in summaries for v in s.field_missing_ingredients.get(f,[]))) for f in FIELDS},
        field_sources={f:sorted({v for s in summaries for v in s.field_sources.get(f,[])}) for f in FIELDS},
        clinical_eligible_fields=[f for f in FIELDS if summaries and all(f in s.clinical_eligible_fields for s in summaries)],
        portion_details=details,value_status='estimated' if any(v is not None for v in fields.values()) else 'insufficient',
        limitations=['每人分配份数为工程规划假设，不是实际摄入实测','仅当每道菜对应字段及份量均可估算时求和；未知菜不按0计入'],
        known_subtotals={f:round(sum((d['allocated_values'][f] if d['allocated_values'][f] is not None else d['allocated_known_subtotals'][f]) for d in details if d['allocated_values'][f] is not None or d['allocated_known_subtotals'][f] is not None),6) if any(d['allocated_values'][f] is not None or d['allocated_known_subtotals'][f] is not None for d in details) else None for f in FIELDS})
