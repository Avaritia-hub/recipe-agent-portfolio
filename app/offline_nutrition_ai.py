"""Qwen offline proposals; no model-produced nutrient values are accepted."""
import asyncio,json,math,time
import httpx
from app.nutrition_evidence import canonical,explicit_occurrences

def validate_proposal(raw,recipe):
    if not isinstance(raw,dict) or set(raw)-{'explicit','quantities','finished_weight_g','servings','rationale','finished_weight_range_g','servings_range'}:raise ValueError('invalid_schema')
    names={canonical(i.name) for i in recipe.ingredients}|{'水'}
    text='\n'.join([*recipe.steps,*[i.raw_text or i.name for i in recipe.ingredients]])
    explicit=[]
    for row in raw.get('explicit',[]):
        if set(row)!={'ingredient','amount','unit','evidence'} or row['evidence'] not in text:raise ValueError('fabricated_explicit_evidence')
        if type(row['amount']) not in (int,float) or not math.isfinite(row['amount']) or row['amount']<=0 or not isinstance(row['unit'],str):raise ValueError('invalid_explicit_value')
        parsed=explicit_occurrences(row['evidence'],names|{'水','温水','清水','开水','冷水'})
        unit=lambda u:{'g':'克','kg':'千克','ml':'毫升','l':'升'}.get(u.lower(),u.lower())
        aligned=any(canonical(row['ingredient'])==p['ingredient'] and type(row['amount']) in (float,int) and abs(row['amount']-p['amount'])<1e-6 and unit(row['unit'])==unit(p['unit']) for p in parsed)
        aligned=aligned or any(row['evidence'] in (i.raw_text or '') and canonical(i.name)==canonical(row['ingredient']) and row['amount']==i.amount and unit(row['unit'])==unit(i.unit or '') for i in recipe.ingredients)
        if not aligned:raise ValueError('fabricated_explicit_value')
        explicit.append({**row,'evidence_location':'steps' if row['evidence'] in '\n'.join(recipe.steps) else 'ingredient_table'})
    quantities=[]
    for row in raw.get('quantities',[]):
        if set(row)!={'ingredient','grams','rationale'} or canonical(row['ingredient']) not in names:raise ValueError('unknown_ingredient')
        if type(row['grams']) not in (int,float) or not math.isfinite(row['grams']) or not 0<row['grams']<=10000:raise ValueError('invalid_grams')
        if not isinstance(row['rationale'],str) or len(row['rationale'])<4:raise ValueError('missing_rationale')
        quantities.append(row)
    for field,minimum,maximum in [('finished_weight_g',1,100000),('servings',.25,100)]:
        value=raw.get(field)
        if value is not None and (type(value) not in (float,int) or not math.isfinite(value) or not minimum<=value<=maximum):raise ValueError('invalid_'+field)
    if any(raw.get(k) is not None for k in ('finished_weight_g','servings')) and (not isinstance(raw.get('rationale'),str) or len(raw['rationale'])<4):raise ValueError('missing_yield_rationale')
    for key,field in [('finished_weight_range_g','finished_weight_g'),('servings_range','servings')]:
        span=raw.get(key)
        if span is not None and (not isinstance(span,list) or len(span)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in span) or span[0]>span[1] or (raw.get(field) is not None and not span[0]<=raw[field]<=span[1])):raise ValueError('invalid_uncertainty_range')
    return {**raw,'explicit':explicit,'quantities':quantities}

async def propose(recipe,settings,client,*,audit_explicit=False):
    start=time.monotonic()
    schema={'explicit':[{'ingredient':'食材原名','amount':100,'unit':'g','evidence':'100g原文'}] if audit_explicit else [],
            'quantities':[{'ingredient':'只限缺少重量的已列原料','grams':10,'rationale':'假设及不确定性依据'}],
            'finished_weight_g':None,'servings':None,'rationale':'成品重量及份数假设依据；不能可靠估计返回null'}
    payload={'model':settings.nutrition_ai_model,'messages':[{'role':'system','content':
        '只返回JSON。离线菜谱用量辅助，不生成热量或任何营养数。原文明确量绝不覆盖。'
        'quantities仅估计缺少克重的食材，明确属于AI假设；不得声称实测、标准标注或临床核验。'
        '水箱用水不计入食物。焯水弃液不可全部计入成品。份数必须有菜型及成品量依据，无法可靠估计则null。'
        'explicit只列做法原文明确量，evidence逐字引用最短的食材和数量，不能编造。返回schema='+json.dumps(schema,ensure_ascii=False)},
        {'role':'user','content':json.dumps({'name':recipe.name,'role':recipe.course_role,'ingredients':[i.model_dump() for i in recipe.ingredients],'steps':recipe.steps,'audit_explicit':audit_explicit},ensure_ascii=False)}],
        'max_tokens':settings.nutrition_ai_max_tokens,'temperature':0,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'}}
    if audit_explicit:
        payload['messages'][0]['content']='只抽取cooking_steps中明确写出的食材重量或容量。不要估计，不抄食材表，不输出温度、时间、设备尺寸。每个数值逐条独立列出，ingredient引用known_ingredient_names，evidence必须逐字截取做法原文。只返回JSON：'+json.dumps({'explicit':[{'ingredient':'原料名','amount':100,'unit':'g','evidence':'100g原料'}],'quantities':[],'finished_weight_g':None,'servings':None,'rationale':'只抽取做法，不作估算'},ensure_ascii=False)
        payload['messages'][1]['content']=json.dumps({'name':recipe.name,'known_ingredient_names':[canonical(i.name) for i in recipe.ingredients]+['水'],'cooking_steps':recipe.steps},ensure_ascii=False)
    else:
        from app.nutrition_evidence import build_record
        base=build_record(recipe)
        payload['messages'][0]['content']='只提出缺失克重、成品重量和份数的工程假设，绝不声称原文/实测/标准值。quantities仅限missing_quantities中的食材，不得增改已明确量。每项rationale说明假设及不确定性，不可靠返回null或空数组。explicit固定为空。输出JSON：'+json.dumps({'explicit':[],'quantities':[{'ingredient':'缺失原料名','grams':5,'rationale':'假设依据和不确定性'}],'finished_weight_g':None,'servings':None,'rationale':'成品重量及份数估算依据'},ensure_ascii=False)
        payload['messages'][1]['content']=json.dumps({'name':recipe.name,'role':recipe.course_role,'known_quantities':[{k:r[k] for k in ('ingredient','grams','origin','consumption_basis')} for r in base['ingredients'] if r['grams'] is not None],
            'missing_quantities':[{'ingredient':r['ingredient'],'original_text':r['table_text']} for r in base['ingredients'] if r['grams'] is None], 'steps':recipe.steps},ensure_ascii=False)
    if not settings.nutrition_ai_json_mode:payload.pop('response_format',None)
    result={'model':settings.nutrition_ai_model,'status':'unknown','elapsed_ms':0}
    try:
        async with asyncio.timeout(settings.nutrition_ai_timeout_seconds):
            response=await client.post(settings.nutrition_ai_base_url.rstrip('/')+'/chat/completions',json=payload,
                headers={'Authorization':'Bearer '+settings.nutrition_ai_api_key} if settings.nutrition_ai_api_key else {},timeout=settings.nutrition_ai_timeout_seconds)
            result['http_status']=response.status_code
            response.raise_for_status();body=response.json();choice=body['choices'][0]
            if choice.get('finish_reason')!='stop':raise ValueError('truncated')
            result['raw_proposal']=choice['message']['content'][:24000]
            result.update(validate_proposal(json.loads(choice['message']['content']),recipe))
            result['status']='validated_assumptions_not_verified';result['usage']=body.get('usage')
    except (TimeoutError,httpx.TimeoutException):result['status']='timeout'
    except (ValueError,KeyError,TypeError,httpx.HTTPError) as exc:result['status']='rejected';result['reason']=str(exc)[:150]
    result['elapsed_ms']=round((time.monotonic()-start)*1000)
    return result
