"""Current meal facts, response dimensions and bounded provenance records."""
from __future__ import annotations

from app.constraints import normalize_term
from app.models import ChatResponse, RecommendationResponse

PROFILE_FIELDS = ('allergens', 'avoid_ingredients', 'diseases', 'preferences')
TASK_FIELDS = ('available_ingredients', 'unavailable_ingredients', 'required_roles', 'required_role_counts',
               'max_role_counts', 'required_staple_types', 'main_course_options', 'required_ingredients',
               'texture_preferences', 'dish_count', 'diner_count', 'meal_type', 'max_cooking_minutes',
               'complexity', 'forbidden_roles', 'forbidden_methods', 'required_methods', 'only_use_available',
               'max_sodium_per_person_mg', 'max_sodium_total_mg', 'required_cuisines')


def state_facts(state):
    facts = {}
    if not state:
        return facts
    for profile in state.profiles:
        for field in PROFILE_FIELDS:
            for value in getattr(profile, field):
                key = (field, str(value), profile.id, None)
                source_key = f'{profile.id}:{field}:{value}'
                sources = state.condition_sources.get(source_key, [])
                facts[key] = {'field':field,'value':value,'owner_profile_id':profile.id, 'target_recipe_id':None,
                              'sources':list(sources) if sources else ['unknown'],
                              'scope':'meal' if field=='preferences' else 'unknown',
                              'source_turn':state.condition_turns.get(source_key), 'uncertainty':'unknown_origin' if not sources else None}
    task = state.task_constraints.model_dump(mode='json')
    for field in TASK_FIELDS:
        value=task.get(field)
        if value is None or value is False or value==[] or value=={}:
            continue
        facts[(field,None,None,None)]={'field':field,'value':value,'owner_profile_id':None,'target_recipe_id':None,
                                      'sources':['unknown'],'scope':'meal','source_turn':state.task_constraints.source_turn,
                                      'uncertainty':'unknown_origin'}
    for index, values in state.dish_avoid_ingredients.items():
        target=state.last_recipe_ids[int(index)] if index.isdigit() and int(index)<len(state.last_recipe_ids) else None
        for value in values:
            facts[('dish_avoid',value,None,target)]={'field':'dish_avoid','value':value,'owner_profile_id':None,
                'target_recipe_id':target,'sources':['unknown'],'scope':'dish','source_turn':None,'uncertainty':'unknown_origin'}
    return facts


def condition_events(before, after, request, intent, turn):
    previous, current=state_facts(before),state_facts(after)
    events=[]
    for key in sorted(previous.keys() | current.keys(), key=str):
        old,new=previous.get(key),current.get(key)
        if old and new and old['value']==new['value'] and old['sources']==new['sources']:
            continue
        fact=dict(new or old);operation='add' if old is None else 'remove' if new is None else 'modify'
        field=fact['field'];value=fact['value']
        owner=fact['owner_profile_id']
        profiles=request.profiles or []
        structured = any(p.id==owner and value in getattr(p,field,[]) for p in profiles if field in PROFILE_FIELDS)
        form = any((h.owner_profile_id in {None,owner}) and field in ('allergens','avoid_ingredients','diseases') and value in getattr(h,field,[]) for h in [*request.health_condition_updates,*([request.health_conditions] if request.health_conditions else [])]) if isinstance(value,str) else False
        has_text = isinstance(value,str) and normalize_term(value) in normalize_term(request.message)
        if field == 'preferences' and not has_text:
            from app.intent import IntentParser, SOFT_PREFERENCE_DIMENSIONS
            if operation == 'remove':
                replacing, removed = IntentParser.preference_revision(request.message)
                has_text = value in removed or any(value in group and group & replacing for group in SOFT_PREFERENCE_DIMENSIONS)
            else:
                has_text = value in IntentParser.preferences(request.message)
        if form: source='form'; evidence=None
        elif structured: source='profile'; evidence=None
        elif has_text: source='text';evidence=request.message
        elif field not in PROFILE_FIELDS:
            from app.intent import IntentParser
            parsed=IntentParser().task_constraints(request.message).model_dump(mode='json')
            if parsed.get(field)==value and value not in (None,False,[],{}):source='text';evidence=request.message
            else:source='unknown';evidence=None
        else: source='unknown';evidence=None
        fact.update(operation=operation,source=source,evidence=evidence,turn=turn,intent=intent,
                    uncertainty=None if source!='unknown' else 'unknown_origin')
        if field in ('allergens','diseases') and source!='unknown':
            fact['scope']='long_term' if any(w in request.message for w in ('长期','一直','以后都')) else 'unknown'
        elif field in PROFILE_FIELDS and fact['scope']=='unknown':fact['scope']='meal' if source=='text' else 'unknown'
        events.append(fact)
    return events


def effective_conditions(state):
    if not state:return []
    facts=state_facts(state)
    for fact in facts.values():
        matches=[e for e in state.condition_events if e.get('field')==fact['field'] and e.get('owner_profile_id')==fact['owner_profile_id'] and e.get('target_recipe_id')==fact['target_recipe_id'] and e.get('operation')!='remove' and e.get('value')==fact['value']]
        if matches:
            last=matches[-1];fact['scope']=last['scope'];fact['evidence']=last.get('evidence');fact['uncertainty']=last.get('uncertainty')
            if fact['sources']==['unknown'] and last.get('source')!='unknown':fact['sources']=[last['source']]
    return list(facts.values())


def dimensions(result, state):
    report=result.validation_report; dishes=result.dishes; requested=report.requested_dish_count
    task_failures=result.planner_trace.get('hard_failures',[])
    disease=[x.get('nutrition_targets_status') for x in report.disease_checks.values()]
    nutrition='violated' if 'violated' in disease else 'unknown' if 'unknown' in disease else 'verified_estimate' if 'verified_estimate' in disease else 'not_requested'
    allergy=[x.get('status') for values in report.allergen_checks.values() for x in values]
    unsafe=any(v.kind not in {'nutrition_data','nutrition_target'} for v in report.violations)
    only_unknown_disease = bool(report.unchecked_conditions) and all(
        item.startswith('疾病:') for item in report.unchecked_conditions
    )
    safety='violated' if unsafe or 'violated' in allergy else 'unknown' if not dishes or (
        report.unchecked_conditions and not only_unknown_disease
    ) or 'unknown' in allergy else 'checked'
    protein_requested=bool(state and any('高蛋白' in p.preferences for p in state.profiles))
    summaries=list(result.per_person_nutrition.values())
    protein='unknown' if protein_requested else 'not_requested'
    if protein_requested and summaries and all(s.data_version=='nutrition-evidence-v1' for s in summaries):
        from app.nutrition import NutritionCalculator
        protein_summaries=[result.per_person_nutrition[p.id] for p in state.profiles if '高蛋白' in p.preferences and p.id in result.per_person_nutrition]
        statuses=[NutritionCalculator.preference_check(s,'高蛋白')['status'] for s in protein_summaries]
        protein='unknown' if 'unknown' in statuses else 'estimated_met' if all(s=='estimated_met' for s in statuses) else 'estimated_unmet'
    coverage='insufficient' if not summaries or any(x.coverage < 0.6 or x.value_status=='unverified' or x.protein_g is None for x in summaries) else 'estimated'
    # A V1 engineering threshold is separate from a regulated nutrition claim.
    # A complete catalog menu with passed ingredient safety is still a valid
    # partial recommendation when disease nutrition evidence is incomplete.
    # The response carries the explicit unknown/limitation status and must not
    # claim clinical suitability.
    partial_disease_ok = (
        not report.violations and not task_failures and nutrition == 'unknown'
        and all(item.startswith('疾病:') or item in {'高血脂','高血压','高尿酸','糖尿病','高血糖','痛风'} for item in report.unchecked_conditions)
    )
    hard_ok = report.hard_constraints_passed or partial_disease_ok
    valid=bool(
        report.catalog_verified and hard_ok and
        not task_failures and nutrition != 'violated' and
        protein not in {'unknown','estimated_unmet'} and
        len(dishes) == requested and requested > 0 and
        safety == 'checked' and result.constraint_report.all_task_hard_satisfied
    )
    sodium = next((entry.value for entry in result.constraint_report.entries if entry.key == "sodium_budget"), {})
    unmet_reasons = list(result.planner_trace.get("unmet_budget_reasons", []))
    budget_status = result.planner_trace.get("nutrition_budget_status") or (
        "unmet_target_fallback" if unmet_reasons or sodium.get("status") == "over_limit"
        else "within_target" if sodium.get("status") == "within_limit" else "insufficient_data"
    )
    return {'operation':'pending', 'menu_completeness':'complete' if len(dishes)==requested and requested>0 else 'incomplete',
            'sodium_budget': sodium.get('status', 'unknown'),
            'nutrition_budget_status': budget_status,
            'unmet_budget_reasons': unmet_reasons,
            'recipe_authenticity':'unknown' if not dishes else 'catalog_verified' if report.catalog_verified else 'unverified',
            'ingredient_safety':safety, 'task_constraints':'unsatisfied' if task_failures or not result.constraint_report.all_task_hard_satisfied else 'satisfied',
            'disease_nutrition':nutrition,'protein_goal':protein,'nutrition_coverage':coverage,'valid_recommendation':valid,
            'reasons':list(dict.fromkeys([*task_failures,*(['疾病营养目标数据不足，尚未核验'] if nutrition=='unknown' else []),
                *(['高蛋白目标缺少可核验依据'] if protein=='unknown' else ['高蛋白工程估算低于本餐25g参考阈值'] if protein=='estimated_unmet' else [])]))}
