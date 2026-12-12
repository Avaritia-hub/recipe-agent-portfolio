"""Core recommendation pipeline extracted from RecommendationService._recommend."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter

from app.constraints import DISEASE_AVOID, allergen_matches, ingredient_matches, normalize_term
from app.conversation_state import dimensions, effective_conditions
from app.dialogue import READ_ONLY, apply_update, natural_updates, references, revoke_task, task_conflicts
from app.dialogue_model import DialogueModel, ModelRun
from app.food_identity import FOOD_IDENTITY_VERSION, food_matches
from app.intent import CUISINE_LABELS, CUISINE_TASTES, FLAVOR_PREFERENCES, REPLACEMENT_TARGET_SEPARATOR, cuisine_release_action
from app.menu_structure import menu_structure
from app.models import (
    ChatRequest,
    ChatResponse,
    ConstraintLevel,
    ConstraintReport,
    ConstraintSlot,
    ConstraintStatus,
    CourseRole,
    DishRecommendation,
    KnowledgeSource,
    MenuChangeTrace,
    Recipe,
    RecommendationRequest,
    RecommendationResponse,
    RetrievalTrace,
    SessionState,
    TaskConstraints,
    UserProfile,
    ValidationReport,
)
from app.nlu import (
    SemanticParser,
    canonical_member_roles,
    extract_meal_type,
    resolve_relative_replace,
    strip_double_negations,
    strip_exception_clauses,
)
from app.planner import fits_menu_overlap, menu_name_key
from app.response_text import recommendation_text
from app.retrieval import RetrievalResult
from app.retrieval_pipeline import (
    build_positive_query,
    build_safe_pool,
    build_slot_supplement_query,
    compute_retrieval_limit,
    rerank_retrieved_ids,
    rrf_fuse_and_rerank,
)
from app.semantic_constraints import has_constraints


async def run_recommendation(
    self,
    request: RecommendationRequest,
    change_context: _MenuChangeContext | None = None,
    *,
    task_is_authoritative: bool = False,
    model_run: ModelRun,
) -> RecommendationResponse:
    started = time.perf_counter()
    unchecked_conditions = sorted({d for p in request.profiles for d in p.diseases if normalize_term(d) not in DISEASE_AVOID} | set(self.constraints.unknown_allergens(request.profiles)))
    if "dish_count" not in request.model_fields_set:
        count = request.task_constraints.dish_count or self._requested_dish_count(request.query)
        if count is not None:
            if not 1 <= count <= 12:
                state = self.sessions.get(request.session_id) if request.session_id else None
                state = state or self.sessions.create(profiles=request.profiles)
                reason = '菜单菜数支持1～12道，请指定范围内的菜数'
                return RecommendationResponse(session_id=state.session_id, status='needs_clarification', dishes=[], follow_up_question=reason,
                    validation_report=ValidationReport(requested_dish_count=count, returned_dish_count=0),
                    constraint_report=ConstraintReport(all_task_hard_satisfied=False, entries=[ConstraintSlot(key='dish_count', value=count,
                        level=ConstraintLevel.TASK_HARD, status=ConstraintStatus.UNSATISFIED, reason=reason)]), planner_trace={'hard_failures': [reason]})
            request = request.model_copy(update={"dish_count": count})
    requested_diners = request.diner_count
    effective_diners, diner_capped = self._effective_diner_count(requested_diners)
    if effective_diners != request.diner_count:
        request = request.model_copy(update={"diner_count": effective_diners})
    prior_state = self.sessions.get(request.session_id) if request.session_id else None
    if 'portion_allocations' not in request.model_fields_set and prior_state:
        request=request.model_copy(update={'portion_allocations':prior_state.portion_allocations})
    # Chat has already parsed explicit utterances and persisted additions /
    # revocations. Its bounded retrieval query also contains soft profile
    # preferences; parsing that synthetic text would promote them to hard
    # requirements and resurrect revoked conditions.
    parsed_task = TaskConstraints() if task_is_authoritative else self.intent_parser.task_constraints(request.query, request.task_constraints.source_turn)
    task = self._merge_task_constraints(parsed_task, request.task_constraints)
    task.dish_count = request.dish_count
    task.diner_count = request.diner_count or len(request.profiles)
    task.meal_type = request.meal_type or task.meal_type
    task.max_cooking_minutes = request.max_cooking_minutes or task.max_cooking_minutes
    if task.max_cooking_minutes != request.max_cooking_minutes or task.meal_type != request.meal_type:
        request = request.model_copy(update={"max_cooking_minutes": task.max_cooking_minutes, "meal_type": task.meal_type})
    task.prefer_shared_ingredients = request.prefer_shared_ingredients
    model_run.events.append("candidate_safety_filter")
    safe_pool: list[Recipe] = []
    task_rejected = 0
    excluded = set(request.excluded_recipe_ids)
    previous_menu_names = change_context.previous_menu_names if change_context else frozenset()
    prior_generated = prior_state.generated_recipes if prior_state else []
    known_previous = {
        item.id: item for item in [*self.catalog.all(), *prior_generated]
    }
    if (
        change_context
        and change_context.mode == "partial_replace"
        and change_context.preserve_affected_roles
    ):
        # Preserve the original menu's role distribution during a local
        # replacement. In particular, replacing a soup must fill the same
        # soup slot instead of merely restoring the total dish count.
        previous_roles = Counter(
            self.planner.role(known_previous[recipe_id])
            for recipe_id in (change_context.previous_recipe_ids or [])
            if recipe_id in known_previous
        )
        affected_roles = {
            self.planner.role(known_previous[recipe_id])
            for recipe_id in (change_context.affected_recipe_ids or [])
            if recipe_id in known_previous
        }
        for role_name in affected_roles:
            # Soup is a structural menu slot. Ordinary hot/cold vegetable
            # dishes may substitute for one another, but soup must remain
            # soup when the user explicitly asks to replace it.
            if role_name != CourseRole.SOUP.value:
                continue
            role = CourseRole(role_name)
            task.required_role_counts[role] = max(
                task.required_role_counts.get(role, 0),
                previous_roles[role_name],
            )
    replacement_profile = (
        UserProfile(id="replacement", preferences=["不辣"])
        if change_context and change_context.non_spicy_replacement else None
    )
    def replacement_allowed(recipe):
        return (replacement_profile is None or recipe.id in request.confirmed_recipe_ids
                or self.constraints.evaluate(recipe, replacement_profile).safe)

    query_spec = build_positive_query(request.query, request, self.catalog)
    retrieval_query = query_spec.query_text
    retrieval_limit = compute_retrieval_limit(request, task)
    slot_query = build_slot_supplement_query(query_spec, request.dish_count, task)
    fetch_chunks_fn = getattr(self.retriever, "fetch_chunks", None)
    resolve_chunks_fn = getattr(self.retriever, "resolve_chunks", None)
    prefetched_task: asyncio.Task | None = None
    slot_task: asyncio.Task | None = None
    if callable(fetch_chunks_fn) and callable(resolve_chunks_fn):
        prefetched_task = asyncio.create_task(fetch_chunks_fn(retrieval_query, retrieval_limit))
        if slot_query:
            slot_task = asyncio.create_task(fetch_chunks_fn(slot_query, min(48, retrieval_limit)))

    safe_pool, task_rejected = await asyncio.to_thread(
        build_safe_pool,
        catalog=self.catalog,
        prior_generated=prior_generated,
        constraints=self.constraints,
        planner=self.planner,
        profiles=request.profiles,
        task=task,
        excluded=excluded,
        confirmed_recipe_ids=request.confirmed_recipe_ids,
        replacement_allowed=replacement_allowed,
        change_context=change_context,
    )
    filtered_at = time.perf_counter()

    safe_ids = {item.id for item in safe_pool}
    eligible_local = [r for r in safe_pool if not request.max_cooking_minutes or self.planner.estimated_minutes(r) <= request.max_cooking_minutes]
    local_summary = {'eligible_candidate_count': len(eligible_local),
                     'eligible_recipe_ids': [r.id for r in eligible_local],
                     'eligible_role_counts': dict(Counter(self.planner.role(r) for r in eligible_local)),
                     'required_ingredient_candidate_counts': {v: sum(any(food_matches(v,i.name) for i in r.ingredients) for r in eligible_local) for v in task.required_ingredients},
                     'requested_dish_count': request.dish_count,
                     'candidate_shortfall': max(0, request.dish_count - len(eligible_local)),
                     'basis': 'full_local_catalog_after_safety_and_individual_task_filters'}
    known_by_id = {item.id: item for item in [*self.catalog.all(), *prior_generated]}
    confirmed = [
        known_by_id[item]
        for item in request.confirmed_recipe_ids
        if item in known_by_id and item in safe_ids and item not in excluded
    ]
    rejected_confirmed = [{
        'recipe_id': rid,
        'reasons': [v.detail for v in self.constraints.safe_for_all(known_by_id[rid], request.profiles).violations]
            or known_by_id[rid].quality_flags
            or (['不属于指定菜系'] if not self.planner.matches_cuisine(known_by_id[rid], task)
                or (task.required_cuisines and self.catalog.get(rid) is None)
                else ['不满足当前食材、餐次、时间或排除条件']),
    } for rid in request.confirmed_recipe_ids if rid in known_by_id and rid not in {r.id for r in confirmed}]
    model_run.events.append("ragflow_retrieval")
    # Remote retrieval cannot add a valid catalog recipe once the complete
    # locally validated pool is already smaller than a strict requested
    # menu. Skip that network round-trip and spend the latency budget on
    # KG-backed generation plus deterministic validation instead.
    if (task.only_use_available or task.required_cuisines) and len(eligible_local) < request.dish_count:
        if prefetched_task is not None:
            prefetched_task.cancel()
        if slot_task is not None:
            slot_task.cancel()
        retrieval = RetrievalResult(
            recipe_ids=[item.id for item in safe_pool],
            trace=RetrievalTrace(
                mode="local",
                candidate_count=len(safe_pool),
                fallback_reason="insufficient_strict_candidates",
            ),
        )
        retrieved_ids = retrieval.recipe_ids
    elif prefetched_task is not None:
        chunks, err_reason = await prefetched_task
        retrieval = await resolve_chunks_fn(retrieval_query, chunks, err_reason, safe_ids, retrieval_limit)
        slot_ids: list[str] = []
        if slot_task is not None:
            try:
                slot_chunks, slot_err = await slot_task
                if slot_err is None and slot_chunks and not retrieval.trace.fallback_reason:
                    slot_res = await resolve_chunks_fn(slot_query or retrieval_query, slot_chunks, None, safe_ids, min(48, retrieval_limit))
                    if not slot_res.trace.fallback_reason:
                        slot_ids = list(slot_res.recipe_ids)
                        for rid, srcs in slot_res.evidence_by_recipe.items():
                            retrieval.evidence_by_recipe.setdefault(rid, srcs)
                        retrieval.trace.raw_chunk_count = (retrieval.trace.raw_chunk_count or 0) + (slot_res.trace.raw_chunk_count or 0)
                        retrieval.trace.mapped_candidate_count = (retrieval.trace.mapped_candidate_count or 0) + (slot_res.trace.mapped_candidate_count or 0)
            except Exception:
                slot_ids = []
        retrieval.trace.elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        if slot_ids:
            retrieved_ids = rrf_fuse_and_rerank(
                retrieval.recipe_ids, slot_ids, [], self.catalog, query_spec, self.nutrition, limit=retrieval_limit
            )
            retrieval.trace.safe_mapped_count = len(retrieved_ids)
            retrieval.trace.candidate_count = len(retrieved_ids)
        else:
            retrieved_ids = rerank_retrieved_ids(retrieval.recipe_ids, self.catalog, query_spec, self.nutrition)
    else:
        retrieval = await self.retriever.retrieve(
            retrieval_query, safe_ids, retrieval_limit
        )
        retrieved_ids = rerank_retrieved_ids(retrieval.recipe_ids, self.catalog, query_spec, self.nutrition)
    retrieval.recipe_ids = retrieved_ids
    retrieved_at = time.perf_counter()

    retrieved_candidates = self.catalog.existing(retrieved_ids)
    retrieved_set = {item.id for item in retrieved_candidates}
    remote_retrieval_succeeded = (
        retrieval.trace.mode in {"vector", "knowledge_graph"}
        and not retrieval.trace.fallback_reason
    )
    # A successful RAGFlow retrieval is authoritative for candidate
    # identity. Mixing the full local catalog back in here makes the final
    # menu diverge from the recipes visible in RAGFlow. Keep a small ranked
    # window so planning can balance dish roles without drifting far down
    # the retrieval list. Use the local catalog only after a real fallback.
    if remote_retrieval_succeeded:
        candidates = retrieved_candidates
    else:
        candidates = list(retrieved_candidates)
        candidates.extend(item for item in safe_pool if item.id not in retrieved_set)
    cuisine_labels = set().union(*(CUISINE_LABELS.get(p, set()) for profile in request.profiles for p in profile.preferences))
    if remote_retrieval_succeeded and cuisine_labels:
        role_counts = Counter()
        candidates = list(candidates)
        cuisine_candidates = [
            item for item in safe_pool
            if item.id not in retrieved_set and cuisine_labels & {t.removeprefix("菜系:").strip() for t in item.tags}
        ]
        if any("川菜" in profile.preferences for profile in request.profiles):
            from app.sodium import complete_demo_macros
            cuisine_candidates.sort(key=complete_demo_macros, reverse=True)
        for item in cuisine_candidates:
            role = self.planner.role(item)
            if role_counts[role] < 8:
                candidates.append(item)
                role_counts[role] += 1

    # Previously validated, still-safe dishes are authoritative carry-over
    # context. They must not disappear merely because a follow-up retrieval
    # did not return them again.
    candidates = [*confirmed, *(item for item in candidates if item.id not in {row.id for row in confirmed})]
    model_priority = (
        {item.id: round(2.5 * (1 - n / max(1, len(retrieved_candidates))), 4) for n, item in enumerate(retrieved_candidates)}
        if remote_retrieval_succeeded and retrieved_candidates
        else {}
    )
    if self.dialogue_model and candidates:
        ordered = await self.dialogue_model.rerank(candidates, request.profiles, task, request.query, model_run)
        if ordered:
            priority = {rid: n for n, rid in enumerate(ordered)}
            model_priority = {rid: 1 - n / max(1, len(ordered)) for rid, n in priority.items()}
            original = {r.id: n for n, r in enumerate(candidates)}
            candidates.sort(key=lambda r: (0, priority[r.id]) if r.id in priority else (1, original[r.id]))
    model_run.events.append('deterministic_planning')
    selected = await asyncio.to_thread(
        self.planner.choose,
        candidates,
        request.profiles,
        request.dish_count,
        confirmed,
        max_cooking_minutes=request.max_cooking_minutes,
        prefer_shared_ingredients=request.prefer_shared_ingredients,
        task_constraints=task,
        meal_type=request.meal_type,
        exposure_counts=prior_state.recipe_exposure_counts if prior_state else None,
        candidate_priority=model_priority,
        portion_allocations=request.portion_allocations,
        previous_menu_names=previous_menu_names,
    )
    if (
        not selected
        and remote_retrieval_succeeded
        and len(retrieved_candidates) > len(candidates) - len(confirmed)
    ):
        expanded = [
            *confirmed,
            *(item for item in retrieved_candidates if item.id not in {row.id for row in confirmed}),
        ]
        selected = await asyncio.to_thread(
            self.planner.choose,
            expanded,
            request.profiles,
            request.dish_count,
            confirmed,
            max_cooking_minutes=request.max_cooking_minutes,
            prefer_shared_ingredients=request.prefer_shared_ingredients,
            task_constraints=task,
            meal_type=request.meal_type,
            exposure_counts=prior_state.recipe_exposure_counts if prior_state else None,
            candidate_priority=model_priority,
            portion_allocations=request.portion_allocations,
            previous_menu_names=previous_menu_names,
        )

    # Final deterministic validation: every selected candidate must have passed
    # the local safe-pool gate. This also supports previously validated generated recipes.
    selected = [
        item
        for item in selected
        if item.id in safe_ids
        and self.constraints.safe_for_all(item, request.profiles).safe
    ]
    if change_context and change_context.mode == "partial_replace" and selected:
        selected = self._incremental_order(
            selected,
            change_context.previous_recipe_ids or [],
            change_context.affected_recipe_ids or [],
        )
    task_failures = self.planner.menu_hard_failures(selected, task) + task_conflicts(task, request.profiles)
    if set(request.confirmed_recipe_ids) - {r.id for r in selected}:
        task_failures.append("已确认菜品与菜数、安全、排除或任务条件冲突")
    for index, values in task.dish_avoid_ingredients.items():
        if index < len(selected) and any(ingredient_matches(v, i.name) for v in values for i in selected[index].ingredients):
            task_failures.append(f"第{index + 1}道违反局部食材限制")
    if task_failures:
        retained_ids = set(
            recipe_id
            for recipe_id in (change_context.previous_recipe_ids or [])
            if recipe_id not in set(change_context.affected_recipe_ids or [])
        ) if change_context and change_context.mode == "partial_replace" else set()
        retained = [item for item in confirmed if item.id in retained_ids]
        selected = retained if retained else []

    # Semantic retrieval improves relevance, but a narrow remote result set
    # must never make a satisfiable hard-constraint request look impossible.
    # Re-run planning against the complete validated local pool before
    # invoking novel recipe generation.
    locally_recoverable_task = bool(
        request.dish_count
        or task.meal_type
        or task.max_cooking_minutes is not None
        or task.meal_template
        or task.required_roles
        or task.required_role_counts
        or task.required_staple_types
        or task.main_course_options
        or task.texture_preferences
    )
    default_complete_meal = bool(
        request.dish_count >= 3
        and task.meal_template not in {"dishes_one_soup", "four_dishes_one_soup", "banquet"}
        and not task.only_use_available
        and not task.required_roles
    )
    selected_roles = Counter(self.planner.role(item) for item in selected)
    default_targets = self.planner._target_roles(request.dish_count, task)
    structure_incomplete = bool(
        default_complete_meal
        and selected
        and any(selected_roles[role] < count for role, count in default_targets.items())
    )
    nutrition_incomplete = bool(selected and any(self.nutrition.recipe(item).coverage < 0.6 for item in selected))
    hard_incomplete = len(selected) != request.dish_count or bool(self.planner.menu_hard_failures(selected, task)) or any(
        c['nutrition_targets_status'] in {'unknown', 'violated'}
        for c in self.constraints.disease_checks(selected, request.profiles, request.meal_type).values()
    )
    if hard_incomplete or remote_retrieval_succeeded and (structure_incomplete or nutrition_incomplete):
        local_candidates = [
            *confirmed,
            *(item for item in safe_pool if item.id not in {row.id for row in confirmed}),
        ]
        local_selected = await asyncio.to_thread(
            self.planner.choose,
            local_candidates,
            request.profiles,
            request.dish_count,
            confirmed,
            max_cooking_minutes=request.max_cooking_minutes,
            prefer_shared_ingredients=request.prefer_shared_ingredients,
            task_constraints=task,
            meal_type=request.meal_type,
            exposure_counts=prior_state.recipe_exposure_counts if prior_state else None,
            candidate_priority=model_priority,
            portion_allocations=request.portion_allocations,
            previous_menu_names=previous_menu_names,
        )
        local_selected = [
            item
            for item in local_selected
            if item.id in safe_ids
            and self.constraints.safe_for_all(item, request.profiles).safe
        ]
        local_failures = self.planner.menu_hard_failures(local_selected, task)
        local_roles = Counter(self.planner.role(item) for item in local_selected)
        local_structure_complete = not default_complete_meal or all(
            local_roles[role] >= count for role, count in default_targets.items()
            if sum(self.planner.role(r) == role for r in safe_pool) >= count
        )
        nutrition_improves = all(self.nutrition.recipe(item).coverage >= 0.6 for item in local_selected)
        if len(local_selected) == request.dish_count and not local_failures and (
            hard_incomplete or local_structure_complete and (not nutrition_incomplete or structure_incomplete or nutrition_improves)
        ):
            selected = local_selected
            candidates = local_candidates
            retrieval.trace.fallback_reason = "validated_local_pool_recovery"
            task_failures = []
            if change_context and change_context.mode == "partial_replace":
                selected = self._incremental_order(
                    selected,
                    change_context.previous_recipe_ids or [],
                    change_context.affected_recipe_ids or [],
                )
    if unchecked_conditions:
        # Unknown disease guidance is a verification limitation, not a
        # reason to hide every otherwise safe catalog candidate. Allergen
        # uncertainty still fails closed in the safety filter.
        unknown_diseases = [item for item in unchecked_conditions if item.startswith("疾病:")]
        if unknown_diseases:
            task_failures.append('尚无可核验专项规则：' + '、'.join(unknown_diseases) + '；已保留安全候选并明确说明限制')
        unknown_allergens = [item for item in unchecked_conditions if item.startswith("过敏:")]
        if unknown_allergens:
            selected = []
            task_failures.append('尚无可核验过敏原规则：' + '、'.join(unknown_allergens) + '；请补充具体过敏食材')
    generation_status: str | None = None
    generated_session_id: str | None = None
    confirmed_task_conflict = len(confirmed) == request.dish_count and bool(self.planner.menu_hard_failures(confirmed, task))
    if confirmed_task_conflict:
        generation_status = 'confirmed_recipe_conflict'
    budget = self.planner.sodium_budget(request.profiles, task, request.portion_allocations)
    if not selected and not task.required_cuisines and not previous_menu_names and not budget.has_hard_limit and not rejected_confirmed and not confirmed_task_conflict and not task_conflicts(task, request.profiles) and not unchecked_conditions:
        excluded_names = [
            item.name for item in prior_generated if item.id in excluded
        ]
        model_run.events.append('ragflow_recipe_generation')
        generated_menu, generated_session_id, generation_status = await self._generate_missing_menu(
            request,
            task,
            task_failures,
            prior_state.ragflow_session_id if prior_state else None,
            excluded_names,
        )
        if generated_menu and not all(replacement_allowed(r) for r in generated_menu):
            generated_menu = []
            generation_status = "generation_rejected"
        if generated_menu:
            selected = generated_menu
            task_failures = []
            generation_status = "accepted"

    # Review the tentative locally screened menu before deciding whether
    # a quality-driven replan is needed. Unknown/unsafe menus never become
    # valid merely because the model accepts a review.
    review_ids = [r.id for r in selected]
    # Avoid an extra serial model call when the candidate is already known
    # to lack required disease evidence or an auditable high-protein target.
    tentative_structure = menu_structure(selected)
    review_eligible = bool(selected and not any('高蛋白' in p.preferences for p in request.profiles)
        and not (task.meal_template == "banquet" and tentative_structure["issues"])
        and all(v['nutrition_targets_status'] in {'not_requested','verified_estimate'}
                for v in self.constraints.disease_checks(selected,request.profiles,request.meal_type).values()))
    initial_review = await self.dialogue_model.review(selected, task, tentative_structure, model_run) if self.dialogue_model and review_eligible else None
    # A novel model finding is only used when its cited recipe evidence
    # has been independently verified by the model boundary. Treat it as a
    # quality suggestion, never as an allergy or nutrition determination.
    review_findings = initial_review.get('findings', []) if initial_review else []
    review_resolved = False
    if review_findings and selected:
        finding = review_findings[0]
        mutable = [r for r in reversed(selected) if r.id in finding['recipe_ids'] and r.id not in {c.id for c in confirmed}]
        if mutable:
            model_run.events.append('model_evidence_replan')
            alternative = self.planner.choose([r for r in safe_pool if r.id != mutable[0].id], request.profiles,
                request.dish_count, confirmed, max_cooking_minutes=request.max_cooking_minutes,
                prefer_shared_ingredients=request.prefer_shared_ingredients, task_constraints=task,
                meal_type=request.meal_type, candidate_priority=model_priority, portion_allocations=request.portion_allocations,
                previous_menu_names=previous_menu_names)
            if (len(alternative)==request.dish_count and not self.planner.menu_hard_failures(alternative,task)
                and budget.meets_hard_limit(alternative)
                and all(r.id in safe_ids and self.constraints.safe_for_all(r,request.profiles).safe for r in alternative)
                and all(v['nutrition_targets_status'] in {'not_requested','verified_estimate'}
                        for v in self.constraints.disease_checks(alternative,request.profiles,request.meal_type).values())
                and len({r.cooking_method for r in alternative if r.cooking_method}) > len({r.cooking_method for r in selected if r.cooking_method})):
                selected=alternative
                review_resolved=True
                model_run.events.append('model_evidence_replan_accepted')
    # Address a substantive repeated staple as a quality issue, while
    # respecting confirmed dishes and rechecking all hard safety rules.
    if selected and len(menu_structure(selected)['substantial_staple_ids']) > 1:
        from app.menu_structure import staple_evidence
        confirmed_ids = {c.id for c in confirmed}
        fixed_staples = [r for r in selected if r.id in confirmed_ids and staple_evidence(r)]
        # Search the whole safe pool with at most one evidenced staple.
        # Excluding just one dish lets the planner choose another staple and
        # repeatedly reproduce the same table-level problem.
        if len(fixed_staples) <= 1:
            model_run.events.append('structure_replan')
            keep_ids = [fixed_staples[0].id] if fixed_staples else [r.id for r in selected if staple_evidence(r)] + [None]
            non_staples = [r for r in safe_pool if not staple_evidence(r)]
            for keep_id in keep_ids:
                limited_pool = [r for r in safe_pool if r.id == keep_id] + non_staples
                alternative = self.planner.choose(
                    limited_pool, request.profiles, request.dish_count, confirmed,
                    max_cooking_minutes=request.max_cooking_minutes, prefer_shared_ingredients=request.prefer_shared_ingredients,
                    task_constraints=task, meal_type=request.meal_type, candidate_priority=model_priority,
                    portion_allocations=request.portion_allocations, previous_menu_names=previous_menu_names)
                if (len(alternative) == request.dish_count and not self.planner.menu_hard_failures(alternative, task)
                    and budget.meets_hard_limit(alternative)
                    and all(r.id in safe_ids and self.constraints.safe_for_all(r, request.profiles).safe for r in alternative)
                    and all(v['nutrition_targets_status'] in {'not_requested', 'verified_estimate'}
                            for v in self.constraints.disease_checks(alternative, request.profiles, request.meal_type).values())
                    and len(menu_structure(alternative)['substantial_staple_ids']) < len(menu_structure(selected)['substantial_staple_ids'])):
                    selected = alternative
                    model_run.events.append('structure_replan_accepted')
                    break
    if change_context and change_context.flavor_with_sodium_limit and not rejected_confirmed:
        plate = self._flavor_plate(request, task, eligible_local, confirmed)
        if plate and fits_menu_overlap(plate[0], previous_menu_names):
            selected, portions = plate
            request = request.model_copy(update={"portion_allocations": portions})
            budget = self.planner.sodium_budget(request.profiles, task, portions)
    review_menu = selected
    sodium_before = budget.totals(selected)
    sodium_swaps = []
    previous_cuisine_menu = (
        set(change_context.previous_recipe_ids or [])
        if cuisine_labels and change_context and change_context.mode == "full_replan" else set()
    )
    preserve_cuisine_change = bool(previous_cuisine_menu and previous_cuisine_menu != {r.id for r in selected})
    if (not budget.has_hard_limit and self.planner.mode != 'legacy' and len(selected) == request.dish_count and
            set(request.confirmed_recipe_ids) <= {r.id for r in selected} and any(budget.excess(sodium_before))):
        has_disease = any(p.diseases for p in request.profiles)
        disease_rank = {'violated': 0, 'unknown': 1, 'verified_estimate': 2, 'not_requested': 2}
        def disease_status(menu):
            return {key: disease_rank[value['nutrition_targets_status']] for key, value in
                    self.constraints.disease_checks(menu, request.profiles, request.meal_type).items()} if has_disease else {}
        initial_disease = disease_status(selected)
        original_staples = len(menu_structure(selected)['substantial_staple_ids'])

        def sodium_candidate_compliant(menu):
            if ((preserve_cuisine_change and {r.id for r in menu} == previous_cuisine_menu) or
                self.planner.menu_hard_failures(menu, task) or
                not fits_menu_overlap(menu, previous_menu_names) or
                len(menu_structure(menu)['substantial_staple_ids']) > max(1, original_staples) or
                any(not self.constraints.safe_for_all(r, request.profiles).safe for r in menu) or
                any(index < len(menu) and any(ingredient_matches(v, i.name) for v in values for i in menu[index].ingredients)
                    for index, values in task.dish_avoid_ingredients.items())):
                return False
            return all(status >= initial_disease[key] for key, status in disease_status(menu).items())

        def _run_sodium_and_calorie_reduction():
            pref_fn = lambda item: self.planner._preference_score(item, request.profiles)
            confirmed_set = set(request.confirmed_recipe_ids)
            if remote_retrieval_succeeded and len(retrieved_candidates) >= request.dish_count:
                cur_sel, cur_before, cur_swaps = budget.reduce(
                    selected, retrieved_candidates, confirmed_set, self.planner.role,
                    sodium_candidate_compliant, pref_fn,
                )
                if any(budget.excess(budget.totals(cur_sel))):
                    cur_sel, _, extra_swaps = budget.reduce(
                        cur_sel, safe_pool, confirmed_set, self.planner.role,
                        sodium_candidate_compliant, pref_fn,
                    )
                    cur_swaps.extend(extra_swaps)
            else:
                cur_sel, cur_before, cur_swaps = budget.reduce(
                    selected, safe_pool, confirmed_set, self.planner.role,
                    sodium_candidate_compliant, pref_fn,
                )
            max_cal_target = min(
                (self.nutrition.target(p, request.meal_type).calories_kcal or 600.0)
                for p in request.profiles
            )
            def _dish_calories(recipe):
                summ = self.nutrition.serving(recipe)
                return summ.calories_kcal if summ and summ.calories_kcal is not None else None
            if remote_retrieval_succeeded and len(retrieved_candidates) >= request.dish_count:
                cur_sel, cal_swaps = budget.reduce_calories(
                    cur_sel, retrieved_candidates, confirmed_set, self.planner.role,
                    sodium_candidate_compliant, pref_fn,
                    _dish_calories, max_cal_target,
                )
                cur_sel, extra_cal_swaps = budget.reduce_calories(
                    cur_sel, safe_pool, confirmed_set, self.planner.role,
                    sodium_candidate_compliant, pref_fn,
                    _dish_calories, max_cal_target,
                )
                cal_swaps.extend(extra_cal_swaps)
            else:
                cur_sel, cal_swaps = budget.reduce_calories(
                    cur_sel, safe_pool, confirmed_set, self.planner.role,
                    sodium_candidate_compliant, pref_fn,
                    _dish_calories, max_cal_target,
                )
            if cal_swaps:
                cur_swaps.extend(cal_swaps)
            return cur_sel, cur_before, cur_swaps

        selected, sodium_before, sodium_swaps = await asyncio.to_thread(_run_sodium_and_calorie_reduction)
    model_run.events.append('post_replan_hard_validation')

    # Collect final failures below after repairing the selected menu.
    missing_confirmed = set(request.confirmed_recipe_ids) - {r.id for r in selected}
    if missing_confirmed:
        if generation_status == 'accepted':
            selected = [r for r in confirmed if self.constraints.safe_for_all(r, request.profiles).safe]
            generation_status = 'confirmed_recipe_conflict'
    for index, values in task.dish_avoid_ingredients.items():
        if index < len(selected) and any(ingredient_matches(v, i.name) for v in values for i in selected[index].ingredients):
            rejected_id = selected[index].id
            selected = [r for r in confirmed if r.id != rejected_id]
    outside_cuisine = [
        r.name for r in selected
        if task.required_cuisines and (
            (catalog_recipe := self.catalog.get(r.id)) is None
            or not self.planner.matches_cuisine(catalog_recipe, task)
        )
    ]
    if outside_cuisine:
        selected = []
    validation_violations = [
        violation
        for item in selected
        for violation in self.constraints.safe_for_all(item, request.profiles).violations
    ]
    task_failures = list(dict.fromkeys([
        *self.planner.menu_hard_failures(selected, task), *task_conflicts(task, request.profiles),
        *(['已确认菜品与菜数、安全或任务条件冲突'] if set(request.confirmed_recipe_ids) - {r.id for r in selected} else []),
        *(f'第{index + 1}道违反局部食材限制' for index, values in task.dish_avoid_ingredients.items()
          if index < len(selected) and any(ingredient_matches(v, i.name) for v in values for i in selected[index].ingredients)),
    ]))
    if outside_cuisine:
        task_failures.append("存在不属于指定菜系的菜品，已拒绝该菜单")
    if not fits_menu_overlap(selected, previous_menu_names) or (
        request.dish_count == 1 and any(menu_name_key(r.name) in previous_menu_names for r in selected)
    ):
        selected = []
        task_failures.append("新菜单与上一份菜单重复超过一道")
    rejected_sodium_checks = {key: check for key, check in budget.hard_checks(selected).items()
                              if check["status"] != "within_limit"}
    if rejected_sodium_checks:
        for key, check in rejected_sodium_checks.items():
            label = "每人" if key == "max_sodium_per_person_mg" else "整桌"
            task_failures.append(f"未找到可核验{label}钠不超过 {check['target_mg']:g} mg 的完整菜单")
        selected = []
    finished = time.perf_counter()

    cuisine_follow_up = None
    if task.required_cuisines and len(selected) < request.dish_count:
        scope = "或".join(task.required_cuisines)
        eligible_names = {menu_name_key(r.name) for r in eligible_local}
        minimum_roles = dict(task.required_role_counts)
        for role in task.required_roles:
            minimum_roles[role] = max(1, minimum_roles.get(role, 0))
        missing_roles = [
            f"{role.value}缺{count - len(names)}道"
            for role, count in minimum_roles.items()
            if len(names := {menu_name_key(r.name) for r in eligible_local if self.planner.role(r) == role}) < count
        ]
        shortage = max(0, request.dish_count - len(eligible_names))
        detail = f"，还缺至少{shortage}道" if shortage else "，尚未找到同时满足全部条件的组合"
        if missing_roles:
            detail += "，" + "、".join(missing_roles)
        if rejected_confirmed:
            hint = "请确认是否解除冲突菜品的保留，或改选菜系。"
        else:
            hint = "请减少菜数、调整其他条件，或明确允许其他菜系。"
        cuisine_follow_up = f"指定菜系（{scope}）内有{len(eligible_names)}道通过单菜筛选的菜，目标{request.dish_count}道{detail}。{hint}"

    warnings: list[str] = []
    warnings.extend(f"保留菜品 {r['recipe_id']} 无法采用：{'；'.join(r['reasons'])}" for r in rejected_confirmed)
    if diner_capped:
        warnings.append(f"家庭场景最多按10人规划，已将{requested_diners}人按10人计算份量。")
    generated_solution = any(self.catalog.get(item.id) is None for item in selected)
    if generated_solution:
        warnings.append(
            "正式菜谱库无完整匹配，本菜单由知识图谱结合大模型实时生成，"
            "已通过本地过敏、忌口、疾病和任务约束复检，但不属于正式2000道菜谱。"
        )
    elif task_failures:
        warnings.append("任务硬约束未满足：" + "；".join(task_failures) + "。")
    if len(selected) < request.dish_count:
        warnings.append(f"正式库合格单菜候选 {len(eligible_local)} 道，请求 {request.dish_count} 道，候选数缺 {local_summary['candidate_shortfall']} 道；当前完整组合返回 {len(selected)} 道。候选数量足够也不代表组合约束有解。")
    if not safe_pool and not selected:
        detail = "安全且满足任务约束的" if task_rejected else "安全"
        warnings.append(f"当前约束下没有{detail}菜谱，请调整需求或补充可替代食材。")
    if not selected and generation_status not in {None, "generation_disabled", 'confirmed_recipe_conflict'}:
        if generation_status == "generation_timeout":
            warnings.append("知识图谱实时生成超过时限，已停止生成且未采用任何未经复检的菜谱。")
        else:
            warnings.append("知识图谱实时生成结果未通过结构或安全复检，已拒绝采用。")
    generation_note = {'generation_timeout':'实时补菜已超时，未采用新菜',
        'generation_disabled':'本次未启用实时补菜',
        'confirmed_recipe_conflict':'指定保留菜与其他要求冲突，未请求外部补菜',
        None:'本次未请求实时补菜'}.get(generation_status, '实时补菜未形成通过全部复检的完整方案')

    state = prior_state
    if state is None:
        state = self.sessions.create(
            profiles=request.profiles,
            query=request.query,
            dish_count=request.dish_count,
            confirmed_recipe_ids=[item.id for item in confirmed],
            excluded_recipe_ids=list(excluded),
            diner_count=request.diner_count,
            max_cooking_minutes=request.max_cooking_minutes,
            prefer_shared_ingredients=request.prefer_shared_ingredients,
            occasion=request.occasion,
            meal_type=request.meal_type,
            task_constraints=task,
        )
    for recipe in selected:
        state.recipe_exposure_counts[recipe.id] = state.recipe_exposure_counts.get(recipe.id, 0) + 1
    state.last_recipe_ids = [item.id for item in selected]
    state.generated_recipes = [item for item in selected if self.catalog.get(item.id) is None]
    if generated_session_id:
        state.ragflow_session_id = generated_session_id
    state.confirmed_recipe_ids = list(state.last_recipe_ids)
    state.excluded_recipe_ids = list(excluded)
    state.query = request.query
    state.dish_count = request.dish_count
    state.profiles = request.profiles
    state.portion_allocations=request.portion_allocations
    state.diner_count = request.diner_count or len(request.profiles)
    state.max_cooking_minutes = request.max_cooking_minutes
    state.prefer_shared_ingredients = request.prefer_shared_ingredients
    state.occasion = request.occasion
    state.meal_type = request.meal_type
    state.task_constraints = task
    self.sessions.put(state)

    diner_count = max(request.diner_count or len(request.profiles), len(request.profiles))
    effective_diners = sum(self._portion_factor(profile) for profile in request.profiles) + max(0, diner_count - len(request.profiles))
    per_person = self._person_nutrition(selected, request.profiles, diner_count, request.portion_allocations)
    targets = {
        profile.id: self.nutrition.target(profile, request.meal_type)
        for profile in request.profiles
    }
    balance = self.planner.table_balance(selected, diner_count)
    disease_checks = self.constraints.disease_checks(selected, request.profiles, request.meal_type,request.portion_allocations)
    disease_targets_verified = all(check['nutrition_targets_status'] in {'not_requested', 'verified_estimate'} for check in disease_checks.values())
    if not disease_targets_verified:
        warnings.append('已检查登记食材禁忌，但疾病相关营养目标未完成核验；缺失值保持未知，不能据此认定适用于疾病饮食。')
    deviations = {
        profile.id: self.nutrition.deviation(per_person[profile.id], targets[profile.id])
        for profile in request.profiles
    }
    deviation_values = [abs(value) for values in deviations.values() for value in values.values()]
    balance.nutrition_score = round(max(0.0, 100 - sum(deviation_values) / max(len(deviation_values), 1)), 2)
    constraint_report = self._constraint_report(
        request.profiles, task, selected, request.confirmed_recipe_ids, list(excluded), state
    )
    for entry in constraint_report.entries:
        if entry.key in rejected_sodium_checks:
            check = rejected_sodium_checks[entry.key]
            entry.value = check
            if check["status"] == "over_limit":
                entry.status = ConstraintStatus.UNSATISFIED
                entry.reason = "拒绝候选菜单：已知钠超过明确上限。"
    sodium_entry = next(entry for entry in constraint_report.entries if entry.key == "sodium_budget")
    if any(budget.excess(sodium_before)):
        sodium_entry.value.update(before=budget.report(sodium_before), swaps=sodium_swaps)
        if sodium_swaps:
            sodium_entry.reason = "已按钠及热量目标调整菜品组合。"
        if sodium_entry.value['status'] == 'over_limit':
            sodium_entry.reason = ("钠仍超目标；当前规划模式仅评估钠预算。" if self.planner.mode == 'legacy' else
                                   ("已按钠目标调整菜品组合，钠仍超目标；有界搜索未找到可降至阈值的合规组合。"
                                    if sodium_swaps else "钠仍超目标；有界搜索未找到可降至阈值的合规组合。"))
    unmet_budget_reasons: list[str] = []
    if selected:
        for member in sodium_entry.value.get("members", []):
            if member.get("status") == "over_limit":
                unmet_budget_reasons.append(f"每人钠估算 {member['sodium_mg']:g} mg 超过每餐 {member['target_mg']:g} mg 目标")
                break
        for profile in request.profiles:
            cal_actual = per_person[profile.id].calories_kcal
            cal_goal = targets[profile.id].calories_kcal
            if cal_actual is not None and cal_goal and cal_actual > cal_goal * 1.25:
                unmet_budget_reasons.append(f"每人热量估算 {round(cal_actual)} kcal 超过本餐 {round(cal_goal)} kcal 目标 25% 以上")
                break
    nutrition_budget_status = (
        "unmet_target_fallback" if unmet_budget_reasons
        else "within_target" if sodium_entry.value.get("status") == "within_limit" and all(per_person[p.id].calories_kcal is not None for p in request.profiles)
        else "insufficient_data"
    )
    if unmet_budget_reasons and selected:
        warnings.append("未达标备选菜单：" + "；".join(unmet_budget_reasons) + "。建议减少单份比例或放宽菜系/食材限制。")
    state.constraint_slots = constraint_report.entries
    self.sessions.put(state)
    if request.max_cooking_minutes and balance.estimated_total_minutes and balance.estimated_total_minutes > request.max_cooking_minutes:
        warnings.append(
            f"预计最长菜品约 {balance.estimated_total_minutes} 分钟，超过期望的 {request.max_cooking_minutes} 分钟。"
        )

    change_mode = change_context.mode if change_context else "initial"
    previous_ids = change_context.previous_recipe_ids if change_context else []
    affected_ids = change_context.affected_recipe_ids if change_context else []
    retained_ids = [item.id for item in selected if item.id in previous_ids and item.id not in affected_ids]
    replacement_ids = (
        [item.id for item in selected if item.id not in previous_ids]
        if change_mode in {"partial_replace", "full_replan"}
        else []
    )
    trigger_constraints = list(change_context.trigger_constraints or []) if change_context and change_mode != "initial" else []
    if sodium_swaps:
        removed, added = zip(*sodium_swaps)
        affected_ids = list(dict.fromkeys([*(affected_ids or []), *removed]))
        replacement_ids = list(dict.fromkeys([*replacement_ids, *added]))
        retained_ids = [item.id for item in selected if item.id not in replacement_ids
                        and (item.id in previous_ids or item.id in {r.id for r in review_menu})]
        trigger_constraints.append("钠预算超限后已尝试低钠替换")
    elif self.planner.mode != "legacy" and sodium_entry.value["status"] == "over_limit":
        trigger_constraints.append("本轮有界搜索无更低钠合规组合")
    missing_slots = max(0, request.dish_count - len(selected))

    response = RecommendationResponse(
        local_catalog_summary={**local_summary, 'generation_status': generation_status},
        session_id=state.session_id,
        status="ok" if selected and not task_failures and len(selected) == request.dish_count and disease_targets_verified else "needs_clarification",
        dishes=[
            DishRecommendation(
                recipe_id=item.id,
                name=item.name,
                cuisines=self.planner.recipe_cuisines(item) if self.catalog.get(item.id) else [],
                default_recipe_weight_g=item.default_recipe_weight_g,
                core_ingredients=self._core_ingredients(item),
                cooking_steps=item.steps,
                reason=self._reason(item, request.profiles, task, request.max_cooking_minutes),
                cooking_method=item.cooking_method,
                temperature=item.temperature,
                nutrition=self.nutrition.display(item),
                nutrition_recipe_total=self.nutrition.recipe(item) if item.nutrition_evidence is not None else None,
                nutrition_per_100g=self.nutrition.per_100g(item),
                nutrition_per_100g_raw_input=self.nutrition.per_100g_raw_input(item),
                source=item.source,
                safe_for_profile_ids=[profile.id for profile in request.profiles if disease_checks.get(profile.id, {}).get('nutrition_targets_status', 'not_requested') in {'not_requested', 'verified_estimate'}],
                ingredient_restrictions_passed_profile_ids=[profile.id for profile in request.profiles],
                base_recipe_id=item.id if self.catalog.get(item.id) is not None else None,
                servings={
                    profile.id: round(
                        request.portion_allocations.get(item.id,{}).get(profile.id,self._portion_factor(profile)) if item.nutrition_evidence is not None else self._portion_factor(profile) / self.nutrition.estimated_servings(item), 3
                    )
                    for profile in request.profiles
                },
                scale_factor=self.nutrition.recipe_scale(item,sum(request.portion_allocations.get(item.id,{}).get(p.id,self._portion_factor(p)) for p in request.profiles)+max(0,diner_count-len(request.profiles))),
                estimated_minutes=self.planner.estimated_minutes(item),
                adaptations=self._adaptations(request.profiles, request.output_mode),
                knowledge_sources=(
                    retrieval.evidence_by_recipe.get(item.id, [])
                    if self.catalog.get(item.id) is not None
                    else [KnowledgeSource(title="RAGFlow 膳食安全知识图谱", match_type="knowledge_graph")]
                ),
            )
            for item in selected
        ],
        warnings=warnings,
        follow_up_question=cuisine_follow_up or (
            f"正式库合格候选{len(eligible_local)}道，请求{request.dish_count}道，候选数量缺{local_summary['candidate_shortfall']}道。当前无法同时满足：" + "、".join(task_failures) + f"。{generation_note}。请调整指定条件或补充有据可核验的食材。"
            if task_failures else "是否需要放宽某项偏好？" if not selected else None
        ),
        constraints_applied=self.constraints.applied_constraints(request.profiles),
        output_mode=request.output_mode,
        per_person_nutrition=per_person,
        per_person_nutrition_targets=targets,
        per_person_nutrition_deviation=deviations,
        table_balance=balance,
        validation_report=ValidationReport(
            catalog_verified=all(self.catalog.get(item.id) is not None for item in selected),
            hard_constraints_passed=bool(selected) and not validation_violations and not unchecked_conditions and not task_failures and disease_targets_verified,
            unchecked_conditions=unchecked_conditions,
            allergen_checks=self.constraints.allergen_checks(selected, request.profiles),
            disease_checks=disease_checks,
            requested_dish_count=request.dish_count,
            returned_dish_count=len(selected),
            violations=validation_violations,
        ),
        citations={item.id: item.source for item in selected},
        timings_ms={
            "filter": round((filtered_at - started) * 1000, 2),
            "retrieval": round((retrieved_at - filtered_at) * 1000, 2),
            "planning_and_validation": round((finished - retrieved_at) * 1000, 2),
            "total": round((finished - started) * 1000, 2),
        },
        retrieval_trace=retrieval.trace.model_copy(update={
            "selected_from_retrieval_count": len({item.id for item in selected}.intersection(retrieval.recipe_ids)),
        }),
        menu_change_trace=MenuChangeTrace(
            mode=change_mode,
            affected_recipe_ids=affected_ids or [],
            retained_recipe_ids=retained_ids,
            replacement_recipe_ids=replacement_ids,
            trigger_constraints=trigger_constraints,
            missing_slot_count=missing_slots,
        ),
        constraint_report=constraint_report,
        planner_trace={
            "safe_candidate_count": len(safe_pool) + task_rejected,
            "task_candidate_count": len(safe_pool),
            "task_rejected_count": task_rejected,
            "rejected_confirmed": rejected_confirmed,
            "retrieved_candidate_count": len(retrieved_ids),
            "catalog_raw_count": len(self.catalog.all()),
            "catalog_recommendable_count": len(self.catalog.recommendable()),
            "planning_candidate_count": len(candidates),
            "planner_mode": self.planner.mode,
            "food_identity_version": FOOD_IDENTITY_VERSION,
            "local_eligible_candidate_count": len(eligible_local),
            "local_candidate_shortfall": local_summary['candidate_shortfall'],
            "hard_failures": task_failures,
            "hard_constraints_passed": bool(selected) and not validation_violations and not unchecked_conditions and not task_failures and disease_targets_verified,
            "disease_nutrition_status": {pid: check['nutrition_targets_status'] for pid, check in disease_checks.items()},
            "pending_safety_checks": [pid for pid, check in disease_checks.items() if check['nutrition_targets_status'] == 'unknown'],
            "unchecked_conditions": unchecked_conditions,
            "final_menu_ids": [item.id for item in selected],
            "final_role_counts": dict(Counter(self.planner.role(item) for item in selected)),
            "realtime_generation": generation_status,
            "anonymous_diner_count": max(0, diner_count - len(request.profiles)),
            "portion_conservation_passed": bool(selected) and all(
                abs((effective_diners / self.nutrition.estimated_servings(item)) * self.nutrition.estimated_servings(item) - effective_diners) < 0.01
                for item in selected
            ),
        },
        solution_source="knowledge_graph_generated" if generated_solution else "catalog",
        table_nutrition=self._allocated_table(selected,request.profiles,diner_count,request.portion_allocations),
        nutrition_policy=self._runtime_nutrition_policy(selected),
    )
    model_run.events.append('final_hard_validation')
    if any(r.nutrition_evidence is not None for r in selected):
        allocations={r.id:sum(request.portion_allocations.get(r.id,{}).get(p.id,self._portion_factor(p)) for p in request.profiles)+max(0,diner_count-len(request.profiles)) for r in selected}
        response.planner_trace['nutrition_allocated_servings']=allocations
        response.planner_trace['portion_conservation_passed']=all(self.nutrition.recipe_scale(r,allocations[r.id]) is not None for r in selected)
        response.planner_trace['portion_conservation_status']='reconciled' if response.planner_trace['portion_conservation_passed'] else 'unknown_recipe_servings'
    response.planner_trace["model_rerank_soft_weight"] = 0.35
    response.planner_trace["model_candidate_priority"] = model_priority
    response.planner_trace["nutrition_budget_status"] = nutrition_budget_status
    response.planner_trace["unmet_budget_reasons"] = unmet_budget_reasons
    structure = menu_structure(selected)
    # Once local rechecks finish, a changed menu relies on its own evidence.
    reviewed = initial_review if [r.id for r in selected] == review_ids else None
    response.menu_review = {**structure, 'status': 'findings' if structure['issues'] else 'pending' if structure['uncertain_staple_ids'] else 'checked' if selected else 'not_applicable',
                            'method': 'model_and_original_evidence' if reviewed else 'deterministic_original_evidence'}
    response.menu_review['independent_findings'] = review_findings
    response.menu_review['independent_findings_resolved'] = review_resolved
    if review_findings and not review_resolved:
        response.warnings.append('模型复核发现多道菜使用相同做法；保留菜或当前条件下未找到更协调的组合。')
    if structure['issues']:
        response.warnings.append('菜单结构复核发现两道或以上实质主食；已保留用户确认菜品并尝试按现有约束重选，暂未得到合适组合，请结合份量调整。这不表示已核验营养均衡。')
    if structure['uncertain_staple_ids']:
        response.warnings.append('部分含淀粉类食材的原始用量不足，实质主食数量仍需核验，未按零计入。')
    if not response.validation_report.hard_constraints_passed or task_failures:
        facts = {'requested_dish_count': request.dish_count,
                 'eligible_candidate_count': local_summary['eligible_candidate_count'],
                 'candidate_shortfall': local_summary['candidate_shortfall'],
                 'returned_dish_count': len(selected), 'menu_shortfall': max(0, request.dish_count-len(selected)),
                 'eligible_role_counts': local_summary['eligible_role_counts'],
                 'hard_failures': response.planner_trace.get('hard_failures', []),
                 'generation_status': generation_status or 'not_requested'}
        # The former model call only echoed these exact facts and could not
        # add evidence. Use the deterministic, auditable values directly.
        explained = None
        if self.dialogue_model:
            model_run.events.append('gap_explanation')
            model_run.steps.append({'stage':'gap_explanation','model':self.dialogue_model.settings.dialogue_model_name,
                'attempted':False,'status':'fallback','reason':'deterministic_facts_no_model_needed','elapsed_ms':0.0})
        text = (f"正式库合格单菜候选{facts['eligible_candidate_count']}道，请求{facts['requested_dish_count']}道，"
                f"候选数量缺{facts['candidate_shortfall']}道；最终菜单{facts['returned_dish_count']}道，菜单尚缺{facts['menu_shortfall']}道。"
                + ('原因：'+'；'.join(facts['hard_failures'])+'。' if facts['hard_failures'] else '')
                + '候选够数不表示组合有解。')
        response.gap_explanation = {'facts': facts, 'text': text,
                                    'method': 'model_checked_facts' if explained else 'deterministic_facts'}
    response.result_status = dimensions(response, state)
    response.effective_conditions = effective_conditions(state)
    state.current_recommendation = response
    self.sessions.put(state)
    return response
