"""One evidence-first publication decision for runtime and every derived artifact."""
from app.classification import classify, RULE_VERSION
from app.models import CourseRole, Recipe
from app.recipe_quality import BLOCKING_QUALITY_FLAGS, quality_flags, cleaning_reason


def apply_publication(recipe: Recipe) -> dict:
    classification = classify(recipe)
    recipe.course_role = CourseRole(classification['course_role'])
    recipe.staple_type = classification['staple_type']
    recipe.classification_version = RULE_VERSION
    recipe.role_evidence_sufficient = classification['role_evidence_sufficient']
    recipe.classification_review = classification['review_required']
    recipe.classification_evidence = classification['evidence']
    # Recompute derived flags AFTER classification. Preserve external/manual
    # flags and explicit manual exclusions, but not stale automatic decisions.
    auto = bool(recipe.metadata_source and recipe.metadata_source.startswith('controlled-'))
    flags = [f for f in recipe.quality_flags if f not in BLOCKING_QUALITY_FLAGS and f != 'missing_steps']
    flags = list(dict.fromkeys([*flags, *quality_flags(recipe)]))
    recipe.quality_flags = flags
    recipe.recommendable = (auto or recipe.recommendable) and not bool(BLOCKING_QUALITY_FLAGS.intersection(flags))
    recipe.cleaning_reason = cleaning_reason(flags)
    return classification
