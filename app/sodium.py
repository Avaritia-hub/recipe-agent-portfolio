"""Per-person planning budgets using the accepted serving ledger."""
from collections import defaultdict

from app.models import UserProfile
from app.nutrition import NutritionCalculator


MACROS = ("protein_g", "fat_g", "carbohydrate_g")


def complete_demo_macros(recipe):
    record = recipe.nutrition_evidence or {}
    return bool(record.get("engineering_estimate") and record.get("servings", {}).get("value")
                and all(record["fields"][key]["value"] is not None for key in MACROS))


def sodium_per_serving(recipe):
    record = recipe.nutrition_evidence or {}
    servings = record.get("servings", {}).get("value")
    if not servings:
        return None, "unknown"
    field = record.get("fields", {}).get("sodium_mg", {})
    if field.get("value") is not None:
        return field["value"] / servings, "complete"
    if field.get("known_subtotal") is not None:
        return field["known_subtotal"] / servings, "partial"
    return None, "unknown"


class SodiumBudget:
    def __init__(self, profiles, task, allocations, multiplier, hypertension_multiplier):
        self.allocations = allocations or {}
        self.per_person_limit = task.max_sodium_per_person_mg
        self.table_limit = task.max_sodium_total_mg
        self.members = [(p.id, 1, p) for p in profiles]
        anonymous = max(0, (task.diner_count or len(profiles)) - len(profiles))
        if anonymous:
            self.members.append((None, anonymous, UserProfile(id="anonymous")))
        self.targets = [
            (NutritionCalculator.target(profile, task.meal_type).sodium_mg or 600)
            * (hypertension_multiplier if "高血压" in profile.diseases else multiplier)
            for _, _, profile in self.members
        ]
        self.factors = [
            .65 if p.age is not None and p.age <= 12 else .85 if p.age is not None and p.age >= 70 else 1
            for _, _, p in self.members
        ]
        self.doses = {}

    def dose(self, recipe):
        if recipe.id not in self.doses:
            milligrams, basis = sodium_per_serving(recipe)
            row = self.allocations.get(recipe.id, {})
            values = tuple(
                milligrams * row.get(pid, factor) if milligrams is not None else None
                for (pid, _, _), factor in zip(self.members, self.factors)
            )
            self.doses[recipe.id] = values, basis
        return self.doses[recipe.id]

    def totals(self, recipes):
        if not recipes:
            return [(None, "unknown") for _ in self.members]
        doses = [self.dose(recipe) for recipe in recipes]
        totals = []
        for column in zip(*(d[0] for d in doses)):
            known = [value for value in column if value is not None]
            complete = len(known) == len(column) and all(d[1] == "complete" for d in doses)
            totals.append((sum(known) if known else None, "complete" if complete else "partial" if known else "unknown"))
        return totals

    def report(self, totals):
        rows = [
            {"owner_profile_id": pid, "diner_count": count, "target_mg": round(target, 3),
             "sodium_mg": round(value, 6) if value is not None else None, "basis": basis,
             "status": "over_limit" if value is not None and value > target else
             "within_limit" if basis == "complete" else "unknown"}
            for (pid, count, _), target, (value, basis) in zip(self.members, self.targets, totals)
        ]
        statuses = {row["status"] for row in rows}
        status = "over_limit" if "over_limit" in statuses else "within_limit" if statuses == {"within_limit"} else "unknown"
        return {"status": status, "members": rows}

    @property
    def has_hard_limit(self):
        return self.per_person_limit is not None or self.table_limit is not None

    def hard_checks(self, recipes):
        if not self.has_hard_limit:
            return {}
        totals = self.totals(recipes)
        known_table = [value * count for (_, count, _), (value, _) in zip(self.members, totals) if value is not None]
        complete = bool(totals) and all(basis == "complete" for _, basis in totals)
        limits = (
            ("max_sodium_per_person_mg", self.per_person_limit,
             max((value for value, _ in totals if value is not None), default=None)),
            ("max_sodium_total_mg", self.table_limit, sum(known_table) if known_table else None),
        )
        return {
            key: {"target_mg": limit, "known_mg": known,
                  "status": "over_limit" if known is not None and known > limit else "within_limit" if complete else "unknown"}
            for key, limit, known in limits if limit is not None
        }

    def meets_hard_limit(self, recipes):
        return all(check["status"] == "within_limit" for check in self.hard_checks(recipes).values())

    def excess(self, totals):
        return tuple(max(0, (value - limit) / limit) if value is not None else 0
                     for (value, _), limit in zip(totals, self.targets))

    def reduce(self, menu, pool, locked, role, compliant, preference):
        current = list(menu)
        original = self.totals(current)
        excess = self.excess(original)
        if not any(excess):
            return current, original, []
        candidates = defaultdict(list)
        for recipe in pool:
            values, basis = self.dose(recipe)
            if basis == "complete":
                candidates[role(recipe)].append((sum(values), -preference(recipe), recipe.id, recipe))
        for items in candidates.values():
            items.sort(key=lambda item: item[:3])
        swaps: list[tuple[str, str]] = []
        for _ in range(len(current)):
            excess = self.excess(self.totals(current))
            if not any(excess):
                break
            ids = {recipe.id for recipe in current}
            slots = sorted(
                (i for i, recipe in enumerate(current) if recipe.id not in locked and self.dose(recipe)[1] != "unknown"),
                key=lambda i: sum((value or 0) * over for value, over in zip(self.dose(current[i])[0], excess)),
                reverse=True,
            )
            swapped = False
            for index in slots:
                recipe = current[index]
                alternatives = [
                    item[3] for item in candidates[role(recipe)]
                    if item[2] not in ids and (not complete_demo_macros(recipe) or complete_demo_macros(item[3]))
                ][:12]
                best = None
                for candidate in alternatives:
                    tentative = [*current[:index], candidate, *current[index + 1:]]
                    new_excess = self.excess(self.totals(tentative))
                    if any(x > y + 1e-9 for x, y in zip(new_excess, excess)) or sum(new_excess) >= sum(excess) - 1e-9:
                        continue
                    if (best is None or sum(new_excess) < best[0]) and compliant(tentative):
                        best = sum(new_excess), tentative, (recipe.id, candidate.id)
                if best:
                    current = best[1]
                    swaps.append(best[2])
                    swapped = True
                    break
            if not swapped:
                break
        return current, original, swaps

    def reduce_calories(self, menu, pool, locked, role, compliant, preference, dish_calories, max_meal_calories):
        current = list(menu)
        if not max_meal_calories or not current:
            return current, []
        def total_cal(items):
            vals = [dish_calories(r) for r in items]
            return sum(vals) if all(v is not None for v in vals) else None
        swaps: list[tuple[str, str]] = []
        candidates = defaultdict(list)
        for recipe in pool:
            cal = dish_calories(recipe)
            if cal is not None:
                candidates[role(recipe)].append((cal, -preference(recipe), recipe.id, recipe))
        for items in candidates.values():
            items.sort(key=lambda item: item[:3])
        for _ in range(len(current)):
            cur_cal = total_cal(current)
            if cur_cal is None or cur_cal <= max_meal_calories * 1.2:
                break
            ids = {r.id for r in current}
            slots = sorted(
                (i for i, r in enumerate(current) if r.id not in locked and dish_calories(r) is not None),
                key=lambda i: dish_calories(current[i]) or 0,
                reverse=True,
            )
            swapped = False
            for index in slots:
                recipe = current[index]
                cur_dish_cal = dish_calories(recipe) or 0
                alternatives = [
                    item[3] for item in candidates[role(recipe)]
                    if item[2] not in ids and item[0] < cur_dish_cal - 20
                    and (not complete_demo_macros(recipe) or complete_demo_macros(item[3]))
                ][:12]
                for candidate in alternatives:
                    tentative = [*current[:index], candidate, *current[index + 1:]]
                    if any(self.excess(self.totals(tentative))):
                        continue
                    if compliant(tentative):
                        current = tentative
                        swaps.append((recipe.id, candidate.id))
                        swapped = True
                        break
                if swapped:
                    break
            if not swapped:
                break
        return current, swaps
