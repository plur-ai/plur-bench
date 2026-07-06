"""Load and validate agent-task scenario YAML files.

Ported from datacore-bench and reframed: the A/B axis is with/without PLUR
memory, so each scenario carries its own `seed_engrams` (the memory the
with-PLUR arm is given). That makes a run reproducible by anyone — it no longer
depends on a particular personal engram store.
"""
import os
from dataclasses import dataclass, field
from typing import Optional
import yaml


@dataclass
class Scenario:
    name: str
    category: str
    description: str
    prompt: str
    scoring: list[dict]
    # The memory the with-PLUR arm is seeded with. Each entry is one engram
    # statement. The baseline arm never sees these. Keep them SYNTHETIC in any
    # public suite — never real personal conventions/preferences.
    seed_engrams: list[str] = field(default_factory=list)
    # The raw source a memoryless agent would be handed to answer the task by
    # brute force (the `full_context` arm, DEV-2 / issue #42): a document,
    # history, or file the gold answer can be read out of. Measuring the token
    # cost of injecting THIS vs. retrieving the seed engrams is the token-economics
    # result. If absent, the full-context arm falls back to the seed engrams
    # themselves (a conservative source that understates the saving).
    full_context_source: Optional[str] = None


def load_scenario(path: str) -> Scenario:
    with open(path) as f:
        data = yaml.safe_load(f)
    return Scenario(
        name=data["name"],
        category=data["category"],
        description=data["description"],
        prompt=data["prompt"],
        scoring=data["scoring"],
        seed_engrams=data.get("seed_engrams", []) or [],
        full_context_source=data.get("full_context_source"),
    )


def load_all_scenarios(scenarios_dir: str) -> list[Scenario]:
    scenarios = []
    for category in sorted(os.listdir(scenarios_dir)):
        cat_path = os.path.join(scenarios_dir, category)
        if not os.path.isdir(cat_path):
            continue
        for fname in sorted(os.listdir(cat_path)):
            if fname.endswith((".yaml", ".yml")):
                scenarios.append(load_scenario(os.path.join(cat_path, fname)))
    return scenarios
