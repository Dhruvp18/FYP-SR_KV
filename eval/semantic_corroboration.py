"""Frozen exploratory work-order task for repeated semantic evidence."""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass

from eval.gist_mcq import GistSample, _make_context, score as score_mcq
from eval.niah import _haystack_ids

VERSION = "semantic-corroboration-workorders-v1"
CORPUS = "pg"
VARIANTS = ("asset_owner", "handling_rule")
ASSETS = (
    "pump AX-17", "flow sensor BK-04", "compressor CM-22", "relay DV-09",
    "control valve EP-31", "battery module FQ-08", "pressure gauge GR-16",
    "cooling unit HS-27", "drive motor JT-13", "filter assembly KU-05",
    "signal unit LW-44", "power converter MX-20",
)
OWNERS = (
    "North Field Crew", "Harbor Maintenance Team",
    "Central Instrumentation Unit", "West Reliability Group",
)
RULES = (
    "isolate the power before opening the casing",
    "use antistatic protection while handling the unit",
    "keep the assembly dry during transport",
    "use a two-person lift when moving the equipment",
)
OWNER_TEMPLATES = (
    "The service register places {asset} under {owner}.",
    "Responsibility for {asset} remains with {owner}.",
    "The follow-up work order routes {asset} to {owner}.",
)
RULE_TEMPLATES = (
    "The handling note for {asset} says to {rule}.",
    "Before work on {asset}, staff are expected to {rule}.",
    "The checklist for {asset} repeats this precaution: {rule}.",
)


@dataclass
class CorroborationSample(GistSample):
    context_sha256: str = ""
    dataset_version: str = VERSION
    seed: int = 0
    target_asset: str = ""
    owner: str = ""
    handling_rule: str = ""
    evidence_depths: tuple[int, ...] = ()

    @property
    def task_id(self):
        return (f"{VERSION}/seed{self.seed}/ctx{self.context_len}/"
                f"s{self.sample_idx}/{self.variant}")

    @property
    def record_metadata(self):
        return {"target_asset": self.target_asset,
                "evidence_depths": list(self.evidence_depths)}

    def to_dict(self):
        return asdict(self)


def build_samples(tokenizer, *, context_len=4096, n_samples=50, seed=261014,
                  corpus="pg"):
    """Build paired questions on 50 independent work-order conversations.

    Each of four asset-owner links and four asset-handling rules is stated in
    three paraphrases. The 24 evidence lines are placed at randomized positions
    among a fixed real-prose haystack; all methods receive identical contexts.
    """
    if context_len < 2048:
        raise ValueError("Use at least 2048 tokens so the evidence and haystack fit")
    hay_rng = random.Random(f"{VERSION}:haystack:{seed}")
    hay_ids = _haystack_ids(tokenizer, hay_rng, corpus, context_len + 512)
    samples = []
    for idx in range(n_samples):
        rng = random.Random(f"{VERSION}:{seed}:{idx}")
        assets = rng.sample(ASSETS, 4)
        owners = rng.sample(OWNERS, 4)
        rules = rng.sample(RULES, 4)
        owner_by_asset = dict(zip(assets, owners))
        rule_by_asset = dict(zip(assets, rules))

        evidence = []
        for asset in assets:
            owner = owner_by_asset[asset]
            rule = rule_by_asset[asset]
            evidence.extend(t.format(asset=asset, owner=owner) for t in OWNER_TEMPLATES)
            evidence.extend(t.format(asset=asset, rule=rule) for t in RULE_TEMPLATES)
        depths = rng.sample(range(7, 92), len(evidence))
        fragments = list(zip(depths, evidence))
        context = _make_context(tokenizer, hay_ids, context_len, fragments)
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()

        target = rng.choice(assets)
        for variant, answer_values, prompt in (
            ("asset_owner", owners,
             f"Which work group is responsible for {target} according to the work-order notes?"),
            ("handling_rule", rules,
             f"Which handling precaution applies to {target} according to the work-order notes?"),
        ):
            answer = owner_by_asset[target] if variant == "asset_owner" else rule_by_asset[target]
            options = list(answer_values)
            rng.shuffle(options)
            answer_letter = "ABCD"[options.index(answer)]
            question = (prompt + " Answer with one letter only.\n" +
                        "\n".join(f"{letter}) {option}"
                                  for letter, option in zip("ABCD", options)) +
                        "\nAnswer:")
            samples.append(CorroborationSample(
                context_len=context_len, variant=variant, sample_idx=idx,
                options=options, answer_letter=answer_letter, context=context,
                question=question, max_new_tokens=12, context_sha256=digest,
                seed=seed, target_asset=target, owner=owner_by_asset[target],
                handling_rule=rule_by_asset[target], evidence_depths=tuple(sorted(depths)),
            ))
    return samples


def score(sample, generated_text):
    return score_mcq(sample, generated_text)
