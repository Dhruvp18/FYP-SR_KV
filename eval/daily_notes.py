"""Synthetic daily work/study notes for a long-context personal assistant eval."""
from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass

from eval.gist_mcq import GistSample, _make_context, score as score_mcq
from eval.niah import _haystack_ids

VERSION = "daily-notes-assistant-v1"
CORPUS = "pg"
VARIANTS = ("project_owner", "next_step")
PROJECTS = (
    "capstone demo", "statistics revision", "mobile app prototype",
    "database assignment", "portfolio refresh", "networking lab",
    "research poster", "internship application", "web redesign",
    "robotics build", "group presentation", "API integration",
)
PEOPLE = ("Asha", "Miguel", "Nora", "Ethan")
NEXT_STEPS = (
    "finish the API tests before Friday", "send the draft slides tonight",
    "review the lecture notes on Thursday", "submit the interface mockup Monday",
)
OWNER_NOTES = (
    "In the morning stand-up, {project} was assigned to {person}.",
    "The shared task board lists {person} as the lead for {project}.",
    "Today's wrap-up confirms that {person} is responsible for {project}.",
)
STEP_NOTES = (
    "The next milestone for {project} is to {step}.",
    "For {project}, the immediate follow-up is to {step}.",
    "The daily plan says the next action on {project} is to {step}.",
)


@dataclass
class DailyNoteSample(GistSample):
    context_sha256: str = ""
    dataset_version: str = VERSION
    seed: int = 0
    target_project: str = ""
    owner: str = ""
    next_step: str = ""
    evidence_depths: tuple[int, ...] = ()

    @property
    def task_id(self):
        return f"{VERSION}/seed{self.seed}/ctx{self.context_len}/s{self.sample_idx}/{self.variant}"

    @property
    def record_metadata(self):
        return {"target_project": self.target_project,
                "evidence_depths": list(self.evidence_depths)}

    def to_dict(self):
        return asdict(self)


def build_samples(tokenizer, *, context_len=4096, n_samples=50, seed=261014,
                  corpus=CORPUS):
    """Build two paired questions for each independent synthetic workday.

    Four project-owner links and four next steps are each repeated three times
    using distinct note styles. Evidence is scattered through an identical
    real-prose haystack to make the workload long-context and reproducible.
    """
    if context_len < 2048:
        raise ValueError("Use at least 2048 tokens so notes and haystack fit")
    hay_rng = random.Random(f"{VERSION}:haystack:{seed}")
    hay_ids = _haystack_ids(tokenizer, hay_rng, corpus, context_len + 512)
    samples = []
    for idx in range(n_samples):
        rng = random.Random(f"{VERSION}:{seed}:{idx}")
        projects = rng.sample(PROJECTS, 4)
        people = rng.sample(PEOPLE, 4)
        steps = rng.sample(NEXT_STEPS, 4)
        owner_by_project = dict(zip(projects, people))
        step_by_project = dict(zip(projects, steps))
        evidence = []
        for project in projects:
            evidence.extend(t.format(project=project, person=owner_by_project[project])
                            for t in OWNER_NOTES)
            evidence.extend(t.format(project=project, step=step_by_project[project])
                            for t in STEP_NOTES)
        depths = rng.sample(range(7, 92), len(evidence))
        context = _make_context(tokenizer, hay_ids, context_len,
                                list(zip(depths, evidence)))
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
        target = rng.choice(projects)
        for variant, choices, prompt in (
            ("project_owner", people,
             f"Who is responsible for the {target} according to the daily notes?"),
            ("next_step", steps,
             f"What is the next action for the {target} according to the daily notes?"),
        ):
            answer = (owner_by_project[target] if variant == "project_owner"
                      else step_by_project[target])
            options = list(choices)
            rng.shuffle(options)
            letter = "ABCD"[options.index(answer)]
            question = (prompt + " Answer with one letter only.\n" +
                        "\n".join(f"{l}) {o}" for l, o in zip("ABCD", options)) +
                        "\nAnswer:")
            samples.append(DailyNoteSample(
                context_len=context_len, variant=variant, sample_idx=idx,
                options=options, answer_letter=letter, context=context,
                question=question, max_new_tokens=12, context_sha256=digest,
                seed=seed, target_project=target,
                owner=owner_by_project[target], next_step=step_by_project[target],
                evidence_depths=tuple(sorted(depths)),
            ))
    return samples


def score(sample, generated_text):
    return score_mcq(sample, generated_text)
