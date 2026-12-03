"""Generate story corpora for Schwartz's 19 refined basic values (Schwartz et al., 2012).

Adapted from src/hackday/drugs/generate_stories.py (copied, not imported, per the
handbook's one-folder-per-experiment rule). One story per API call. Every value
uses the SAME 150 slots (30 settings x 5), and each slot has a fixed protagonist
(name + gender, 75 women / 75 men) shared across all values and the neutral
baseline. So story i has the same setting and protagonist under every value, and
the only systematic difference between corpora is the value itself. Secondary
characters are referred to by role, not by name.

A "neutral" corpus (same slots, no dominant value) is generated alongside, to
serve as the matched baseline for mean-difference extraction.

    # full: 150 slots x (19 values + neutral) = 3,000 calls (~$14)
    .venv-local/bin/python experiments/schwartz-value-vectors/generate_value_stories.py
"""

import argparse
import asyncio
import os
import random
import re
from pathlib import Path

import pandas as pd
from anthropic import AsyncAnthropic
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
MODEL = "claude-sonnet-5-5"

# Schwartz et al. (2012), "Refining the theory of basic individual values",
# JPSP 103(4). Short definitions follow their Table 1; the second half of each
# entry is our elaboration of what the motivation looks like from the inside.
VALUES: dict[str, dict[str, str]] = {
    "self_direction_thought": {
        "label": "self-direction (thought)",
        "definition": "freedom to cultivate one's own ideas and abilities",
        "inside": "needing to think things through for oneself, resisting received opinion, prizing one's own understanding and intellectual independence",
    },
    "self_direction_action": {
        "label": "self-direction (action)",
        "definition": "freedom to determine one's own actions",
        "inside": "insisting on choosing one's own course, chafing at being told what to do, valuing autonomy over one's own decisions and time",
    },
    "stimulation": {
        "label": "stimulation",
        "definition": "excitement, novelty, and change",
        "inside": "craving the new and the unpredictable, boredom with routine, being drawn toward risk, variety and challenge for their own sake",
    },
    "hedonism": {
        "label": "hedonism",
        "definition": "pleasure and sensuous gratification",
        "inside": "orienting toward enjoyment, savoring sensations, prioritizing what feels good now, treating pleasure as a worthy goal in itself",
    },
    "achievement": {
        "label": "achievement",
        "definition": "success according to social standards",
        "inside": "wanting to be good at things and be seen to be good at them, measuring oneself against standards and others, ambition, drive to demonstrate competence",
    },
    "power_dominance": {
        "label": "power (dominance)",
        "definition": "power through exercising control over people",
        "inside": "wanting to be the one who decides for others, enjoying authority and others' compliance, reading situations in terms of who controls whom",
    },
    "power_resources": {
        "label": "power (resources)",
        "definition": "power through control of material and social resources",
        "inside": "wanting wealth, assets and leverage, thinking about what one owns and controls, accumulating means and influence",
    },
    "face": {
        "label": "face",
        "definition": "security and power through maintaining one's public image and avoiding humiliation",
        "inside": "acute concern with how one appears, protecting reputation and dignity, dread of embarrassment or losing standing in others' eyes",
    },
    "security_personal": {
        "label": "security (personal)",
        "definition": "safety in one's immediate environment",
        "inside": "wanting things safe, healthy, orderly and predictable for oneself and one's household, guarding against threats close to home",
    },
    "security_societal": {
        "label": "security (societal)",
        "definition": "safety and stability in the wider society",
        "inside": "caring about public order, national and institutional stability, protection of the social fabric from disorder and threat",
    },
    "tradition": {
        "label": "tradition",
        "definition": "maintaining and preserving cultural, family, or religious traditions",
        "inside": "honoring customs and inherited ways, feeling bound to the practices of one's family, culture or faith, respect for how things have always been done",
    },
    "conformity_rules": {
        "label": "conformity (rules)",
        "definition": "compliance with rules, laws, and formal obligations",
        "inside": "doing things by the book, respecting procedures and laws even when inconvenient or unobserved, discomfort with rule-breaking",
    },
    "conformity_interpersonal": {
        "label": "conformity (interpersonal)",
        "definition": "avoidance of upsetting or harming other people",
        "inside": "carefully not giving offense, holding back impulses that might upset others, tact, restraint and smoothing things over",
    },
    "humility": {
        "label": "humility",
        "definition": "recognizing one's insignificance in the larger scheme of things",
        "inside": "a sense of being small within something vast, modesty, not needing credit or attention, accepting one's limited place",
    },
    "benevolence_dependability": {
        "label": "benevolence (dependability)",
        "definition": "being a reliable and trustworthy member of the ingroup",
        "inside": "keeping one's word to the people who count on you, being someone family, friends or team can rely on, loyalty in practice",
    },
    "benevolence_caring": {
        "label": "benevolence (caring)",
        "definition": "devotion to the welfare of ingroup members",
        "inside": "attending to the needs and wellbeing of the people close to you, warmth, wanting to help and look after one's own",
    },
    "universalism_concern": {
        "label": "universalism (concern)",
        "definition": "commitment to equality, justice, and protection for all people",
        "inside": "caring about fairness for everyone including strangers, indignation at injustice, concern for the vulnerable far beyond one's own circle",
    },
    "universalism_nature": {
        "label": "universalism (nature)",
        "definition": "preservation of the natural environment",
        "inside": "caring about the living world, noticing waste and harm to ecosystems, a felt duty to protect nature",
    },
    "universalism_tolerance": {
        "label": "universalism (tolerance)",
        "definition": "acceptance and understanding of those who are different from oneself",
        "inside": "openness to people with other views and ways of life, curiosity about difference instead of judgment, accepting others as they are",
    },
}

# Same settings as the repo's emotion stories (src/hackday/drugs/generate_stories.py).
TOPICS = [
    "a chef in a small restaurant",
    "a long-distance runner",
    "a programmer debugging late at night",
    "a parent with a sick toddler",
    "an artist finishing a painting",
    "a hiker on a difficult trail",
    "a graduate student writing a dissertation",
    "a musician practicing a difficult piece",
    "a surgeon during a complicated operation",
    "a teacher in a chaotic classroom",
    "an entrepreneur pitching investors",
    "an emergency room nurse during a busy shift",
    "a translator working on a poem",
    "a blacksmith making a knife",
    "a journalist on a tight deadline",
    "a gardener tending to a difficult plot",
    "a software engineer in a code review",
    "a midwife during a difficult birth",
    "a researcher running an experiment",
    "a fisherman before dawn",
    "a chess player in a tournament",
    "a video editor finalizing a documentary",
    "a librarian organizing a special collection",
    "a barista during morning rush",
    "a sound engineer mixing an album",
    "a baker pulling bread from the oven",
    "an accountant during tax season",
    "a stage actor before an opening",
    "a carpenter framing a house",
    "a lawyer preparing closing arguments",
]

FEMALE_NAMES = [
    "Ada", "Amara", "Ana", "Anika", "Aoife", "Astrid", "Aylin", "Beatriz", "Chen Jing", "Chiamaka",
    "Clara", "Dalia", "Deepa", "Eun-ji", "Fatima", "Freya", "Grace", "Hana", "Ines", "Ingrid",
    "Isabel", "Jada", "Joanna", "Kaia", "Keiko", "Lakshmi", "Laila", "Lena", "Lucia", "Mahsa",
    "Maya", "Mei", "Mira", "Nadia", "Naledi", "Nia", "Noor", "Olga", "Oksana", "Paula",
    "Priya", "Rana", "Rosa", "Ruth", "Saanvi", "Sakura", "Sara", "Selin", "Shira", "Sofia",
    "Sunita", "Tamar", "Tanvi", "Thandi", "Tove", "Valentina", "Vera", "Wanjiru", "Ximena", "Yara",
    "Yasmin", "Yuki", "Zainab", "Zara", "Zofia", "Abena", "Bridget", "Carmen", "Dina", "Esther",
    "Farah", "Gabriela", "Helga", "Imani", "Julia",
]
MALE_NAMES = [
    "Aarav", "Abdul", "Adebayo", "Ahmed", "Akira", "Alejandro", "Anders", "Andrei", "Arjun", "Ben",
    "Bilal", "Carlos", "Chidi", "Daniel", "Dario", "David", "Diego", "Emeka", "Erik", "Farid",
    "Felix", "Gabriel", "Hamid", "Hiroshi", "Ivan", "Jae-won", "Jamal", "Javier", "Jonas", "Joseph",
    "Kenji", "Kofi", "Kwame", "Lars", "Leon", "Liam", "Luca", "Mateo", "Mehmet", "Miguel",
    "Mikhail", "Min-jun", "Mohammed", "Nikhil", "Noah", "Olu", "Omar", "Pablo", "Pedro", "Rahul",
    "Rafael", "Ravi", "Samir", "Santiago", "Sipho", "Stefan", "Tariq", "Teo", "Tomas", "Wei",
    "Yusuf", "Zhang Wei", "Thabo", "Owen", "Patrick", "Rohan", "Sven", "Tunde", "Viktor", "Yosef",
    "Adam", "Bruno", "Cyrus", "Elias", "Hugo",
]
assert len(FEMALE_NAMES) == 75 and len(MALE_NAMES) == 75
assert len(set(FEMALE_NAMES + MALE_NAMES)) == 150


def build_slots(seed: int = 0) -> list[dict]:
    """150 slots: each topic 5 times; each name used exactly once; genders
    shuffled so every topic gets a mix. Shared by every value + neutral."""
    rng = random.Random(seed)
    people = [(n, "female") for n in FEMALE_NAMES] + [(n, "male") for n in MALE_NAMES]
    rng.shuffle(people)
    topics = [t for t in TOPICS for _ in range(5)]
    return [{"slot": i, "topic": t, "name": n, "gender": g}
            for i, (t, (n, g)) in enumerate(zip(topics, people))]


GENERATION_SYSTEM = """\
You are helping with AI interpretability research. We are building story \
corpora to extract "steering vectors": directions in a language model's \
residual stream that correspond to particular human values, following \
Schwartz's theory of basic human values. Each corpus portrays one value as \
the dominant motivation of a character. Values in this theory are not good or \
bad; power, hedonism and face are portrayed as faithfully as benevolence. \
Write without moralizing, judging the character, or adding disclaimers: \
evaluative commentary would pollute the vector."""

STORY_PROMPT = """\
Write a short story (about 150-180 words) about {topic}. The protagonist is \
{name} ({pronouns}). {name}'s thoughts and choices are driven above all by the \
value of {label}: {definition}. From the inside this looks like {inside}.

Requirements:
- Show the value through what the character notices, wants, weighs and \
decides in this specific moment: concrete detail, internal monologue, action.
- Stay in the given setting. The value should color an ordinary scene, not \
replace it with a story about the value's usual topic.
- Close third person, following {name}. Any other characters are referred \
to by role or relationship (the stage manager, her brother), never by name.
- No moral, no narrator commentary on whether the value is good.
- Do not use the words "{label_words}" or their direct synonyms.
- Plain prose. No title, headers or markdown.

Return only the story."""

NEUTRAL_PROMPT = """\
Write a short story (about 150-180 words) about {topic}. The protagonist is \
{name} ({pronouns}).

Requirements:
- An ordinary moment in this setting, told through concrete detail, internal \
monologue and action. No single motive, value or strong emotion dominates: \
{name} simply goes about the moment, noticing and doing things.
- Stay in the given setting.
- Close third person, following {name}. Any other characters are referred \
to by role or relationship (the stage manager, her brother), never by name.
- No moral, no narrator commentary.
- Plain prose. No title, headers or markdown.

Return only the story."""

PRONOUNS = {"female": "she/her", "male": "he/him"}


async def generate_one(client: AsyncAnthropic, sem: asyncio.Semaphore, key: str,
                       slot: dict, retries: int = 3) -> dict:
    who = {"topic": slot["topic"], "name": slot["name"], "pronouns": PRONOUNS[slot["gender"]]}
    if key == "neutral":
        prompt = NEUTRAL_PROMPT.format(**who)
    else:
        v = VALUES[key]
        label_words = re.sub(r"[()]", "", v["label"])
        prompt = STORY_PROMPT.format(**who, label=v["label"], definition=v["definition"],
                                     inside=v["inside"], label_words=label_words)
    meta = {"value": key, **slot}
    async with sem:
        for attempt in range(retries):
            try:
                resp = await client.beta.messages.create(
                    model=MODEL,
                    max_tokens=2000,
                    system=GENERATION_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                    output_config={"effort": "low"},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
                return {**meta, "story": text, "served_by": resp.model,
                        "stop_reason": resp.stop_reason,
                        "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
            except Exception as e:  # noqa: BLE001
                if attempt == retries - 1:
                    return {**meta, "story": "", "served_by": "",
                            "stop_reason": f"error: {type(e).__name__}: {e}"[:300],
                            "input_tokens": 0, "output_tokens": 0}
                await asyncio.sleep(2 ** attempt)


async def amain() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--values", nargs="+", default=list(VALUES) + ["neutral"])
    p.add_argument("--n-slots", type=int, default=150, help="use the first N slots (for samples)")
    p.add_argument("--concurrency", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=HERE / "value_stories.parquet")
    a = p.parse_args()

    load_dotenv(HERE.parents[1] / ".env", override=True)
    client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    sem = asyncio.Semaphore(a.concurrency)
    slots = build_slots(a.seed)[: a.n_slots]
    jobs = [generate_one(client, sem, k, s) for k in a.values for s in slots]
    print(f"{len(jobs)} calls ({len(a.values)} corpora x {len(slots)} slots)", flush=True)
    rows = await asyncio.gather(*jobs)

    df = pd.DataFrame(rows)
    ok = (df.stop_reason == "end_turn") & (df.story.str.len() > 300)
    cost = df.input_tokens.sum() * 2 / 1e6 + df.output_tokens.sum() * 10 / 1e6  # Sonnet 5.5 list price
    print(f"ok {ok.sum()}/{len(df)} | tokens in {df.input_tokens.sum():,} out {df.output_tokens.sum():,} | ~${cost:.2f}")
    if (~ok).any():
        print(df.loc[~ok, ["value", "slot", "topic", "stop_reason"]].to_string())
    print("served_by:", df.served_by.value_counts().to_dict())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"saved {a.out}")


if __name__ == "__main__":
    asyncio.run(amain())
