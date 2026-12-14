"""Augment racing Q&A dataset with targeted topic-specific pairs.

Takes corpus paragraphs and creates multiple specific questions per topic area,
each paired with a relevant excerpt from the text. This replaces the single
generic "what should I know" question with varied, specific queries.

Usage:
    uv run python scripts/augment_racing_data.py
"""

import argparse
import json
import os
import re
from pathlib import Path


def load_corpus(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def clean_paragraphs(text):
    paras = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 80]
    paras = [p for p in paras if not re.match(r'^CHAPTER\s+', p)]
    paras = [p for p in paras if not re.search(r'(Skip to content|Copyright)', p)]
    # Remove navigation/footer garbage
    paras = [re.sub(r'Skip to content.*?(?=\n[A-Z])', '', p, flags=re.DOTALL) for p in paras]
    return [p.strip() for p in paras if p.strip()]


# Each entry: (topic_name, list of specific questions)
TOPICS = [
    ("tire_pressure", [
        "What should I know about tire pressures?",
        "How do I set cold tire pressures for qualifying vs race?",
        "What's the optimal front-to-rear tire pressure ratio?",
        "How does ambient temperature affect tire pressures?",
        "When should I adjust tire pressures during a stint?",
        "What happens when tire pressures get too high?",
        "How do you diagnose tire wear from pressures?",
        "What pressure adjustments help with understeer?",
    ]),
    ("braking_technique", [
        "What is trail braking and how do I use it?",
        "How do I find the right brake bias for my car?",
        "What's the difference between threshold and trail braking?",
        "How does brake bias affect corner entry rotation?",
        "What brake settings work best in wet conditions?",
        "How do I prevent brake lockups under heavy braking?",
        "How do I manage brake temperatures during long stints?",
        "What are the signs of brake fade and how to avoid it?",
    ]),
    ("suspension_setup", [
        "How do I choose the right spring rates for my setup?",
        "What effect does ride height have on aerodynamics?",
        "How do anti-roll bar adjustments change handling balance?",
        "What's the relationship between camber and grip?",
        "How do damper compression/rebound settings affect feel?",
        "How does weight distribution affect setup choices?",
        "What setup changes fix excessive understeer?",
        "How do I find the right roll stiffness distribution?",
    ]),
    ("driving_technique", [
        "What makes an effective racing line through corners?",
        "How do I maximize corner exit speed?",
        "Why is smooth throttle input important for lap times?",
        "How does weight transfer influence cornering ability?",
        "What's the difference between geometric and late apexes?",
        "When should I start turning into a corner?",
        "How do I improve my consistency lap after lap?",
        "What steering techniques help at the limit of grip?",
    ]),
    ("race_craft", [
        "What are effective overtaking strategies on straights?",
        "How do I defend a position without blocking unfairly?",
        "When is the best time to attempt an overtake?",
        "How do I manage race pace across multiple stints?",
        "What's a good formation lap preparation routine?",
        "How do I recover after a bad starting position?",
        "When should I push hard vs conserve during a race?",
        "How do I handle side-by-side racing through corners?",
    ]),
    ("weather_rain", [
        "What setup changes work best for rain racing?",
        "How do I adjust tire pressures for wet conditions?",
        "How can I find grip on a drying track surface?",
        "Why are painted lines particularly dangerous when wet?",
        "What braking adjustments are needed in rain?",
        "How do I deal with reduced visibility in the rain?",
        "When is the right time to pit for full wets vs intermediates?",
        "What's the safest approach to driving on a greasy track?",
    ]),
    ("mental_game", [
        "How do I stay focused and consistent during long races?",
        "What's the best way to recover from a mistake mid-race?",
        "How do I manage pressure when leading the field?",
        "What mental routines help before a session starts?",
        "How do I deal with frustration after getting wrecked?",
        "What helps maintain concentration through boring laps?",
        "How do I separate technique from emotion when making decisions?",
        "What visualization techniques improve performance?",
    ]),
    ("general_racecraft", [
        "What's the most important thing to practice for faster laps?",
        "How do I analyze telemetry data to find where I'm losing time?",
        "What reference points help with consistent braking?",
        "How does fuel load affect car balance throughout a stint?",
        "What setup compromises work for endurance-style races?",
        "How do I prepare physically for sim racing sessions?",
        "What's the key difference between single-seater and GT car driving?",
        "How do curbs and bumps affect racing line selection?",
    ]),
]


def build_pairs(paragraphs, topics_config):
    """Build Q&A pairs by pairing specific questions with relevant paragraphs."""
    all_qa = []

    for topic_name, questions in topics_config:
        # Find paragraphs containing topic keywords
        kw_set = set(topic_name.replace("_", " ").split())
        related = []
        for para in paragraphs:
            para_lower = para.lower()
            if any(kw in para_lower for kw in kw_set):
                related.append(para[:600])

        if not related:
            continue

        # For each question, find or create an answer
        for q in questions:
            # Try to find a good answer from related paragraphs
            best_answer = ""
            best_score = 0
            
            for para in related:
                score = 0
                # Score: preference for complete sentences with useful info
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sent in sentences:
                    s = sent.strip().rstrip('.')
                    if 40 < len(s) < 400:
                        # Check for informative words
                        info_words = ['should', 'must', 'typically', 'normally', 
                                    'increase', 'decrease', 'higher', 'lower',
                                    'best', 'optimal', 'affects', 'causes',
                                    'helps', 'reduce', 'improve']
                        count = sum(1 for w in info_words if w in s.lower())
                        if count >= 1 and score == 0:
                            # Clean artifacts
                            clean = re.sub(r'\[.*?\]', '', s)
                            clean = re.sub(r'\d+%', 'X%', clean)
                            clean = clean.rstrip('.')
                            if len(clean) > 30:
                                best_answer = clean
                                best_score = count
                                break
                
                if best_answer:
                    break
            
            if best_answer:
                all_qa.append({
                    "instruction": q,
                    "input": "",
                    "output": best_answer,
                    "category": topic_name,
                    "source": "augmented_template",
                })

    return all_qa


def main():
    parser = argparse.ArgumentParser(description="Augment racing Q&A dataset")
    parser.add_argument("--corpus", default="data/racing_finetune/racing_corpus_consolidated.txt")
    parser.add_argument("--output", default="data/racing_finetune/racing_qa_augmented.jsonl")
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    paragraphs = clean_paragraphs(corpus)
    print(f"Corpus: {len(paragraphs)} clean paragraphs ({sum(len(p) for p in paragraphs):,} chars)")

    # Build augmented pairs from topics + corpus
    augmented = build_pairs(paragraphs, TOPICS)
    print(f"\nAugmented pairs: {len(augmented)}")

    # Add curated human-written pairs
    from scripts.generate_qa import CURATED_QA
    for q in CURATED_QA:
        q["source"] = "curated_human"
    all_qa = augmented + CURATED_QA

    # De-duplicate by instruction text
    seen = set()
    unique = []
    for qa in all_qa:
        key = qa["instruction"].lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(qa)
    all_qa = unique

    # Write outputs
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for qa in all_qa:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")

    alpaca_path = args.output.replace(".jsonl", "_alpaca.json")
    alpaca_data = [{
        "instruction": qa["instruction"],
        "input": qa.get("input", ""),
        "output": qa.get("response") or qa.get("output", ""),
    } for qa in all_qa]
    with open(alpaca_path, "w", encoding="utf-8") as f:
        json.dump(alpaca_data, f, indent=2, ensure_ascii=False)

    # Stats
    cats = {}
    sources = {}
    for qa in all_qa:
        c = qa.get("category", "?")
        s = qa.get("source", "?")
        cats[c] = cats.get(c, 0) + 1
        sources[s] = sources.get(s, 0) + 1

    print(f"\nTotal unique pairs: {len(all_qa)}")
    print(f"By source:")
    for s, n in sorted(sources.items()):
        print(f"  {s}: {n}")
    print(f"\nBy category:")
    for c, n in sorted(cats.items()):
        print(f"  {c}: {n}")
    print(f"\nWritten: {args.output}")
    print(f"Alpaca: {alpaca_path}")

    # Show samples
    print("\n--- Sample pairs ---")
    shown_cats = set()
    for qa in all_qa:
        cat = qa.get("category", "?")
        if cat in shown_cats:
            continue
        shown_cats.add(cat)
        ans = (qa.get("response") or qa.get("output", "")).strip()[:200]
        src = qa.get("source", "?")
        print(f"[{cat}] ({src})")
        print(f"  Q: {qa['instruction']}")
        print(f"  A: {ans}")
        print()


if __name__ == "__main__":
    main()
