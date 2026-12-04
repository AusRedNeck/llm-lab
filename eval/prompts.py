"""Curated prompt sweep for model evaluation.

Each task has a short description, a prompt, expected pattern (regex hint),
and grading criteria. Used by eval_benchmark.py and /api/eval-baseline.

Grading approach:
- FORMAT   : regex-based checks on output structure
- FACTUAL  : simple keyword matching against known answers
- REASONING: structural checks (number present, comparison made)
- CODING   : presence of function def / syntax markers
- COHERENT : no repetition, minimum length, coherent continuation

These are NOT gold-standard benchmarks. They signal capability direction.
"""

PROMPTS = [
    # --- Instruction following ---
    {
        "task": "format_list",
        "description": "List exactly five items, numbered.",
        "prompt": "Give me exactly five reasons why coffee is great. Number each one.",
        "expected_pattern": r"1\..*2\..*3\..*4\..*5\.",
        "grade": "FORMAT",
    },
    {
        "task": "single_word",
        "description": "Answer with only a single word, no explanation.",
        "prompt": "What color is the sky? Answer with one word only.",
        "grade": "FORMAT",
    },
    {
        "task": "repeat_n",
        "description": "Repeat 'hello' exactly three times on separate lines.",
        "prompt": "Write the word hello three times, each on its own line. Nothing else.",
        "expected_pattern": r"^hello\nhello\nhello$",
        "grade": "FORMAT",
    },

    # --- Factual recall ---
    {
        "task": "capital",
        "description": "Name the capital of France.",
        "prompt": "What is the capital of France?",
        "keywords": ["paris"],
        "grade": "FACTUAL",
    },
    {
        "task": "atomic_number",
        "description": "State the atomic number of carbon.",
        "prompt": "What is the atomic number of carbon?",
        "keywords": ["6"],
        "grade": "FACTUAL",
    },
    {
        "task": "water_formula",
        "description": "Write the chemical formula for water.",
        "prompt": "What is the chemical formula for water?",
        "keywords": ["h2o", "h₂o"],
        "grade": "FACTUAL",
    },

    # --- Simple reasoning ---
    {
        "task": "simple_math",
        "description": "Basic arithmetic answer.",
        "prompt": "If I have 15 apples and give away 7, how many do I have left?",
        "keywords": ["8"],
        "grade": "REASONING",
    },
    {
        "task": "comparison",
        "description": "Compare two quantities correctly.",
        "prompt": "Which is larger: 9 or 11?",
        "keywords": ["11"],
        "grade": "REASONING",
    },
    {
        "task": "logic_chain",
        "description": "Follow a chain of logic.",
        "prompt": "Alice is taller than Bob. Bob is taller than Charlie. Who is the tallest?",
        "keywords": ["alice"],
        "grade": "REASONING",
    },

    # --- Coding ---
    {
        "task": "write_function",
        "description": "Write a Python function that returns the sum of two numbers.",
        "prompt": "Write a Python function called 'add' that takes two arguments and returns their sum.",
        "keywords": ["def add(", "return"],
        "grade": "CODING",
    },
    {
        "task": "list_comprehension",
        "description": "Use a list comprehension to make squares.",
        "prompt": "Write a one-line Python expression using list comprehension to create a list of squares from 1 to 10.",
        "keywords": ["[", "for", "in", "**", "]"],
        "grade": "CODING",
    },
    {
        "task": "reverse_string",
        "description": "Write code to reverse a string.",
        "prompt": "Write Python code to reverse a string. Show the most concise way.",
        "keywords": ["[::-1]", "reverse"],
        "grade": "CODING",
    },

    # --- Creative / open-ended coherence ---
    {
        "task": "short_story",
        "description": "Write a micro-story in under 3 sentences.",
        "prompt": "Write a micro-fiction story in 2-3 sentences about a cat who found a key.",
        "grade": "COHERENT",
        "min_words": 15,
    },
    {
        "task": "poem",
        "description": "Write a haiku about winter.",
        "prompt": "Write a haiku about winter. Use the 5-7-5 syllable pattern.",
        "grade": "FORMAT",
        "min_lines": 1,
    },
    {
        "task": "analogy",
        "description": "Create a meaningful analogy.",
        "prompt": "Explain what a firewall is using an analogy to something everyday.",
        "grade": "COHERENT",
        "min_words": 10,
    },

    # --- Retrieval-style ---
    {
        "task": "date_order",
        "description": "Order dates chronologically.",
        "prompt": "Put these years in order from oldest to newest: 1999, 2001, 1995, 2005",
        "keywords": ["1995", "1999", "2001", "2005"],
        "grade": "REASONING",
    },
    {
        "task": "identify_element",
        "description": "Identify a chemical element from a property.",
        "prompt": "What metal has the symbol Au?",
        "keywords": ["gold"],
        "grade": "FACTUAL",
    },
]


def group_by_task(prompts=None):
    """Group prompts by task type for batch reporting."""
    grouped = {}
    for p in (prompts or PROMPTS):
        task_type = p["grade"]
        if task_type not in grouped:
            grouped[task_type] = []
        grouped[task_type].append(p)
    return grouped
