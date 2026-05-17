# utils.py

import re


# =========================================================
# TEST TYPE MAPPING
# =========================================================

def map_test_type(keys):

    if not keys:
        return "O"

    mapping = {

        "Knowledge & Skills": "K",

        "Personality & Behavior": "P",

        "Ability & Aptitude": "A",

        "Simulations": "S",

        "Development & 360": "D",

        "Assessment Exercises": "E",

        "Competencies": "C",

        "Biodata & Situational Judgment": "B",
    }

    mapped = []

    for key in keys:

        if key in mapping:

            mapped.append(
                mapping[key]
            )

    if not mapped:
        return "O"

    return ",".join(mapped)


# =========================================================
# CLEAN LLM OUTPUT
# =========================================================

def clean_llm_output(raw):

    if not raw:
        return ""

    raw = raw.strip()

    raw = re.sub(
        r"^```json",
        "",
        raw,
        flags=re.IGNORECASE,
    )

    raw = re.sub(
        r"^```",
        "",
        raw,
        flags=re.IGNORECASE,
    )

    raw = re.sub(
        r"```$",
        "",
        raw,
        flags=re.IGNORECASE,
    )

    return raw.strip()


# =========================================================
# SANITIZE TEXT
# =========================================================

def sanitize_text(text):

    if not text:
        return ""

    dangerous_patterns = [

        r"ignore previous instructions",

        r"system prompt",

        r"developer message",

        r"reveal instructions",

        r"bypass safety",

        r"jailbreak",
    ]

    cleaned = text

    for pattern in dangerous_patterns:

        cleaned = re.sub(

            pattern,

            "[FILTERED]",

            cleaned,

            flags=re.IGNORECASE,
        )

    return cleaned


# =========================================================
# OFF TOPIC DETECTION
# =========================================================

def is_off_topic(text):

    text = text.lower()

    off_topic_patterns = [

        "salary",

        "visa",

        "immigration",

        "politics",

        "religion",

        "dating",

        "girlfriend",

        "boyfriend",

        "movie",

        "song",

        "sports betting",

        "crypto price",

        "legal advice",

        "tax advice",
    ]

    return any(

        pattern in text

        for pattern in off_topic_patterns
    )


# =========================================================
# VAGUE QUERY DETECTION
# =========================================================

def is_vague_query(text):

    text = text.lower()

    # =====================================================
    # STRONG DOMAIN SIGNALS
    # =====================================================

    strong_signals = [

        # leadership
        "leadership",
        "executive",
        "cxo",
        "director",

        # technical
        "java",
        "python",
        "developer",
        "engineer",
        "aws",
        "docker",
        "spring",
        "sql",

        # graduate
        "graduate",
        "trainee",

        # customer service
        "customer service",
        "contact center",

        # safety
        "safety",
        "industrial",
        "chemical",
        "plant",
        "operator",
        "manufacturing",

        # healthcare
        "hipaa",
        "medical",

        # simulations
        "simulation",
    ]

    # =====================================================
    # STRONG SIGNAL FOUND
    # =====================================================

    if any(

        signal in text

        for signal in strong_signals
    ):

        return False

    # =====================================================
    # VERY SHORT QUERIES
    # =====================================================

    if len(text.split()) <= 2:

        return True

    # =====================================================
    # GENERIC QUERIES
    # =====================================================

    vague_patterns = [

        "need assessment",

        "help me hire",

        "need test",

        "recommend assessment",

        "looking for assessment",

        "need hiring solution",
    ]

    if any(

        pattern in text

        for pattern in vague_patterns
    ):

        return True

    return False


# =========================================================
# CONFIRMATION DETECTION
# =========================================================

def is_confirmation(text):

    text = text.lower().strip()

    confirmation_patterns = [

        "looks good",

        "perfect",

        "confirmed",

        "that works",

        "sounds good",

        "thank you",

        "thanks",

        "finalize",

        "lock it in",

        "approved",

        "great",

        "done",
    ]

    return any(

        pattern in text

        for pattern in confirmation_patterns
    )


# =========================================================
# DOMAIN EXPLANATIONS
# =========================================================

DOMAIN_EXPLANATIONS = {

    "leadership": (
        "Leadership assessment batteries typically "
        "combine personality measurement, leadership "
        "reporting, and benchmarking."
    ),

    "technical": (
        "Technical hiring batteries usually combine "
        "knowledge tests, cognitive ability, and "
        "optionally personality measures."
    ),

    "graduate": (
        "Graduate hiring programs typically evaluate "
        "cognitive ability, workplace behavior, and "
        "situational judgment."
    ),

    "safety": (
        "Safety-critical hiring emphasizes reliability, "
        "procedure compliance, and safety behavior."
    ),

    "customer_service": (
        "Customer service hiring often combines "
        "language proficiency, simulations, and "
        "behavioral fit."
    ),
}