import json

from langchain.prompts import ChatPromptTemplate

from app.config import llm
from app.retriever import search_assessments

from app.utils import (
    clean_llm_output,
    DOMAIN_EXPLANATIONS,
    is_confirmation,
    is_off_topic,
    is_vague_query,
    map_test_type,
    sanitize_text,
)


SYSTEM_PROMPT = """
You are an SHL assessment recommendation consultant.

You ONLY recommend SHL assessments.

STRICT RULES:
1. Recommend ONLY assessments present in catalog context.
2. Never invent assessments or URLs.
3. Return VALID JSON ONLY.
4. Keep explanations concise.
5. Prefer business-oriented recommendations.
"""


# =========================================================
# PENDING CLARIFICATION DETECTION
# =========================================================

def get_pending_clarification(messages):

    if len(messages) < 2:
        return None

    last_assistant = None

    for msg in reversed(messages):

        role = (
            msg.role
            if hasattr(msg, "role")
            else msg["role"]
        )

        content = (
            msg.content
            if hasattr(msg, "content")
            else msg["content"]
        )

        if role == "assistant":

            last_assistant = (
                content.lower()
            )

            break

    if not last_assistant:
        return None

    # =====================================================
    # SAFETY
    # =====================================================

    if (
        "industrial manufacturing" in last_assistant
        and "utilities" in last_assistant
    ):

        return "safety"

    # =====================================================
    # LEADERSHIP
    # =====================================================

    if (
        "executive selection" in last_assistant
        or "succession planning" in last_assistant
    ):

        return "leadership"

    # =====================================================
    # TECHNICAL
    # =====================================================

    if (
        "backend" in last_assistant
        and "frontend" in last_assistant
    ):

        return "technical"

    # =====================================================
    # CUSTOMER SERVICE
    # =====================================================

    if (
        "language or accent" in last_assistant
    ):

        return "customer_service"

    return None


# =========================================================
# BUILD CATALOG CONTEXT
# =========================================================

def build_catalog_context(docs):

    chunks = []

    for doc in docs:

        metadata = doc.metadata or {}

        chunk = f"""
Name: {metadata.get('name')}
URL: {metadata.get('url')}
Categories: {", ".join(metadata.get('keys', []))}
Job Levels: {", ".join(metadata.get('job_levels', []))}
Languages: {", ".join(metadata.get('languages', []))}
Duration: {metadata.get('duration')}
Description: {sanitize_text(doc.page_content[:300])}
"""

        chunks.append(chunk.strip())

    return "\n\n".join(chunks)


# =========================================================
# FORMAT CONVERSATION
# =========================================================

def format_conversation(messages):

    formatted = []

    for msg in messages:

        formatted.append(
            f"{msg.role}: {msg.content}"
        )

    return "\n".join(formatted)


# =========================================================
# BUILD SEARCH QUERY
# =========================================================

def build_search_query(messages):

    user_messages = []

    for msg in messages:

        if msg.role == "user":

            user_messages.append(
                msg.content
            )

    return " ".join(
        user_messages[-3:]
    )


# =========================================================
# MAIN CHAT PROCESSOR
# =========================================================

def process_chat(messages):

    print("\n========== NEW AGENT LOADED ==========\n")

    latest_user_message = None

    for msg in reversed(messages):

        if msg.role == "user":

            latest_user_message = (
                msg.content
            )

            break

    # =====================================================
    # EMPTY INPUT
    # =====================================================

    if not latest_user_message:

        return {
            "reply": (
                "Please describe your "
                "assessment requirements."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    query_lower = latest_user_message.lower()

    # =====================================================
    # CONFIRMATION DETECTION EARLY EXIT
    # =====================================================

    if is_confirmation(latest_user_message):

        return {
            "reply": (
                "Glad I could help with your "
                "SHL assessment selection."
            ),
            "recommendations": [],
            "end_of_conversation": True,
        }

    print("LATEST USER MESSAGE:", latest_user_message)
    print("MESSAGE COUNT:", len(messages))

    # =====================================================
    # OFF TOPIC
    # =====================================================

    if is_off_topic(latest_user_message):

        return {
            "reply": (
                "I can only help with "
                "SHL assessment recommendations."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    # =====================================================
    # PENDING CLARIFICATION
    # =====================================================

    pending_context = (
        get_pending_clarification(messages)
    )

    print("PENDING CONTEXT:", pending_context)

    clarification_resolved = False

    contexts = []

    # =====================================================
    # SAFETY CLARIFICATION RESOLUTION
    # =====================================================

    if pending_context == "safety":

        print("SAFETY CLARIFICATION RESOLVED")

        contexts.append("safety")

        clarification_resolved = True

    # =====================================================
    # LEADERSHIP CLARIFICATION RESOLUTION
    # =====================================================

    elif pending_context == "leadership":

        print("LEADERSHIP CLARIFICATION RESOLVED")

        contexts.append("leadership")

        clarification_resolved = True

    # =====================================================
    # TECHNICAL CLARIFICATION RESOLUTION
    # =====================================================

    elif pending_context == "technical":

        print("TECHNICAL CLARIFICATION RESOLVED")

        contexts.append("technical")

        clarification_resolved = True

    # =====================================================
    # CUSTOMER SERVICE RESOLUTION
    # =====================================================

    elif pending_context == "customer_service":

        print("CUSTOMER SERVICE CLARIFICATION RESOLVED")

        contexts.append("customer_service")

        clarification_resolved = True

    # =====================================================
    # NORMAL CONTEXT DETECTION
    # =====================================================

    if not clarification_resolved:

        leadership_terms = [
            "leadership",
            "executive",
            "cxo",
            "director",
            "vp",
        ]

        safety_terms = [
            "safety",
            "industrial",
            "chemical",
            "plant",
            "operator",
            "manufacturing",
            "compliance",
        ]

        technical_terms = [
            "java",
            "python",
            "developer",
            "engineer",
            "aws",
            "docker",
            "spring",
            "sql",
        ]

        graduate_terms = [
            "graduate",
            "trainee",
            "campus hiring",
        ]

        customer_terms = [
            "customer service",
            "contact center",
            "call center",
        ]

        if any(
            term in query_lower
            for term in leadership_terms
        ):
            contexts.append("leadership")

        if any(
            term in query_lower
            for term in safety_terms
        ):
            contexts.append("safety")

        if any(
            term in query_lower
            for term in technical_terms
        ):
            contexts.append("technical")

        if any(
            term in query_lower
            for term in graduate_terms
        ):
            contexts.append("graduate")

        if any(
            term in query_lower
            for term in customer_terms
        ):
            contexts.append("customer_service")

    contexts = list(set(contexts))

    print("FINAL CONTEXTS:", contexts)

    # =====================================================
    # FIRST TURN CLARIFICATIONS ONLY
    # =====================================================

    if len(messages) <= 1:

        if "leadership" in contexts:

            return {
                "reply": (
                    "Happy to help narrow that down. "
                    "Is this for executive selection, "
                    "succession planning, or "
                    "leadership development?"
                ),
                "recommendations": [],
                "end_of_conversation": False,
            }

        if "safety" in contexts:

            return {
                "reply": (
                    "Is this for industrial manufacturing, "
                    "utilities, or general operations?"
                ),
                "recommendations": [],
                "end_of_conversation": False,
            }

        if "customer_service" in contexts:

            return {
                "reply": (
                    "What language or accent "
                    "will your agents support?"
                ),
                "recommendations": [],
                "end_of_conversation": False,
            }

    # =====================================================
    # VAGUE CHECK
    # =====================================================

    if (
        len(messages) <= 1
        and is_vague_query(
            latest_user_message
        )
    ):

        print("VAGUE CHECK EXECUTED")

        return {
            "reply": (
                "Please share more details "
                "about the role and assessment needs."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    # =====================================================
    # SEARCH
    # =====================================================

    search_query = build_search_query(messages)

    print("SEARCH QUERY:", search_query)

    docs = search_assessments(
        search_query,
        k=10,
    )

    if not docs:

        return {
            "reply": (
                "No matching SHL assessments found."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    # =====================================================
    # CONTEXT EXPLANATION
    # =====================================================

    explanation = ""

    for context in contexts:

        if context in DOMAIN_EXPLANATIONS:

            explanation += (
                DOMAIN_EXPLANATIONS[context]
                + " "
            )

    # =====================================================
    # PROMPT
    # =====================================================

    catalog_context = build_catalog_context(docs)

    conversation_context = (
        format_conversation(messages)
    )

    prompt = ChatPromptTemplate.from_messages([

        ("system", SYSTEM_PROMPT),

        (
            "human",
            """
Conversation:
{conversation}

Catalog:
{catalog}

User Request:
{query}

Return JSON ONLY:

{{
  "reply": "string",
  "recommended_assessments": [
    {{
      "name": "assessment",
      "reason": "why"
    }}
  ]
}}
"""
        ),
    ])

    chain = prompt | llm

    response = chain.invoke({

        "conversation": conversation_context,
        "catalog": catalog_context,
        "query": latest_user_message,
    })

    raw = response.content

    cleaned_output = (
        clean_llm_output(raw)
    )

    # =====================================================
    # JSON PARSE
    # =====================================================

    try:

        parsed_json = json.loads(
            cleaned_output
        )

    except Exception as e:

        print("JSON PARSE ERROR:", e)

        return {
            "reply": (
                "Could not parse model response."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    reply = parsed_json.get(
        "reply",
        "",
    )

    recommended_items = (
        parsed_json.get(
            "recommended_assessments",
            []
        )
    )

    # =====================================================
    # DETERMINISTIC LEADERSHIP INJECTION
    # =====================================================

    if "leadership" in contexts:

        leadership_priority = [

            "OPQ32r",

            "OPQ Universal Competency Report 2.0",

            "OPQ Leadership Report",
        ]

        existing_names = set(

            item.get("name", "").lower()

            for item in recommended_items
        )

        for priority_name in leadership_priority:

            if priority_name.lower() not in existing_names:

                recommended_items.insert(0, {

                    "name": priority_name,

                    "reason": (
                        "Core leadership assessment "
                        "recommended for executive evaluation."
                    )
                })

        print(
            "\nLEADERSHIP INJECTED:",
            recommended_items
        )

    # =====================================================
    # DOC MAP
    # =====================================================

    retrieved_docs_map = {}

    for doc in docs:

        metadata = doc.metadata or {}

        name = metadata.get("name")

        if name:

            retrieved_docs_map[
                name.lower()
            ] = doc

    print("\nAVAILABLE DOC NAMES:\n")

    for key in retrieved_docs_map.keys():
        print(key)

    # =====================================================
    # BUILD RECOMMENDATIONS
    # =====================================================

    recommendations = []

    for item in recommended_items:

        assessment_name = (
            item.get("name", "")
        )

        reason = item.get(
            "reason",
            ""
        )

        matched_doc = (
            retrieved_docs_map.get(
                assessment_name.lower()
            )
        )

        if not matched_doc:
            continue

        metadata = matched_doc.metadata

        recommendations.append({

            "name": metadata.get("name"),

            "url": metadata.get("url"),

            "test_type": map_test_type(
                metadata.get("keys", [])
            ),

            "reason": reason,
        })

    # =====================================================
    # REMOVE DUPLICATES
    # =====================================================

    unique_recommendations = []

    seen = set()

    for rec in recommendations:

        name = rec.get("name")

        if name in seen:
            continue

        seen.add(name)

        unique_recommendations.append(rec)

    recommendations = unique_recommendations

    # =====================================================
    # EMPTY
    # =====================================================

    if not recommendations:

        return {
            "reply": (
                "No valid SHL recommendations generated."
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    final_reply = (
        explanation + " " + reply
    ).strip()

    return {

        "reply": final_reply,

        "recommendations": (
            recommendations[:10]
        ),

        "end_of_conversation": False,
    }