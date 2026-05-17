# retriever.py

import json
import os

from rank_bm25 import BM25Okapi

from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from app.config import embeddings


DATA_PATH = "data/shl_catalog.json"
VECTORSTORE_PATH = "vectorstore/shl_index"


# =========================================================
# LOAD CATALOG
# =========================================================

def load_catalog():

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# =========================================================
# BUILD DOCUMENTS
# =========================================================

def build_documents(catalog):

    documents = []

    for item in catalog:

        content = f"""
        Name: {item.get('name', '')}
        Description: {item.get('description', '')}
        Categories: {", ".join(item.get('keys', []))}
        Job Levels: {", ".join(item.get('job_levels', []))}
        Languages: {", ".join(item.get('languages', []))}
        Duration: {item.get('duration', '')}
        """

        metadata = {
            "name": item.get("name"),
            "url": item.get("link"),
            "keys": item.get("keys", []),
            "job_levels": item.get("job_levels", []),
            "languages": item.get("languages", []),
            "duration": item.get("duration"),
        }

        documents.append(
            Document(
                page_content=content,
                metadata=metadata,
            )
        )

    return documents


# =========================================================
# BUILD VECTORSTORE
# =========================================================

def build_vectorstore():

    catalog = load_catalog()

    documents = build_documents(
        catalog
    )

    vectorstore = FAISS.from_documents(
        documents,
        embeddings,
    )

    os.makedirs(
        "vectorstore",
        exist_ok=True,
    )

    vectorstore.save_local(
        VECTORSTORE_PATH
    )

    return vectorstore, documents


# =========================================================
# LOAD VECTORSTORE
# =========================================================

def load_vectorstore():

    if os.path.exists(
        VECTORSTORE_PATH
    ):

        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )

        catalog = load_catalog()

        docs = build_documents(
            catalog
        )

        return vectorstore, docs

    return build_vectorstore()


VECTORSTORE, ALL_DOCS = (
    load_vectorstore()
)


# =========================================================
# BM25 INDEX
# =========================================================

TOKENIZED_DOCS = [

    (
        doc.page_content.lower()
        + " "
        + doc.metadata.get(
            "name",
            "",
        ).lower()
    ).split()

    for doc in ALL_DOCS
]

BM25 = BM25Okapi(
    TOKENIZED_DOCS
)


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_text(text):

    return (
        text.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("-", " ")
        .replace("/", " ")
        .replace(",", " ")
        .strip()
    )


# =========================================================
# HYBRID SEARCH
# =========================================================

def search_assessments(
    query,
    k=10,
):

    query_lower = normalize_text(
        query
    )

    # =====================================================
    # VECTOR SEARCH
    # =====================================================

    semantic_docs = (
        VECTORSTORE.similarity_search(
            query,
            k=200,
        )
    )

    # =====================================================
    # ENSURE FULL CATALOG AVAILABLE
    # =====================================================

    existing_names = set()

    for d in semantic_docs:

        existing_names.add(
            d.metadata.get("name")
        )

    for d in ALL_DOCS:

        name = d.metadata.get(
            "name"
        )

        if name not in existing_names:

            semantic_docs.append(d)

    # =====================================================
    # BM25
    # =====================================================

    bm25_scores = BM25.get_scores(
        query_lower.split()
    )

    bm25_map = {}

    for idx, score in enumerate(
        bm25_scores
    ):

        doc = ALL_DOCS[idx]

        name = doc.metadata.get(
            "name"
        )

        bm25_map[name] = score

    # =====================================================
    # RANKING
    # =====================================================

    scored_docs = []

    for rank, doc in enumerate(
        semantic_docs
    ):

        metadata = (
            doc.metadata or {}
        )

        name = metadata.get(
            "name",
            "",
        )

        normalized_name = (
            normalize_text(name)
        )

        categories = metadata.get(
            "keys",
            [],
        )

        score = 0

        # =================================================
        # VECTOR SCORE
        # =================================================

        score += (
            300 - rank
        )

        # =================================================
        # BM25 SCORE
        # =================================================

        score += (
            bm25_map.get(
                name,
                0,
            ) * 4
        )

        # =================================================
        # TOKEN OVERLAP
        # =================================================

        query_tokens = set(
            query_lower.split()
        )

        name_tokens = set(
            normalized_name.split()
        )

        overlap = len(
            query_tokens.intersection(
                name_tokens
            )
        )

        score += overlap * 40

        # =================================================
        # LEADERSHIP BOOSTING
        # =================================================

        leadership_terms = [
            "leadership",
            "executive",
            "cxo",
            "director",
            "benchmark",
            "succession",
            "selection",
        ]

        leadership_query = any(
            term in query_lower
            for term in leadership_terms
        )

        if leadership_query:

            if (
                "occupational personality questionnaire opq32r"
                in normalized_name
            ):

                score += 100000

            if (
                "opq universal competency report"
                in normalized_name
            ):

                score += 90000

            if (
                "opq leadership report"
                in normalized_name
            ):

                score += 85000

            if (
                "enterprise leadership report"
                in normalized_name
            ):

                score += 30000

            if (
                "executive scenarios"
                in normalized_name
            ):

                score += 25000

            if (
                "Personality & Behavior"
                in categories
            ):

                score += 5000

        # =================================================
        # TECHNICAL BOOSTING
        # =================================================

        technical_terms = [
            "java",
            "spring",
            "sql",
            "aws",
            "docker",
            "python",
            "react",
            "angular",
        ]

        for term in technical_terms:

            if (
                term in query_lower
                and term in normalized_name
            ):

                score += 25000

        # =================================================
        # GRADUATE BOOSTING
        # =================================================

        if (
            "graduate" in query_lower
            or "trainee" in query_lower
            or "entry level" in query_lower
        ):

            if (
                "graduate"
                in normalized_name
            ):

                score += 25000

            if (
                "verify"
                in normalized_name
            ):

                score += 18000

            if (
                "opq32r"
                in normalized_name
            ):

                score += 12000

        # =================================================
        # SAFETY BOOSTING
        # =================================================

        if (
            "safety" in query_lower
            or "industrial" in query_lower
            or "chemical" in query_lower
        ):

            if (
                "safety"
                in normalized_name
            ):

                score += 25000

            if (
                "dependability"
                in normalized_name
            ):

                score += 22000

        # =================================================
        # CUSTOMER SERVICE BOOSTING
        # =================================================

        if (
            "customer service" in query_lower
            or "contact center" in query_lower
            or "call center" in query_lower
        ):

            if (
                "customer service"
                in normalized_name
            ):

                score += 25000

            if (
                "contact center"
                in normalized_name
            ):

                score += 25000

            if (
                "svar"
                in normalized_name
            ):

                score += 18000

        # =================================================
        # SIMULATION BOOSTING
        # =================================================

        if (
            "simulation" in query_lower
            or "practical" in query_lower
            or "real world" in query_lower
        ):

            if (
                "Simulations"
                in categories
            ):

                score += 15000

        scored_docs.append(
            (
                score,
                doc,
            )
        )

    # =====================================================
    # SORT
    # =====================================================

    scored_docs.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    # =====================================================
    # REMOVE DUPLICATES
    # =====================================================

    final_docs = []

    seen = set()

    for score, doc in scored_docs:

        name = doc.metadata.get(
            "name"
        )

        if name in seen:
            continue

        seen.add(name)

        final_docs.append(
            doc
        )

        if len(final_docs) >= k:
            break

    # =====================================================
    # DEBUG
    # =====================================================

    print(
        "\n===== RETRIEVED DOCS ====="
    )

    for doc in final_docs:

        print(
            doc.metadata.get(
                "name"
            )
        )

    print(
        "==========================\n"
    )

    return final_docs