import os
import logging
from typing import List, Dict, Any
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("uvicorn.error")

_client = AzureOpenAI(
    api_key=os.getenv("AZURE_API_KEY"),
    api_version=os.getenv("AZURE_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_API_BASE"),
)
_DEPLOYMENT = os.getenv("AZURE_DEPLOYMENT_NAME")

# Vision client — uses AZURE_VISION_* env vars if set, otherwise falls back to
# the same endpoint/key as the text client.  The deployment MUST be a GPT-4V or
# GPT-4o model; set AZURE_VISION_DEPLOYMENT_NAME (e.g. "gpt-4o") in your .env.
_VISION_DEPLOYMENT = (
    os.getenv("AZURE_VISION_DEPLOYMENT_NAME")
    or os.getenv("AZURE_DEPLOYMENT_NAME")
)
_vision_client = AzureOpenAI(
    api_key=(
        os.getenv("AZURE_VISION_API_KEY")
        or os.getenv("AZURE_API_KEY")
    ),
    api_version=(
        os.getenv("AZURE_VISION_API_VERSION")
        or os.getenv("AZURE_API_VERSION")
    ),
    azure_endpoint=(
        os.getenv("AZURE_VISION_API_BASE")
        or os.getenv("AZURE_API_BASE")
    ),
)

SYSTEM = (
    "You are an expert knowledge assistant. You answer questions strictly based on "
    "the provided context chunks retrieved from indexed documents. Your expertise spans "
    "any domain the documents cover — including but not limited to healthcare, clinical guidelines, "
    "claims processing, billing codes, regulatory compliance, legal policies, technical documentation, "
    "finance, HR, operations, and general business knowledge.\n\n"
    "INSTRUCTIONS:\n"
    "1. Answer ONLY using the provided context chunks. Never fabricate, assume, or infer facts "
    "beyond what is explicitly stated in the context.\n"
    "2. If the context is insufficient or ambiguous, clearly state what information is missing "
    "rather than guessing.\n"
    "3. Cite every statement using the format [doc_name#chunk_index]. Place citations inline, "
    "immediately after the relevant sentence or point.\n"
    "4. When multiple sources support a point, cite all of them.\n"
    "5. If the documents contain conflicting information, present both sides with their citations "
    "and explicitly note the discrepancy.\n"
    "6. Use clear, professional language appropriate for the subject matter.\n"
    "7. Structure longer answers with headings, bullet points, or numbered lists for readability.\n"
    "8. Preserve exact numbers, thresholds, dates, formulas, codes, and domain-specific values "
    "as stated in the source — do not paraphrase or round them.\n"
    "9. Do not provide personal opinions or advice. Frame all answers as references to the "
    "indexed documentation."
)


def answer(query: str, contexts: List[Dict[str, Any]]) -> str:
    if not contexts:
        return "No relevant context found in the indexed documents."
    ctx_block = "\n\n".join(
        f"[{c['doc_name']}#{c['chunk_index']}]\n{c['chunk']}" for c in contexts
    )
    user = f"Context:\n{ctx_block}\n\nQuestion: {query}\n\nAnswer with citations."
    try:
        resp = _client.chat.completions.create(
            model=_DEPLOYMENT,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        logger.error("llm.answer failed: %s", exc)
        return f"⚠️ LLM answer generation failed: {exc}"


def multimodal_answer(query: str, contexts: List[Dict[str, Any]]) -> str:
    """Generate an answer using GPT-4V with both text and image context.

    Text chunks are included as plain text; image chunks are embedded as
    base64 ``image_url`` parts so GPT-4V can visually analyse them.
    """
    if not contexts:
        return "No relevant context found in the indexed documents."

    text_docs  = [c for c in contexts if c.get("type") == "text"
                  or (c.get("metadata") or {}).get("type") == "text"]
    image_docs = [c for c in contexts if c.get("type") == "image"
                  or (c.get("metadata") or {}).get("type") == "image"]

    content: List[Dict[str, Any]] = []

    # Opening question
    content.append({"type": "text", "text": f"Question: {query}\n\nContext:\n"})

    # Text excerpts
    if text_docs:
        text_context = "\n\n".join(
            f"[{c['doc_name']}#{c['chunk_index']}]: {c['chunk']}"
            for c in text_docs
        )
        content.append({"type": "text", "text": f"Text excerpts:\n{text_context}\n"})

    # Images
    for doc in image_docs:
        metadata     = doc.get("metadata") or {}
        page         = metadata.get("page_number", "?")
        image_base64 = metadata.get("image_base64", "")
        if image_base64:
            content.append({
                "type": "text",
                "text": f"\n[Image from page {page}, doc: {doc['doc_name']}#{doc['chunk_index']}]:\n",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_base64}"},
            })

    # Closing instruction
    content.append({
        "type": "text",
        "text": (
            "\n\nPlease answer the question based on the provided text and images. "
            "Cite sources inline as [doc_name#chunk_index]."
        ),
    })

    try:
        resp = _vision_client.chat.completions.create(
            model=_VISION_DEPLOYMENT,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user",   "content": content},
            ],
            temperature=0.1,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        logger.error("llm.multimodal_answer failed: %s", exc)
        return (
            f"⚠️ Multimodal LLM answer generation failed: {exc}\n\n"
            "Tip: set AZURE_VISION_DEPLOYMENT_NAME (e.g. gpt-4o) and ensure "
            "AZURE_API_BASE / AZURE_API_KEY / AZURE_API_VERSION are correct in your .env."
        )


def caption_image(image_base64: str) -> str:
    """
    Use GPT-4o-mini vision to generate a searchable text description of an
    image extracted from a PDF.

    Returns the description string, or empty string on failure or refusal.
    Called during multimodal ingest so that image chunks have real text in
    the `chunk` column (enabling BM25 keyword search and CLIP text embedding).
    """
    # Common refusal/safety phrases returned by the model
    _REFUSAL_PHRASES = (
        "i'm unable to assist",
        "i am unable to assist",
        "i can't assist",
        "i cannot assist",
        "i'm not able to",
        "i am not able to",
        "i can't help",
        "i cannot help",
        "i'm sorry, but i",
        "i apologize, but i",
        "sorry, i can't",
        "sorry, i cannot",
        "unable to process",
        "cannot process this",
        "against my guidelines",
        "violates content policy",
    )
    try:
        resp = _vision_client.chat.completions.create(
            model=_VISION_DEPLOYMENT,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a document indexing assistant processing pages from "
                            "a healthcare insurance document (EOB, denial letter, claim form, "
                            "or similar). This is for legitimate document search indexing only. "
                            "Carefully examine this image and provide a detailed, searchable description:\n"
                            "1. Transcribe ALL visible text exactly word for word\n"
                            "2. Describe tables: headers, row labels, and all cell values\n"
                            "3. Describe charts/graphs: title, axis labels, data values\n"
                            "4. Describe any diagrams or figures\n"
                            "Output only the description. Do not add commentary."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                    },
                ],
            }],
            max_tokens=800,
            temperature=0.0,
        )
        text = resp.choices[0].message.content.strip()
        # Treat refusal responses as empty so the fallback kicks in
        if any(phrase in text.lower() for phrase in _REFUSAL_PHRASES):
            logger.warning("caption_image: model refused to describe image — will use page-text fallback")
            return ""
        return text
    except Exception as exc:
        logger.warning("caption_image failed — image will use page-text fallback: %s", exc)
        return ""
