import os
from typing import List, Dict, Any
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

_client = AzureOpenAI(
    api_key=os.getenv("AZURE_API_KEY"),
    api_version=os.getenv("AZURE_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_API_BASE"),
)
_DEPLOYMENT = os.getenv("AZURE_DEPLOYMENT_NAME")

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
    resp = _client.chat.completions.create(
        model=_DEPLOYMENT,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        temperature=0.1,
    )
    return resp.choices[0].message.content
