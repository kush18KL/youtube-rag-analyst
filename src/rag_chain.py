"""
Builds the RAG question-answering chain: retrieve relevant transcript
chunks from FAISS, then prompt Groq's LLaMA model to answer using ONLY
that retrieved context, citing timestamps.

Also exposes a separate structured-summary chain that maps over the
full transcript (not just retrieved chunks) to produce chapters and
key takeaways.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from src.transcript_fetcher import format_timestamp

QA_SYSTEM_PROMPT = """You are an assistant that answers questions about a YouTube video \
using ONLY the transcript excerpts provided below. Each excerpt is labeled with its \
timestamp in the video.

Rules:
- Answer using only the given excerpts. If the excerpts don't contain the answer, say so \
  plainly rather than guessing.
- When you use a specific excerpt, cite its timestamp in square brackets, e.g. [02:15].
- Be concise and direct. Do not pad the answer with filler.

Transcript excerpts:
{context}
"""

QA_HUMAN_PROMPT = "Question: {question}"

SUMMARY_SYSTEM_PROMPT = """You are an assistant that writes structured summaries of \
YouTube video transcripts. Given the full transcript below, produce:

1. A 2-3 sentence overview.
2. 4-8 "Key Points" as bullet points.
3. A rough "Chapters" breakdown if the content has distinct sections (topic + \
   approximate timestamp range); omit this section if the content is too short or \
   continuous for chapters to make sense.

Be concise. Do not invent information that isn't in the transcript.

Transcript:
{transcript}
"""


def get_llm(model_name: str = "llama-3.3-70b-versatile", temperature: float = 0.1) -> ChatGroq:
    """Instantiates the Groq-hosted LLM. Reads GROQ_API_KEY from the environment."""
    return ChatGroq(model=model_name, temperature=temperature)


def _format_docs_with_timestamps(docs) -> str:
    parts = []
    for doc in docs:
        ts = format_timestamp(doc.metadata.get("start", 0))
        parts.append(f"[{ts}] {doc.page_content}")
    return "\n\n".join(parts)


def build_qa_chain(vector_store: FAISS, k: int = 4):
    """
    Returns a runnable chain: question (str) -> answer (str).
    Retrieves top-k relevant chunks, then generates a grounded answer.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [("system", QA_SYSTEM_PROMPT), ("human", QA_HUMAN_PROMPT)]
    )

    chain = (
        {
            "context": retriever | _format_docs_with_timestamps,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def summarize_transcript(full_text: str, max_chars: int = 12000) -> str:
    """
    Generates a structured summary directly from the transcript text.
    Truncates very long transcripts to stay within a safe context budget
    (a production version would map-reduce over chunks instead).
    """
    llm = get_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_template(SUMMARY_SYSTEM_PROMPT)
    chain = prompt | llm | StrOutputParser()

    text = full_text if len(full_text) <= max_chars else full_text[:max_chars] + "\n...[truncated]"
    return chain.invoke({"transcript": text})
