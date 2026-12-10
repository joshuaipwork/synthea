import asyncio
import hashlib
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from mem0 import AsyncMemory

from synthea.config import Config
from synthea.utilities import inference_logger

bot_config = Config()
os.environ["OPENAI_API_KEY"] = bot_config.api_key


def create_config(llm_model: str):
    config = {
        "llm": {
            "provider": "openai",
            "config": {
                "model": llm_model,
                "api_key": bot_config.api_key,
                "openai_base_url": bot_config.api_base_url,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": bot_config.embeddings_model,
                "api_key": bot_config.api_key,
                "openai_base_url": bot_config.embeddings_base_url,
            },
        },
        "vector_store": {
            "provider": "chroma",
            "config": {
                # keyed on the embeddings scope: switching provider (or model)
                # opens a new collection rather than colliding with memories
                # already stored in the old provider's vector shape
                "collection_name": f"chatbot_memories-{bot_config.embeddings_scope}",
                "path": "./chroma_db/memories",  # just a local folder
            },
        },
    }

    return config


# cache of AsyncMemory clients, keyed by the model used for memory extraction.
# constructing an AsyncMemory instantiates its LLM, embedder, vector store and
# analytics clients, so reuse one instance per model instead of rebuilding it on
# every call (also avoids repeated "multiple PostHog clients" warnings)
_MEMORY_CLIENTS: dict[str, AsyncMemory] = {}


def _get_memory(model_name: str) -> AsyncMemory:
    """Returns a cached AsyncMemory client for the given model, creating it if needed.
    """
    if model_name not in _MEMORY_CLIENTS:
        _MEMORY_CLIENTS[model_name] = AsyncMemory.from_config(create_config(model_name))
    return _MEMORY_CLIENTS[model_name]


# ---------------------------------------------------------------------------
# background memory writes
#
# Memories are saved *after* the reply has been handed back to the user, so the
# comparatively slow mem0 extraction/embedding/persistence work runs in
# parallel with (rather than before) the response. The in-flight saves are
# tracked here so callers that do need the writes to be complete (graceful
# shutdown, tests) can wait for them.
# ---------------------------------------------------------------------------

# one lock per extraction model: mem0/chroma clients are shared per model, so
# concurrent writes are serialized to keep them from interleaving
_SAVE_LOCKS: dict[str, asyncio.Lock] = {}

# every background save task that has been scheduled and not yet finished
_PENDING_SAVES: set[asyncio.Task] = set()


def _save_lock(model_name: str) -> asyncio.Lock:
    """Returns the lock serializing background saves for the given model."""
    if model_name not in _SAVE_LOCKS:
        _SAVE_LOCKS[model_name] = asyncio.Lock()
    return _SAVE_LOCKS[model_name]


def _on_save_finished(task: asyncio.Task) -> None:
    """Bookkeeping for a finished background save: forget it and log failures.

    Nobody awaits a background save, so its exception has to be retrieved and
    logged here, otherwise it would only surface as
    "Task exception was never retrieved" at shutdown.
    """
    _PENDING_SAVES.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        inference_logger.error(
            "Background memory save failed: %s", error, exc_info=error,
        )


async def _save_memories_in_background(
    model_name: str, messages: list[BaseMessage],
) -> None:
    async with _save_lock(model_name):
        await add_memories(messages=messages, model_name=model_name)


def schedule_memory_save(
    messages: list[BaseMessage], model_name: str,
) -> asyncio.Task:
    """Saves memories for ``messages`` in the background and returns immediately.

    The reply to the user is never delayed by this call: the returned task is
    already running but is not awaited. A copy of the message list is taken so
    later state updates cannot mutate what the save sees. Failures are logged
    by the done-callback instead of being raised, since nothing is waiting on
    the result.
    """
    task = asyncio.create_task(
        _save_memories_in_background(model_name, list(messages)),
    )
    _PENDING_SAVES.add(task)
    task.add_done_callback(_on_save_finished)
    return task


async def wait_for_pending_memory_saves(timeout: float | None = None) -> bool:
    """Waits for every scheduled background save to finish.

    Returns True if all of them finished before ``timeout`` seconds elapsed.
    """
    pending = [task for task in _PENDING_SAVES if not task.done()]
    if not pending:
        return True
    _, still_pending = await asyncio.wait(pending, timeout=timeout)
    return not still_pending


# how many candidates one lookup fetches before dedupe/cap, and how many
# distinct memories survive into the result: enough for a targeted question
# without dumping a user's whole history into the prompt
SEARCH_FETCH_K: int = bot_config.memory_context_fetch_k
SEARCH_KEEP_K: int = bot_config.memory_context_keep_k

# memories whose token sets overlap this much are considered the same fact
# for retrieval purposes; cheap enough to run on the hot path
RETRIEVAL_DEDUPE_SIMILARITY = 0.8


def _token_set(text: str) -> set[str]:
    # single characters are skipped: they carry no meaning ("user's" would
    # otherwise contribute a stray "s") and would drag down the overlap score
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def _token_overlap(a: set[str], b: set[str]) -> float:
    """Fraction of the smaller token set found in the other.

    Containment rather than Jaccard on purpose: paraphrases usually differ by
    a handful of filler words, so the shorter memory is nearly a subset of the
    longer one, while Jaccard punishes that length difference.
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def dedupe_memories(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Removes token-overlap duplicates, keeping the first of each cluster.

    Search results arrive ranked by score, so the first occurrence is the
    best-scoring one.
    """
    kept: list[dict[str, Any]] = []
    kept_tokens: list[set[str]] = []
    for item in items:
        tokens = _token_set(str(item.get("memory", "")))
        if any(
            _token_overlap(tokens, existing) >= RETRIEVAL_DEDUPE_SIMILARITY
            for existing in kept_tokens
        ):
            continue
        kept.append(item)
        kept_tokens.append(tokens)
    return kept


def format_memories(
    memories: list[dict[str, Any]], *, with_ids: bool = False,
) -> str:
    """Stored memories as one bullet per line, or an empty string for none.

    Ids are opt-in: the prompt injection stays a clean list of facts, while a
    search result also names each entry so the user can delete one of them
    with /delete_memory afterwards.
    """
    lines: list[str] = []
    for item in memories:
        line = f"- {item['memory']}"
        if with_ids and item.get("id"):
            line += f" (id: {item['id']})"
        lines.append(line)
    return "\n".join(lines)


async def search_user_memories(query: str, user_id: str, model_name: str) -> str:
    """The stored memories about ``user_id`` matching ``query``, as bullets.

    This backs the agent's memory search tool: unlike the prompt injection it
    carries each memory's id, because the point of searching on demand is to
    find something the injection left out - including an entry the user then
    wants gone.
    """
    memory = _get_memory(model_name)
    found = await memory.search(
        query=query, filters={"user_id": user_id}, top_k=SEARCH_FETCH_K,
    )

    results = dedupe_memories(found.get("results", []))[:SEARCH_KEEP_K]
    if not results:
        return "No stored memories matched that search."
    return format_memories(results, with_ids=True)


async def retrieve_relevant_memories(
    messages: list[BaseMessage], model_name: str,
) -> str:
    """From a list of messages, retrieves a list of relevant memories about the last user from mem0
    """
    memory = _get_memory(model_name)
    user_turns: list[HumanMessage] = [
        msg for msg in messages if isinstance(msg, HumanMessage)
    ]

    # get the user id from the last user
    user_id = user_turns[-1].name
    # user_content = [turn.content for turn in user_turns]
    user_content = extract_text(user_turns[-1].content)

    # retrieve the memories from the last user
    relevant_memories = await memory.search(
        query=user_content, filters={"user_id": user_id}, top_k=SEARCH_FETCH_K,
    )

    results = dedupe_memories(relevant_memories.get("results", []))
    return _format_within_budget(results[:SEARCH_KEEP_K])


def _format_within_budget(items: list[dict[str, Any]]) -> str:
    """Bullet list capped at the configured character budget."""
    lines: list[str] = []
    used = 0
    for item in items:
        line = f"- {item['memory']}"
        if used + len(line) > bot_config.memory_context_max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


EXTRACTION_PROMPT = """Here is a message submitted by a user to a chatbot. Extract relevant long-term factual information about the user, which will be made available as context to future chat sessions.

Guidance:
- Disregard information the user provides about other AI assistants such as Syn or other system users.
- Focus on information which is likely to be stable about the user: the mere fact that the user asked a particular question is unlikely to be useful. If in doubt, make the call based on whether the information may be useful context even in unrelated topics of conversation.
- Information to remember may include the user's possessions, preferences, job/hobbies, personal context, aspirations, etc."""


# ---------------------------------------------------------------------------
# processed-message ledger
#
# A tiny SQLite record of which discord messages have already been extracted
# into memories. The reply chain a request is compiled from contains earlier
# turns that were already ingested on previous invocations, and a regenerated
# response repeats its trigger message - without this record both would run
# the same turns through mem0 again, which is a leading source of duplicate
# memories.
# ---------------------------------------------------------------------------

LEDGER_DB_PATH = "./chroma_db/memory_state.db"

# ledger rows older than this are pruned on every maintenance run; a message
# is never re-processed after this long anyway (reply chains die sooner)
LEDGER_RETENTION_DAYS = 30


def _ledger() -> sqlite3.Connection:
    conn = sqlite3.connect(LEDGER_DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS processed_messages (
            message_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            processed_at TEXT NOT NULL
        )""",
    )
    return conn


def _was_processed(message_id: str, content_hash: str) -> bool:
    """Whether this exact message content was already ingested.

    A row for the same message id with a *different* content hash means the
    user edited the message, which counts as new content and is processed
    again (the original extraction staying behind is the lesser evil versus
    silently dropping the edit).
    """
    with _ledger() as conn:
        row = conn.execute(
            "SELECT content_hash FROM processed_messages WHERE message_id = ?",
            (message_id,),
        ).fetchone()
    return row is not None and row[0] == content_hash


def _mark_processed(message_id: str, user_id: str, content_hash: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _ledger() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO processed_messages
               (message_id, user_id, content_hash, processed_at)
               VALUES (?, ?, ?, ?)""",
            (message_id, user_id, content_hash, now),
        )


def _prune_ledger() -> int:
    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=LEDGER_RETENTION_DAYS)
    ).isoformat()
    with _ledger() as conn:
        cursor = conn.execute(
            "DELETE FROM processed_messages WHERE processed_at < ?", (cutoff,),
        )
        return cursor.rowcount


async def add_memories(messages: list[BaseMessage], model_name: str) -> dict:
    """Extract and store memories from the newest user turn of ``messages``.

    Only the last human message is sent to mem0: the reply chain this list
    comes from contains earlier turns that were already extracted from when
    they were the newest turn, and re-extracting them is a leading source of
    duplicate memories. A processed-message ledger additionally guarantees a
    message is only ever ingested once, even across regenerations of the same
    reply chain.
    """
    memory = _get_memory(model_name)

    # only the newest user turn is a candidate for extraction
    user_turns = [msg for msg in messages if isinstance(msg, HumanMessage)]
    if not user_turns:
        return {"results": []}
    turn = user_turns[-1]
    user_id = turn.name

    text = extract_text(turn.content).strip()
    if not text:
        return {"results": []}

    # messages compiled by the context manager carry their discord id; fall
    # back to a content-derived key if one is somehow missing
    message_id = str(turn.id) if turn.id else hashlib.sha256(
        f"{user_id}\n{text}".encode("utf-8"),
    ).hexdigest()
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    if _was_processed(message_id, content_hash):
        inference_logger.info(
            "Skipping memory extraction for already-processed message %s",
            message_id,
        )
        return {"results": [], "skipped": "already_processed"}

    result = await memory.add(
        [{"role": "user", "content": text}],
        user_id=user_id,
        metadata={"source": "auto"},
        prompt=EXTRACTION_PROMPT,
    )

    _mark_processed(message_id, user_id, content_hash)
    return result


def extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return content


# mem0's get_all() defaults to top_k=20 and truncates its answer to the first
# top_k rows the vector store hands back, in insertion order (oldest first).
# Left at the default, /view_memory could only ever show the 20 oldest memories
# - exactly two pages - and everything stored later stayed invisible no matter
# how far you paged. Ask for plenty (mem0 itself uses 10000 for its own
# listings); get_user_memories also sorts newest-first, so if the cap is ever
# reached it is the oldest entries that fall off rather than the newest.
MAX_LISTED_MEMORIES: int = 1_000


def _memory_recency(memory: dict[str, Any]) -> str:
    """Sort key ordering memories most-recently-written first.

    Timestamps are ISO strings (mem0's MemoryItem.created_at/updated_at);
    records carrying neither sort last instead of breaking the listing.
    """
    return str(memory.get("updated_at") or memory.get("created_at") or "")


async def get_user_memories(user_id) -> list[dict[str, Any]]:
    """Every stored memory about ``user_id``, newest first.

    The explicit top_k is load-bearing - see MAX_LISTED_MEMORIES.
    """
    memory = _get_memory(bot_config.default_model_name)

    result = await memory.get_all(
        filters={"user_id": user_id}, top_k=MAX_LISTED_MEMORIES,
    )
    memories: list[dict[str, Any]] = result.get("results", [])
    return sorted(memories, key=_memory_recency, reverse=True)


async def clear_user_memory(user_id: str, persona=None):
    memory = _get_memory(bot_config.default_model_name)

    if persona:
        await memory.delete_all(user_id=user_id, agent_id=persona)
    else:
        await memory.delete_all(user_id=user_id)


async def add_user_memory(
    new_memory: str, user_id: str, persona=None,
) -> dict[str, Any]:
    memory = _get_memory(bot_config.default_model_name)

    if persona:
        return await memory.add(new_memory, user_id=user_id, agent_id=persona)
    return await memory.add(new_memory, user_id=user_id)


async def delete_memory(memory_id: str):
    memory = _get_memory(bot_config.default_model_name)

    await memory.delete(memory_id)


async def get_memory(memory_id: str) -> dict[str, Any] | None:
    memory = _get_memory(bot_config.default_model_name)

    try:
        return await memory.get(memory_id)
    except IndexError:
        return None
