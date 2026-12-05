"""SAAKSHI as an ADK agent (Google Agent Development Kit).

One agent definition: the verification voice agent that phones the consumer. The same prompt and the
same tools as before, now declared the ADK way, so it can run live on Gemini (app/adk_live.py)
and be packaged for Agent Engine and Gemini Enterprise.

Guardrail, unchanged: no tool here can close, reopen or dispatch. Tools only read the ticket and
record what the consumer said; a supervisor decides in app/commit.py. backend/tests checks the tool
list, so adding one is a deliberate change.

Each tool runs inside the live call it belongs to. The call registers itself in CALLS under its id,
and the ADK session state carries that id, so evidence, audit entries and console events behave
exactly as on the direct Live path.
"""
import contextlib

from google.adk.agents import LlmAgent
from google.adk.models import Gemini
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools import FunctionTool, ToolContext
from google.genai import types

from . import config, discom, live_config, prompt

CALLS: dict = {}  # call id -> LiveCall running it


async def _run(tool_context: ToolContext, name: str, args: dict) -> dict:
    call = CALLS.get(tool_context.state.get("call_id"))
    if call is None:
        return {"error": "this call has ended"}
    return await call.run_tool(name, args)


async def get_ticket(tool_context: ToolContext) -> dict:
    """Read the complaint being verified: type, section, address hint, what the field officer reported."""
    return await _run(tool_context, "get_ticket", {})


async def get_checklist(tool_context: ToolContext) -> dict:
    """Get the completion checklist for this complaint. Ask the consumer one question per item."""
    return await _run(tool_context, "get_checklist", {})


async def record_evidence(item_key: str, outcome: str, consumer_said: str, summary_en: str,
                          tool_context: ToolContext) -> dict:
    """Record the consumer's answer for one checklist item. Invoke after each answer, once per item, with the consumer's own words.

    Args:
      item_key: Checklist item key.
      outcome: One of confirmed, disputed, unclear. Confirmed only when the consumer clearly says it works.
      consumer_said: The consumer's own words about this item, copied from what they said, in their language.
      summary_en: One-line English summary for the supervisor.
    """
    return await _run(tool_context, "record_evidence", {"item_key": item_key, "outcome": outcome,
                                                        "consumer_said": consumer_said, "summary_en": summary_en})


async def propose_followup(item_key: str, description: str, tool_context: ToolContext,
                           location_hint: str = "") -> dict:
    """Draft follow-up work for a disputed item. The supervisor decides whether it happens.

    Args:
      item_key: Checklist item key.
      description: What still needs to be done, in English.
      location_hint: Location as the consumer described it, e.g. pole next to the temple.
    """
    return await _run(tool_context, "propose_followup", {"item_key": item_key, "description": description,
                                                         "location_hint": location_hint})


async def record_correction(field: str, new_value: str, tool_context: ToolContext, old_value: str = "") -> dict:
    """Record that the consumer corrected a detail (location, name, what was done).

    Args:
      field: What was corrected, e.g. fault location.
      new_value: The corrected value.
      old_value: The value on the ticket, if known.
    """
    return await _run(tool_context, "record_correction", {"field": field, "new_value": new_value,
                                                          "old_value": old_value})


async def request_human(reason: str, urgent: bool, tool_context: ToolContext, language: str = "") -> dict:
    """Ask staff to call the consumer back (there is no live transfer; never say you are connecting them). Invoke only when the consumer asks for a person or officer, or reports danger (fallen or sparking wire, shock, fire). Never at the start of the call or because an answer is unclear.

    Args:
      reason: Why, in English.
      urgent: True only for danger.
      language: The consumer's language code.
    """
    return await _run(tool_context, "request_human", {"reason": reason, "urgent": urgent, "language": language})


async def lookup_help(need: str, tool_context: ToolContext) -> dict:
    """Look up what you may tell the consumer, from the board's documents. Invoke only when the consumer asks for a phone number or whom to contact, reports danger (fallen or sparking wire, shock), or asks about power cuts. Say numbers only from this result.

    Args:
      need: contact (helpline and their section office numbers), safety (steps after a fallen wire, sparking or
        shock, plus the emergency number), or outage (planned shutdown in their area).
    """
    return await _run(tool_context, "lookup_help", {"need": need})


async def record_callback_time(when_en: str, tool_context: ToolContext, consumer_said: str = "") -> dict:
    """Record when to call back. Invoke only when someone other than the consumer answered, or the consumer cannot talk now; do not ask the checklist then.

    Args:
      when_en: When, in English, e.g. after 6 pm today.
      consumer_said: Their own words.
    """
    return await _run(tool_context, "record_callback_time", {"when_en": when_en, "consumer_said": consumer_said})


async def end_call(reason: str, tool_context: ToolContext) -> dict:
    """End the call. Invoke only when the consumer says they have no more questions or says goodbye, after
    submit_for_review; then say a short goodbye.

    Args:
      reason: Why, in English, e.g. no more questions.
    """
    return await _run(tool_context, "end_call", {"reason": reason})


async def submit_for_review(summary_en: str, language_used: str, tool_context: ToolContext) -> dict:
    """End the check. Invoke as soon as every item is answered (or they cannot go on); then say what the reply tells you.

    Args:
      summary_en: Two-line English summary of the call.
      language_used: Main language of the conversation, e.g. ta, te, hi, en.
    """
    return await _run(tool_context, "submit_for_review", {"summary_en": summary_en, "language_used": language_used})


FUNCTIONS = [get_ticket, get_checklist, record_evidence, propose_followup, record_correction, request_human,
             lookup_help, record_callback_time, submit_for_review, end_call]


def _tool(fn) -> FunctionTool:
    """Record tools only save what was said, so Gemini need not wait on them: declared NON_BLOCKING,
    and their result is taken in when the agent is idle (WHEN_IDLE), not as a new turn. Measured on
    Vertex: first audio after the tool call about 0.2 s sooner. Read tools stay blocking, because
    the agent needs their answer before it speaks."""
    t = FunctionTool(fn)
    if fn.__name__ in config.LIVE_NONBLOCKING_TOOLS:
        t.response_scheduling = types.FunctionResponseScheduling.WHEN_IDLE
        t.behavior = types.Behavior.NON_BLOCKING
    return t


TOOLS = [_tool(f) for f in FUNCTIONS]


def _instruction(ctx: ReadonlyContext) -> str:
    # The prompt depends on the ticket, so it is built per call from the session state.
    return prompt.system_instruction(ctx.state["ticket"], ctx.state["checklist"])


class LiveGemini(Gemini):
    """Gemini with our Live tuning. ADK does not pass a thinking setting to live sessions, so it is
    set here on the connect config, just before the session opens."""

    @contextlib.asynccontextmanager
    async def connect(self, llm_request):
        think = live_config.thinking()
        if think and llm_request.live_connect_config.thinking_config is None:
            llm_request.live_connect_config.thinking_config = think
        async with super().connect(llm_request) as conn:
            yield conn


def build_agent(model=None) -> LlmAgent:
    return LlmAgent(
        name="saakshi",
        description=f"Phones a {discom.get()['short_name']} consumer before a complaint closes, checks each checklist item in their "
                    "language and records evidence for a supervisor. Cannot close or reopen tickets.",
        model=model or LiveGemini(model=config.LIVE_MODEL),
        instruction=_instruction,
        tools=TOOLS,
    )
