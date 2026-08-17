import os
import warnings
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.tools import ToolContext
from google.genai import types

load_dotenv()
warnings.filterwarnings("ignore")

# Gemini model
MODEL_NAME = "gemini-2.5-flash"

# File where unanswered questions are logged
UNANSWERED_LOG_PATH = "unanswered_questions.txt"


# ============================================================
# BUSINESS KNOWLEDGE BASE
# ============================================================

FAQ_KNOWLEDGE_BASE = """
Business Name: GadgetHub (Online Electronics Store)

Q: How long does shipping take?
A: Standard shipping takes 3-5 business days within the country.
   Express shipping (extra charge) takes 1-2 business days.

Q: What is the return policy?
A: Items can be returned within 14 days of delivery if unused and in
   original packaging. Refunds are processed within 5-7 business days
   after we receive the returned item.

Q: Do products have a warranty?
A: Yes, all electronics come with a 1-year manufacturer warranty
   covering manufacturing defects. Physical damage is not covered.

Q: What payment methods are accepted?
A: We accept credit/debit cards, bank transfer, and cash on delivery
   (COD) for orders within the country.

Q: How can I track my order?
A: After your order ships, you'll receive a tracking link via email
   and SMS. You can also check order status using your order ID.

Q: Do you ship internationally?
A: Currently we only ship within the country. International shipping
   is not yet supported.
"""


# ============================================================
# TOOL 1 — LOG UNANSWERED QUESTIONS
# ============================================================

def log_unanswered_question(
    question: str,
    tool_context: ToolContext
) -> str:
    """Logs questions that are not covered by the knowledge base."""

    with open(UNANSWERED_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(question.strip() + "\n")

    return "Question logged for human support follow-up."


# ============================================================
# TOOL 2 — CHECK ORDER STATUS
# ============================================================

def check_order_status(order_id: str) -> str:
    """Checks the status of a demo order using its order ID."""

    demo_orders = {
        "1001": "Your order has been shipped and is expected to arrive in 2-3 business days.",
        "1002": "Your order is currently being processed.",
        "1003": "Your order has been delivered.",
        "1004": "Your order is out for delivery today.",
    }

    # Allow both 1001 and #1001
    order_id = order_id.strip().replace("#", "")

    if order_id in demo_orders:
        return demo_orders[order_id]

    return "I couldn't find that order ID in our demo order system."


# ============================================================
# AI AGENT
# ============================================================

support_agent = Agent(
    model=MODEL_NAME,
    name="support_agent",

    description=(
        "Customer support assistant for GadgetHub that answers "
        "FAQs, checks demo order status, and escalates unanswered questions."
    ),

    instruction=f"""
You are a friendly customer support assistant for GadgetHub,
an online electronics store.

Your job is to help customers using the available knowledge base
and tools.

GENERAL RULES:
1. Keep answers short, clear, and friendly.
2. Never invent information.
3. Only provide information supported by the knowledge base or tools.
4. If you don't know something, be honest about it.

FAQ QUESTIONS:
Answer FAQ questions using the knowledge base below.

ORDER STATUS QUESTIONS:
1. If the customer asks about an order and provides an order ID,
   use the check_order_status tool.
2. If they don't provide an order ID, politely ask them for it.
3. Never invent an order status.
4. If the order ID doesn't exist in the demo system, tell the customer
   that the order could not be found.

UNANSWERED QUESTIONS:
If a question is not covered by the knowledge base:
1. Politely tell the customer you don't have that information.
2. Tell them you are forwarding the question to the support team.
3. Call the log_unanswered_question tool with their exact question.

=== KNOWLEDGE BASE ===

{FAQ_KNOWLEDGE_BASE}
""",

    generate_content_config=types.GenerateContentConfig(
        temperature=0.2
    ),

    tools=[
        log_unanswered_question,
        check_order_status,
    ],
)


# ============================================================
# ROOT AGENT
# ============================================================

root_agent = support_agent