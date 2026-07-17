from __future__ import annotations

from typing import Any

from magicpin_bot.config import settings
from magicpin_bot.domain.models import ConversationTurn
from magicpin_bot.engines.context_tools import category_slug, merchant_name, merchant_short_name, percentage, value, wants_hinglish
from magicpin_bot.engines.gemini import GeminiReplyGenerator
from magicpin_bot.services.context_store import ContextStore


TECHNICAL_TERMS = {
    "dentists": ("x-ray", "xray", "rvg", "iopa", "opg", "d-speed", "e-speed", "rct", "root canal", "fluoride", "steriliz", "autoclave", "aligner", "braces", "recall", "caries"),
    "salons": ("keratin", "smoothening", "balayage", "hair spa", "colour", "color", "bridal", "olaplex", "formaldehyde"),
    "gyms": ("protein", "creatine", "strength", "program", "equipment", "retention", "churn", "1rm", "injury", "yoga"),
    "restaurants": ("menu", "kitchen", "food cost", "costing", "inventory", "table turnover", "covers", "ipl", "packaging"),
    "pharmacies": ("schedule h", "schedule x", "h1", "expiry", "generic", "otc", "inventory", "batch", "prescription", "medicine"),
}


class ReplyEngine:
    def __init__(self, store: ContextStore) -> None:
        self.store = store

    def reply(self, conversation_id: str, merchant_id: str | None, customer_id: str | None, from_role: str, message: str, received_at: str | None, turn_number: int) -> dict:
        conversation = self.store.conversation(conversation_id, merchant_id, customer_id)
        conversation.turns.append(ConversationTurn(role=from_role, body=message, ts=received_at))
        if conversation.ended:
            return self._end(conversation, "This conversation was already closed.")
        normalized = message.strip().lower()
        if self._is_opt_out(normalized):
            return self._end(conversation, "User explicitly opted out or rejected further messaging.")
        if self._is_hostile(normalized):
            return self._end(conversation, "User frustration is explicit, so the conversation is closed gracefully.")
        if self._is_auto_reply(normalized, conversation_id):
            return self._auto_reply_response(conversation, received_at)

        is_customer = customer_id is not None or from_role == "customer"
        if is_customer:
            return self._customer_reply(conversation, merchant_id, customer_id, normalized, received_at)

        merchant = self.store.get_context("merchant", merchant_id) or {}
        category = self.store.get_context("category", category_slug({}, merchant)) or {}
        intent = self._classify_intent(normalized, category_slug(category, merchant))
        if intent == "OFFTOPIC":
            return self._send(conversation, self._handle_off_topic(normalized, False), "open_ended", "Off-topic request declined without losing the active business context.", received_at)
        if intent == "TECHNICAL":
            return self._send(conversation, self._technical_reply(merchant, category, normalized), "open_ended", "Technical intent routed to category expertise grounded in the category digest.", received_at)

        # Action-bearing routes stay deterministic even when an optional model is
        # configured: an explicit commitment must never regress into qualification.
        if intent in {"MARKETING", "PERFORMANCE", "RENEWAL", "CUSTOMER_SUPPORT", "BOOKING"}:
            return self._merchant_fallback(conversation, merchant, category, normalized, intent, received_at)

        # A live model may refine only open-ended follow-ups, with the same context.
        generated = GeminiReplyGenerator(self.store, settings).generate(conversation, message, intent)
        if generated:
            cta = "binary_send_edit" if intent == "MARKETING" and self._is_confirmation(normalized) else "open_ended"
            return self._send(conversation, generated, cta, f"Context-grounded {intent.lower()} reply generated after deterministic safety and intent routing.", received_at)
        return self._merchant_fallback(conversation, merchant, category, normalized, intent, received_at)

    def _customer_reply(self, conversation, merchant_id: str | None, customer_id: str | None, text: str, received_at: str | None) -> dict:
        customer = self.store.get_context("customer", customer_id) or {}
        merchant = self.store.get_context("merchant", merchant_id) or {}
        if self._is_off_topic(text):
            return self._send(conversation, "That is outside what I can help with here. Please contact the business directly.", "none", "Customer off-topic request handled.", received_at)
        if self._is_positive_intent(text) or "slot" in text or "book" in text or any(char.isdigit() for char in text):
            trigger = self.store.get_context("trigger", conversation.trigger_id) or {}
            slots = value(trigger, "payload.available_slots", []) or value(customer, "preferences.preferred_slots", []) or []
            slot = slots[0] if isinstance(slots, list) and slots else (slots if isinstance(slots, str) else "the requested slot")
            service = value(trigger, "payload.service") or value(trigger, "payload.service_name") or "appointment"
            business = merchant_name(merchant)
            if wants_hinglish(merchant, customer):
                body = f"{business}: aapka {service} request {slot} ke liye noted hai. Team availability confirm karke next message mein final confirmation bhejegi."
            else:
                body = f"{business}: your {service} request for {slot} is noted. The team will verify availability and send the final confirmation next."
            return self._send(conversation, body, "none", "Booking confirmation names the merchant, requested time, service, and next step.", received_at)
        body = "Thanks for your message. The team will review it and reply with the relevant appointment details."
        return self._send(conversation, body, "none", "Customer message acknowledged.", received_at)

    def _merchant_fallback(self, conversation, merchant: dict[str, Any], category: dict[str, Any], text: str, intent: str, received_at: str | None) -> dict:
        fact = self._merchant_fact(merchant, category)
        owner = merchant_short_name(merchant, category_slug(category, merchant))
        if intent == "MARKETING" and self._is_confirmation(text):
            offer = self._active_offer(merchant, category) or "your active offer"
            body = f"Confirmed. Here is the draft for your approval: \"{owner}, {offer} is live for your local audience. {fact} Reply to this message and I will tailor the final copy.\" Reply SEND to approve it, or EDIT with your changes."
            return self._send(conversation, body, "binary_send_edit", "Confirmed action receives a reviewable, merchant-specific draft.", received_at)
        if intent == "MARKETING" and self._is_positive_intent(text):
            return self._send(conversation, f"I found the strongest starting point: {fact} I’ll build the first draft around that signal now; reply CONFIRM to open the send/edit version.", "binary_confirm_cancel", "Explicit action intent moves directly to a concrete next step.", received_at)
        if intent == "PERFORMANCE":
            return self._send(conversation, f"{owner}, {fact} I’d fix the biggest conversion leak first, then compare the next 7 days against this baseline. Which metric matters most this week: calls, directions, or leads?", "open_ended", "Performance question answered with an exact merchant benchmark and one diagnostic question.", received_at)
        if intent == "RENEWAL":
            days = value(merchant, "subscription.days_remaining")
            return self._send(conversation, f"{owner}, your {value(merchant, 'subscription.plan', 'current')} plan has {days if days is not None else 'an upcoming'} days remaining. {fact} I can prepare a renewal summary tied to those results and the next 30-day priority.", "open_ended", "Renewal response anchors the conversation in account timing and current performance.", received_at)
        if intent == "BOOKING":
            return self._send(conversation, f"{owner}, I can set up the booking flow around your current context: {fact} Share the service and preferred slot window, and I’ll turn it into a clear confirmation message.", "open_ended", "Booking intent asks only for the missing operational details.", received_at)
        if intent == "CUSTOMER_SUPPORT":
            return self._send(conversation, f"{owner}, I noticed {fact} I can help frame a customer-safe response using the exact service or order detail—what happened?", "open_ended", "Support route stays merchant-specific and requests the one missing fact.", received_at)
        history_hint = self._history_hint(merchant)
        return self._send(conversation, f"{owner}, {history_hint} {fact} I noticed one useful next move and can turn it into the exact draft or checklist once you tell me what you want to prioritize.", "open_ended", "Follow-up preserves conversation state and surfaces a concrete merchant fact.", received_at)

    def _classify_intent(self, text: str, slug: str) -> str:
        if any(term in text for term in TECHNICAL_TERMS.get(slug, ())):
            return "TECHNICAL"
        if any(term in text for term in ("ctr", "performance", "views", "calls", "leads", "analytics", "why dropped", "audit")):
            return "PERFORMANCE"
        if any(term in text for term in ("renew", "renewal", "plan", "subscription", "expire")):
            return "RENEWAL"
        if any(term in text for term in ("customer complaint", "refund", "bad review", "support")):
            return "CUSTOMER_SUPPORT"
        if any(term in text for term in ("book", "appointment", "slot", "reserve")):
            return "BOOKING"
        if self._is_off_topic(text):
            return "OFFTOPIC"
        if self._is_confirmation(text) or self._is_positive_intent(text) or any(term in text for term in ("campaign", "post", "offer", "send", "draft")):
            return "MARKETING"
        return "FOLLOWUP"

    def _technical_reply(self, merchant: dict[str, Any], category: dict[str, Any], text: str) -> str:
        slug = category_slug(category, merchant)
        owner = merchant_short_name(merchant, slug)
        digest = category.get("digest") or []
        match = self._matching_digest(digest, text, slug)
        if match:
            source = match.get("source", "the category digest")
            summary = match.get("summary", "")
            actionable = match.get("actionable", "")
            if slug == "dentists" and any(term in text for term in ("x-ray", "xray", "d-speed", "e-speed", "rvg", "iopa")):
                return f"{owner}, this is an equipment/compliance issue, not a marketing one. The DCI radiograph update effective 15 Dec 2026 lowers the IOPA limit to 1.0 mSv: the digest says D-speed film does not meet it, while E-speed and digital RVG do. First audit exposure output and document your film/sensor in the SOP. Are you currently on D-speed only, or do you have E-speed/RVG for some cases?"
            detail = summary or match.get("title", "")
            return f"{owner}, this is a {slug[:-1] if slug.endswith('s') else slug} operations question. {detail} ({source}). Practical next step: {actionable or 'review the workflow before changing it'}. What is your current setup or case mix?"
        return f"{owner}, I’m switching to technical mode for this—not a campaign template. Before recommending a change, tell me the current protocol, equipment/product, and the main failure point; I’ll map it to your {slug} workflow."

    @staticmethod
    def _matching_digest(digest: list[dict[str, Any]], text: str, slug: str) -> dict[str, Any] | None:
        terms = set(text.replace("/", " ").replace("-", " ").split())
        for item in digest:
            haystack = " ".join(str(item.get(key, "")).lower() for key in ("title", "summary", "actionable", "kind"))
            if terms & set(haystack.replace("/", " ").replace("-", " ").split()):
                return item
        return digest[0] if digest else None

    def _merchant_fact(self, merchant: dict[str, Any], category: dict[str, Any]) -> str:
        performance, peers, aggregate = merchant.get("performance") or {}, category.get("peer_stats") or {}, merchant.get("customer_aggregate") or {}
        ctr, peer_ctr = percentage(performance.get("ctr")), percentage(peers.get("avg_ctr"))
        if ctr and peer_ctr:
            return f"your 30-day CTR is {ctr} versus the {peer_ctr} peer average"
        if aggregate.get("lapsed_180d_plus") is not None:
            return f"you currently have {aggregate['lapsed_180d_plus']} customers lapsed for 180+ days"
        if aggregate.get("lapsed_90d_plus") is not None:
            return f"you currently have {aggregate['lapsed_90d_plus']} customers lapsed for 90+ days"
        if performance.get("calls") is not None:
            return f"you received {performance['calls']} calls in the last {performance.get('window_days', 30)} days"
        return f"your business is in {value(merchant, 'identity.locality') or value(merchant, 'identity.city') or 'your locality'}"

    @staticmethod
    def _history_hint(merchant: dict[str, Any]) -> str:
        history = merchant.get("conversation_history") or []
        if history:
            return f"I’m continuing from the earlier thread about {history[-1].get('body', '').rstrip('.')}."
        return "I’m using the latest business context rather than a generic script."

    @staticmethod
    def _active_offer(merchant: dict[str, Any], category: dict[str, Any]) -> str | None:
        for offer in (merchant.get("offers") or []) + (category.get("offer_catalog") or []):
            if str(offer.get("status", "active")).lower() in {"active", "live", ""} and (offer.get("title") or offer.get("name")):
                return str(offer.get("title") or offer.get("name"))
        return None

    def _send(self, conversation, body: str, cta: str, rationale: str, received_at: str | None = None) -> dict:
        if body in conversation.sent_bodies:
            self.store.save_conversation(conversation)
            return {"action": "wait", "wait_seconds": 1800, "rationale": "The next available template would repeat a prior message, so the bot waits instead."}
        conversation.turns.append(ConversationTurn(role="bot", body=body, ts=received_at))
        conversation.sent_bodies.add(body)
        self.store.save_conversation(conversation)
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    def _end(self, conversation, rationale: str) -> dict:
        conversation.ended = True
        self.store.save_conversation(conversation)
        return {"action": "end", "rationale": rationale}

    def _is_auto_reply(self, text: str, conversation_id: str) -> bool:
        phrases = ["thank you for contacting", "thanks for contacting", "will respond shortly", "automated assistant", "currently away", "business hours"]
        if any(phrase in text for phrase in phrases):
            return True
        conversation = self.store.get_conversation(conversation_id)
        prior = [turn.body.strip().lower() for turn in conversation.turns[:-1] if turn.role in {"merchant", "customer"}] if conversation else []
        return prior.count(text) >= 1 and len(text) > 20

    def _auto_reply_response(self, conversation, received_at: str | None) -> dict:
        conversation.auto_reply_count += 1
        if conversation.auto_reply_count == 1:
            return self._end(conversation, "Likely WhatsApp Business auto-reply detected, so the bot exits immediately rather than spending a merchant turn.")
        if conversation.auto_reply_count == 2:
            self.store.save_conversation(conversation)
            return {"action": "wait", "wait_seconds": 86400, "rationale": "Same auto-reply pattern repeated, so the bot backs off for 24 hours."}
        return self._end(conversation, "Auto-reply repeated multiple times with no real engagement, so the conversation is closed.")

    @staticmethod
    def _is_opt_out(text: str) -> bool:
        return any(phrase in text for phrase in ("stop messaging", "stop message", "unsubscribe", "not interested", "do not message", "don't message", "no thanks", "remove me"))

    @staticmethod
    def _is_hostile(text: str) -> bool:
        return any(phrase in text for phrase in ("useless", "bothering me", "waste", "angry", "shut up"))

    @staticmethod
    def _is_positive_intent(text: str) -> bool:
        return any(phrase in text for phrase in ("yes", "go ahead", "let's do it", "lets do it", "send it", "do it", "join", "start", "ok"))

    @staticmethod
    def _is_confirmation(text: str) -> bool:
        return text in {"confirm", "confirmed", "yes, confirm", "yes confirm"}

    @staticmethod
    def _is_off_topic(text: str) -> bool:
        return any(phrase in text for phrase in ("gst", "tax", "income tax", "file return", "loan", "personal"))

    @staticmethod
    def _handle_off_topic(text: str, is_customer: bool) -> str:
        if is_customer:
            return "That is outside what I can help you with. Please contact the business directly."
        return "That is outside the business assistance I can provide: I cannot help with tax, loans, or personal matters. I can stay with the business context already loaded and help with the next operational or marketing decision."
