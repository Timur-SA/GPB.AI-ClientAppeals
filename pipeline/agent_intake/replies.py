from pipeline.agent_intake.schemas import ReplySource
from pipeline.DataModels import AgentState, ResolutionType, TraceStatus
from pipeline.knowledge_documents import DOCUMENT_NAMES
from pipeline.retrieval.verified_faq import reviewed_excerpt


def _failed_to_escalation(state: AgentState) -> bool:
    return state.decision == ResolutionType.ESCALATED and any(
        event.status is TraceStatus.ERROR for event in state.trace
    )


def reply_sources(state: AgentState) -> list[ReplySource]:
    if not (
        state.decision == ResolutionType.AUTO
        and state.reply_verified
        and state.reply_sent
        and state.ticket_status == "auto-resolved"
    ):
        return []
    return [
        ReplySource(
            chunk_id=hit.chunk.chunk_id,
            document_name=DOCUMENT_NAMES.get(
                hit.chunk.chunk_id.split("-v", 1)[0], hit.chunk.product
            ),
            section=hit.chunk.section,
            version=hit.chunk.version,
            effective_date=hit.chunk.date,
            source_url=hit.chunk.source_url,
            excerpt=reviewed_excerpt(hit.chunk) or "",
        )
        for hit in state.retrieved_chunks
    ]


AUTO_REPLIES = {
    "account_info": "Выписки и реквизиты доступны в приложении в разделе нужного счёта.",
    "cards": "Информацию по карте можно посмотреть в приложении в разделе «Карты».",
    "credits": "Информация по кредиту и график платежей доступны в разделе «Кредиты».",
    "payments_transfers": "Статус платежа или перевода можно посмотреть в истории операций.",
    "tariffs_fees": "Условия и комиссии указаны в тарифах выбранного продукта в приложении.",
    "deposits": "Условия и сроки по вкладу доступны в разделе «Вклады».",
    "dbo_tech": "Проверьте настройки приложения. Если вопрос останется, уточните, на каком шаге возникла проблема.",
}


def _multi_intent_reply(state: AgentState) -> str:
    answers: list[str] = []
    for intent in state.intents:
        if (
            state.reply_sent
            and intent.decision == ResolutionType.AUTO
            and intent.answer is not None
        ):
            answers.append(intent.answer.text)
        elif intent.decision == ResolutionType.CLARIFY:
            answers.append(intent.clarification or "Уточните, пожалуйста, подробности обращения.")
    escalated = any(intent.decision == ResolutionType.ESCALATED for intent in state.intents)
    pending = any(intent.decision == ResolutionType.L2 for intent in state.intents)
    if escalated:
        note = "Вопросы, требующие проверки специалистом, переданы специалисту."
    elif pending:
        note = "Вопросы, требующие дополнительной проверки, переданы специалисту."
    else:
        note = ""
    if (
        not state.reply_sent
        and state.decision in {ResolutionType.L2, ResolutionType.ESCALATED}
        and not note
    ):
        return "Обращение принято и передано специалисту для проверки."
    if answers:
        return "\n\n".join([*answers, note] if note else answers)
    if note:
        return note
    if state.clarification:
        return state.clarification
    return "Обращение принято и передано специалисту для проверки."


def client_reply(state: AgentState) -> str:
    if state.intents:
        if _failed_to_escalation(state):
            return "Обращение принято и передано специалисту для проверки."
        return _multi_intent_reply(state)
    if state.decision == ResolutionType.AUTO and state.ticket_status == "queued":
        return "Обращение принято. Готовим ответ, он появится в течение пары минут."
    if state.decision == ResolutionType.AUTO and state.classification is not None:
        if state.answer is not None:
            return state.answer.text
        if state.grounding == "supported" and state.evidence_excerpt:
            # Return the admitted excerpt verbatim, preserving numbers, conditions and tables.
            return state.evidence_excerpt
        return AUTO_REPLIES.get(
            state.classification.category,
            "Обращение принято. Уточните, пожалуйста, о каком продукте или услуге идёт речь.",
        )
    if state.decision == ResolutionType.CLARIFY:
        return state.clarification or "Уточните, пожалуйста, подробности обращения."
    if state.decision == ResolutionType.L2:
        return "Обращение принято и направлено в профильную команду."
    return "Обращение принято и передано специалисту для проверки."
