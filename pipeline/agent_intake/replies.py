from pipeline.agent_intake.schemas import ReplySource
from pipeline.DataModels import AgentState, ResolutionType

DOCUMENT_NAMES = {
    "faq": "Часто задаваемые вопросы (FAQ)",
    "cards": "Тарифы по картам",
    "deposits": "Вклады и накопительные счета",
    "credits": "Кредиты",
    "loans": "Кредиты",
    "transfers": "Переводы и платежи",
    "dbo": "Дистанционное банковское обслуживание",
    "claims": "Регламент обращений и претензий",
}


def reply_sources(state: AgentState) -> list[ReplySource]:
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
            excerpt=hit.chunk.text,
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


def client_reply(state: AgentState) -> str:
    if state.decision == ResolutionType.AUTO and state.classification is not None:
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
