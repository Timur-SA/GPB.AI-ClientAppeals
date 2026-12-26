import re
from unicodedata import normalize

from pipeline.agent_intake.safety import URL_PATTERN
from pipeline.agent_intake.tools import REDACTION_PATTERN, TAG_PATTERN

# Public traces retain common banking words only. Free-form text and numbers
# can contain identifiers which the intake redactor cannot reliably recognize.
_PUBLIC_VOCABULARY = """
    а без в во где для до за из или и как какая какой какие когда мне мой моя мы на
    не нет но о об от по под при с со у что это я вы подскажите пожалуйста хочу нужно
    можно почему куда сколько могу через есть будет был нету взять получить проверить
    счёт счёта счёту счет счета карте карту карта карт картой карточка карточку
    выписку выписка выписки реквизиты баланс остаток лимит лимиты комиссии комиссия
    вклад вклада вкладу депозит депозита накопительный накопительному накопительного
    процент проценты ставка ставки кредит кредита кредиту займ ипотека погасить
    погашение досрочно досрочное закрыть закрытие открыть пополнить пополнение
    перевод перевода переводу переводы перевёл перевел отправил отправила дошёл дошел
    пришёл пришел зачислился списалось списали платёж платеж платежа оплата оплатил
    операции операция операцию транзакция статус сумма сумму деньги средства рублей
    руб рубля ₽ rub комиссия ошибочный отменить вернуть возврат списание дважды
    украли потерял потеряла мошенники заблокировать блокировка код пароль телефон
    почта адрес номер серия паспорт владелец получатель приложение приложении ошибка
    войти вход уведомления подключить отключить правила условия тариф обслуживание
    клиент специалист оператор человеку оператору документ документы чек вложение
    к вчера сегодня завтра срок сроку дней доступ просрочка
"""
_PUBLIC_WORDS = frozenset(_PUBLIC_VOCABULARY.split())
_TOKEN = re.compile(r"\[СКРЫТО\]|[^\W_]+(?:[-_][^\W_]+)*|[.!?,\n₽]|[^\s]")
_HIDDEN = "[СКРЫТО]"


def anonymized_trace_text(text_model: str, *, extra_words: frozenset[str] = frozenset()) -> str:
    text = normalize("NFKC", text_model)
    text = URL_PATTERN.sub(_HIDDEN, text)
    text = REDACTION_PATTERN.sub(_HIDDEN, text)
    text = TAG_PATTERN.sub(_HIDDEN, text)
    parts: list[str] = []
    for token in _TOKEN.findall(text):
        word = token.casefold()
        if word in _PUBLIC_WORDS or word in extra_words or token in {".", "!", "?", ",", "\n"}:
            parts.append(word)
        elif not parts or parts[-1] != _HIDDEN:
            parts.append(_HIDDEN)
    return " ".join(parts).replace(" \n ", "\n")
