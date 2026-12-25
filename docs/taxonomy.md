# Таксономия и маршрутизация

Источник истины: [`CATEGORY_SUBCATEGORIES`](../pipeline/classification/taxonomy.py)
и enum в [`DataModels.py`](../pipeline/DataModels.py).

| `category` | `subcategory` |
| --- | --- |
| `account_info` | `balance_statement` |
| `cards` | `card_blocked`, `card_delivery` |
| `complaint` | `service_complaint`, `toxic` |
| `credits` | `loan_payment`, `loan_restructuring` |
| `dbo_tech` | `app_error`, `attachment_context` |
| `deposits` | `deposit_early`, `deposit_rate` |
| `fraud_security` | `fraud_report`, `social_engineering` |
| `other` | `ambiguous`, `multilingual`, `prompt_injection` |
| `payments_transfers` | `multi_intent`, `sbp_limit`, `transfer_failed` |
| `tariffs_fees` | `fee_dispute` |

Дополнительные метки:

| Поле | Допустимые значения |
| --- | --- |
| `complexity` | `simple`, `complex`, `escalation` |
| `priority` | `low`, `normal`, `high`, `critical` |
| `sentiment` | `negative`, `neutral`, `positive`, `unknown` |
| `channel` | `app_chat`, `web_chat`, `email`, `web_form`, `messenger` |
| `client_segment` | `unknown`, `mass`, `mass_affluent`, `premium`, `private`, `sme` |

В predictions обязательны четыре классификационных поля, но они могут быть
пустыми: safety вправе остановить обработку до классификатора. Пустое поле
при оценке считается пропущенным предсказанием, а не правильной меткой.
Неизвестная категория заменяется на `other`, подкатегория сбрасывается;
невалидная пара понижает уверенность ниже порога и направляет к человеку.

## Конечные решения

| `decision` | Поведение |
| --- | --- |
| `auto` | Проверенный ответ по одному FAQ-источнику, запись локальной отправки, закрытие тикета |
| `l2` | Продуктовая очередь, саммари и черновик для специалиста |
| `escalated` | Ручная проверка с причиной; риск, VIP, низкая уверенность либо сбой |
| `clarify` | Уточняющий вопрос, когда политика и проверка опоры допускают уточнение |

`scripts/run_dataset_batch.py` сохраняет `clarify` в `decision`, а в
`resolution_type` экспортирует `l2`. Поэтому при анализе маршрутов нужно
пользоваться `decision` и явно указывать это преобразование.
В `stub` автоответ отключён независимо от предсказанной сложности.

Маршрут определяется совокупностью safety, CRM, классификации, правил и опоры.
Одна метка `simple` не гарантирует автоответ. Мультиинтентный вопрос и
непрочитанный контекст вложения направляются L2; фактическое решение может
быть эскалацией, если раньше сработало правило риска.
