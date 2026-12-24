"""Browser charts for the recorded S4-05 benchmark."""

import json
from datetime import datetime
from pathlib import Path

import altair as alt
import streamlit as st

REPORT = Path(__file__).resolve().parents[1] / 'docs' / 'sprint4-metrics.json'
SLICES = {
    'unseen': 'Группы вне обучения',
    'test': 'Grouped test',
    'validation': 'Grouped val',
    'unique': 'Все уникальные группы',
}
TARGETS = {
    'category': 'Категория', 'subcategory': 'Подкатегория',
    'complexity': 'Сложность', 'priority': 'Приоритет',
}
ROUTES = {'auto': 'Автоответ', 'l2': 'Специалист L2', 'escalated': 'Оператор (HITL)', 'clarify': 'Уточнение'}
SERIES = {'baseline': 'Baseline', 'candidate': 'Кандидат'}


def style_chart(chart):
    return chart.properties(padding={'top': 12, 'right': 14, 'bottom': 12, 'left': 14}).configure(
        background='#cce5f5', font='GPBText',
    ).configure_view(stroke=None).configure_axis(
        labelColor='#31536e', labelFontSize=14, labelPadding=8, titleColor='#2355d7',
        titleFontSize=14, titlePadding=10, gridColor='#accee8', domain=False, ticks=False,
    ).configure_legend(
        labelFontSize=14, labelColor='#31536e', symbolSize=130, offset=12,
    )


def quality_chart(targets):
    rows = [
        {'target': label, 'series': series, 'f1': targets[target][f'{key}_macro_f1']}
        for target, label in TARGETS.items()
        for key, series in SERIES.items()
    ]
    order = list(SERIES.values())
    chart = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X('f1:Q', title='Macro-F1', scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(values=[0, .2, .4, .6, .8, 1])),
        y=alt.Y('target:N', sort=list(TARGETS.values()), title=None, axis=alt.Axis(labelOverlap=False)),
        yOffset=alt.YOffset('series:N', sort=order),
        tooltip=[alt.Tooltip('target:N', title='Метка'), alt.Tooltip('series:N', title='Версия'),
                 alt.Tooltip('f1:Q', title='Macro-F1', format='.4f')],
    )
    bars = chart.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color('series:N', title=None, legend=alt.Legend(orient='bottom'),
                        scale=alt.Scale(domain=order, range=['#527798', '#2355d7'])),
    )
    labels = chart.mark_text(align='right', dx=-6, color='white', fontSize=13, fontWeight=600).encode(
        text=alt.Text('f1:Q', format='.2f'),
    )
    return style_chart(bars + labels)


def cost_chart(routes):
    rows = []
    for key, label in ROUTES.items():
        route = routes[key]
        cost = route['trace_cost_per_request_rub']
        count = f'{route["trace_cost_coverage"]:,}'.replace(',', ' ')
        amount = 'Нет данных' if cost is None else f'{cost:.2f} ₽'.replace('.', ',')
        rows.append({'route': label, 'metric': 'Обращений', 'value': count, 'cost': None})
        rows.append({'route': label, 'metric': 'За обращение', 'value': amount, 'cost': cost})

    chart = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X('metric:N', sort=['Обращений', 'За обращение'], title=None,
                axis=alt.Axis(orient='top', labelAngle=0, labelOverlap=False, labelFontSize=13,
                              labelExpr="width < 170 ? (datum.label === 'Обращений' ? 'Всего' : 'Цена') : datum.label"),
                scale=alt.Scale(paddingInner=.06, paddingOuter=0)),
        y=alt.Y('route:N', sort=list(ROUTES.values()), title=None,
                axis=alt.Axis(labelOverlap=False), scale=alt.Scale(paddingInner=.1)),
        tooltip=[alt.Tooltip('route:N', title='Маршрут'), alt.Tooltip('metric:N', title='Показатель'),
                 alt.Tooltip('value:N', title='Значение')],
    )
    cells = chart.mark_rect(cornerRadius=8).encode(
        color=alt.condition('isValid(datum.cost)', alt.value('#b3d8f6'), alt.value('#deeffb')),
    )
    labels = chart.mark_text(fontSize=alt.ExprRef(expr='width < 170 ? 12 : 16'), fontWeight=600).encode(
        text='value:N', color=alt.condition('isValid(datum.cost)', alt.value('#1645a9'), alt.value('#31536e')),
    )
    return style_chart(cells + labels)


def render():
    try:
        report = json.loads(REPORT.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        st.warning('Файл замера S4-05 недоступен. Отправка обращений доступна через API.')
        return

    measurement = report['measurement']
    measured_at = datetime.fromisoformat(measurement['utc']).strftime('%d.%m.%Y %H:%M')
    selection, sample_info = st.columns(2, gap='medium', vertical_alignment='center')
    with selection:
        selected = st.selectbox('Выборка', list(SLICES), format_func=SLICES.get, key='sprint4_quality_slice')
    sample = report['quality'][selected]
    with sample_info:
        st.caption(f'Замер S4-05 · {measured_at} UTC · ревизия API {measurement["source_revision"][:7]}')
        st.caption(f'Оценено {sample["groups_scored"]} из {sample["groups_total"]} текстовых групп. '
                   f'Остановлено проверкой безопасности: {sample["groups_stopped_by_safety"]}.')

    quality, cost = st.columns(2, gap='medium')
    with quality:
        st.markdown('### Качество классификации')
        st.altair_chart(quality_chart(sample['targets']), height=290, theme=None,
                        alt='Сравнение Macro-F1 baseline и кандидата по четырём меткам')

    with cost:
        st.markdown('### Стоимость по маршрутам')
        spend = report['cost']['full']
        routes = report['by_route']['full']
        st.altair_chart(cost_chart(routes), height=290, theme=None,
                        alt='Число обращений и стоимость внешнего инференса на одно обращение по маршрутам')
        st.caption('Стоимость внешнего инференса по каждому маршруту. Учитываются обращения с замером.')
    total = f'{spend["external_inference_cost_rub"]:.2f}'.replace('.', ',')
    measured = f'{spend["trace_cost_coverage"]:,}'.replace(',', ' ')
    requests = f'{spend["requests"]:,}'.replace(',', ' ')
    st.caption(f'Внешний инференс за весь поток · {total} ₽. '
               f'Стоимость измерена для {measured} из {requests} обращений.')
    st.caption(f'Локальная обработка заняла {spend["process_cpu_seconds"]:.2f} CPU-с. '
               'Стоимость хоста и ручной обработки не измерялась.')
