{
const $ = s => document.querySelector(s), esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const fmt = n => Math.round(n).toLocaleString('ru-RU');
const ROUTE = { hitl: 'HITL', l2: 'L2', auto: 'Автоответ' };
const SRC = { web_form: 'Форма на сайте', web_chat: 'Чат на сайте', app_chat: 'Чат в приложении', email: 'Почта', messenger: 'Мессенджер', none: 'Канал не указан' };
const ST = { need: 'Необходим<br> ответ', prep: 'Готовим<br> ответ', autosent: 'Автоответ<br> отправлен', sent: 'Ответ<br> отправлен', hold: 'Ответ<br> отправляется' };
const CAT = { account_info: 'Счета и документы', payments_transfers: 'Переводы и платежи', fraud_security: 'Безопасность', cards: 'Карты', credits: 'Кредиты', deposits: 'Вклады', dbo_tech: 'Онлайн-банк', tariffs_fees: 'Тарифы и комиссии', complaint: 'Жалоба', other: 'Другая тема' };
const PROD = { cards: 'Карты', accounts: 'Счета', deposits: 'Вклады', loans: 'Кредиты', payments: 'Платежи', premium_service: 'Премиальное обслуживание', private_service: 'Private-обслуживание', investments: 'Инвестиции', business_account: 'Счёт для бизнеса', business_card: 'Карта для бизнеса', mortgage: 'Ипотека' };
const WHY = { financial_action: 'Нужно финансовое действие', insufficient_evidence: 'Нет опоры на источник', complaint_or_legal: 'Жалоба или правовой вопрос', fraud_or_security: 'Риск мошенничества', prompt_injection: 'Подозрительный текст', low_confidence: 'Агент не уверен в теме', vip_or_large_amount: 'VIP-клиент или крупная сумма', out_of_domain: 'Вопрос не о банке', attachment_required: 'Нужны данные из вложения', system_fallback: 'Сбой сервиса', sensitive_data: 'Чувствительные данные', empty_message: 'Пустое сообщение', spam: 'Спам', unsupported_language: 'Другой язык', toxic_content: 'Оскорбления', operator_request: 'Передал сотрудник' };
const RISKY = ['fraud_or_security', 'prompt_injection', 'sensitive_data', 'spam', 'toxic_content'];
const ic = d => `<svg viewBox="0 0 72 56" fill="#f5fbff" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">${d}</svg>`;
const ICON = {
  web_form: ic('<rect x="9" y="4" width="54" height="48" rx="4"/><rect x="16" y="11" width="40" height="7" rx="1.5"/><rect x="16" y="23" width="40" height="14" rx="1.5"/><path d="M46 42v4h9m-3-3 3 3-3 3" fill="none"/>'),
  web_chat: ic('<rect x="6" y="6" width="60" height="44" rx="4"/><path d="M6 17h60"/><rect x="11" y="9.5" width="34" height="4.5" rx="2.2"/><circle cx="59" cy="11.7" r="2" fill="currentColor"/><path d="M24 24h24a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3H34l-6 5v-5h-4a3 3 0 0 1-3-3v-9a3 3 0 0 1 3-3z"/>'),
  app_chat: ic('<rect x="22" y="3" width="28" height="50" rx="4"/><path d="M22 42h28"/><circle cx="36" cy="47.500" r="2.200"/>'),
  email: ic('<rect x="6" y="8" width="60" height="41" rx="3"/><path d="m7 10 29 22 29-22" fill="none"/>'),
  messenger: ic('<path d="M62 7 8 27l17 6 6 16 9-10 13 9z"/><path d="M25 33 62 7 31 49" fill="none"/>') };
ICON.none = ICON.web_chat;
const clip = '<svg viewBox="0 0 18 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><path d="M2 1h9l5 5v13H2z"/><path d="M11 1v5h5"/></svg>';
const mini = r => { const Y = { auto: 9, l2: 28, hitl: 47 };
  return `<svg class="mini" viewBox="0 0 92 56" role="img" aria-label="Маршрут: ${ROUTE[r]}"><g fill="none" stroke="#2f536f" stroke-width="1.8"><path d="M8 28h34"/>${Object.values(Y).map(y => `<path d="M42 28 78 ${y}"/>`).join('')}</g><path d="M8 28h34L78 ${Y[r]}" fill="none" stroke="#2355d7" stroke-width="3"/><circle cx="8" cy="28" r="5" fill="#2f536f"/><circle cx="42" cy="28" r="6" fill="#2f536f"/>${Object.entries(Y).map(([k, y]) => `<circle cx="80" cy="${y}" r="${k === r ? 7 : 5.5}" fill="${k === r ? '#2355d7' : '#f5fbff'}" stroke="${k === r ? '#2355d7' : '#2f536f'}" stroke-width="1.8"/>`).join('')}</svg>`; };

/* ---------- очередь ---------- */
const S = { view: 'tickets', tab: 'all', q: '', id: null, period: 'week' };
let TICKETS = [], STATS = [], EVAL = null, CLIENTS = {}, TOTAL = { tickets: 0, archive: 0 }, OFFLINE = null, READY = false, HAS_OPERATOR_TOKEN = true;
let listKey, listDay, tabsKey, searchTimer, ticketVersion = null, clientTickets = [];
const ANS = {}, SENT = new Map(); // тексты ответов и действия, которые ждут подтверждения API
// Решённые обращения остаются в списке 5 секунд, затем уходят в архив
const PAUSE = 5000;
const HOLD = new Map();  // ответ ещё можно отменить: id → { text, until }
const LEAVE = new Map(); // уже решённые, но ещё видны в списке: id → сколько мс осталось
const GONE = new Set();  // уже в архиве
const sending = (id, type) => [...SENT.values()].some(x => x.request_id === id && (!type || x.type === type));
const stat = t => HOLD.has(t.id) || sending(t.id, 'reply') ? 'hold' : t.status;
const waits = t => stat(t) === 'need';
// prep — ответ FAQ ещё пишет и проверяет нейросеть
const live = t => t.status === 'need' || t.status === 'prep';
const inQueue = t => HOLD.has(t.id) || LEAVE.has(t.id) || waits(t) || t.status === 'prep' || sending(t.id, 'escalate');
const inArchive = t => !live(t) && !inQueue(t);
const pool = () => TICKETS.filter(S.view === 'archive' ? inArchive : inQueue);
const secs = id => Math.max(1, Math.ceil((HOLD.has(id) ? HOLD.get(id).until - Date.now() : LEAVE.get(id) || 0) / 1000));
const left = id => `<small data-left="${id}">${secs(id)} с</small>`;
const files = n => `${n} ${n % 10 === 1 && n % 100 !== 11 ? 'файл' : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100) ? 'файла' : 'файлов'}`;
const MSK = o => new Intl.DateTimeFormat('ru-RU', { timeZone: 'Europe/Moscow', ...o });
const DAY = MSK({ day: 'numeric', month: 'short' }), TIME = MSK({ hour: '2-digit', minute: '2-digit' });
const HOUR = MSK({ hour: '2-digit', hourCycle: 'h23' });
const day = d => DAY.format(d).replace('.', ''), when = d => !d ? '' : day(d) === day(new Date()) ? TIME.format(d) : `${day(d)}, ${TIME.format(d)}`;

/* ---------- данные API ---------- */
const plain = s => s.replace(/\\([\\[\]`<>*_])/g, '$1');
const NOTE = '\n\nСправка для сотрудника.';
// Ссылка на регламент приходит в виде [раздел](<адрес>)
const rule = s => { const m = s.match(/\[((?:\\.|[^\]])+)\]\(<(https?:[^>]+)>\)/); return m ? { name: plain(m[1]), url: m[2] } : null; };
function adapt(x) {
  const l2 = x.route === 'l2', hitl = x.route === 'hitl', [body, extra = ''] = x.draft.split(NOTE), cat = CAT[x.category] || x.category || '';
  const lines = hitl && x.escalation_reason !== 'operator_request' ? x.draft.split('\n').map(s => s.trim()).filter(s => s && !/^(Данные для проверки|Разбор по вопросам)/.test(s)) : [];
  const sum = /^[a-z_]+\/[a-z_]+ \([a-z]+\)$/.test(x.summary) ? `Тема: ${cat || 'не определена'}` : plain(x.summary.split('\n').filter(s => !s.startsWith('Регламент')).join('\n'));
  const why = hitl ? WHY[x.escalation_reason] || x.escalation_reason || 'Ручная проверка' : l2 ? (x.complexity === 'complex' ? 'Нужна проверка специалиста' : 'Агент не ответил сам') : 'Типовой вопрос';
  return { id: x.request_id, no: x.ticket_id.slice(0, 8), name: x.client_id, vip: ['premium', 'private'].includes(x.segment), at: x.created_at ? new Date(x.created_at) : null, src: SRC[x.channel] ? x.channel : 'none', route: x.route,
    status: x.status === 'open' ? 'need' : x.status === 'queued' ? 'prep' : x.status === 'auto-resolved' ? 'autosent' : 'sent', text: x.text || sum, att: x.attachments, cat, code: x.escalation_reason, sum, why,
    whyText: lines.length ? lines[0].replace(/^Причина эскалации \([^)]*\) — /, '') : hitl ? 'Сотрудник решил, что обращению нужен ответ оператора.' : 'Ответ подтверждён банковским документом.',
    check: lines.slice(1).map(plain), draft: l2 ? plain(body) : '', doc: rule(extra), extra: plain((extra.split('Разбор по вопросам:')[1] || '').trim()), degraded: x.crm_degraded, llm: x.llm_status, reply: x.reply || '', done: x.answered_at ? new Date(x.answered_at) : null };
}
const status = t => `<span class="st ${stat(t)}"><b>${ST[stat(t)]}</b></span>`;
// VIP, которые ждут ответа, всегда первые; остальные по времени поступления
const ordered = a => [...a].sort((x, y) => (y.vip && y.status === 'need') - (x.vip && x.status === 'need') || (y.at || 0) - (x.at || 0));
const TABS = { all: ['Все', () => 1], hitl: ['HITL', t => t.route === 'hitl'], l2: ['L2', t => t.route === 'l2'], auto: ['Автоответ', t => t.route === 'auto'] };
function row(t) {
  const line = `<button class="row ${t.vip ? 'isvip' : ''}" data-id="${t.id}">
  <span class="src" title="${SRC[t.src]}">${ICON[t.src]}<span class="vh">${SRC[t.src]}</span></span>
  <span class="main"><span class="who">${esc(t.name)}${t.vip ? '<em class="vip">VIP</em>' : ''}</span>
   <span class="msg"><span>${esc(t.text)}</span>${t.att ? `<span class="files" aria-label="Вложения: ${files(t.att)}"><span>+${t.att}</span>${clip}</span>` : ''}</span>
   <span class="when">${S.view === 'archive' ? 'Закрыто: ' : ''}${when(S.view === 'archive' ? t.done || t.at : t.at)}</span></span>
  ${mini(t.route)}${status(t)}</button>`;
  if (!HOLD.has(t.id) && !LEAVE.has(t.id)) return line;
  const late = HOLD.has(t.id) ? `<button class="btn" data-act="cancel" data-for="${t.id}">Отменить ${left(t.id)}</button>`
    : t.status === 'autosent' ? `<button class="btn esc" data-act="escalate" data-for="${t.id}">Эскалация ${left(t.id)}</button>` : `<span class="btn">В архив ${left(t.id)}</span>`;
  return `<div class="slot">${line}${late}</div>`;
}
function visible(all) {
  const q = S.q.trim().toLowerCase();
  const a = all.filter(t => TABS[S.tab][1](t) && (!q || [t.name, t.text, t.no, t.cat, t.why].join(' ').toLowerCase().includes(q)));
  return S.view === 'archive' ? a.sort((x, y) => (y.done || y.at || 0) - (x.done || x.at || 0)) : ordered(a);
}
function drawList(tickets, empty) {
  const list = $('#list'), top = list.scrollTop, focus = document.activeElement?.closest?.('.row')?.dataset.id;
  list.innerHTML = tickets.map(row).join('') || `<p class="none">${empty}</p>`;
  list.scrollTop = top; if (focus) $(`.row[data-id="${focus}"]`)?.focus({ preventScroll: true });
}
function updateList() {
  if ($('#desk').hidden) return;
  listDay = day(new Date());
  const arc = S.view === 'archive', all = pool(), a = visible(all);
  $('#qtitle').textContent = arc ? 'Архив' : 'Обращения'; $('#arcn').textContent = TOTAL.archive ? fmt(Math.max(0, TOTAL.archive - LEAVE.size)) : '';
  const tabs = Object.entries(TABS).map(([k, [n, f]]) => [k, n, all.filter(f).length]);
  const nextTabs = JSON.stringify([S.tab, tabs]);
  if (nextTabs !== tabsKey) {
    tabsKey = nextTabs;
    $('#tabs').innerHTML = tabs.map(([k, n, count]) => `<button data-tab="${k}" aria-pressed="${k === S.tab}">${n} <span>${count}</span></button>`).join('');
  }
  const empty = a.length ? '' : !READY ? (OFFLINE ? '<b>Обращения не загрузились</b>Повторим сами через несколько секунд.' : '<b>Загружаем обращения</b>') : all.length ? '<b>Ничего не нашлось</b>Измените запрос или выберите другой маршрут.' : arc ? '<b>В архиве пусто</b>Решённые обращения переходят сюда через 5 секунд.' : '<b>Все обращения разобраны</b>Новые появятся здесь сами, решённые лежат в архиве.';
  // Таймеры обновляют свой текст отдельно, поэтому в сравнении важен только тип строки.
  const nextList = JSON.stringify([arc, listDay, empty, a.map(t => [
    t.id, t.vip, t.name, t.src, t.text, t.att, arc ? t.done || t.at : t.at,
    t.route, stat(t), HOLD.has(t.id), LEAVE.has(t.id),
  ])]);
  if (nextList !== listKey) { listKey = nextList; drawList(a, empty); }
  $('#note').classList.toggle('bad', !!OFFLINE); const n = TICKETS.filter(t => arc === !live(t)).length, total = TOTAL[S.view]; $('#note').hidden = !OFFLINE && total <= n;
  $('#note').textContent = OFFLINE || `Показаны последние ${fmt(n)} из ${fmt(total)}`;
}

/* ---------- экран обращения ---------- */
const cur = () => TICKETS.find(x => x.id === S.id);
// Вертикальный граф: общий ствол, затем ветка автоответа (влево), L2 (прямо) или HITL (вправо)
function graph(t) {
  const prep = t.status === 'prep', sent = !waits(t) && !prep, R = t.route, X0 = 104, bx = { auto: 62, l2: X0, hitl: 150 }[R];
  const trunk = [['Обращение получено', 'start'], ['Данные клиента', t.degraded ? 'warn' : 'done', t.degraded && 'не загрузились'], ['Безопасность', RISKY.includes(t.code) ? 'warn' : 'done', RISKY.includes(t.code) && t.why.toLowerCase()], t.cat ? ['Тема определена', 'done', t.cat] : ['Тема', 'skip', 'не определялась']];
  const human = ['Ответ оператора', sent ? 'done' : 'alert', !sent && 'нужен оператор'];
  const branch = { auto: [['Ответ найден', 'done'], ['Проверка ответа', prep ? 'skip' : 'done', prep && 'проверяет нейросеть']], l2: [['Черновик', t.llm === 'queued' ? 'skip' : 'done', t.llm === 'queued' && 'пишет нейросеть'], human], hitl: [human] }[R];
  const N = [...trunk.map(n => [...n.slice(0, 2), n[2] || '', X0]), ...branch.map(n => [...n.slice(0, 2), n[2] || '', bx]), ['Ответ клиенту', sent ? 'end on' : 'end', '', X0]];
  const G = N.length > 7 ? 80 : 84, y = i => 30 + i * G + (i > 3 ? 14 : 0), rad = i => i === 0 || i === N.length - 1 ? 23 : 19, H = y(N.length - 1) + 34;
  const passed = i => N[i][1] !== 'end';
  const arrow = (a, b, on, dash) => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]), ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L, e = [b[0] - ux * 2, b[1] - uy * 2], w = 6;
    return `<path class="ar ${on ? 'on' : ''} ${dash ? 'dash' : ''}" d="M${a[0]} ${a[1]}L${e[0]} ${e[1]}"/><path class="ar ${on ? 'on' : ''}" d="M${e[0] - ux * w - uy * w} ${e[1] - uy * w + ux * w}L${e[0]} ${e[1]}L${e[0] - ux * w + uy * w} ${e[1] - uy * w - ux * w}"/>`; };
  const link = i => { const a = N[i], b = N[i + 1], dx = b[3] - a[3], dy = y(i + 1) - y(i), L = Math.hypot(dx, dy); return arrow([a[3] + dx / L * (rad(i) + 3), y(i) + dy / L * (rad(i) + 3)], [b[3] - dx / L * (rad(i + 1) + 3), y(i + 1) - dy / L * (rad(i + 1) + 3)], passed(i + 1)); };
  const f = y(3), ghost = { auto: [[X0 - 17, f + 17], [X0 - 42, f + 44]], l2: [[X0, f + 23], [X0, f + 48]], hitl: [[X0 + 17, f + 17], [X0 + 42, f + 44]] };
  const lab = { auto: [X0 - 46, f + 36, 'end'], l2: [X0 + 7, f + 64, 'start'], hitl: [X0 + 48, f + 40, 'start'] }, nm = { auto: 'FAQ', l2: 'L2', hitl: 'Escalated' };
  if (R === 'l2') lab.l2 = [X0 + 8, f + 48, 'start']; if (R === 'hitl') lab.hitl = [X0 + 44, f + 36, 'start'];
  const mark = { done: '<path class="ok" d="m-7 0 5 5 9-10"/>', alert: '<path class="ex" d="M0-9V3M0 8v.5"/>', warn: '<path class="ex" d="M0-9V3M0 8v.5"/>', skip: '' };
  const node = ([n, s, sub, x], i) => { const env = /start|end/.test(s), icon = ICON[t.src].replace('<svg ', '<svg x="-15" y="-12" width="30" height="24" ');
    return `<g class="nd ${s} ${R}" transform="translate(${x} ${y(i)})"><circle class="ring" r="${rad(i)}"/>${env ? icon : mark[s]}<text x="${rad(i) + 11}" y="${sub ? -2 : 5}">${n}${sub ? `<tspan class="sub" x="${rad(i) + 11}" dy="18">${esc(sub)}</tspan>` : ''}</text></g>`; };
  return `<svg viewBox="0 0 300 ${H}" width="300" height="${H}" role="img" aria-label="Путь обращения: ${N.map(n => n[0] + (n[2] ? ', ' + n[2] : '')).join('; ')}">${N.slice(0, -1).map((_, i) => link(i)).join('')}${Object.keys(ghost).filter(k => k !== R).map(k => arrow(...ghost[k], false, true)).join('')}${Object.entries(lab).map(([k, [x, yy, a]]) => `<text class="br ${k === R ? 'on' : ''}" x="${x}" y="${yy}" text-anchor="${a}">${nm[k]}</text>`).join('')}${N.map(node).join('')}</svg>`;
}
const draftPane = t => `${t.llm === 'queued' && waits(t) ? '<p class="srcdoc">Нейросеть готовит черновик, пока показан текст регламента.</p>' : ''}<div class="dtext" tabindex="0">${esc(t.draft || 'Агент не подготовил черновик.')}${t.extra ? `\n\n<b>Разбор по вопросам</b>\n${esc(t.extra)}` : ''}</div><p class="srcdoc">${t.doc ? `Источник: <a href="${esc(t.doc.url)}" target="_blank" rel="noopener">${esc(t.doc.name)}</a>` : 'Источник не найден'}</p>${waits(t) && t.draft ? '<button class="btn" data-act="insert">Вставить в ответ</button>' : ''}`;
const reason = t => `<section class="why"><h3>${{ auto: 'Почему автоответ', l2: 'Причина передачи в L2', hitl: 'Причина эскалации' }[t.route]}</h3><b>${esc(t.why)}</b><p>${esc(t.whyText)}</p></section>`;
function drawCard() {
  const t = cur(), c = $('#card'); $('.queue').hidden = !!t; c.hidden = !t; if (!t) return;
  const w = waits(t), R = t.route, busy = sending(t.id), p = CLIENTS[t.name];
  const send = w ? '<button class="btn" data-act="preview">Превью</button><button class="btn go" data-act="send">Отправить</button>' : (HOLD.has(t.id) ? `<button class="btn" data-act="cancel">Отменить ${left(t.id)}</button>` : '<button class="btn" data-act="preview">Превью</button>') + '<button class="btn go" data-act="next">Следующее</button>';
  const answer = `<section class="ans"><div class="dh"><h2>Ответ</h2></div><textarea id="answer" aria-label="Текст ответа" ${w ? 'placeholder="Напишите ответ клиенту"' : t.status === 'prep' ? 'readonly placeholder="Нейросеть пишет и проверяет ответ"' : 'readonly'}></textarea>${w ? '' : `<p class="state">Статус: <span class="st ${stat(t)}"><b>${ST[stat(t)].replace('<br>', '')}</b></span></p>`}</section>`;
  c.innerHTML = `<div class="ftab"><span>${esc(t.name)}</span>${t.vip ? '<em class="vip">VIP</em>' : ''}<b>#${t.no}</b></div>
  <div class="panel sheet">
   <button class="back" data-act="close" aria-label="Назад к списку"><svg width="34" height="18" viewBox="0 0 34 18" fill="none" stroke="currentColor" stroke-width="2.200" stroke-linecap="round" stroke-linejoin="round"><path d="M32 9H2m8-7L2 9l8 7"/></svg></button>
   <div class="path" tabindex="0" aria-label="Путь обращения">${graph(t)}</div>
   <div class="person"><h1 tabindex="-1">${esc(p?.client_name || t.name)}${p?.client_name ? `<small>${esc(t.name)}</small>` : ''}</h1><h3>Продукты</h3>${p ? `<ul>${p.active_products.map(x => `<li>${esc(PROD[x] || x)}</li>`).join('') || '<li>нет данных</li>'}</ul>` : '<p>Загружаем</p>'}<h3>Саммари</h3><p class="sum">${esc(t.sum)}</p></div>
   <div class="letter" tabindex="0" aria-label="Полный текст обращения"><h3>Полный текст</h3><p class="full">${esc(t.text)}</p>${t.att ? `<ul class="atts"><li>${clip}${files(t.att)}, содержимое в систему не передаётся</li></ul>` : ''}</div>
   <div class="work ${R}">${R === 'l2' ? `<section class="draft"><h3>Черновик</h3><div id="dp">${draftPane(t)}</div></section>` : R === 'hitl' ? `<div class="side">${reason(t)}${t.check.length ? `<section><h3>Проверить</h3><ul class="chk">${t.check.map(x => `<li>${esc(x)}</li>`).join('')}</ul></section>` : ''}</div>` : ''}${answer}
    <div class="acts">${R === 'auto' ? '<button class="btn" data-act="preview">Превью</button><button class="btn esc" data-act="escalate"' + (busy ? ' disabled' : '') + '>Эскалация</button>' : send}</div></div>
  </div>`;
  if (R === 'l2') c.querySelector('.person').insertAdjacentHTML('beforeend', `<h3>Причина передачи в L2</h3><p><b>${esc(t.why)}</b></p>`);
  $('#answer').value = w || stat(t) === 'hold' ? ANS[t.id] ?? '' : t.reply;
}
let undo = null, timer;
function toast(msg, back) { undo = back; const e = $('#toast'); e.innerHTML = `<span></span>${back ? '<button data-act="undo">Отменить</button>' : ''}`; e.firstChild.textContent = msg; e.hidden = false; clearTimeout(timer); timer = setTimeout(() => e.hidden = true, 6000); }
const go = id => open(id ? 't-' + id : S.view);
function preview(t, text) {
  const d = $('#preview'), letter = t.src === 'email';
  d.innerHTML = `<div class="pvh"><h2>Превью ответа</h2><button class="x" data-act="pvclose" aria-label="Закрыть превью"><svg width="18" height="18" viewBox="0 0 18 18" stroke="currentColor" stroke-width="2.200" stroke-linecap="round"><path d="m3 3 12 12M15 3 3 15"/></svg></button></div>
  <p class="pvm">Так ответ увидит клиент, канал: ${t.src === 'none' ? 'не указан' : SRC[t.src].toLowerCase()}</p><div class="${letter ? 'pvletter' : 'pvchat'}">${letter ? `<div class="logo" role="img" aria-label="Газпромбанк"></div>` : ''}<p>${esc(text)}</p></div>
  <div class="pva"><button class="btn" data-act="pvclose">${waits(t) ? 'Вернуться к правке' : 'Закрыть'}</button>${waits(t) ? '<button class="btn go" data-act="send">Отправить</button>' : ''}</div>`;
  d.showModal();
}
function act(a, id) {
  const t = id ? TICKETS.find(x => x.id === id) : cur(), text = () => $('#answer').value.trim();
  if (a === 'close') { const id = S.id; go(); setTimeout(() => $(`.row[data-id="${id}"]`)?.focus(), 30); }
  if (a === 'undo') { undo?.(); $('#toast').hidden = true; }
  if (a === 'pvclose') $('#preview').close();
  if (a === 'insert') { const e = $('#answer'), old = e.value; e.value = ANS[t.id] = t.draft; e.focus(); if (old.trim() && old !== t.draft) toast('Черновик заменил ваш текст', () => { ANS[t.id] = old; drawCard(); }); }
  if (a === 'preview') text() ? preview(t, text()) : toast(t.status === 'prep' ? 'Ответ ещё готовится' : 'Сначала напишите ответ');
  if (a === 'send') { if (!text()) { toast('Сначала напишите ответ'); return $('#answer').focus(); } if ($('#preview').open) $('#preview').close(); if (waits(t)) { ANS[t.id] = text(); HOLD.set(t.id, { text: text(), until: Date.now() + PAUSE }); updateList(); drawCard(); } }
  if (a === 'cancel' && HOLD.delete(t.id)) { updateList(); if (S.id === t.id) drawCard(); else go(t.id); $('#answer').focus(); toast('Отправка отменена, текст сохранён'); }
  if (a === 'escalate' && !sending(t.id)) { LEAVE.delete(t.id); ask({ type: 'escalate', request_id: t.id }, 'Обращение передано оператору'); updateList(); drawCard(); }
  if (a === 'logout') logout();
  if (a === 'demo') { if (DEMO.result && DEMO.result.decision !== 'clarify') Object.assign(DEMO, { text: '', files: [], thread: '', result: null }); drawDemo(); $('#demo').showModal(); }
  if (a === 'dmclose') $('#demo').close();
  if (a === 'dmagain') { Object.assign(DEMO, { text: '', files: [], thread: '', result: null, error: '' }); drawDemo(); }
  if (a === 'dmreply') { Object.assign(DEMO, { text: '', files: [], thread: DEMO.result.thread_id, result: null }); drawDemo(); $('#dtext').focus(); }
  if (a === 'dmopen') { $('#demo').close(); go(DEMO.result.request_id); }
  if (a === 'next') { const n = ordered(TICKETS).find(x => waits(x) && x.id !== S.id); n ? go(n.id) : toast('Все обращения обработаны'); }
}
document.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return; const d = b.dataset;
  if (d.id) go(d.id);
  else if (d.tab) { S.tab = d.tab; updateList(); $(`[data-tab=${d.tab}]`).focus(); }
  else if (d.period) { S.period = d.period; drawMetrics(); $(`[data-period=${d.period}]`).focus(); }
  else if (d.table) { const c = b.closest('.chart'), v = c.querySelector('.view'), t = c.querySelector('.tw'); t.hidden = !t.hidden; v.hidden = !t.hidden; b.textContent = t.hidden ? 'Таблица' : 'График'; if (t.hidden) plots(); }
  else if (d.example) { const [, text, client, channel] = EXAMPLES[d.example]; Object.assign(DEMO, { text, client, channel, error: '' }); drawDemo(); $(`[data-example="${d.example}"]`).focus(); }
  else if (d.act) act(d.act, d.for);
});
document.addEventListener('input', e => {
  if (e.target.id === 'q') {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { S.q = e.target.value; updateList(); }, 180);
  }
  if (e.target.id === 'answer') ANS[S.id] = e.target.value;
  if (e.target.dataset.demo) { DEMO[e.target.dataset.demo] = e.target.value; if (e.target.id === 'dclient') $('#down').hidden = e.target.value !== 'own'; }
  const box = { dfiles: DEMO, cfiles: MINE }[e.target.id];
  if (box) { box.files = [...e.target.files].map(f => ({ filename: f.name, mime_type: f.type || 'application/octet-stream', size_bytes: f.size })); e.target.parentElement.querySelector('small').textContent = box.files.length ? files(box.files.length) : ''; }
  if (e.target.id === 'ctext') MINE.text = e.target.value;
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && S.id && !document.querySelector('dialog[open]')) act('close');
  if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && e.target.classList.contains('row')) { e.preventDefault(); const r = [...document.querySelectorAll('.row')]; r[r.indexOf(e.target) + (e.key === 'ArrowDown' ? 1 : -1)]?.focus(); }
});

/* ---------- демо-обращение ---------- */
const EXAMPLES = [['Автоответ', 'Где взять выписку по счёту?', 'demo-standard', 'app_chat'], ['Специалист L2', 'Перевод по СБП списан, но получатель его не получил.', 'demo-standard', 'web_chat'],
  ['Мошенничество', 'Подозреваю мошенничество: обнаружил незнакомую операцию.', 'demo-standard', 'app_chat'], ['VIP-клиент', 'Не могу провести платёж, приложение пишет, что превышен лимит.', 'demo-private', 'email']];
const DCL = { 'demo-standard': 'Обычный клиент', 'demo-premium': 'Премиальный клиент (VIP)', 'demo-private': 'Private-клиент (VIP)', 'demo-sme': 'Бизнес-клиент', own: 'Другой, указать ID' };
const DEMO = { text: '', client: 'demo-standard', own: '', channel: 'app_chat', files: [], thread: '', busy: false, result: null, error: '' };
const opts = (o, v) => Object.entries(o).map(([k, n]) => `<option value="${k}" ${k === v ? 'selected' : ''}>${n}</option>`).join('');
// Решение демо-обращения приходит раньше обновления очереди, поэтому берём его из тикета, когда он появился
function demoNow(r) {
  const t = TICKETS.find(x => x.id === r.request_id); if (!t) return r;
  return { ...r, decision: t.status === 'prep' ? 'prep' : t.route === 'auto' ? 'auto' : t.route === 'l2' ? 'l2' : 'escalated', reply: t.reply || r.reply, ticketFound: true };
}
const demoKey = r => r ? [r.decision, r.reply, TICKETS.some(t => t.id === r.request_id), HAS_OPERATOR_TOKEN].join('\u0000') : '';
function drawDemo() {
  const D = DEMO, r = D.result && demoNow(D.result), lock = D.thread ? 'disabled' : '', head = `<div class="pvh"><h2>${r ? 'Решение агента' : 'Демо-обращение'}</h2><button type="button" class="x" data-act="dmclose" aria-label="Закрыть"><svg width="18" height="18" viewBox="0 0 18 18" stroke="currentColor" stroke-width="2.200" stroke-linecap="round"><path d="m3 3 12 12M15 3 3 15"/></svg></button></div>`;
  demoSeen = demoKey(r);
  if (r) {
    const clarify = r.decision === 'clarify', why = r.decision === 'escalated' && WHY[r.reasons[0]], found = TICKETS.some(t => t.id === r.request_id);
    const hidden = r.decision === 'l2' && !found && !HAS_OPERATOR_TOKEN ? '<p class="srcdoc">Обращение создано, но скрыто в кабинете: для API и кабинета не задан одинаковый AGENT_OPERATOR_TOKEN.</p>' : '';
    $('#demo').innerHTML = `${head}<p class="dres ${r.decision}"><b>${{ prep: 'Агент готовит ответ', auto: 'Агент ответил сам', l2: 'Передал специалисту L2', escalated: 'Передал оператору (HITL)', clarify: 'Попросил уточнить' }[r.decision] || esc(r.decision)}</b>${why ? `<span>Причина: ${why.startsWith('VIP') ? why : why.toLowerCase()}</span>` : ''}<span>Решение принято за ${r.seconds.toFixed(1).replace('.', ',')} с</span></p>
    <h3>Что получил клиент</h3><div class="pvchat"><p>${esc(r.reply || 'Текст ответа не передан')}</p></div>${r.documents.length && !/Источник/.test(r.reply) ? `<p class="srcdoc">Источник: ${esc([...new Set(r.documents)].join(', '))}</p>` : ''}${hidden}
    <div class="pva"><button class="btn" data-act="dmagain">Новое обращение</button>${clarify ? '<button class="btn go" data-act="dmreply">Ответить агенту</button>' : found ? '<button class="btn go" data-act="dmopen">Открыть обращение</button>' : ''}</div>`;
    return;
  }
  $('#demo').innerHTML = `${head}<p class="pvm">${D.thread ? 'Продолжение диалога: ответьте на вопрос агента от имени клиента' : 'Напишите от имени клиента или возьмите готовый пример'}</p><form id="dform"><fieldset ${D.busy ? 'disabled' : ''}>
  ${D.thread ? '' : `<div class="ex" role="group" aria-label="Примеры">${EXAMPLES.map(([n], i) => `<button type="button" data-example="${i}">${n}</button>`).join('')}</div>`}
  <textarea id="dtext" data-demo="text" maxlength="5000" aria-label="Текст обращения" placeholder="Например, перевод списан, но не поступил получателю" required>${esc(D.text)}</textarea>
  <div class="dset"><label>Клиент<select id="dclient" data-demo="client" ${lock}>${opts(DCL, D.client)}</select></label>
  <label>Канал<select data-demo="channel" ${lock}>${opts(Object.fromEntries(Object.entries(SRC).filter(([k]) => k !== 'none')), D.channel)}</select></label>
  <label id="down" ${D.client === 'own' ? '' : 'hidden'}>ID клиента<input data-demo="own" maxlength="200" value="${esc(D.own)}" ${lock}></label>
  <label>Вложения<input type="file" id="dfiles" multiple><span class="btn">Выбрать файлы</span><small id="dfn">${D.files.length ? files(D.files.length) : ''}</small></label></div></fieldset>
  ${D.error ? `<p class="derr" role="alert">${esc(D.error)}</p>` : ''}<div class="pva"><button class="btn go" ${D.busy ? 'disabled' : ''}>${D.busy ? 'Агент обрабатывает' : 'Отправить агенту'}</button></div></form>`;
}
document.addEventListener('submit', e => {
  e.preventDefault(); if (e.target.id === 'login') return login(); if (e.target.id === 'cform') return write();
  const D = DEMO, client = D.client === 'own' ? D.own.trim() : D.client;
  if (!D.text.trim() || !client) { D.error = client ? 'Введите текст обращения' : 'Укажите ID клиента'; return drawDemo(); }
  Object.assign(D, { busy: true, error: '' }); drawDemo();
  ask({ type: 'demo', text: D.text, client_id: client, channel: D.channel, attachments: D.files, thread_id: D.thread });
});

/* ---------- вход ---------- */
const KEY = 'cabinet-token'; // сеанс вкладки, чтобы обновление страницы не требовало входа
let TOKEN = null, ROLE; try { TOKEN = sessionStorage.getItem(KEY); } catch {}
const keep = t => { TOKEN = t || null; try { t ? sessionStorage.setItem(KEY, t) : sessionStorage.removeItem(KEY); } catch {} };
// Ссылка из QR-кода: ключ стоит после #, поэтому не попадает в журналы сервера
let QR = null; try { QR = parent.location.hash.match(/^#qr=([\w-]{20,})$/)?.[1] || null; } catch {}
if (QR) keep();
const asked = type => [...SENT.values()].some(x => x.type === type);
function login() {
  if (asked('login')) return; const l = $('#lname').value, p = $('#lpass').value;
  if (!l.trim() || !p) { $('#lerr').textContent = 'Введите логин и пароль'; return; }
  $('#lerr').textContent = ''; $('#lgo').disabled = true; $('#lgo').textContent = 'Проверяем'; ask({ type: 'login', login: l, password: p });
}
function logout() {
  // Ответы, которые ждали 5 секунд, отправляем до выхода
  for (const [id, h] of HOLD) ask({ type: 'reply', request_id: id, text: h.text }, 'Ответ отправлен, обращение в архиве');
  HOLD.clear(); ask({ type: 'logout', token: TOKEN });
}
function enter(role) {
  ROLE = role; document.body.dataset.role = role || 'guest';
  TICKETS = []; STATS = []; CLIENTS = {}; TOTAL = { tickets: 0, archive: 0 }; READY = false; S.id = null; GONE.clear(); LEAVE.clear(); Object.keys(ANS).forEach(k => delete ANS[k]);
  listKey = listDay = tabsKey = metricsKey = adaptedStatsVersion = undefined;
  ticketVersion = statsVersion = rawStats = statsError = EVAL = null;
  clientTickets = []; points = []; clearTimeout(searchTimer);
  Object.assign(DEMO, { text: '', files: [], thread: '', result: null, error: '', busy: false }); Object.assign(MINE, { text: '', files: [], thread: '', ask: '', error: '', busy: false });
  document.querySelectorAll('dialog[open]').forEach(d => d.close()); $('#lgo').disabled = false; $('#lgo').textContent = 'Войти'; $('#lpass').value = '';
  if (role !== 'operator') { document.body.classList.remove('tickets'); history.replaceState(null, '', location.pathname + location.search); }
  if (!role) { SENT.clear(); $('#lname').focus(); }
  if (role === 'client') { drawWrite(); drawMine([], null); }
}

/* ---------- кабинет клиента ---------- */
const MINE = { text: '', files: [], thread: '', ask: '', error: '', busy: false };
function drawWrite() {
  const M = MINE;
  $('#write').innerHTML = `<h1>${M.ask ? 'Уточните обращение' : 'Новое обращение'}</h1>${M.ask ? `<div class="pvchat"><p>${esc(M.ask)}</p></div>` : '<p class="pvm">Опишите вопрос, ответ появится на этой странице</p>'}
  <form id="cform"><fieldset ${M.busy ? 'disabled' : ''}><textarea id="ctext" maxlength="5000" aria-label="Текст обращения" placeholder="Например, перевод списан, но не поступил получателю">${esc(M.text)}</textarea>
  <div class="dset"><label>Вложения<input type="file" id="cfiles" multiple><span class="btn">Выбрать файлы</span><small>${M.files.length ? files(M.files.length) : ''}</small></label></div></fieldset>
  ${M.error ? `<p class="derr" role="alert">${esc(M.error)}</p>` : ''}<div class="pva"><button class="btn go" ${M.busy ? 'disabled' : ''}>${M.busy ? 'Отправляем' : 'Отправить'}</button></div></form>`;
}
function write() {
  const M = MINE; if (!M.text.trim()) { M.error = 'Введите текст обращения'; drawWrite(); return $('#ctext').focus(); }
  Object.assign(M, { busy: true, error: '' }); drawWrite();
  ask({ type: 'demo', text: M.text, client_id: '', channel: 'web_form', attachments: M.files, thread_id: M.thread });
}
function written(r) {
  const d = r.demo, more = d?.decision === 'clarify';
  if (r.error) Object.assign(MINE, { busy: false, error: r.error });
  else Object.assign(MINE, { busy: false, text: '', files: [], thread: more ? d.thread_id : '', ask: more ? d.reply : '' });
  drawWrite(); if (!r.error) toast(more ? 'Нужно уточнение' : d.decision === 'auto' ? 'Ответ готов' : 'Обращение принято'); if (more) $('#ctext').focus();
}
function drawMine(a, error) {
  $('#mine').innerHTML = `<h2>Мои обращения</h2>${error ? `<p class="derr" role="alert">${esc(error)}</p>` : ''}${a.map(t => `<article><header><span class="when">${t.created_at ? when(new Date(t.created_at)) : ''}</span><span class="st ${t.waiting ? 'wait' : 'sent'}"><b>${t.waiting ? 'Ждёт ответа' : 'Есть ответ'}</b></span></header>
  <p class="own">${esc(t.text)}</p>${t.attachments ? `<p class="when">Вложения: ${files(t.attachments)}</p>` : ''}${t.reply ? `<div class="pvchat"><p>${esc(t.reply)}</p></div>` : ''}</article>`).join('') || (error ? '' : '<p class="empty">Здесь появятся ваши обращения и ответы на них</p>')}`;
}

/* ---------- метрики ---------- */
let rawStats = null, statsError = null, points = [], statsVersion = null, adaptedStatsVersion, metricsKey;
const RC = [['hitl', 'Оператор (HITL)'], ['l2', 'Специалист L2'], ['auto', 'Автоответ']];
const tbl = (h, rows) => `<div class="tw" hidden tabindex="0"><table><thead><tr>${h.map(x => `<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(x => `<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const chart = (w, title, sub, body, table) => `<section class="panel chart ${w}"><header><h3>${title}</h3><button class="link" data-table="1">Таблица</button></header><p>${sub}</p><div class="view">${body}</div>${table}</section>`;
const hbars = (a, total) => { const m = a[0][1]; return `<div class="hb">${a.map(([n, v]) => `<span>${n}</span><div data-tip="${n}\n${fmt(v)} (${Math.round(v / total * 100)}%)"><i style="width:${v / m * 82}%"></i><b>${fmt(v)}</b></div>`).join('')}</div>`; };
const PERIOD = { day: ['Сегодня', 1], week: ['7 дней', 7], month: ['30 дней', 30] };
// Точки графика: часы сегодняшнего дня либо календарные дни по Москве
function series(now) {
  const n = PERIOD[S.period][1];
  const keys = n === 1 ? Array.from({ length: +HOUR.format(now) + 1 }, (_, i) => `${i}:00`) : Array.from({ length: n }, (_, i) => day(new Date(now - (n - 1 - i) * 864e5)));
  const days = new Set(n === 1 ? [day(now)] : keys), rows = STATS.filter(x => days.has(day(x.at)));
  const key = x => n === 1 ? `${+HOUR.format(x.at)}:00` : day(x.at), mean = a => a.length ? a.reduce((s, x) => s + x.wait, 0) / a.length : null;
  return { rows, mean, pts: keys.map(k => { const a = rows.filter(x => x.wait != null && key(x) === k); return { key: k, tL: mean(a.filter(x => x.route === 'l2')), tH: mean(a.filter(x => x.route === 'hitl')) }; }) };
}
const mins = v => v == null ? 'нет' : v < 1 ? 'меньше 1 мин' : v < 120 ? fmt(v) + ' мин' : fmt(v / 60) + ' ч';
function drawMetrics() {
  if ($('#metrics').hidden) return;
  const now = new Date(), nextKey = JSON.stringify([statsVersion, EVAL, S.period, day(now), S.period === 'day' ? HOUR.format(now) : null]);
  if (nextKey !== metricsKey) {
    metricsKey = nextKey;
    renderMetrics(now);
  }
  const notice = $('#metrics-status');
  const text = statsError ? (rawStats === null ? `Метрики недоступны. ${statsError}`
    : `Не удалось обновить метрики. Показаны последние полученные данные. ${statsError}`)
    : rawStats === null ? 'Загружаем метрики…' : '';
  if (notice.textContent !== text) {
    notice.textContent = text;
    notice.hidden = !text;
    notice.classList.toggle('bad', !!statsError);
  }
}
function liveMetrics(now) {
  if (statsVersion !== adaptedStatsVersion) {
    adaptedStatsVersion = statsVersion;
    STATS = rawStats.map(x => {
      const at = new Date(x.created_at);
      return { at, route: x.route, open: x.open, reason: x.escalation_reason, kept: x.draft_kept,
        wait: x.answered_at ? Math.max(0, (new Date(x.answered_at) - at) / 6e4) : null };
    });
  }
  const { rows, pts, mean } = series(now), answered = rows.filter(x => x.wait != null), kept = rows.filter(x => x.kept != null), by = {};
  points = pts;
  rows.filter(x => x.route === 'hitl').forEach(x => { const k = WHY[x.reason] || x.reason || 'Ручная проверка'; by[k] = (by[k] || 0) + 1; });
  const why = Object.entries(by).sort((x, y) => y[1] - x[1]), people = why.reduce((s, x) => s + x[1], 0);
  const none = s => `<p class="empty">${s}</p>`;
  const tile = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
  return `<dl class="panel tiles">${tile('Всего обращений', fmt(rows.length))}${tile('Ждут ответа', fmt(rows.filter(x => x.open).length))}${tile('Среднее время ответа', answered.length ? mins(mean(answered)) : 'нет данных')}${tile('Черновик не правили', kept.length ? Math.round(kept.filter(x => x.kept).length / kept.length * 100) + '%' : 'нет данных')}</dl>
  <div class="grid">
  ${chart('w7', 'Почему обращение попало к оператору (HITL)', `Всего: ${fmt(people)}`, people ? hbars(why, people) : none('За этот период таких обращений нет'), tbl(['Причина', 'Обращений', 'Доля'], why.map(x => [x[0], fmt(x[1]), Math.round(x[1] / people * 100) + '%'])))}
  ${chart('w5', 'Сколько клиент ждёт ответа', 'Среднее время до ответа сотрудника', `<div class="key"><span><i class="ln" style="background:var(--l2)"></i>Специалист L2</span><span><i class="ln" style="background:var(--hitl)"></i>Оператор (HITL)</span></div>${answered.length ? '<svg class="plot" id="time" role="img" aria-label="Среднее время ответа"></svg>' : none('За этот период сотрудники ещё не отвечали')}`, tbl(['Период', 'L2, минут', 'HITL, минут'], pts.filter(x => x.tL != null || x.tH != null).map(x => [x.key, mins(x.tL), mins(x.tH)])))}
  </div>`;
}
function renderMetrics(now) {
  const E = EVAL?.routes, tot = E ? E.hitl + E.l2 + E.auto : 0, pct = v => Math.round(v / tot * 100);
  const dec = v => v.toFixed(2).replace('.', ',');
  const period = rawStats === null ? '' : `<div class="seg" role="group" aria-label="Период">${Object.entries(PERIOD).map(([k, [t]]) => `<button data-period="${k}" aria-pressed="${k === S.period}">${t}</button>`).join('')}</div>`;
  $('#metrics').innerHTML = `<div class="mhead"><h1>Метрики</h1>${period}</div>
  <p id="metrics-status" class="panel legend" role="status" hidden></p>
  ${rawStats === null ? '' : liveMetrics(now)}
  ${E ? `<div class="sec"><h2>Результаты теста агента</h2><p>Отдельный замер от ${MSK({ day: 'numeric', month: 'long' }).format(new Date(EVAL.date + 'T12:00:00Z'))} на тестовых обращениях, с цифрами выше не связан</p></div>
  <div class="grid">
  ${chart('w5', 'Кто отвечал клиентам', `Агент сам ответил на ${E.auto} из ${fmt(tot)} обращений`, `<div class="split">${RC.map(([k, t]) => `<i style="flex:${E[k]} 0 0;background:var(--${k});${k === 'auto' ? 'padding:0' : ''}" data-tip="${t}\n${fmt(E[k])} (${pct(E[k])}%)">${k === 'auto' ? '' : pct(E[k]) + '%'}</i>`).join('')}</div><dl class="nums">${RC.map(([k, t]) => `<div><dt><i style="background:var(--${k})"></i>${t}</dt><dd>${fmt(E[k])}</dd></div>`).join('')}</dl>`, tbl(['Кто', 'Обращений', 'Доля'], RC.map(([k, t]) => [t, fmt(E[k]), pct(E[k]) + '%'])))}
  ${chart('w7', 'Насколько верно агент разбирает обращения', 'Оценка от 0 до 1, чем больше, тем лучше', `<div class="key"><span><i style="background:var(--base)"></i>Прежняя версия</span><span><i style="background:var(--blue)"></i>Новая версия</span></div><div class="hb two">${EVAL.f1.map(([t, b, c]) => `<span>${t}</span><div data-tip="${t}\nПрежняя ${dec(b)}\nНовая ${dec(c)}">${[[b, 'base'], [c, 'blue']].map(([v, k]) => `<span><i style="width:${v * 86}%;background:var(--${k})"></i><b>${dec(v)}</b></span>`).join('')}</div>`).join('')}</div>`, tbl(['Что определяет', 'Прежняя', 'Новая'], EVAL.f1.map(x => [x[0], dec(x[1]), dec(x[2])])))}
  </div>` : ''}`;
  plots();
}
const nice = m => { const p = 10 ** Math.floor(Math.log10(m / 4)), s = [1, 2, 2.5, 3, 4, 5, 6, 8, 10].find(k => k * p * 4 >= m) * p; return [0, 1, 2, 3, 4].map(i => i * s); };
function axes(svg, max, keys, L, R, unit) {
  const W = svg.clientWidth, H = 270, T = 14, Bt = 30, ticks = nice(max), y = v => H - Bt - v / ticks[4] * (H - T - Bt), bw = (W - L - R) / keys.length, every = Math.ceil(keys.length * 52 / (W - L - R));
  const x = i => L + bw * (i + .5);
  return { W, H, y, x, bw, L, R, html: ticks.map(t => `<path d="M${L} ${y(t)}H${W - R}" stroke="#a9cfe6"/><text x="${L - 8}" y="${y(t) + 5}" text-anchor="end">${(+t.toFixed(2)).toLocaleString('ru-RU')}${unit}</text>`).join('') + keys.map((k, i) => (keys.length - 1 - i) % every ? '' : `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${k}</text>`).join('') };
}
function plots() {
  if (ROLE !== 'operator' || $('#metrics').hidden) return;
  const t = $('#time'); if (!t?.clientWidth) return;
  const pts = points, top = Math.max(1, ...pts.flatMap(x => [x.tL || 0, x.tH || 0])), hours = top >= 180, u = hours ? 60 : 1, a = axes(t, top / u, pts.map(x => x.key), 62, 24, hours ? ' ч' : ' мин');
  // Дни без ответов не рисуем нулём: линия соединяет только измеренные точки
  const line = (k, c) => { const p = pts.map((d, i) => [d[k], i]).filter(x => x[0] != null).map(([v, i]) => [a.x(i), a.y(v / u)]); return p.length ? `<path d="M${p.map(x => x.join(' ')).join('L')}" fill="none" stroke="var(--${c})" stroke-width="2.500" stroke-linejoin="round" stroke-linecap="round"/>${p.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4.500" fill="var(--${c})" stroke="var(--panel)" stroke-width="2"/>`).join('')}` : ''; };
  t.innerHTML = a.html + `<path id="cross" stroke="#3f617b" d=""/>` + line('tL', 'l2') + line('tH', 'hitl') + pts.map((d, i) => `<rect data-x="${a.x(i)}" data-tip="${d.key}\nL2: ${mins(d.tL)}\nHITL: ${mins(d.tH)}" x="${a.x(i) - a.bw / 2}" y="0" width="${a.bw}" height="${a.H - 30}" fill="transparent"/>`).join('');
}
document.addEventListener('pointermove', e => { const h = e.target.closest?.('[data-tip]'), t = $('#tip'), c = $('#cross'); t.hidden = !h; if (c) c.setAttribute('d', h?.dataset.x ? `M${h.dataset.x} 14V240` : ''); if (!h) return; t.textContent = h.dataset.tip; t.style.left = Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8) + 'px'; t.style.top = Math.max(8, e.clientY - t.offsetHeight - 12) + 'px'; });
const ro = new ResizeObserver(() => { if (!$('#metrics').hidden) plots(); }); ro.observe($('#metrics'));

/* ---------- маршруты ---------- */
function open(h) { history.pushState(null, '', '#' + h); route(h); }
function route(h) {
  const m = h === 'metrics', view = h === 'archive' || h === 'tickets' ? h : S.view;
  if (view !== S.view) {
    clearTimeout(searchTimer);
    Object.assign(S, { view, tab: 'all', q: '' }); $('#q').value = '';
  }
  const id = h.startsWith('t-') && TICKETS.some(t => t.id === h.slice(2)) ? h.slice(2) : null, was = S.id; S.id = m ? null : id;
  document.body.classList.toggle('tickets', !m); $('#desk').hidden = m; $('#metrics').hidden = !m;
  document.querySelectorAll('.nav a[href^="#"]').forEach(a => a.getAttribute('href') === (m ? '#metrics' : '#' + S.view) ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  $('#tip').hidden = true; if ($('#preview').open) $('#preview').close();
  if (m) { drawMetrics(); document.body.scrollTop = 0; } else { updateList(); drawCard(); if (S.id && S.id !== was) { const n = cur().name; if (!CLIENTS[n]) ask({ type: 'client', client_id: n }); $('#card h1').focus({ preventScroll: true }); document.body.scrollTop = 0; } }
}
const fromUrl = () => { if (ROLE === 'operator') route(location.hash.slice(1) || 'tickets'); }; addEventListener('popstate', fromUrl);
document.querySelector('.nav').addEventListener('click', e => { const h = e.target.closest('a')?.getAttribute('href'); if (h?.startsWith('#')) { e.preventDefault(); open(h.slice(1)); } });

/* ---------- связь со Streamlit ---------- */
const post = (type, x) => parent.postMessage({ isStreamlitMessage: true, type, ...x }, '*');
// Подтверждение снимка передаём вместе с действиями, которые ещё ждут результата.
function flush() {
  const actions = [...SENT.values()].sort((x, y) => (y.type === 'session') - (x.type === 'session')).map(({ done, ...x }) => x);
  const versions = { data: ticketVersion, stats: statsVersion };
  post('streamlit:setComponentValue', { dataType: 'json', value: { actions, versions } });
}
function ask(action, done) {
  if (action.type === 'client' && [...SENT.values()].some(x => x.type === 'client' && x.client_id === action.client_id)) return;
  const id = Date.now() + '-' + Math.random().toString(36).slice(2); SENT.set(id, { ...action, id, done }); flush();
}
const LOST = {}; // клиенты, чьи данные не загрузились
let mine = '';
const face = () => { const t = cur(); return JSON.stringify([t, t && CLIENTS[t.name], t && [stat(t), sending(t.id)]]); };
addEventListener('message', e => {
  if (e.source !== parent || e.data?.type !== 'streamlit:render') return;
  const args = e.data.args;
  const { data, data_version, stats, stats_version, stats_error, clients, results, error, evaluation, role, operator_token_configured } = args; let secret = false;
  if (operator_token_configured !== undefined) HAS_OPERATOR_TOKEN = operator_token_configured !== false;
  for (const r of results) {
    const a = SENT.get(r.id); if (!['login', 'session', 'logout'].includes(a?.type)) continue; SENT.delete(r.id); secret = true;
    if (a.login === 'qr') { QR = null; parent.history.replaceState(null, '', parent.location.pathname + parent.location.search); }
    if (a.type === 'login') { if (r.error) { $('#lerr').textContent = a.login === 'qr' ? 'QR-код больше не действует. Войдите по логину и паролю' : r.error; $('#lgo').disabled = false; $('#lgo').textContent = 'Войти'; $('#lpass').select(); } else keep(r.token); } else if (r.error || a.type === 'logout') keep();
  }
  if (secret) flush(); // пароль не должен оставаться в последнем сообщении
  // Соединение прервалось: сервер забыл роль, но ключ сеанса ещё есть
  if (!role && TOKEN) { if (!asked('session')) ask({ type: 'session', token: TOKEN }); return; }
  if (!role && QR) { if (!asked('login')) ask({ type: 'login', login: 'qr', password: QR }); return; }
  const fresh = (role || null) !== ROLE; if (fresh) enter(role || null);
  if (!role) return;
  const queueChanged = data_version !== ticketVersion, statsChanged = stats_version !== statsVersion;
  const gotQueue = queueChanged && Object.hasOwn(args, 'data');
  if (gotQueue) ticketVersion = data_version;
  if (statsChanged && Object.hasOwn(args, 'stats')) {
    rawStats = stats;
    statsVersion = stats_version;
  }
  // Перезагруженный iframe может получить сообщение только с версиями старого iframe.
  const sync = queueChanged || statsChanged;
  if (role === 'client') {
    for (const r of results) if (SENT.has(r.id)) { SENT.delete(r.id); written(r); }
    if (gotQueue) clientTickets = data?.tickets || [];
    const m = JSON.stringify([ticketVersion, error]); if (fresh || m !== mine) { mine = m; drawMine(clientTickets, error); }
    if (sync) flush();
    return;
  }
  let listChanged = gotQueue || OFFLINE !== error || listDay !== day(new Date());
  const shown = face(); CLIENTS = { ...LOST, ...clients }; EVAL = evaluation; OFFLINE = error;
  statsError = stats_error;
  if (gotQueue) {
    TOTAL = { tickets: data?.open_total ?? 0, archive: data?.archive_total ?? 0 };
    TICKETS = data?.tickets.map(adapt) || [];
    if (!data) READY = false;
  }
  if (READY || (gotQueue && data)) {
    for (const t of TICKETS) {
      if (live(t)) { GONE.delete(t.id); LEAVE.delete(t.id); continue; }
      if (GONE.has(t.id) || LEAVE.has(t.id)) continue;
      // Старые обращения, которые впервые попали в выборку, сразу относим к архиву
      if (READY && Date.now() - (t.done || t.at || 0) < 36e5) { LEAVE.set(t.id, PAUSE); listChanged = true; } else GONE.add(t.id);
    }
    READY = true;
  }
  for (const r of results) {
    const a = SENT.get(r.id);
    if (!a) continue;
    SENT.delete(r.id);
    if (a.type === 'client') {
      if (r.error) CLIENTS[a.client_id] = LOST[a.client_id] = { active_products: [] };
    } else if (a.type === 'demo') {
      Object.assign(DEMO, { busy: false, result: r.demo || null, error: r.error || '' });
      drawDemo();
      if (!$('#demo').open) toast(r.error || 'Агент обработал демо-обращение');
    } else {
      listChanged = true;
      if (r.error) GONE.delete(a.request_id);
      else if (a.type === 'reply') delete ANS[a.request_id];
      toast(r.error || a.done);
    }
  }
  if (sync) flush();
  if (S.id && !cur()) { S.id = null; history.replaceState(null, '', '#' + S.view); }
  if ($('#demo').open && DEMO.result) { const r = demoNow(DEMO.result); if (demoKey(r) !== demoSeen) drawDemo(); }
  if (fresh) fromUrl(); else { if (listChanged) updateList(); drawMetrics(); }
  if (!fresh && face() !== shown) { const a = document.activeElement, at = a?.id === 'answer' && [a.selectionStart, a.selectionEnd]; drawCard(); if (at && $('#answer')) { $('#answer').focus({ preventScroll: true }); $('#answer').setSelectionRange(...at); } }
});
let last = Date.now();
setInterval(() => {
  const now = Date.now(), step = Math.min(now - last, 1000), seen = !$('#desk').hidden && !S.id && S.view === 'tickets' && !document.hidden && !document.querySelector('dialog[open]'); last = now;
  let moved = false;
  for (const [id, h] of HOLD) if (h.until <= now) { HOLD.delete(id); GONE.add(id); ask({ type: 'reply', request_id: id, text: h.text }, 'Ответ отправлен, обращение в архиве'); moved = true; }
  // Отсчёт идёт, только пока оператор видит список
  if (seen) for (const [id, ms] of LEAVE) if (ms <= step) { LEAVE.delete(id); GONE.add(id); moved = true; } else LEAVE.set(id, ms - step);
  if (moved) { updateList(); drawCard(); }
  document.querySelectorAll('[data-left]').forEach(e => { const s = secs(e.dataset.left) + ' с'; if (e.textContent !== s) e.textContent = s; });
}, 200);
addEventListener('beforeunload', e => { if (HOLD.size || [...SENT.values()].some(x => x.type === 'reply')) e.preventDefault(); });
post('streamlit:componentReady', { apiVersion: 1 });
}
