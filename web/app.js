/* K12 英语基准评测台 — 原生 JS，无依赖。
 * 约定：raw / 题干等所有服务端文本一律用 textContent 渲染，绝不使用 innerHTML。
 */
'use strict';

(function () {

  const REFRESH_DEFAULT = 2000;
  const PAGE_SIZE = 50;

  const TYPE_LABELS = {
    'reading': '阅读理解',
    'cloze': '完形填空',
    'seven choose five': '七选五',
    'grammar_fill': '语法填空'
  };

  const TYPE_ORDER = ['reading', 'cloze', 'seven choose five', 'grammar_fill'];

  const STATE_LABELS = {
    pending: '待跑',
    running: '运行中',
    done: '已完成',
    failed: '执行失败',
    reported: '报告失败'
  };

  const JUDGE_LABELS = {
    correct: '正确',
    wrong: '错误',
    blank: '未作答',
    unparsed: '未解析'
  };

  const JUDGE_BADGE = {
    correct: 'badge-green',
    wrong: 'badge-red',
    blank: 'badge-amber',
    unparsed: 'badge-gray'
  };

  const AVAILABILITY = {
    online: { text: '可用', dot: 'dot-green', badge: 'badge-green' },
    degraded: { text: '降级', dot: 'dot-amber', badge: 'badge-amber' },
    offline: { text: '离线', dot: 'dot-red', badge: 'badge-red' },
    unknown: { text: '未知', dot: 'dot-gray', badge: 'badge-gray' }
  };

  const numberFmt = new Intl.NumberFormat('en-US');

  const S = {
    stats: null,
    ok: false,
    error: null,
    lastOkAt: null,
    loading: false,
    autoRefresh: true,
    interval: REFRESH_DEFAULT,
    timer: null,
    seq: 0,
    posting: false,
    drawer: {
      open: false,
      view: 'list',
      model: '',
      status: '',
      page: 1,
      list: null,
      listLoading: false,
      listError: null,
      taskId: null,
      task: null,
      taskLoading: false,
      taskError: null
    }
  };

  const els = {};

  /* ------------------------------------------------------------------ */
  /* 基础工具                                                            */
  /* ------------------------------------------------------------------ */

  function el(tag, opts, children) {
    const node = document.createElement(tag);
    opts = opts || {};
    if (opts.class) node.className = opts.class;
    if (opts.text != null) node.textContent = String(opts.text);
    if (opts.title) node.title = opts.title;
    if (opts.attrs) {
      for (const key of Object.keys(opts.attrs)) {
        const value = opts.attrs[key];
        if (value != null) node.setAttribute(key, String(value));
      }
    }
    if (opts.style) Object.assign(node.style, opts.style);
    if (opts.on) {
      for (const key of Object.keys(opts.on)) node.addEventListener(key, opts.on[key]);
    }
    const list = Array.isArray(children) ? children : (children == null ? [] : [children]);
    for (const child of list) {
      if (child == null || child === false) continue;
      node.append(typeof child === 'string' ? document.createTextNode(child) : child);
    }
    return node;
  }

  function svgIcon(d, size) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', String(size || 16));
    svg.setAttribute('height', String(size || 16));
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', d);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', 'currentColor');
    path.setAttribute('stroke-width', '2');
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('stroke-linejoin', 'round');
    svg.append(path);
    return svg;
  }

  function isNum(value) {
    return value != null && value !== '' && Number.isFinite(Number(value));
  }

  function int(value) {
    return isNum(value) ? numberFmt.format(Math.round(Number(value))) : '—';
  }

  function ratio(value) {
    return isNum(value) ? Number(value) : null;
  }

  function pct(value) {
    const r = ratio(value);
    return r == null ? '—' : (r * 100).toFixed(1) + '%';
  }

  function share(part, total) {
    if (!isNum(part) || !isNum(total) || Number(total) <= 0) return '—';
    return ((Number(part) / Number(total)) * 100).toFixed(1) + '%';
  }

  function dur(ms) {
    const v = ratio(ms);
    if (v == null) return '—';
    return v >= 1000 ? (v / 1000).toFixed(1) + 's' : Math.round(v) + 'ms';
  }

  function pad(n) {
    return String(n).padStart(2, '0');
  }

  function clock(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
  }

  function ago(seconds) {
    const v = ratio(seconds);
    if (v == null) return '—';
    if (v < 1) return '刚刚';
    if (v < 60) return Math.floor(v) + 's 前';
    if (v < 3600) return Math.floor(v / 60) + 'm 前';
    return Math.floor(v / 3600) + 'h 前';
  }

  function timeOfDay(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
  }

  function typeLabel(type) {
    return TYPE_LABELS[type] || type || '未知题型';
  }

  function modelShort(model) {
    if (!model) return '—';
    return String(model).split(':')[0];
  }

  function availabilityOf(entry) {
    const raw = entry && entry.status;
    if (raw && AVAILABILITY[raw]) return { key: raw, meta: AVAILABILITY[raw] };
    if (entry && entry.online === true) return { key: 'online', meta: AVAILABILITY.online };
    if (entry && entry.online === false) return { key: 'offline', meta: AVAILABILITY.offline };
    return { key: 'unknown', meta: AVAILABILITY.unknown };
  }

  function setHidden(node, hidden) {
    if (node) node.hidden = !!hidden;
  }

  function toast(message, isError) {
    els.toast.textContent = message;
    els.toast.className = 'toast' + (isError ? ' is-error' : '');
    setHidden(els.toast, false);
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => setHidden(els.toast, true), 2600);
  }

  /* ------------------------------------------------------------------ */
  /* API                                                                 */
  /* ------------------------------------------------------------------ */

  async function getJSON(path, timeoutMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs || 10000);
    try {
      const res = await fetch(path, {
        signal: controller.signal,
        cache: 'no-store',
        headers: { Accept: 'application/json' }
      });
      if (!res.ok) {
        let detail = '';
        try { detail = (await res.text()).slice(0, 160); } catch (ignored) { /* noop */ }
        throw new Error('HTTP ' + res.status + (detail ? ' · ' + detail : ''));
      }
      return await res.json();
    } catch (err) {
      if (err && err.name === 'AbortError') throw new Error('请求超时');
      if (err instanceof TypeError) throw new Error('网络不可达（后端未启动或已断开）');
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  async function postJSON(path, body) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body)
    });
    let data = null;
    try { data = await res.json(); } catch (ignored) { /* 可能是空响应 */ }
    if (!res.ok) {
      const msg = data && (data.detail || data.error) ? String(data.detail || data.error) : 'HTTP ' + res.status;
      throw new Error(msg);
    }
    return data || {};
  }

  /* ------------------------------------------------------------------ */
  /* 顶栏 / 页面骨架状态                                                  */
  /* ------------------------------------------------------------------ */

  function setActiveTab(nav) {
    for (const btn of document.querySelectorAll('[data-nav]')) {
      btn.classList.toggle('is-active', btn.dataset.nav === nav);
    }
  }

  function renderChrome() {
    const stats = S.stats;
    const run = stats && stats.run;
    const runLabel = (run && (run.label || run.id)) || '本次评测';
    els.runChip.textContent = runLabel;
    els.runChip.title = run && run.id ? 'run ' + run.id : '当前评测 run';

    const paused = !!(stats && stats.paused);
    let stateText = '连接中';
    let dotClass = 'dot-gray';
    if (!S.ok && S.error) {
      stateText = '连接失败';
      dotClass = 'dot-red';
    } else if (stats) {
      if (paused) {
        stateText = '已暂停';
        dotClass = 'dot-amber';
      } else {
        stateText = '运行中';
        dotClass = 'dot-green';
      }
    }
    els.stateChipText.textContent = stateText;
    const dot = els.stateChip.querySelector('.dot');
    if (dot) dot.className = 'dot ' + dotClass;

    const toggle = els.togglePauseBtn;
    toggle.textContent = paused ? '继续' : '暂停';
    toggle.title = paused
      ? '继续派发：/next 恢复返回任务'
      : '暂停后 /next 返回 204，已领走任务照常做完';
    toggle.disabled = !stats || S.posting;
    els.retryFailedBtn.disabled = !stats || S.posting;

    const scope = (stats && stats.scope) || {};
    els.crumbRun.textContent = runLabel;
    const dataset = stats && stats.dataset;
    const crumbParts = [];
    if (isNum(scope.passages)) crumbParts.push(int(scope.passages) + ' 篇');
    if (isNum(scope.items)) crumbParts.push(int(scope.items) + ' 小题');
    if (isNum(scope.models)) crumbParts.push(int(scope.models) + ' 模型');
    els.crumbDataset.textContent = crumbParts.length ? crumbParts.join(' / ') : '数据集未载入';
    if (dataset && dataset.sha256) {
      const full = 'sha256 ' + dataset.sha256;
      els.crumbDataset.title = full;
      els.crumbDataset.append(el('span', { class: 'mono', text: '  sha256 ' + String(dataset.sha256).slice(0, 6) + '…' }));
    }

    els.exportLink.href = '/api/export.csv';
  }

  function renderConnection() {
    const banner = els.errorBanner;
    if (S.error && !S.ok) {
      els.errorText.textContent = '无法连接服务器：' + S.error + '。' + (S.stats ? '页面保留最后一次数据。' : '');
      setHidden(banner, false);
    } else if (S.error && S.ok) {
      els.errorText.textContent = '刷新失败：' + S.error + '。页面保留上一次数据。';
      setHidden(banner, false);
    } else {
      setHidden(banner, true);
    }
  }

  function updateRefreshNote() {
    const pulse = els.refreshPulse;
    if (S.autoRefresh) {
      pulse.className = 'pulse' + (S.ok ? ' is-live' : ' is-stale');
    } else {
      pulse.className = 'pulse' + (S.ok ? '' : ' is-stale');
    }
    let text;
    if (!S.autoRefresh) {
      text = '已暂停轮询' + (S.lastOkAt ? ' · 数据 ' + clock(new Date(S.lastOkAt).toISOString()) : '');
    } else if (!S.ok) {
      text = '轮询 ' + (S.interval / 1000) + 's · 等待连接';
    } else {
      const seconds = S.lastOkAt ? Math.max(0, (Date.now() - S.lastOkAt) / 1000) : null;
      text = '轮询 ' + (S.interval / 1000) + 's · ' + (seconds == null ? '—' : seconds < 2 ? '刚刚更新' : '更新于 ' + clock(new Date(S.lastOkAt).toISOString()));
    }
    els.refreshNote.textContent = text;
  }

  /* ------------------------------------------------------------------ */
  /* KPI                                                                 */
  /* ------------------------------------------------------------------ */

  function renderKpis() {
    const host = els.kpis;
    const stats = S.stats;
    if (!stats) {
      host.replaceChildren(el('div', { class: 'empty', text: '等待 /api/stats…' }));
      return;
    }
    const t = stats.totals || {};
    const scope = stats.scope || {};
    const latency = t.latency_ms || {};

    const itemRuns = Number(t.item_runs || 0);
    const done = Number(t.done || 0);
    const execFailed = isNum(t.failed_items) ? Number(t.failed_items) : 0;
    const timeouts = isNum(t.timeout_items) ? Number(t.timeout_items) : 0;
    const reported = isNum(t.reported_items) ? Number(t.reported_items) : 0;
    const pending = isNum(t.pending_items) ? Number(t.pending_items) : 0;
    const running = isNum(t.running_items) ? Number(t.running_items) : 0;
    const processed = isNum(t.processed_items)
      ? Number(t.processed_items)
      : done + execFailed + reported;
    const unfinished = isNum(t.unfinished) ? Number(t.unfinished) : pending + running;
    const progress = isNum(t.progress)
      ? Number(t.progress)
      : (itemRuns ? processed / itemRuns : null);
    const completion = isNum(t.completion)
      ? Number(t.completion)
      : (itemRuns ? done / itemRuns : null);

    const cards = [
      {
        label: '总评测条目',
        value: int(itemRuns),
        sub: int(scope.items) + ' 小题 × ' + int(scope.models) + ' 模型'
      },
      {
        label: '进度',
        value: pct(progress),
        sub: '已处理 ' + int(processed) + ' / ' + int(itemRuns),
        cls: 'is-accent'
      },
      {
        label: '完成率',
        value: pct(completion),
        sub: '已完成 ' + int(done) + ' / ' + int(itemRuns),
        cls: 'is-good'
      },
      {
        label: '执行失败',
        value: int(execFailed),
        sub: '其中超时 ' + int(timeouts) + ' · 占总量 ' + share(execFailed, itemRuns),
        cls: 'is-warn'
      },
      {
        label: '报告失败',
        value: int(reported),
        sub: '占总量 ' + share(reported, itemRuns),
        cls: 'is-warn'
      },
      {
        label: '未完成',
        value: int(unfinished),
        sub: '待跑 ' + int(pending) + ' · 运行 ' + int(running)
      },
      {
        label: '总正确率',
        value: pct(t.accuracy),
        sub: '正确 ' + int(t.correct) + ' · 错误 ' + int(t.wrong),
        cls: 'is-accent'
      },
      {
        label: '平均响应',
        value: dur(latency.mean != null ? latency.mean : latency.p50),
        sub: 'p50 ' + dur(latency.p50) + ' · p95 ' + dur(latency.p95)
      }
    ];

    host.replaceChildren.apply(host, cards.map(card => el('div', { class: 'kpi ' + (card.cls || '') }, [
      el('div', { class: 'kpi-label', text: card.label }),
      el('div', { class: 'kpi-value', text: card.value }),
      el('div', { class: 'kpi-sub', text: card.sub })
    ])));
  }

  /* ------------------------------------------------------------------ */
  /* 模型表                                                              */
  /* ------------------------------------------------------------------ */

  function renderModels() {
    const host = els.modelsBody;
    const stats = S.stats;
    const models = (stats && Array.isArray(stats.models)) ? stats.models : [];

    els.modelsHint.textContent = models.length ? models.length + ' 个模型 · 按进度排序' : '';

    if (!models.length) {
      host.replaceChildren(el('div', { class: 'empty', text: '尚无模型数据（等待 Agent 注册 name / model）' }));
      return;
    }

    const table = el('table', { class: 'data-table' });
    const headerRow = el('tr');
    for (const label of ['模型', '端点', '可用', '进度 / 完成率', '正确 / 错误', '执行失败', '报告失败', '未完成', '正确率', 'p50 / p95']) {
      headerRow.append(el('th', { text: label }));
    }
    table.append(el('thead', null, headerRow));

    const tbody = el('tbody');
    const total = {
      items: 0, done: 0, correct: 0, wrong: 0,
      failed: 0, reported: 0, unfinished: 0, timeouts: 0
    };

    const progressOf = (model) => {
      const items = Number(model.items || 0);
      if (!items) return 0;
      if (isNum(model.progress)) return Number(model.progress);
      const processed = isNum(model.processed)
        ? Number(model.processed)
        : Number(model.done || 0) + Number(model.failed || 0) + Number(model.reported || 0);
      return Math.min(1, processed / items);
    };
    const sorted = models.slice().sort((a, b) => progressOf(b) - progressOf(a));

    for (const model of sorted) {
      const name = model.model || model.name || '—';
      const agent = model.agent || '—';
      const avail = availabilityOf(model);
      const items = Number(model.items || 0);
      const done = Number(model.done || 0);
      const correct = Number(model.correct || 0);
      const wrong = Number(model.wrong || 0);
      const execFailed = Number(model.failed || 0);
      const timeouts = Number(model.timeouts || 0);
      const reported = Number(model.reported || 0);
      const unfinished = isNum(model.unfinished)
        ? Number(model.unfinished)
        : Number(model.pending || 0) + Number(model.running || 0);
      const progress = progressOf(model);
      const completion = items
        ? (isNum(model.completion) ? Number(model.completion) : done / items)
        : 0;

      total.items += items;
      total.done += done;
      total.correct += correct;
      total.wrong += wrong;
      total.failed += execFailed;
      total.timeouts += timeouts;
      total.reported += reported;
      total.unfinished += unfinished;

      const reason = model.note || model.reason || '';
      const progressCell = el('div', { class: 'cell-progress' }, [
        el('div', {
          class: 'progress' + (progress >= 1 ? ' is-full' : ''),
          attrs: {
            role: 'progressbar',
            'aria-valuenow': String(Math.round(progress * 100)),
            'aria-valuemin': '0',
            'aria-valuemax': '100',
            'aria-label': name + ' 进度 ' + Math.round(progress * 100) + '%，完成率 ' + Math.round(completion * 100) + '%'
          }
        }, el('span', { style: { width: (progress * 100).toFixed(1) + '%' } })),
        el('span', {
          class: 'pct-text',
          text: Math.round(progress * 100) + '% / ' + Math.round(completion * 100) + '%',
          title: '进度 / 完成率'
        })
      ]);

      const row = el('tr', {
        attrs: { tabindex: '0', 'data-fid': 'model:' + name, title: '点击查看 ' + name + ' 的任务明细' }
      }, [
        el('td', null, el('span', { class: 'model-name', text: name })),
        el('td', { class: 'muted', text: agent }),
        el('td', null, el('span', {
          class: 'state-text',
          attrs: reason ? { title: reason } : null
        }, [
          el('span', { class: 'dot ' + avail.meta.dot }),
          el('span', { text: avail.meta.text })
        ])),
        el('td', null, progressCell),
        el('td', { class: 'mono', text: int(correct) + '\u00a0/\u00a0' + int(wrong), title: '正确 / 错误' }),
        el('td', {
          class: 'muted',
          text: int(execFailed),
          title: timeouts ? '其中超时 ' + int(timeouts) : '执行失败（Ollama/网络/超时）'
        }),
        el('td', { class: 'muted', text: int(reported) }),
        el('td', { class: 'muted', text: int(unfinished) }),
        el('td', { class: 'num-strong', text: pct(model.accuracy) }),
        el('td', { class: 'muted', text: dur(model.p50_ms) + '\u00a0/\u00a0' + dur(model.p95_ms), title: 'p50 / p95' })
      ]);

      row.addEventListener('click', () => openDrawer({ model: name }));
      row.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          openDrawer({ model: name });
        }
      });
      tbody.append(row);
    }

    const totalAccuracy = total.done > 0 ? total.correct / total.done : null;
    const totalProgress = total.items > 0 ? (total.done + total.failed + total.reported) / total.items : 0;
    const totalCompletion = total.items > 0 ? total.done / total.items : 0;
    tbody.append(el('tr', { class: 'row-total' }, [
      el('td', { text: '合计（' + models.length + ' 模型）' }),
      el('td', { class: 'faint', text: '—' }),
      el('td', { class: 'faint', text: '—' }),
      el('td', null, el('div', { class: 'cell-progress' }, [
        el('div', {
          class: 'progress' + (totalProgress >= 1 ? ' is-full' : ''),
          attrs: {
            role: 'progressbar',
            'aria-valuenow': String(Math.round(totalProgress * 100)),
            'aria-valuemin': '0',
            'aria-valuemax': '100',
            'aria-label': '合计进度 ' + Math.round(totalProgress * 100) + '%，完成率 ' + Math.round(totalCompletion * 100) + '%'
          }
        }, el('span', { style: { width: (totalProgress * 100).toFixed(1) + '%' } })),
        el('span', {
          class: 'pct-text',
          text: Math.round(totalProgress * 100) + '% / ' + Math.round(totalCompletion * 100) + '%',
          title: '进度 / 完成率'
        })
      ])),
      el('td', { class: 'mono', text: int(total.correct) + '\u00a0/\u00a0' + int(total.wrong), title: '正确 / 错误' }),
      el('td', {
        class: 'muted',
        text: int(total.failed),
        title: total.timeouts ? '其中超时 ' + int(total.timeouts) : '执行失败（Ollama/网络/超时）'
      }),
      el('td', { class: 'muted', text: int(total.reported) }),
      el('td', { text: int(total.unfinished) }),
      el('td', { text: pct(totalAccuracy) }),
      el('td', { class: 'faint', text: '— / —' })
    ]));

    table.append(tbody);

    const foot = el('div', { class: 'table-foot' }, [
      '进度 =（已完成 + 执行失败 + 报告失败）÷ 总条目；完成率 = 已完成 ÷ 总条目；'
      + '正确率 = 正确 ÷ 已完成；超时含在执行失败中，不回队（需手动「重试失败」）；'
      + '进度 / 完成率同一单元格内两个百分数；点行看明细。'
    ]);

    host.replaceChildren(el('div', { class: 'table-wrap' }, table), foot);
  }

  /* ------------------------------------------------------------------ */
  /* 端点卡                                                              */
  /* ------------------------------------------------------------------ */

  function renderAgents() {
    const host = els.agentsBody;
    const stats = S.stats;
    const agents = (stats && Array.isArray(stats.agents)) ? stats.agents : [];
    const models = (stats && Array.isArray(stats.models)) ? stats.models : [];

    els.agentsNote.textContent = agents.length ? countSummary(agents) : '';

    if (!agents.length) {
      host.replaceChildren(el('div', { class: 'empty', text: '尚无 Agent 注册（页面每 2s 自动重试）' }));
      return;
    }

    const list = el('div', { class: 'agent-list' });

    for (const agent of agents) {
      const avail = availabilityOf(agent);
      const modelName = agent.model || (models.find(m => m.agent === agent.name) || {}).model || '—';
      const note = agent.note || agent.reason || '';
      const heart = isNum(agent.last_seen_s)
        ? ago(agent.last_seen_s) + '心跳'
        : (agent.last_seen ? '最后心跳 ' + timeOfDay(agent.last_seen) : '从未心跳');
      const slot = agent.slots && isNum(agent.slots.total)
        ? '槽位 ' + int(agent.slots.used || 0) + '/' + int(agent.slots.total)
        : (isNum(agent.slot) ? '槽位 ' + agent.slot + '/1' : '');

      const children = [
        el('div', { class: 'agent-top' }, [
          el('span', { class: 'dot ' + avail.meta.dot }),
          el('span', { class: 'agent-name', text: agent.name || '未命名' }),
          slot ? el('span', { class: 'agent-slot', text: slot }) : null
        ]),
        el('div', { class: 'agent-line' }, [
          el('span', { text: avail.meta.text }),
          el('span', { class: 'sep', text: '·' }),
          el('span', { text: heart })
        ]),
        el('div', { class: 'agent-line' }, el('span', { class: 'agent-model', text: modelName }))
      ];

      if (note) {
        const isError = avail.key === 'offline' || /失败|错误|OOM|missing|not found/i.test(note);
        children.push(el('div', {
          class: 'agent-note' + (isError ? ' is-error' : ''),
          text: note,
          attrs: { title: note }
        }));
      }

      list.append(el('div', { class: 'agent' }, children));
    }

    const online = agents.filter(a => availabilityOf(a).key === 'online').length;
    const foot = el('div', {
      class: 'agent-foot',
      text: online + ' 台在线 · ' + agents.length + ' 台已注册；离线 60s 后名下 running 自动回队。'
    });

    host.replaceChildren(list, foot);
  }

  function countSummary(agents) {
    const counts = { online: 0, degraded: 0, offline: 0, unknown: 0 };
    for (const agent of agents) counts[availabilityOf(agent).key] += 1;
    const parts = [];
    if (counts.online) parts.push(counts.online + ' 可用');
    if (counts.degraded) parts.push(counts.degraded + ' 降级');
    if (counts.offline) parts.push(counts.offline + ' 离线');
    if (counts.unknown) parts.push(counts.unknown + ' 未知');
    return parts.join(' · ');
  }

  /* ------------------------------------------------------------------ */
  /* 分题型                                                              */
  /* ------------------------------------------------------------------ */

  function renderTypes() {
    const host = els.typesBody;
    const stats = S.stats;
    const types = (stats && Array.isArray(stats.types)) ? stats.types.slice() : [];

    if (!types.length) {
      host.replaceChildren(el('div', { class: 'empty', text: '服务端未提供分题型统计（stats.types）' }));
      return;
    }

    types.sort((a, b) => {
      const ia = TYPE_ORDER.indexOf(a.type);
      const ib = TYPE_ORDER.indexOf(b.type);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });

    const rows = [];
    let doneSum = 0;
    for (const item of types) {
      const done = Number(item.done || 0);
      doneSum += done;
      const accuracy = ratio(item.accuracy);
      rows.push(el('div', { class: 'type-row' }, [
        el('div', { class: 'type-name', text: typeLabel(item.type) }),
        el('div', { class: 'meter', attrs: { role: 'img', 'aria-label': typeLabel(item.type) + ' 正确率 ' + pct(accuracy) } },
          el('span', { style: { width: ((accuracy == null ? 0 : accuracy) * 100).toFixed(1) + '%' } })),
        el('div', { class: 'type-count', text: int(done) }),
        el('div', { class: 'type-pct', text: pct(accuracy) })
      ]));
    }

    const children = [el('div', null, rows)];

    const scoring = stats.scoring && stats.scoring.grammar_fill;
    if (scoring) {
      children.push(el('div', { class: 'scoring-note' }, [
        '语法填空三档：S0 ',
        el('b', { text: pct(scoring.s0) }),
        ' · S1 ',
        el('b', { text: pct(scoring.s1) }),
        ' · S2 ',
        el('b', { text: pct(scoring.s2) }),
        '（S1 为主口径）'
      ]));
    } else {
      children.push(el('div', {
        class: 'scoring-note',
        text: '数字为已完成条目的正确率；题型样本量差异大，跨题型慎比。'
      }));
    }

    children.push(el('div', {
      class: 'table-foot',
      text: '已完成合计 ' + int(doneSum) + ' 小题；正确率 = 正确 ÷ 已完成。'
    }));

    host.replaceChildren.apply(host, children);
  }

  /* ------------------------------------------------------------------ */
  /* 延迟柱状图                                                          */
  /* ------------------------------------------------------------------ */

  function renderLatency() {
    const host = els.latencyBody;
    const stats = S.stats;
    const models = (stats && Array.isArray(stats.models)) ? stats.models : [];

    if (!models.length) {
      host.replaceChildren(el('div', { class: 'empty', text: '尚无响应时间数据' }));
      return;
    }

    const values = models.map(model => {
      const mean = ratio(model.mean_ms);
      return mean != null ? mean : ratio(model.p50_ms);
    });
    const max = Math.max.apply(null, values.filter(v => v != null).concat([0]));

    const bars = el('div', { class: 'bars' });
    for (let i = 0; i < models.length; i++) {
      const model = models[i];
      const value = values[i];
      const height = value == null || max <= 0 ? 0 : Math.max(2, Math.round((value / max) * 100));
      const isSlow = value != null && max > 0 && value === max && models.length > 1;
      bars.append(el('div', { class: 'bar-col' }, [
        el('div', { class: 'bar-value', text: dur(value) }),
        el('div', { class: 'bar-track' }, el('div', {
          class: 'bar' + (isSlow ? '' : ''),
          style: { height: height + '%' },
          attrs: { title: (model.model || '') + ' 平均 ' + dur(value) }
        })),
        el('div', { class: 'bar-label', text: modelShort(model.model) })
      ]));
    }

    host.replaceChildren(bars, el('div', {
      class: 'bars-note',
      text: '按模型已完成任务的平均墙钟时间；27B 是瓶颈，p95 以实测为准。'
    }));
  }

  /* ------------------------------------------------------------------ */
  /* 事件                                                                */
  /* ------------------------------------------------------------------ */

  function renderEvents() {
    const host = els.eventsBody;
    const stats = S.stats;
    const events = (stats && Array.isArray(stats.events)) ? stats.events.slice(0, 8) : [];

    if (!events.length) {
      host.replaceChildren(el('div', { class: 'empty', text: '暂无事件' }));
      return;
    }

    const list = el('div', { class: 'event-list' });
    for (const event of events) {
      const level = event.level === 'error' ? 'is-error' : (event.level === 'warn' ? 'is-warn' : '');
      const dotColor = event.level === 'error' ? 'var(--red)' : (event.level === 'warn' ? 'var(--amber)' : 'var(--blue)');
      list.append(el('div', { class: 'event ' + level }, [
        el('span', { class: 'event-time', text: timeOfDay(event.ts) }),
        el('span', { class: 'event-dot', style: { background: dotColor } }),
        el('span', { class: 'event-msg', text: event.msg || '' })
      ]));
    }
    host.replaceChildren(list);
  }

  /* ------------------------------------------------------------------ */
  /* 页脚校验                                                            */
  /* ------------------------------------------------------------------ */

  function renderFooter() {
    const stats = S.stats;
    if (!stats) {
      els.footerCheck.textContent = '';
      return;
    }
    const t = stats.totals || {};
    const sum = Number(t.correct || 0) + Number(t.wrong || 0);
    const done = Number(t.done || 0);
    const total = Number(t.item_runs || 0);
    const execFailed = Number(t.failed_items || 0);
    const reported = Number(t.reported_items || 0);
    const pending = Number(t.pending_items || 0);
    const running = Number(t.running_items || 0);
    const processed = isNum(t.processed_items)
      ? Number(t.processed_items)
      : done + execFailed + reported;
    const ok1 = sum === done;
    const ok2 = processed + pending + running === total;

    const parts = [];
    parts.push(el('span', { class: ok1 ? 'ok' : 'bad' },
      (ok1 ? '✓' : '⚠') + ' 正确+错误 = 已完成（' + int(sum) + ' / ' + int(done) + '）'));
    parts.push(el('span', { text: ' · ' }));
    parts.push(el('span', { class: ok2 ? 'ok' : 'bad' },
      (ok2 ? '✓' : '⚠') + ' 已处理+未完成 = 总条目（'
        + int(processed + pending + running) + ' / ' + int(total) + '）'));
    els.footerCheck.replaceChildren.apply(els.footerCheck, parts);
  }

  /* ------------------------------------------------------------------ */
  /* 抽屉：任务列表                                                       */
  /* ------------------------------------------------------------------ */

  function fillModelSelect() {
    const select = els.filterModel;
    const stats = S.stats;
    const models = (stats && Array.isArray(stats.models)) ? stats.models.map(m => m.model).filter(Boolean) : [];
    const signature = models.join('|');
    if (select.dataset.signature === signature) {
      select.value = S.drawer.model || '';
      return;
    }
    select.replaceChildren(
      el('option', { text: '全部模型', attrs: { value: '' } }),
      ...models.map(name => el('option', { text: name, attrs: { value: name } }))
    );
    select.dataset.signature = signature;
    select.value = models.indexOf(S.drawer.model) >= 0 ? S.drawer.model : '';
  }

  function openDrawer(options) {
    const d = S.drawer;
    if (!d.open) {
      d.lastFocus = document.activeElement;
    }
    d.open = true;
    d.view = 'list';
    d.model = (options && options.model) ? String(options.model) : '';
    d.status = '';
    d.page = 1;
    d.list = null;
    d.listError = null;
    d.task = null;
    d.taskId = null;
    d.taskError = null;

    setHidden(els.drawer, false);
    setHidden(els.drawerBackdrop, false);
    setHidden(els.drawerToolbar, false);
    setHidden(els.drawerFoot, false);
    document.body.style.overflow = 'hidden';
    setActiveTab('detail');

    fillModelSelect();
    els.filterStatus.value = '';
    els.drawerSub.textContent = d.model ? d.model + ' · 任务明细' : '全部模型 · 任务明细';
    renderDrawerBody();
    renderDrawerFoot();
    els.drawerBody.scrollTop = 0;
    loadTaskList();
    els.drawerClose.focus({ preventScroll: true });
  }

  function closeDrawer() {
    const d = S.drawer;
    d.open = false;
    d.view = 'list';
    d.task = null;
    d.taskId = null;
    setHidden(els.drawer, true);
    setHidden(els.drawerBackdrop, true);
    document.body.style.overflow = '';
    setActiveTab('overview');
    if (d.lastFocus && typeof d.lastFocus.focus === 'function') {
      d.lastFocus.focus({ preventScroll: true });
    }
  }

  async function loadTaskList() {
    const d = S.drawer;
    if (!d.open) return;
    const requestId = (d.listSeq = (d.listSeq || 0) + 1);
    d.listLoading = true;
    d.listError = null;
    renderDrawerBody();
    renderDrawerFoot();

    const params = new URLSearchParams();
    if (d.model) params.set('model', d.model);
    if (d.status) params.set('status', d.status);
    params.set('page', String(d.page));
    params.set('page_size', String(PAGE_SIZE));

    try {
      const data = await getJSON('/api/tasks?' + params.toString());
      if (!d.open || requestId !== d.listSeq) return;
      d.list = data;
      d.page = Number(data.page || d.page);
    } catch (err) {
      if (!d.open || requestId !== d.listSeq) return;
      d.listError = err.message || String(err);
      d.list = null;
    } finally {
      if (d.open && requestId === d.listSeq) {
        d.listLoading = false;
        renderDrawerBody();
        renderDrawerFoot();
        if (d.view === 'list') els.drawerBody.scrollTop = 0;
      }
    }
  }

  function taskStateBadge(state) {
    const key = STATE_LABELS[state] ? state : 'pending';
    const cls = key === 'done' ? 'badge-green'
      : key === 'running' ? 'badge-blue'
        : key === 'failed' ? 'badge-red'
          : key === 'reported' ? 'badge-amber'
            : 'badge-gray';
    return el('span', { class: 'badge ' + cls, text: STATE_LABELS[key] || state || '未知' });
  }

  function renderTaskList() {
    const d = S.drawer;
    if (d.listLoading) {
      return el('div', { class: 'empty', text: '加载任务中…' });
    }
    if (d.listError) {
      return el('div', { class: 'empty' }, [
        el('div', { text: '任务列表加载失败：' + d.listError }),
        el('button', {
          type: 'button', class: 'btn btn-ghost btn-small', text: '重试',
          on: { click: () => loadTaskList() }
        })
      ]);
    }
    const data = d.list;
    if (!data || !Array.isArray(data.items) || !data.items.length) {
      return el('div', { class: 'empty', text: '没有符合条件的任务' });
    }

    const list = el('div', { class: 'task-list' });
    for (const task of data.items) {
      const meta = el('div', { class: 'task-meta' });
      const parts = [];
      if (isNum(task.item_count)) parts.push(int(task.item_count) + ' 小题');
      if (isNum(task.ord)) parts.push('#' + int(task.ord));
      if (task.state === 'done') {
        if (isNum(task.latency_ms)) parts.push(dur(task.latency_ms));
        if (task.finished_at) parts.push(timeOfDay(task.finished_at));
      } else if (task.error) {
        parts.push(String(task.error).slice(0, 80));
      } else if (isNum(task.attempts) && task.attempts > 0) {
        parts.push('已尝试 ' + int(task.attempts) + ' 次');
      }
      parts.forEach((part, index) => {
        if (index) meta.append(el('span', { class: 'sep', text: '·' }));
        meta.append(el('span', { text: part }));
      });

      const side = el('div', { class: 'task-side' });
      if (task.state === 'done') {
        side.append(el('span', { class: 'badge badge-green', text: '正确 ' + int(task.correct) }));
        side.append(el('span', { class: 'badge badge-red', text: '错误 ' + int(task.wrong) }));
        if (task.parse_status && task.parse_status !== 'ok') {
          side.append(el('span', { class: 'badge badge-gray', text: '未解析' }));
        }
      } else {
        side.append(taskStateBadge(task.state));
      }

      const row = el('button', { type: 'button', class: 'task-row' }, [
        el('div', { class: 'task-main' }, [
          el('div', { class: 'task-top' }, [
            el('span', { class: 'badge badge-outline', text: typeLabel(task.type) }),
            isNum(task.thinking_chars) && Number(task.thinking_chars) > 0
              ? el('span', {
                  class: 'badge badge-blue',
                  text: '思维链',
                  title: '思维链 ' + int(task.thinking_chars) + ' 字符'
                })
              : null,
            task.done_reason === 'length'
              ? el('span', { class: 'badge badge-amber', text: '生成截断' })
              : null,
            task.done_reason === 'timeout'
              ? el('span', { class: 'badge badge-amber', text: '执行超时' })
              : null
          ]),
          el('div', { class: 'task-stem', text: task.stem || '（无题干预览）' }),
          meta
        ]),
        side
      ]);
      row.addEventListener('click', () => openTask(task.task_id));
      list.append(row);
    }

    return list;
  }

  function renderDrawerFoot() {
    const d = S.drawer;
    if (!d.open) {
      setHidden(els.drawerFoot, true);
      return;
    }
    const showPager = d.view === 'list';
    setHidden(els.drawerFoot, !showPager);
    setHidden(els.drawerToolbar, !showPager);
    if (!showPager) return;

    const data = d.list;
    const pages = data && isNum(data.pages) ? Math.max(1, Number(data.pages)) : 1;
    const total = data && isNum(data.total) ? Number(data.total) : null;
    els.pageInfo.textContent = (total == null ? '—' : '第 ' + int(d.page) + ' / ' + int(pages) + ' 页 · 共 ' + int(total) + ' 条');
    els.pagePrev.disabled = d.listLoading || d.page <= 1;
    els.pageNext.disabled = d.listLoading || d.page >= pages;
    els.drawerReload.disabled = d.listLoading;
    els.filterModel.disabled = d.listLoading;
    els.filterStatus.disabled = d.listLoading;
  }

  /* ------------------------------------------------------------------ */
  /* 抽屉：单题详情                                                       */
  /* ------------------------------------------------------------------ */

  async function openTask(taskId) {
    const d = S.drawer;
    if (!taskId) return;
    d.view = 'detail';
    d.taskId = taskId;
    d.task = null;
    d.taskError = null;
    d.taskLoading = true;
    renderDrawerBody();
    renderDrawerFoot();
    els.drawerBody.scrollTop = 0;

    try {
      const data = await getJSON('/api/tasks/' + encodeURIComponent(taskId));
      if (!d.open || d.taskId !== taskId) return;
      d.task = data;
    } catch (err) {
      if (!d.open || d.taskId !== taskId) return;
      d.taskError = err.message || String(err);
    } finally {
      if (d.open && d.taskId === taskId) {
        d.taskLoading = false;
        renderDrawerBody();
      }
    }
  }

  function backToList() {
    const d = S.drawer;
    d.view = 'list';
    d.task = null;
    d.taskId = null;
    d.taskError = null;
    renderDrawerBody();
    renderDrawerFoot();
    els.drawerBody.scrollTop = 0;
    loadTaskList();
  }

  function questionList(item) {
    if (!item || !Array.isArray(item.question) || !item.question.length) return [];
    return item.question.map(function (question, index) {
      const options = [];
      for (const key of ['a', 'b', 'c', 'd']) {
        const value = question['option_' + key];
        if (value != null && value !== '') options.push({ key: key.toUpperCase(), text: String(value) });
      }
      const content = question.question_content;
      return {
        n: index + 1,
        stem: content == null || content === '' ? '第 ' + (index + 1) + ' 空' : String(content),
        options: options
      };
    });
  }

  function optionList(item) {
    if (!item) return [];
    const out = [];
    for (const key of ['a', 'b', 'c', 'd', 'e', 'f', 'g']) {
      let value = item['option_' + key];
      if (value == null && item.options && typeof item.options === 'object') value = item.options[key];
      if (value != null && value !== '') out.push({ key: key.toUpperCase(), text: String(value) });
    }
    return out;
  }

  function passageNode(text) {
    const pre = el('pre', { class: 'passage' });
    if (!text) {
      pre.textContent = '（无正文）';
      return pre;
    }
    const parts = String(text).split(/(__\d+__)/g);
    for (const part of parts) {
      if (!part) continue;
      if (/^__\d+__$/.test(part)) {
        pre.append(el('span', { class: 'blank-mark', text: part.replace(/_/g, '') }));
      } else {
        pre.append(document.createTextNode(part));
      }
    }
    return pre;
  }

  function section(title, note, body) {
    const children = [];
    if (note) children.push(el('span', { class: 'section-note', text: note }));
    return el('section', { class: 'section' }, [
      el('div', { class: 'section-head' }, [
        el('h3', { class: 'section-title', text: title }),
        children.length ? children[0] : null
      ]),
      el('div', { class: 'section-body' }, body)
    ]);
  }

  function judgeRows(task) {
    const parsed = task.parsed || {};
    const gold = Array.isArray(task.gold) ? task.gold : [];
    if (Array.isArray(parsed.results) && parsed.results.length) {
      return parsed.results.map(function (row, index) {
        const status = row.status || (row.ok === true ? 'correct' : row.ok === false ? 'wrong' : 'wrong');
        return {
          n: row.n != null ? row.n : (row.idx != null ? row.idx : index + 1),
          pred: row.pred,
          gold: row.gold != null ? row.gold : gold[index],
          status: status
        };
      });
    }
    const answers = Array.isArray(parsed.answers) ? parsed.answers : [];
    return gold.map(function (expected, index) {
      const pred = answers[index];
      let status = 'wrong';
      if (pred == null || pred === '') status = 'blank';
      else if (String(pred).trim() === String(expected).trim()) status = 'correct';
      return { n: index + 1, pred: pred, gold: expected, status: status };
    });
  }

  function doneReasonLabel(reason) {
    const labels = {
      stop: 'stop（正常结束）',
      length: 'length（达到上下文/token 上限，生成被截断）',
      timeout: 'timeout（生成超时，已中止流式生成）'
    };
    return labels[reason] || String(reason);
  }

  /* 思维链（调试/分析）：完整按纯文本渲染，超长由 CSS 的滚动容器承载。
     showEmpty=true 时即使没有思维链也展示区块，明确告诉用户"没采集到"，
     避免看起来像功能缺失。 */
  function thinkingSection(task, showEmpty) {
    const hasThinking = !!task.thinking;
    if (!hasThinking && !showEmpty) return null;
    const box = el('div');
    if (hasThinking) {
      box.append(el('pre', { class: 'raw-box thinking-box', text: String(task.thinking) }));
      if (task.thinking_truncated) {
        box.append(el('div', {
          class: 'raw-meta',
          text: '思维链落库时已截断（原始 ' + int(task.thinking_chars) + ' 字符，上限由 server.thinking_limit 控制）。'
        }));
      }
    } else {
      box.append(el('div', {
        class: 'thinking-empty',
        text: '未采集到思维链（' + (task.model || '当前模型') + '）：该模型可能不输出思考（如 llama3.1），'
          + '或模型机 Agent 尚未更新到会回传 message.thinking 的版本。'
          + '思考模型（如 qwen3、deepseek-r1）且 Agent 已更新时，这里会显示完整思维链。'
          + '如果下方「模型原始输出」里是一大段推理，那是模型正文（content），不是 thinking 字段；'
          + '有些模型即使关闭 thinking 也会把推理写进正文。'
      }));
    }
    const note = hasThinking && isNum(task.thinking_chars)
      ? int(task.thinking_chars) + ' 字符'
      : (hasThinking ? null : '未采集');
    return section('思维链', note, box);
  }

  /* 有真正的逐题判分数据才展示表格：failed 任务可能只有错误信息，不能全按“空作答”算错 */
  function hasJudgeData(task) {
    const parsed = task.parsed || {};
    return (Array.isArray(parsed.results) && parsed.results.length > 0)
      || (Array.isArray(parsed.answers) && parsed.answers.length > 0);
  }

  function failedSection(task, state) {
    const reported = state === 'reported';
    const timedOut = !reported && task.done_reason === 'timeout';
    const box = el('div');
    box.append(el('div', {
      class: 'error-box',
      text: task.error || (reported ? '题目报告失败（没有错误详情）'
        : timedOut ? '任务执行超时（没有错误详情）' : '任务执行失败（没有错误详情）')
    }));
    const hints = [];
    if (isNum(task.attempts)) hints.push('已尝试 ' + int(task.attempts) + ' 次');
    if (task.agent) hints.push('最后领取端点：' + task.agent);
    if (task.quarantined) hints.push('题目已隔离');
    if (timedOut) {
      hints.push(task.raw || task.thinking
        ? '超时前已保留部分输出与思维链（常见原因是模型陷入重复输出）'
        : '超时前没有收到模型输出（Agent 可能未回传或进程已卡死）');
    }
    if (isNum(task.correct) && isNum(task.wrong)
        && (Number(task.correct) + Number(task.wrong)) > 0) {
      hints.push('已有判分：正确 ' + int(task.correct) + ' · 错误 ' + int(task.wrong));
    }
    if (hints.length) {
      box.append(el('div', {
        class: 'raw-meta',
        text: hints.join(' · ') + (reported
          ? '；复核确认题目正常或数据修复后可用 clear_quarantine 解除（报告详情见 /api/issues）。'
          : timedOut
            ? '；超时任务不会自动重排，确认后可点页面顶部「重试失败」手动重跑。'
            : '；关闭详情后可在页面顶部用「重试失败」重排。')
      }));
    }
    return section(
      reported ? '报告失败原因' : timedOut ? '执行超时原因' : '执行失败原因',
      null,
      box
    );
  }

  /* 模型上报题目异常时，展示后端独立结构校验的结果；unconfirmed 也会隔离待复核 */
  function validationSection(task) {
    const parsed = task.parsed || {};
    if (parsed.parse_status !== 'problem') return null;
    const issues = Array.isArray(parsed.validation) ? parsed.validation : [];
    const box = el('div');
    box.append(el('div', {
      class: 'muted',
      text: issues.length
        ? '后端结构校验确认题目有问题（' + issues.length + ' 项）：'
        : '后端结构校验未发现可确认的结构问题；按当前策略题目仍已隔离停派，'
          + '待人工复核或数据修复后用 clear_quarantine 解除。'
    }));
    if (issues.length) {
      const list = el('ul', { class: 'issue-list' });
      for (const issue of issues) list.append(el('li', { text: String(issue) }));
      box.append(list);
    }
    return section('题目结构校验', task.quarantined ? '题目已隔离' : '未隔离', box);
  }

  function renderTaskDetail() {
    const d = S.drawer;
    if (d.taskLoading) {
      return el('div', { class: 'empty', text: '加载任务详情…' });
    }
    if (d.taskError) {
      return el('div', null, [
        el('button', {
          type: 'button', class: 'detail-back', on: { click: backToList }
        }, [svgIcon('M15 18l-6-6 6-6', 14), el('span', { text: '返回列表' })]),
        el('div', { class: 'error-box', text: '任务详情加载失败：' + d.taskError })
      ]);
    }

    const task = d.task;
    if (!task) {
      return el('div', { class: 'empty', text: '没有任务数据' });
    }

    const item = task.item || {};
    const state = task.state || 'pending';
    const header = el('div', { class: 'detail-head' }, [
      el('button', {
        type: 'button', class: 'detail-back', on: { click: backToList }
      }, [svgIcon('M15 18l-6-6 6-6', 14), el('span', { text: '返回列表' })]),
      el('span', { class: 'detail-title', text: typeLabel(task.type || item.type) }),
      taskStateBadge(state),
      el('span', { class: 'badge badge-outline', text: task.model || '—' })
    ]);

    const body = [header];

    const meta = el('dl', { class: 'meta-grid' }, [
      el('div', { class: 'meta-wide' }, [el('dt', { text: '任务' }), el('dd', { class: 'mono', text: task.task_id || '—' })]),
      el('div', null, [el('dt', { text: '题号' }), el('dd', { text: isNum(task.ord) ? '#' + int(task.ord) : '—' })]),
      el('div', null, [el('dt', { text: '小题数' }), el('dd', { text: int(task.item_count != null ? task.item_count : item.item_count) })]),
      el('div', null, [el('dt', { text: '尝试' }), el('dd', { text: int(task.attempts) + ' 次' })]),
      el('div', null, [el('dt', { text: '耗时' }), el('dd', { text: dur(task.latency_ms) })]),
      el('div', null, [el('dt', { text: '完成于' }), el('dd', { text: task.finished_at ? timeOfDay(task.finished_at) : '—' })]),
      el('div', null, [el('dt', { text: '判分' }), el('dd', { text: '正确 ' + int(task.correct) + ' · 错误 ' + int(task.wrong) })]),
      el('div', null, [el('dt', { text: '解析' }), el('dd', { text: task.parse_status || '—' })]),
      task.done_reason
        ? el('div', null, [el('dt', { text: '终止原因' }), el('dd', { text: doneReasonLabel(task.done_reason) })])
        : null
    ]);
    body.push(section('任务状态', null, meta));

    const reported = state === 'reported';
    const failed = state === 'failed';
    const terminalFailure = failed || reported;
    if (state !== 'done' && !terminalFailure) {
      const reasonText = el('p', {
        class: 'muted',
        text: state === 'pending'
          ? '任务在队列中，等待 Agent 领取（' + (task.not_before ? '退避至 ' + timeToClock(task.not_before) : '无退避') + '）。'
          : '任务已被 ' + (task.agent || '某台 Agent') + ' 领取，等待结果回传；超时后直接标记执行失败（不自动回队）。'
      });
      body.push(section(
        '未完成原因',
        null,
        task.error ? el('div', { class: 'error-box', text: String(task.error) }) : reasonText
      ));
      body.push(el('div', {
        class: 'table-foot',
        text: '任务还没有结果；成功后这里会出现题干、标准答案、原始输出与逐题判分。'
          + '执行失败/报告失败的任务会保留题干与标准答案供排查。'
      }));
      return el('div', null, body);
    }

    // 执行失败、报告失败也继续往下渲染：题干、选项、标准答案、原始输出、思维链都是排查依据
    if (terminalFailure) {
      body.push(failedSection(task, state));
      const validation = validationSection(task);
      if (validation) body.push(validation);
    }

    const text = item.text || item.passage || '';
    if (text) {
      body.push(section('语篇正文', isNum(item.item_count) ? null : (item.confidence ? '置信度 ' + item.confidence : null), passageNode(text)));
    }

    const questions = questionList(item);
    const options = optionList(item);
    if (questions.length) {
      const list = el('div');
      for (const question of questions) {
        const children = [el('div', { class: 'q-stem' }, [
          el('span', { class: 'q-no', text: String(question.n) + '.' }),
          document.createTextNode(question.stem || '（无题干）')
        ])];
        if (question.options.length) {
          const ul = el('ul', { class: 'options' });
          for (const option of question.options) {
            ul.append(el('li', null, [
              el('span', { class: 'option-key', text: option.key }),
              document.createTextNode(option.text)
            ]));
          }
          children.push(ul);
        }
        list.append(el('div', { class: 'q-item' }, children));
      }
      body.push(section('题目', questions.length + ' 小题', list));
    } else if (options.length) {
      const ul = el('ul', { class: 'options' });
      for (const option of options) {
        ul.append(el('li', null, [
          el('span', { class: 'option-key', text: option.key }),
          document.createTextNode(option.text)
        ]));
      }
      body.push(section('选项', 'A–' + options[options.length - 1].key, ul));
    }

    const gold = Array.isArray(task.gold) ? task.gold : [];
    if (gold.length) {
      const chips = el('div', { class: 'answer-chips' });
      gold.forEach(function (answer, index) {
        chips.append(el('span', { class: 'chip' }, [
          el('span', { class: 'chip-no', text: String(index + 1) }),
          document.createTextNode(answer == null || answer === '' ? '（空）' : String(answer))
        ]));
      });
      body.push(section('标准答案', task.scoring || null, chips));
    }

    const rows = hasJudgeData(task) ? judgeRows(task) : [];
    if (rows.length) {
      const table = el('table', { class: 'judge-table' });
      const headRow = el('tr');
      for (const label of ['题号', '模型输出', '标准答案', '结果']) headRow.append(el('th', { text: label }));
      table.append(el('thead', null, headRow));
      const tbody = el('tbody');
      let correctCount = 0;
      for (const row of rows) {
        const ok = row.status === 'correct';
        if (ok) correctCount += 1;
        tbody.append(el('tr', { class: ok ? '' : 'is-wrong' }, [
          el('td', { text: String(row.n) }),
          el('td', { class: 'mono', text: row.pred == null || row.pred === '' ? '（空）' : String(row.pred) }),
          el('td', { class: 'mono', text: row.gold == null || row.gold === '' ? '（空）' : String(row.gold) }),
          el('td', null, el('span', {
            class: 'badge ' + (JUDGE_BADGE[row.status] || 'badge-gray'),
            text: JUDGE_LABELS[row.status] || row.status
          }))
        ]));
      }
      table.append(tbody);
      body.push(section('逐题判分', int(correctCount) + ' / ' + int(rows.length) + ' 正确', table));
    }

    const thinking = thinkingSection(task, !terminalFailure);
    if (thinking) body.push(thinking);

    const raw = task.raw;
    const rawSection = el('div');
    if (raw == null || raw === '') {
      rawSection.append(el('div', {
        class: 'muted',
        text: reported
          ? '（报告失败没有模型原始输出）'
          : failed
            ? (task.done_reason === 'timeout'
              ? '（超时前没有收到任何输出；只保留了错误信息）'
              : '（本次执行失败没有模型原始输出）')
            : '（服务器未保留原始输出）'
      }));
    } else {
      rawSection.append(el('pre', { class: 'raw-box', text: String(raw) }));
      if (task.raw_truncated) {
        rawSection.append(el('div', {
          class: 'raw-meta',
          text: (failed || reported)
            ? '原始输出落库时已截断（上限由 server.raw_limit 控制）。'
            : '原始输出落库时已截断（判分用的是完整输出）；上限由 server.raw_limit 控制。'
        }));
      }
    }
    body.push(section('模型原始输出', task.parse_status || null, rawSection));

    return el('div', null, body);
  }

  function timeToClock(iso) {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
  }

  function renderDrawerBody() {
    const d = S.drawer;
    const host = els.drawerBody;
    if (!d.open) {
      host.replaceChildren();
      return;
    }
    if (d.view === 'detail') {
      host.replaceChildren(renderTaskDetail());
      els.drawerSub.textContent = d.taskId || '';
    } else {
      host.replaceChildren(renderTaskList());
      if (d.list) {
        els.drawerSub.textContent = (d.model || '全部模型') + ' · ' + (d.status ? statusLabel(d.status) : '全部状态');
      } else {
        els.drawerSub.textContent = (d.model || '全部模型') + ' · 任务明细';
      }
    }
  }

  function statusLabel(status) {
    if (status === 'unfinished') return '未完成';
    return STATE_LABELS[status] || status;
  }

  /* ------------------------------------------------------------------ */
  /* 设置                                                                */
  /* ------------------------------------------------------------------ */

  function renderSettingsInfo() {
    const stats = S.stats;
    const scope = (stats && stats.scope) || {};
    const dataset = (stats && stats.dataset) || {};
    const t = (stats && stats.totals) || {};
    const rows = [
      ['API', location.origin],
      ['数据集', dataset.name || 'final_dataset'],
      ['sha256', dataset.sha256 || '—'],
      ['prompt', dataset.prompt_version != null ? 'v' + dataset.prompt_version : '—'],
      ['规模', int(scope.passages) + ' 篇 / ' + int(scope.items) + ' 小题 / ' + int(scope.models) + ' 模型'],
      ['条目', int(t.item_runs) + '（已完成 ' + int(t.done) + '）'],
      ['抽查', dataset.excluded_passages != null ? '已排除 ' + int(dataset.excluded_passages) + ' 篇 / ' + int(dataset.excluded_items) + ' 小题' : '—'],
      ['暂停', stats ? (stats.paused ? '是（/next 返回 204）' : '否') : '—'],
      ['更新', S.lastOkAt ? clock(new Date(S.lastOkAt).toISOString()) : '—']
    ];
    const nodes = [];
    for (const pair of rows) {
      nodes.push(el('dt', { text: pair[0] }));
      nodes.push(el('dd', { class: pair[0] === 'sha256' || pair[0] === 'API' ? 'mono' : '', text: pair[1] }));
    }
    els.settingsInfo.replaceChildren.apply(els.settingsInfo, nodes);
  }

  function openSettings() {
    renderSettingsInfo();
    els.optAutoRefresh.checked = S.autoRefresh;
    els.optInterval.value = String(S.interval);
    setActiveTab('settings');
    if (typeof els.settings.showModal === 'function') {
      els.settings.showModal();
    } else {
      els.settings.setAttribute('open', '');
    }
  }

  function applySettings() {
    S.autoRefresh = !!els.optAutoRefresh.checked;
    const next = Number(els.optInterval.value);
    S.interval = Number.isFinite(next) && next >= 500 ? next : REFRESH_DEFAULT;
    els.modelsCard.querySelector('.card-note').textContent = '每 ' + (S.interval / 1000) + ' s 轮询';
    if (!S.autoRefresh) {
      clearTimeout(S.timer);
    } else {
      scheduleRefresh();
    }
    updateRefreshNote();
    toast(S.autoRefresh ? '已开启轮询 · 每 ' + (S.interval / 1000) + ' s' : '已暂停轮询（可点「立即重试」或刷新页面）');
  }

  /* ------------------------------------------------------------------ */
  /* 控制按钮                                                            */
  /* ------------------------------------------------------------------ */

  async function control(action) {
    if (S.posting) return;
    S.posting = true;
    renderChrome();
    try {
      const result = await postJSON('/api/control', { action: action });
      let message;
      if (action === 'pause') message = '已暂停：/next 返回 204，已领走任务照常做完';
      else if (action === 'start') message = '已继续派发任务';
      else if (action === 'retry_failed') {
        const n = result.affected != null ? result.affected : result.retried;
        message = n != null ? '已把 ' + int(n) + ' 条失败任务改回 pending' : '已重排失败任务';
      } else if (action === 'rescore') {
        const n = result.affected != null ? result.affected : result.rescored;
        message = n != null ? '已重新判分 ' + int(n) + ' 条已完成任务' : '已重新判分';
      } else {
        message = '已完成：' + action;
      }
      toast(message, false);
    } catch (err) {
      toast('操作失败：' + (err.message || err), true);
    } finally {
      S.posting = false;
      renderChrome();
    }
    await refresh();
    if (S.drawer.open && S.drawer.view === 'list') loadTaskList();
  }

  /* ------------------------------------------------------------------ */
  /* 轮询                                                                */
  /* ------------------------------------------------------------------ */

  function rememberFocus() {
    const active = document.activeElement;
    if (!active || active === document.body) return null;
    return active.dataset && active.dataset.fid ? active.dataset.fid : null;
  }

  function restoreFocus(id) {
    if (!id) return;
    const node = document.querySelector('[data-fid="' + id.replace(/"/g, '\\"') + '"]');
    if (node && typeof node.focus === 'function') node.focus({ preventScroll: true });
  }

  function renderAll() {
    const focus = rememberFocus();
    renderChrome();
    renderKpis();
    renderModels();
    renderAgents();
    renderTypes();
    renderLatency();
    renderEvents();
    renderFooter();
    renderConnection();
    updateRefreshNote();
    if (S.drawer.open) fillModelSelect();
    restoreFocus(focus);
  }

  function scheduleRefresh() {
    clearTimeout(S.timer);
    if (!S.autoRefresh) return;
    S.timer = setTimeout(tick, S.interval);
  }

  function tick() {
    if (S.loading) {
      scheduleRefresh();
      return;
    }
    refresh();
  }

  async function refresh() {
    const seq = ++S.seq;
    S.loading = true;
    updateRefreshNote();
    try {
      const stats = await getJSON('/api/stats');
      if (seq !== S.seq) return;
      S.stats = stats;
      S.ok = true;
      S.error = null;
      S.lastOkAt = Date.now();
      renderAll();
      if (S.drawer.open && S.drawer.view === 'list' && !S.drawer.listLoading) renderDrawerFoot();
    } catch (err) {
      if (seq !== S.seq) return;
      S.ok = false;
      S.error = err && err.message ? err.message : String(err);
      renderChrome();
      renderConnection();
    } finally {
      if (seq === S.seq) {
        S.loading = false;
        updateRefreshNote();
        scheduleRefresh();
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* 绑定                                                                */
  /* ------------------------------------------------------------------ */

  function cacheElements() {
    els.runChip = document.getElementById('runChip');
    els.stateChip = document.getElementById('stateChip');
    els.stateChipText = document.getElementById('stateChipText');
    els.togglePauseBtn = document.getElementById('togglePauseBtn');
    els.retryFailedBtn = document.getElementById('retryFailedBtn');
    els.exportLink = document.getElementById('exportLink');
    els.crumbRun = document.getElementById('crumbRun');
    els.crumbDataset = document.getElementById('crumbDataset');
    els.refreshNote = document.getElementById('refreshNote');
    els.refreshPulse = document.getElementById('refreshPulse');
    els.errorBanner = document.getElementById('errorBanner');
    els.errorText = document.getElementById('errorText');
    els.errorRetryBtn = document.getElementById('errorRetryBtn');
    els.kpis = document.getElementById('kpis');
    els.modelsCard = document.getElementById('modelsCard');
    els.modelsHint = document.getElementById('modelsHint');
    els.modelsBody = document.getElementById('modelsBody');
    els.agentsBody = document.getElementById('agentsBody');
    els.agentsNote = document.getElementById('agentsNote');
    els.typesBody = document.getElementById('typesBody');
    els.latencyBody = document.getElementById('latencyBody');
    els.eventsBody = document.getElementById('eventsBody');
    els.footerCheck = document.getElementById('footerCheck');

    els.drawer = document.getElementById('drawer');
    els.drawerBackdrop = document.getElementById('drawerBackdrop');
    els.drawerClose = document.getElementById('drawerClose');
    els.drawerSub = document.getElementById('drawerSub');
    els.drawerBody = document.getElementById('drawerBody');
    els.drawerToolbar = document.getElementById('drawerToolbar');
    els.drawerFoot = document.getElementById('drawerFoot');
    els.drawerMeta = document.getElementById('drawerMeta');
    els.drawerReload = document.getElementById('drawerReload');
    els.filterModel = document.getElementById('filterModel');
    els.filterStatus = document.getElementById('filterStatus');
    els.pagePrev = document.getElementById('pagePrev');
    els.pageNext = document.getElementById('pageNext');
    els.pageInfo = document.getElementById('pageInfo');

    els.settings = document.getElementById('settingsDialog');
    els.settingsForm = document.getElementById('settingsForm');
    els.settingsInfo = document.getElementById('settingsInfo');
    els.optAutoRefresh = document.getElementById('optAutoRefresh');
    els.optInterval = document.getElementById('optInterval');
    els.rescoreBtn = document.getElementById('rescoreBtn');

    els.toast = document.getElementById('toast');
  }

  function bindEvents() {
    els.togglePauseBtn.addEventListener('click', function () {
      const paused = !!(S.stats && S.stats.paused);
      control(paused ? 'start' : 'pause');
    });

    els.retryFailedBtn.addEventListener('click', function () { control('retry_failed'); });
    els.errorRetryBtn.addEventListener('click', function () { refresh(); });

    for (const btn of document.querySelectorAll('[data-nav]')) {
      btn.addEventListener('click', function () {
        const nav = btn.dataset.nav;
        if (nav === 'overview') {
          setActiveTab('overview');
          window.scrollTo({ top: 0, behavior: 'smooth' });
        } else if (nav === 'models') {
          setActiveTab('models');
          els.modelsCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
        } else if (nav === 'agents') {
          setActiveTab('agents');
          document.getElementById('agentsCard').scrollIntoView({ behavior: 'smooth', block: 'center' });
        } else if (nav === 'detail') {
          openDrawer({ model: '' });
        } else if (nav === 'settings') {
          openSettings();
        }
      });
    }

    els.drawerClose.addEventListener('click', closeDrawer);
    els.drawerBackdrop.addEventListener('click', closeDrawer);

    els.drawerReload.addEventListener('click', function () { loadTaskList(); });
    els.pagePrev.addEventListener('click', function () {
      if (!S.drawer.listLoading && S.drawer.page > 1) {
        S.drawer.page -= 1;
        loadTaskList();
      }
    });
    els.pageNext.addEventListener('click', function () {
      const pages = S.drawer.list && isNum(S.drawer.list.pages) ? Number(S.drawer.list.pages) : 1;
      if (!S.drawer.listLoading && S.drawer.page < pages) {
        S.drawer.page += 1;
        loadTaskList();
      }
    });
    els.filterModel.addEventListener('change', function () {
      S.drawer.model = els.filterModel.value;
      S.drawer.page = 1;
      loadTaskList();
    });
    els.filterStatus.addEventListener('change', function () {
      S.drawer.status = els.filterStatus.value;
      S.drawer.page = 1;
      loadTaskList();
    });

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && S.drawer.open && !els.settings.open) {
        closeDrawer();
        return;
      }
      if (event.key !== 'Tab' || !S.drawer.open) return;
      const focusables = els.drawer.querySelectorAll(
        'button:not([disabled]), [href], select:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])'
      );
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    });

    els.optAutoRefresh.addEventListener('change', applySettings);
    els.optInterval.addEventListener('change', applySettings);
    els.rescoreBtn.addEventListener('click', function () { control('rescore'); });

    els.settings.addEventListener('close', function () {
      setActiveTab('overview');
    });

    document.addEventListener('visibilitychange', function () {
      if (!document.hidden && S.autoRefresh) refresh();
    });
  }

  function boot() {
    cacheElements();
    bindEvents();
    updateRefreshNote();
    renderConnection();
    refresh();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }

})();
