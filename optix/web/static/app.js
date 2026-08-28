/* =====================================================================
   OptiX - logique du dashboard
   ===================================================================== */
'use strict';

/* ------------------------------------------------------------ palette */
const C = {
  s1: '#3987e5', s2: '#d95926', s3: '#199e70', s4: '#c98500',
  s5: '#d55181', s6: '#008300', s7: '#9085e9', s8: '#e66767',
  good: '#0ca30c', warn: '#fab219', serious: '#ec835a', crit: '#d03b3b',
  surface: '#1a1a19', surface2: '#222220', grid: '#2f2f2c',
  text: '#ffffff', text2: '#c3c2b7', muted: '#8a8a80',
};

/* Attribution FIXE : une entite garde sa couleur et son style de trait,
   quels que soient les filtres actifs. */
const MODEL_STYLE = {
  marche:   { color: C.s1, dash: 'solid',   name: 'Marche' },
  svi:      { color: C.s2, dash: 'solid',   name: 'SVI' },
  sabr:     { color: C.s3, dash: 'dash',    name: 'SABR' },
  heston:   { color: C.s4, dash: 'dot',     name: 'Heston' },
  localvol: { color: C.s5, dash: 'dashdot', name: 'Vol locale (Dupire)' },
  bs_flat:  { color: C.s7, dash: 'longdash',name: 'Black-Scholes (vol plate)' },
};

/* Rampe sequentielle bleue (magnitude) - clair vers fonce */
const SEQ_BLUE = [
  [0.00, '#cde2fb'], [0.17, '#9ec5f4'], [0.34, '#6da7ec'],
  [0.50, '#3987e5'], [0.67, '#256abf'], [0.84, '#184f95'], [1.00, '#0d366b']];
/* Rampe divergente bleu <-> rouge, gris neutre au centre */
const DIVERGING = [
  [0.00, '#d03b3b'], [0.25, '#e66767'], [0.48, '#4a4a46'],
  [0.52, '#4a4a46'], [0.75, '#6da7ec'], [1.00, '#0d366b']];

/* --------------------------------------------------------- mise en page */
function layout(extra = {}) {
  return Object.assign({
    paper_bgcolor: C.surface,
    plot_bgcolor: C.surface,
    font: { color: C.text2, family: 'system-ui, sans-serif', size: 11.5 },
    margin: { l: 58, r: 22, t: 68, b: 46 },
    hovermode: 'closest',
    hoverlabel: { bgcolor: C.surface2, bordercolor: C.grid,
                  font: { color: C.text, family: 'monospace', size: 11 } },
    xaxis: { gridcolor: C.grid, zerolinecolor: C.grid, linecolor: C.grid },
    yaxis: { gridcolor: C.grid, zerolinecolor: C.grid, linecolor: C.grid },
    /* Le titre vit dans l'espace "container" (au-dessus de la marge) et la
       legende juste au-dessus de la zone de trace : les deux ne peuvent plus
       se chevaucher, quelle que soit la longueur du titre. */
    legend: { bgcolor: 'rgba(0,0,0,0)', font: { size: 11 },
              orientation: 'h', y: 1.0, yanchor: 'bottom', x: 0, xanchor: 'left' },
    title: { font: { size: 12.5, color: C.text2 }, x: 0, xanchor: 'left',
             yref: 'container', y: 0.97, yanchor: 'top' },
  }, extra);
}
const CONF = { displayModeBar: true, responsive: true, displaylogo: false,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'] };

function scene(zTitle) {
  return {
    xaxis: { title: { text: 'log-moneyness k' }, gridcolor: C.grid,
             backgroundcolor: C.surface, showbackground: true, zerolinecolor: C.muted },
    yaxis: { title: { text: 'maturite (ans)' }, gridcolor: C.grid,
             backgroundcolor: C.surface, showbackground: true },
    zaxis: { title: { text: zTitle }, gridcolor: C.grid,
             backgroundcolor: C.surface, showbackground: true },
    camera: { eye: { x: 1.45, y: -1.45, z: 0.62 } },
    aspectmode: 'manual',
    aspectratio: { x: 1.25, y: 1.25, z: 0.9 },
  };
}

/* --------------------------------------------------------------- etat */
const S = {
  index: 'SPX', source: 'auto', quoteDate: '', heston: 1, lv: 1,
  spot: null, currency: '', multiplier: 1, tick: 0.05,
  summary: null, chain: null, maturities: null, signals: null,
  legs: [], expiries: [], busy: false,
};

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v))
  ? '&mdash;' : Number(v).toLocaleString('fr-FR',
      { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v))
  ? '&mdash;' : (100 * v).toFixed(d) + ' %';

function params(extra = {}) {
  const p = new URLSearchParams(Object.assign({
    index: S.index, source: S.source,
    heston_enabled: S.heston ? 'true' : 'false',
    localvol_enabled: S.lv ? 'true' : 'false',
  }, S.quoteDate ? { quote_date: S.quoteDate } : {}, extra));
  return p.toString();
}
function bodyParams(extra = {}) {
  return Object.assign({
    index: S.index, source: S.source,
    heston_enabled: S.heston ? 'true' : 'false',
    localvol_enabled: S.lv ? 'true' : 'false',
  }, S.quoteDate ? { quote_date: S.quoteDate } : {}, extra);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const t = await r.text();
  try { return JSON.parse(t); }
  catch (e) { throw new Error('reponse invalide : ' + t.slice(0, 300)); }
}
const get = (path, extra) => api('/api/' + path + '?' + params(extra));
const post = (path, body) => api('/api/' + path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(bodyParams(body || {})) });

function setStat(msg, cls) {
  const c = $('statChip');
  c.textContent = msg;
  c.className = 'chip' + (cls ? ' ' + cls : '');
}
function overlay(on, step) {
  $('overlay').classList.toggle('show', !!on);
  if (step) $('loadStep').textContent = step;
}
function exportCsv(what, fmt2) {
  window.location = '/api/export/' + what + '?' + params(fmt2 ? { fmt: fmt2 } : {});
}

/* ---------------------------------------------------------- tableaux */
function renderTable(el, rows, cols, opts = {}) {
  if (!rows || !rows.length) {
    el.innerHTML = '<tbody><tr><td class="dim">aucune donnee</td></tr></tbody>';
    return;
  }
  const head = '<thead><tr>' + cols.map((c, i) =>
    `<th data-i="${i}">${c.label}</th>`).join('') + '</tr></thead>';
  const body = '<tbody>' + rows.map(r => '<tr>' + cols.map(c => {
    let v = r[c.key];
    let cls = c.cls || '';
    let txt;
    if (c.render) txt = c.render(v, r);
    else if (v === null || v === undefined) txt = '<span class="dim">&mdash;</span>';
    else if (c.type === 'pct') txt = pct(v, c.d ?? 2);
    else if (c.type === 'num') txt = fmt(v, c.d ?? 2);
    else txt = String(v);
    if (c.signed && typeof v === 'number') cls += v > 0 ? ' pos' : (v < 0 ? ' neg' : '');
    return `<td class="${cls}">${txt}</td>`;
  }).join('') + '</tr>').join('') + '</tbody>';
  el.innerHTML = head + body;
  // tri au clic sur l'entete
  el.querySelectorAll('th').forEach(th => th.onclick = () => {
    const i = +th.dataset.i, key = cols[i].key;
    const dir = th.dataset.dir === 'asc' ? -1 : 1;
    el.querySelectorAll('th').forEach(x => delete x.dataset.dir);
    th.dataset.dir = dir === 1 ? 'asc' : 'desc';
    const sorted = rows.slice().sort((a, b) => {
      const x = a[key], y = b[key];
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))) * dir;
    });
    renderTable(el, sorted, cols, opts);
  });
}

function tiles(el, items) {
  el.innerHTML = items.map(t => `
    <div class="tile ${t.cls || ''}">
      <div class="label">${t.label}</div>
      <div class="value">${t.value}</div>
      <div class="hint">${t.hint || ''}</div>
    </div>`).join('');
}

/* ==================================================================== */
/*  Lancement de l'analyse                                              */
/* ==================================================================== */
async function runAnalysis(force) {
  if (S.busy) return;
  S.busy = true;
  S.index = $('selIndex').value;
  S.source = $('selSource').value;
  S.quoteDate = $('inQuoteDate').value.trim();
  S.heston = +$('selHeston').value;
  S.lv = +$('selLV').value;
  overlay(true, 'demarrage');
  setStat('calcul en cours', 'warn');
  try {
    const j = await post('analyze', { force: !!force });
    if (j.error) throw new Error(j.error);
    let state = 'running';
    while (state === 'running') {
      await new Promise(r => setTimeout(r, 400));
      const st = await api('/api/job/' + j.job);
      state = st.state;
      overlay(true, st.progress || '...');
    }
    await loadSummary();
    await loadMarket();
    setStat('analyse a jour', 'ok');
  } catch (e) {
    setStat('erreur : ' + e.message, 'crit');
    alert('Echec de l\'analyse : ' + e.message);
  } finally {
    overlay(false); S.busy = false;
  }
}

async function loadSummary() {
  const s = await get('summary');
  S.summary = s;
  S.currency = s.currency; S.multiplier = s.multiplier;
  if (s.chain) {
    S.spot = s.chain.spot;
    $('spotBadge').innerHTML =
      `${s.index_name} &nbsp;<b>${fmt(s.chain.spot, 2)}</b> ${s.currency}` +
      ` &nbsp;<span class="muted">au ${s.chain.quote_date}</span>`;
    $('sourceChip').textContent = 'source : ' + s.chain.source;
    $('sourceChip').className = 'chip ' +
      (s.chain.source === 'synthetique' ? 'warn' : 'ok');
  }
  $('timeChip').textContent = Object.entries(s.timings || {})
    .reduce((a, [, v]) => a + v, 0).toFixed(1) + ' s de calcul';
  $('multHint').textContent = `1 point = ${fmt(s.multiplier, 0)} ${s.currency}`;
  // pre-remplissage du pricer
  if (S.spot && !$('pS').value) {
    $('pS').value = Math.round(S.spot);
    $('pK').value = Math.round(S.spot);
    $('pR').value = (100 * (s.r_implied || 0.03)).toFixed(2);
    $('pQ').value = (100 * (s.q_implied || 0.01)).toFixed(2);
    $('pEx').value = s.exercise;
  }
  // selecteurs de surface
  const opts = [['marche', 'Marche (vol implicite cotee)'], ['svi', 'SVI'],
                ['sabr', 'SABR'], ['heston', 'Heston'], ['localvol', 'Vol locale (Dupire)']];
  ['selSurfA', 'selSurfB'].forEach((id, i) => {
    const sel = $(id);
    if (sel.options.length) return;
    opts.forEach(([v, l]) => sel.add(new Option(l, v)));
    sel.value = i === 0 ? 'marche' : 'svi';
  });
  renderDiagnostics(s);
}

function renderDiagnostics(s) {
  const t = [];
  if (s.chain) {
    t.push({ label: 'Options chargees', value: fmt(s.chain.n_options, 0),
             hint: `${s.chain.n_expiries} echeances, ${s.chain.n_strikes} strikes` });
    t.push({ label: 'Points de surface', value: fmt(s.n_surface_points || 0, 0),
             hint: 'vol implicite inversee avec succes' });
  }
  t.push({ label: 'Taux implicite', value: pct(s.r_implied, 2), cls: 'accent',
           hint: 'extrait de la parite call-put' });
  t.push({ label: 'Dividende implicite', value: pct(s.q_implied, 2),
           hint: 'idem, sans hypothese de catalogue' });
  tiles($('marketTiles'), t);

  const notes = [];
  if (s.chain && s.chain.source === 'synthetique') {
    notes.push(['warn', 'Donnees simulees. La surface est realiste mais fabriquee : ' +
      'les signaux affiches servent a valider l\'outil, pas a trader. ' +
      'Charge un fichier OptionsDX dans l\'onglet Donnees pour passer en reel.']);
  }
  if (s.svi) {
    const cal = s.svi.calendar ? s.svi.calendar.n_violations : 0;
    notes.push([cal === 0 && s.svi.butterfly_free ? '' : 'warn',
      `SVI : ${s.svi.n_slices} tranches, erreur moyenne ` +
      `${(100 * s.svi.rmse_vol_moyen).toFixed(2)} point de vol ` +
      `(max ${(100 * s.svi.rmse_vol_max).toFixed(2)}). ` +
      `Arbitrage papillon : ${s.svi.butterfly_free ? 'aucun' : 'PRESENT'}. ` +
      `Arbitrage calendaire : ${cal === 0 ? 'aucun' : cal + ' croisement(s)'}.`]);
  }
  if (s.heston) {
    const h = s.heston;
    notes.push([h.rmse_vol > 0.02 ? 'warn' : '',
      `Heston : erreur ${(100 * h.rmse_vol).toFixed(2)} point de vol ` +
      `(max ${(100 * h.max_err_vol).toFixed(2)}). ` +
      `vol instantanee ${(100 * h.vol_instantanee).toFixed(1)} %, ` +
      `vol de long terme ${(100 * h.vol_long_terme).toFixed(1)} %, ` +
      `rho = ${h.rho.toFixed(3)}, xi = ${h.xi.toFixed(3)}. ` +
      `Condition de Feller ${h.feller ? 'respectee' : 'violee'} ` +
      `(ratio ${h.feller_ratio.toFixed(2)}) : ` +
      (h.feller ? 'la variance reste strictement positive.'
                : 'la variance peut toucher zero, ce qui est courant sur les indices.')]);
  }
  if (s.localvol) {
    notes.push([s.localvol.arbitrage_flag ? 'crit' : '',
      `Vol locale : grille ${s.localvol.n_t} x ${s.localvol.n_x}, ` +
      `denominateur de Dupire minimal ${s.localvol.denom_min.toFixed(3)} ` +
      (s.localvol.arbitrage_flag
        ? '(NEGATIF : la surface implicite contient un arbitrage papillon).'
        : '(positif partout, la surface est admissible).')]);
  }
  if (s.errors && Object.keys(s.errors).length) {
    notes.push(['crit', 'Etapes en echec : ' +
      Object.entries(s.errors).map(([k, v]) => `${k} (${v})`).join(' ; ')]);
  }
  const html = notes.map(([cls, txt]) => `<div class="note ${cls}">${txt}</div>`).join('');
  document.querySelectorAll('#surfDiag').forEach(e => e.innerHTML = html);
  let host = $('marketNotes');
  if (!host) {
    host = document.createElement('div');
    host.id = 'marketNotes';
    $('marketTiles').after(host);
  }
  host.innerHTML = html;
}

/* ==================================================================== */
/*  Onglet Marche                                                       */
/* ==================================================================== */
async function loadMarket() {
  const m = await get('maturities');
  S.maturities = m.rows;
  S.expiries = m.rows.map(r => r.expiry);
  ['selChainExp', 'selSmileExp'].forEach(id => {
    const sel = $(id);
    sel.innerHTML = (id === 'selChainExp' ? '<option value="">Toutes</option>' : '') +
      m.rows.map(r => `<option value="${r.expiry}">${r.expiry} (${Math.round(r.dte)} j)</option>`).join('');
    if (id === 'selSmileExp' && m.rows.length) sel.selectedIndex = Math.min(3, m.rows.length - 1);
  });

  renderTable($('tblMaturities'), m.rows, [
    { key: 'expiry', label: 'Echeance' },
    { key: 'dte', label: 'Jours', type: 'num', d: 0 },
    { key: 'forward', label: 'Forward', type: 'num' },
    { key: 'basis_pct', label: 'Base / spot', type: 'pct', d: 3, signed: true },
    { key: 'df', label: 'Actualisation', type: 'num', d: 5 },
    { key: 'r_implied', label: 'r implicite', type: 'pct' },
    { key: 'q_implied', label: 'q implicite', type: 'pct' },
    { key: 'atm_iv', label: 'Vol ATM', type: 'pct' },
    { key: 'skew', label: 'Skew (d.vol/dk)', type: 'num', d: 3, signed: true },
    { key: 'convexity', label: 'Convexite', type: 'num', d: 3 },
    { key: 'n_pairs', label: 'Paires C/P', type: 'num', d: 0 },
    { key: 'fit_r2', label: 'R2 parite', type: 'num', d: 5 },
    { key: 'n_options', label: 'Options', type: 'num', d: 0 },
    { key: 'volume', label: 'Volume', type: 'num', d: 0 },
    { key: 'method', label: 'Methode' },
  ]);

  // --- structure par terme ---
  const term = await get('term');
  const traces = [];
  if (term.market && term.market.length) {
    traces.push({
      x: term.market.map(r => r.dte), y: term.market.map(r => 100 * r.atm_iv),
      name: 'Marche', mode: 'lines+markers', type: 'scatter',
      line: { color: C.s1, width: 2 }, marker: { size: 8, color: C.s1 },
      hovertemplate: '%{x:.0f} j - %{y:.2f} %<extra>Marche</extra>' });
  }
  [['svi', C.s2, 'solid'], ['sabr', C.s3, 'dash'], ['heston', C.s4, 'dot']].forEach(([k, col, dash]) => {
    if (term[k] && term[k].length) traces.push({
      x: term[k].map(r => 365 * r.T), y: term[k].map(r => 100 * r.atm_iv),
      name: MODEL_STYLE[k].name, mode: 'lines', type: 'scatter',
      line: { color: col, width: 2, dash },
      hovertemplate: '%{x:.0f} j - %{y:.2f} %<extra>' + MODEL_STYLE[k].name + '</extra>' });
  });
  Plotly.react('plotTerm', traces, layout({
    title: { text: 'Volatilite a la monnaie par maturite (%)' },
    xaxis: { title: { text: 'jours jusqu\'a l\'echeance' }, type: 'log',
             tickvals: [1, 7, 14, 30, 60, 91, 182, 365, 547, 730, 1095],
             ticktext: ['1', '7', '14', '30', '60', '91', '182', '365', '547', '730', '1095'],
             gridcolor: C.grid, linecolor: C.grid },
    yaxis: { title: { text: 'volatilite implicite (%)' }, gridcolor: C.grid, linecolor: C.grid },
  }), CONF);

  Plotly.react('plotFwd', [
    { x: m.rows.map(r => r.dte), y: m.rows.map(r => 100 * r.r_implied),
      name: 'Taux r implicite', type: 'scatter', mode: 'lines+markers',
      line: { color: C.s1, width: 2 }, marker: { size: 7 },
      hovertemplate: '%{x:.0f} j - r = %{y:.2f} %<extra></extra>' },
    { x: m.rows.map(r => r.dte), y: m.rows.map(r => 100 * r.q_implied),
      name: 'Dividende q implicite', type: 'scatter', mode: 'lines+markers',
      line: { color: C.s2, width: 2, dash: 'dash' }, marker: { size: 7, symbol: 'square' },
      hovertemplate: '%{x:.0f} j - q = %{y:.2f} %<extra></extra>' },
  ], layout({
    title: { text: 'Taux et dividende implicites, extraits de la parite call-put (%)' },
    xaxis: { title: { text: 'jours jusqu\'a l\'echeance' }, gridcolor: C.grid, linecolor: C.grid },
    yaxis: { title: { text: '% annualise' }, gridcolor: C.grid, linecolor: C.grid },
  }), CONF);

  await loadChain();
}

async function loadChain() {
  const c = await get('chain', {
    expiry: $('selChainExp').value, cp: $('selChainCP').value,
    otm_only: $('chkOtm').checked ? '1' : '0' });
  S.chain = c.rows; S.tick = c.tick_size;
  const has = (k) => c.rows.length && c.rows[0][k] !== undefined;
  const cols = [
    { key: 'expiry', label: 'Echeance' },
    { key: 'dte', label: 'J', type: 'num', d: 0 },
    { key: 'strike', label: 'Strike', type: 'num', d: 0 },
    { key: 'cp', label: 'C/P', render: v => `<span class="badge ${v.toLowerCase()}">${v}</span>` },
    { key: 'moneyness', label: 'K/S', type: 'num', d: 3 },
    { key: 'bid', label: 'Bid', type: 'num' },
    { key: 'ask', label: 'Ask', type: 'num' },
    { key: 'mid', label: 'Mid', type: 'num' },
    { key: 'spread_pct', label: 'Fourchette', type: 'pct', d: 1 },
    { key: 'volume', label: 'Volume', type: 'num', d: 0 },
    { key: 'open_interest', label: 'Pos. ouverte', type: 'num', d: 0 },
    { key: 'iv', label: 'Vol impl.', type: 'pct' },
    { key: 'iv_spread', label: 'Vol bid-ask', type: 'pct' },
    { key: 'delta', label: 'Delta', type: 'num', d: 4 },
    { key: 'gamma', label: 'Gamma', type: 'num', d: 6 },
    { key: 'vega', label: 'Vega', type: 'num', d: 3 },
    { key: 'theta', label: 'Theta/j', type: 'num', d: 4 },
  ];
  if (has('px_bs_svi')) cols.push(
    { key: 'px_bs_svi', label: 'SVI', type: 'num' },
    { key: 'edge_vol_bs_svi', label: 'Ecart vol SVI', type: 'pct', signed: true });
  if (has('px_heston')) cols.push(
    { key: 'px_heston', label: 'Heston', type: 'num' },
    { key: 'edge_vol_heston', label: 'Ecart vol Heston', type: 'pct', signed: true });
  if (has('px_localvol')) cols.push({ key: 'px_localvol', label: 'Vol locale', type: 'num' });
  if (has('px_sabr')) cols.push({ key: 'px_sabr', label: 'SABR', type: 'num' });
  renderTable($('tblChain'), c.rows, cols);
}

/* ==================================================================== */
/*  Onglet Pricer                                                       */
/* ==================================================================== */
function pricerBody() {
  return {
    S: +$('pS').value, K: +$('pK').value, T: (+$('pDte').value) / 365,
    r: (+$('pR').value) / 100, q: (+$('pQ').value) / 100,
    sigma: (+$('pVol').value) / 100, cp: $('pCp').value,
    exercise: $('pEx').value, tree_steps: +$('pSteps').value,
    mc_paths: +$('pPaths').value, use_calibrated: $('pCal').checked,
  };
}

async function doPrice() {
  setStat('valorisation...', 'warn');
  const res = await post('price', pricerBody());
  if (res.error) { setStat(res.error, 'crit'); return; }
  const names = Object.keys(res.models);
  const rows = names.map(n => Object.assign({ modele: n.replace(/_/g, ' ') }, res.models[n]));

  const ref = res.models.black_scholes ? res.models.black_scholes.price : rows[0].price;
  // Deux familles distinctes : meme dynamique que Black-Scholes (l'ecart n'est
  // qu'une erreur numerique) ou dynamique differente (l'ecart est economique).
  const isAlt = (n) => /heston|vol locale/.test(n);
  const numer = rows.filter(r => !isAlt(r.modele));
  const alt = rows.filter(r => isAlt(r.modele));
  const bar = (rs, name, color) => ({
    type: 'bar', orientation: 'h', name,
    y: rs.map(r => r.modele), x: rs.map(r => r.price - ref),
    marker: { color, line: { color: C.surface, width: 2 } },
    hovertemplate: '%{y}<br>prix %{customdata:.4f}<br>ecart %{x:+.4f}<extra>' + name + '</extra>',
    customdata: rs.map(r => r.price),
  });
  Plotly.react('plotPricer', [
    bar(numer, 'ecart numerique', C.s1),
    bar(alt, 'ecart economique', C.s2),
  ], layout({
    // Legende sous le graphe : les etiquettes sont trop longues pour tenir
    // au-dessus sans mordre sur le titre.
    legend: { orientation: 'h', y: -0.22, yanchor: 'top', x: 0, xanchor: 'left',
              bgcolor: 'rgba(0,0,0,0)', font: { size: 11 } },
    title: { text: `Ecart au prix Black-Scholes (${fmt(ref, 4)} points d'indice)` },
    margin: { l: 175, r: 22, t: 68, b: 86 },
    xaxis: { title: { text: 'ecart en points d\'indice' }, gridcolor: C.grid, zerolinecolor: C.muted },
    yaxis: { gridcolor: C.grid, automargin: true },
  }), CONF);

  renderTable($('tblPricer'), rows, [
    { key: 'modele', label: 'Modele' },
    { key: 'price', label: 'Prix (pts)', type: 'num', d: 4 },
    { key: 'contract_value', label: '1 contrat (' + res.currency + ')', type: 'num', d: 0 },
    { key: 'delta', label: 'Delta', type: 'num', d: 4 },
    { key: 'gamma', label: 'Gamma', type: 'num', d: 6 },
    { key: 'vega', label: 'Vega', type: 'num', d: 3 },
    { key: 'theta', label: 'Theta/j', type: 'num', d: 4 },
    { key: 'rho', label: 'Rho', type: 'num', d: 3 },
    { key: 'std_err', label: 'Err. type MC', type: 'num', d: 4 },
    { key: 'note', label: 'Remarque' },
  ]);
  setStat('valorisation faite', 'ok');
}

async function doConvergence() {
  setStat('etude de convergence...', 'warn');
  const b = pricerBody();
  const res = await post('convergence', b);
  const byM = {};
  res.rows.forEach(r => { (byM[r.methode] = byM[r.methode] || []).push(r); });
  const colors = { CRR: C.s1, JR: C.s2, TIAN: C.s3, LR: C.s4, 'Monte Carlo': C.s5 };
  const dashes = { CRR: 'solid', JR: 'dash', TIAN: 'dot', LR: 'dashdot', 'Monte Carlo': 'solid' };
  const traces = Object.entries(byM).map(([m, rows]) => ({
    x: rows.map(r => r.n), y: rows.map(r => Math.abs(r.erreur)),
    name: m, type: 'scatter', mode: 'lines+markers',
    line: { color: colors[m] || C.s8, width: 2, dash: dashes[m] || 'solid' },
    marker: { size: 7 },
    hovertemplate: 'n = %{x}<br>erreur absolue %{y:.3e}<extra>' + m + '</extra>',
  }));
  Plotly.react('plotConv', traces, layout({
    title: { text: `Erreur absolue vs reference (${fmt(res.reference, 5)} points)` },
    xaxis: { title: { text: 'pas d\'arbre ou trajectoires' }, type: 'log', gridcolor: C.grid },
    yaxis: { title: { text: 'erreur absolue (points d\'indice)' }, type: 'log', gridcolor: C.grid },
  }), CONF);
  setStat('convergence calculee', 'ok');
}

/* ==================================================================== */
/*  Onglet Surfaces                                                     */
/* ==================================================================== */
let LAST_SURF = {};
async function drawSurfaces() {
  setStat('calcul des surfaces...', 'warn');
  const a = $('selSurfA').value, b = $('selSurfB').value;
  const ga = await get('surface', { model: a });
  if (ga.error) { setStat(ga.error, 'crit'); return; }
  const [gb, pts] = await Promise.all([
    get('surface', { model: b }),
    $('chkPoints').checked
      ? get('surface_points', { k_span: ga.k_span, t_max: ga.T[ga.T.length - 1] })
      : Promise.resolve(null)]);
  LAST_SURF = { a: ga, b: gb };
  if (gb.error) { setStat(gb.error, 'crit'); return; }

  const all = [].concat(...ga.z, ...gb.z).filter(v => v !== null);
  const zmin = Math.min(...all), zmax = Math.max(...all);

  const mk = (g, div, showbar) => {
    const traces = [{
      type: 'surface', x: g.k, y: g.T, z: g.z,
      colorscale: SEQ_BLUE, cmin: zmin, cmax: zmax,
      showscale: showbar,
      colorbar: { title: { text: 'vol %', side: 'right' }, thickness: 12, len: 0.7,
                  outlinewidth: 0, tickfont: { color: C.text2, size: 10 } },
      contours: { z: { show: true, usecolormap: true, project: { z: false },
                       highlightcolor: C.text2, width: 1 } },
      hovertemplate: 'k = %{x:.3f}<br>T = %{y:.3f} an<br>vol = %{z:.2f} %<extra></extra>',
      name: g.label,
    }];
    if (pts) traces.push({
      type: 'scatter3d', mode: 'markers',
      x: pts.k, y: pts.T, z: pts.iv,
      marker: { size: 2.6, color: C.s2, line: { width: 0 } },
      name: 'cotations', showlegend: true,
      hovertemplate: 'K = %{customdata[0]:.0f} - %{customdata[1]} j<br>' +
                     'vol cotee %{z:.2f} %<extra></extra>',
      customdata: pts.strike.map((s, i) => [s, Math.round(pts.dte[i])]),
    });
    Plotly.react(div, traces, layout({
      title: { text: g.label }, scene: scene('volatilite (%)'),
      margin: { l: 4, r: 4, t: 44, b: 4 },
      legend: { orientation: 'h', y: 0.02, x: 0, font: { size: 10 } },
    }), CONF);
  };
  mk(ga, 'plotSurfA', false); mk(gb, 'plotSurfB', true);

  // --- carte des ecarts ---
  const diff = ga.z.map((row, i) => row.map((v, j) =>
    (v === null || gb.z[i][j] === null) ? null : v - gb.z[i][j]));
  const flat = [].concat(...diff).filter(v => v !== null);
  const amp = Math.max(0.2, ...flat.map(Math.abs));
  const masked = ga.n_masked || 0;
  if (masked) {
    const host = document.querySelector('#surfDiag');
    if (host) host.insertAdjacentHTML('afterbegin',
      `<div class="note">Zone laissee vide : ${masked} noeuds de grille situes ` +
      `au-dela des strikes reellement cotes pour leur maturite. Les modeles ` +
      `savent y repondre, mais aucune option n'y est negociable : extrapoler ` +
      `y donnerait des pics de volatilite sans contrepartie de marche.</div>`);
  }
  Plotly.react('plotSurfDiff', [{
    type: 'surface', x: ga.k, y: ga.T, z: diff,
    colorscale: DIVERGING, cmin: -amp, cmax: amp,
    colorbar: { title: { text: 'ecart<br>(pts de vol)', side: 'right' }, thickness: 12,
                len: 0.7, outlinewidth: 0, tickfont: { color: C.text2, size: 10 } },
    hovertemplate: 'k = %{x:.3f}<br>T = %{y:.3f}<br>ecart %{z:+.3f} pt<extra></extra>',
  }], layout({
    title: { text: `${ga.label} moins ${gb.label} (points de volatilite)` },
    scene: scene('ecart (pts de vol)'), margin: { l: 4, r: 4, t: 44, b: 4 },
  }), CONF);
  setStat('surfaces tracees', 'ok');
}

/* ==================================================================== */
/*  Onglet Smile                                                        */
/* ==================================================================== */
async function drawSmile() {
  setStat('calcul du smile...', 'warn');
  const s = await get('smile', { expiry: $('selSmileExp').value });
  if (s.error) { setStat(s.error, 'crit'); return; }

  const pts = s.market_points;
  const traces = [];
  // fourchette bid/ask en volatilite : barre verticale par point
  traces.push({
    x: pts.map(p => p.k), y: pts.map(p => p.iv), name: 'Marche (mid)',
    type: 'scatter', mode: 'markers',
    marker: { size: 8, color: C.s1, symbol: pts.map(p => p.cp === 'C' ? 'circle' : 'diamond'),
              line: { color: C.surface, width: 2 } },
    error_y: {
      type: 'data', symmetric: false,
      array: pts.map(p => (p.iv_ask ?? p.iv) - p.iv),
      arrayminus: pts.map(p => p.iv - (p.iv_bid ?? p.iv)),
      color: C.muted, thickness: 1, width: 2 },
    customdata: pts.map(p => [p.strike, p.cp, p.iv_bid, p.iv_ask, p.volume]),
    hovertemplate: 'K = %{customdata[0]:.0f} (%{customdata[1]})<br>' +
      'vol mid %{y:.2f} %<br>bid %{customdata[2]:.2f} / ask %{customdata[3]:.2f} %<br>' +
      'volume %{customdata[4]:.0f}<extra></extra>',
  });
  [['svi', C.s2, 'solid'], ['sabr', C.s3, 'dash'], ['heston', C.s4, 'dot'],
   ['localvol', C.s5, 'dashdot']].forEach(([k, col, dash]) => {
    if (!s[k]) return;
    traces.push({
      x: s.k_grid, y: s[k], name: MODEL_STYLE[k].name, type: 'scatter', mode: 'lines',
      line: { color: col, width: 2, dash },
      hovertemplate: 'k = %{x:.3f}<br>%{y:.2f} %<extra>' + MODEL_STYLE[k].name + '</extra>',
    });
  });
  Plotly.react('plotSmile', traces, layout({
    title: { text: `Smile du ${s.expiry} (${Math.round(s.dte)} jours) - ` +
             `forward ${fmt(s.forward, 1)} ${s.currency}` },
    xaxis: { title: { text: 'log-moneyness  k = ln(K/F)' }, gridcolor: C.grid,
             zerolinecolor: C.muted, zerolinewidth: 1 },
    yaxis: { title: { text: 'volatilite implicite (%)' }, gridcolor: C.grid },
  }), CONF);

  if (s.svi_density) {
    const neg = s.svi_density.some(v => v < 0);
    Plotly.react('plotDensity', [{
      x: s.k_grid, y: s.svi_density, type: 'scatter', mode: 'lines',
      fill: 'tozeroy', line: { color: C.s2, width: 2 },
      fillcolor: 'rgba(217,89,38,.18)',
      hovertemplate: 'k = %{x:.3f}<br>densite %{y:.4f}<extra></extra>', name: 'densite',
    }], layout({
      title: { text: neg ? 'Densite NEGATIVE quelque part : arbitrage papillon'
                         : 'Densite positive partout : surface admissible' },
      xaxis: { title: { text: 'k' }, gridcolor: C.grid, zerolinecolor: C.muted },
      yaxis: { gridcolor: C.grid, zerolinecolor: C.muted },
      margin: { l: 52, r: 18, t: 62, b: 40 },
    }), CONF);
  }

  const p = s.svi_params, q = s.sabr_params;
  $('smileParams').innerHTML = `
    ${p ? `<div class="card" style="margin:0 0 10px;background:var(--surface-2)">
      <b style="color:${C.s2}">SVI</b> &mdash; w(k) = a + b [ &rho;(k&minus;m) + &radic;((k&minus;m)&sup2; + &sigma;&sup2;) ]
      <dl class="kv" style="margin-top:8px">
        <dt>a</dt><dd>${fmt(p.a, 6)}</dd>
        <dt>b</dt><dd>${fmt(p.b, 6)}</dd>
        <dt>rho</dt><dd>${fmt(p.rho, 4)} <span class="muted">(pente du skew)</span></dd>
        <dt>m</dt><dd>${fmt(p.m, 4)}</dd>
        <dt>sigma</dt><dd>${fmt(p.sigma, 4)} <span class="muted">(largeur du sourire)</span></dd>
        <dt>erreur</dt><dd>${(100 * p.rmse_vol).toFixed(3)} pt de vol sur ${p.n_points} points</dd>
        <dt>papillon</dt><dd>${p.butterfly_free ? 'aucun arbitrage' : 'ARBITRAGE'}
          (min g = ${fmt(p.min_durrleman, 4)})</dd>
      </dl></div>` : ''}
    ${q ? `<div class="card" style="margin:0;background:var(--surface-2)">
      <b style="color:${C.s3}">SABR</b> &mdash; dF = &alpha; F<sup>&beta;</sup> dW
      <dl class="kv" style="margin-top:8px">
        <dt>alpha</dt><dd>${fmt(q.alpha, 5)}</dd>
        <dt>beta</dt><dd>${fmt(q.beta, 2)} <span class="muted">(fixe, non calibre)</span></dd>
        <dt>rho</dt><dd>${fmt(q.rho, 4)} <span class="muted">(skew)</span></dd>
        <dt>nu</dt><dd>${fmt(q.nu, 4)} <span class="muted">(vol de la vol)</span></dd>
        <dt>erreur</dt><dd>${(100 * q.rmse_vol).toFixed(3)} pt de vol</dd>
      </dl></div>` : ''}`;
  setStat('smile trace', 'ok');
}

/* ==================================================================== */
/*  Onglet Signaux                                                      */
/* ==================================================================== */
async function findSignals() {
  setStat('recherche de signaux...', 'warn');
  const body = {
    reference_model: $('sgModel').value || 'bs_svi',
    min_vol_edge: (+$('sgVolEdge').value) / 100,
    edge_vs_half_spread: +$('sgHalf').value,
    min_volume: +$('sgVol').value,
    min_open_interest: +$('sgOi').value,
    max_spread_pct: (+$('sgSpread').value) / 100,
    min_dte: +$('sgDteMin').value, max_dte: +$('sgDteMax').value,
    contracts: +$('sgQty').value, capital: +$('sgCapital').value,
    require_executable: $('sgExec').checked, otm_only: $('sgOtm').checked,
  };
  const res = await post('signals', body);
  if (res.error) { setStat(res.error, 'crit'); return; }
  S.signals = res.rows;

  const sel = $('sgModel');
  if (!sel.options.length && res.available_models) {
    res.available_models.forEach(m => sel.add(new Option(res.model_labels[m] || m, m)));
    sel.value = 'bs_svi';
  }

  const sm = res.summary;
  tiles($('sigTiles'), [
    { label: 'Opportunites', value: sm.n || 0, cls: 'accent',
      hint: `sur ${sm.n_candidates || 0} options examinees` },
    { label: 'Achats / ventes', value: `${sm.n_achat || 0} / ${sm.n_vente || 0}`,
      hint: 'sous-valorisees / sur-valorisees' },
    { label: 'Ecart cumule', value: fmt(sm.edge_total_ccy || 0, 0) + ' ' + res.currency,
      cls: 'good', hint: `sur ${body.contracts} contrat(s) par ligne` },
    { label: 'Ecart median', value: sm.edge_median_vol ? (100 * sm.edge_median_vol).toFixed(2) + ' pt' : '&mdash;',
      hint: 'en points de volatilite' },
  ]);

  // --- carte des ecarts ---
  const buy = res.rows.filter(r => r.side === 'ACHAT');
  const sell = res.rows.filter(r => r.side === 'VENTE');
  const mk = (rows, name, color) => ({
    x: rows.map(r => r.dte), y: rows.map(r => 100 * r.edge_vol),
    name, type: 'scatter', mode: 'markers',
    marker: { size: rows.map(r => 8 + r.score_100 / 5), color,
              line: { color: C.surface, width: 2 },
              symbol: rows.map(r => r.cp === 'C' ? 'circle' : 'diamond') },
    customdata: rows.map(r => [r.strike, r.cp, r.score_100, r.edge_ccy, r.conviction]),
    hovertemplate: 'K = %{customdata[0]:.0f} (%{customdata[1]}) - %{x:.0f} j<br>' +
      'ecart %{y:.2f} pt de vol<br>gain theorique %{customdata[3]:,.0f} ' + res.currency +
      '<br>conviction %{customdata[4]} (%{customdata[2]:.0f}/100)<extra>' + name + '</extra>',
  });
  Plotly.react('plotSignals', [mk(buy, 'Achat', C.s1), mk(sell, 'Vente', C.s8)],
    layout({
      title: { text: 'Ecart en volatilite par maturite (taille = conviction)' },
      xaxis: { title: { text: 'jours jusqu\'a l\'echeance' }, gridcolor: C.grid },
      yaxis: { title: { text: 'ecart (points de volatilite)' }, gridcolor: C.grid },
    }), CONF);

  // --- filtres rejetants ---
  const rej = Object.entries(sm.rejects || {}).sort((a, b) => b[1] - a[1]);
  Plotly.react('plotRejects', [{
    type: 'bar', orientation: 'h',
    y: rej.map(r => r[0]), x: rej.map(r => r[1]),
    marker: { color: C.s1, line: { color: C.surface, width: 2 } },
    hovertemplate: '%{y} : %{x} options ecartees<extra></extra>',
  }], layout({
    title: { text: 'Options ecartees par filtre' },
    margin: { l: 165, r: 22, t: 68, b: 42 },
    xaxis: { title: { text: 'nombre d\'options' }, gridcolor: C.grid },
    yaxis: { gridcolor: C.grid, automargin: true },
  }), CONF);

  renderTable($('tblSignals'), res.rows, [
    { key: 'side', label: 'Sens',
      render: v => `<span class="badge ${v === 'ACHAT' ? 'buy' : 'sell'}">${v}</span>` },
    { key: 'conviction', label: 'Conviction' },
    { key: 'score_100', label: 'Score', type: 'num', d: 0 },
    { key: 'expiry', label: 'Echeance' },
    { key: 'dte', label: 'J', type: 'num', d: 0 },
    { key: 'strike', label: 'Strike', type: 'num', d: 0 },
    { key: 'cp', label: 'C/P', render: v => `<span class="badge ${v.toLowerCase()}">${v}</span>` },
    { key: 'bid', label: 'Bid', type: 'num' },
    { key: 'ask', label: 'Ask', type: 'num' },
    { key: 'exec_price', label: 'Prix exec.', type: 'num' },
    { key: 'fair', label: 'Juste valeur', type: 'num' },
    { key: 'edge_points', label: 'Ecart (pts)', type: 'num', signed: true },
    { key: 'iv_exec', label: 'Vol exec.', type: 'pct' },
    { key: 'iv_fair', label: 'Vol juste', type: 'pct' },
    { key: 'edge_vol', label: 'Ecart vol', type: 'pct', signed: true },
    { key: 'half_spread_vol', label: 'Demi-fourchette', type: 'pct' },
    { key: 'n_confirmations', label: 'Modeles OK', type: 'num', d: 0 },
    { key: 'edge_ccy', label: 'Gain (' + res.currency + ')', type: 'num', d: 0, signed: true },
    { key: 'hedge_units', label: 'Couverture (unites)', type: 'num', d: 2 },
    { key: 'vega_position', label: 'Vega position', type: 'num', d: 1 },
    { key: 'theta_position', label: 'Theta/j', type: 'num', d: 1, signed: true },
    { key: 'volume', label: 'Volume', type: 'num', d: 0 },
    { key: 'open_interest', label: 'Pos. ouv.', type: 'num', d: 0 },
  ]);

  $('sigDetail').innerHTML = res.rows.slice(0, 6).map(r => `
    <div class="note ${r.side === 'ACHAT' ? '' : 'warn'}">
      <b>${r.ticket}</b><br>${r.rationale}<br>
      <span class="muted small">Couverture : ${r.hedge_units > 0 ? 'acheter' : 'vendre'}
      ${fmt(Math.abs(r.hedge_units), 2)} unite(s) d'indice
      (${fmt(Math.abs(r.hedge_notional), 0)} ${res.currency}). ${r.carry || ''}</span>
    </div>`).join('');
  setStat(`${res.rows.length} signal(aux)`, res.rows.length ? 'ok' : '');
}

/* ==================================================================== */
/*  Onglet Arbitrage                                                    */
/* ==================================================================== */
async function findArb() {
  setStat('recherche d\'arbitrages...', 'warn');
  const res = await get('arbitrage', {
    min_gain_ticks: $('arbTicks').value, min_volume: $('arbVol').value });
  const by = res.by_type || [];
  Plotly.react('plotArb', [{
    type: 'bar', x: by.map(r => r.type), y: by.map(r => r['count']),
    marker: { color: C.s2, line: { color: C.surface, width: 2 } },
    text: by.map(r => r['count']), textposition: 'outside',
    textfont: { color: C.text2 },
    customdata: by.map(r => [r.sum, r.max]),
    hovertemplate: '%{x}<br>%{y} cas<br>gain cumule %{customdata[0]:.1f} pts<extra></extra>',
  }], layout({
    title: { text: 'Violations detectees par famille' },
    xaxis: { gridcolor: C.grid, automargin: true },
    yaxis: { title: { text: 'nombre de cas' }, gridcolor: C.grid },
    margin: { l: 52, r: 18, t: 68, b: 70 },
  }), CONF);

  renderTable($('tblArb'), res.rows, [
    { key: 'type', label: 'Type' },
    { key: 'expiry', label: 'Echeance' },
    { key: 'strike', label: 'Strike', type: 'num', d: 0 },
    { key: 'gain_points', label: 'Gain (pts)', type: 'num', d: 3 },
    { key: 'gain_ccy', label: 'Gain (' + res.currency + ')', type: 'num', d: 0 },
    { key: 'volume', label: 'Volume min.', type: 'num', d: 0 },
    { key: 'detail', label: 'Detail' },
    { key: 'jambes', label: 'Jambes' },
  ]);
  setStat(res.n + ' violation(s)', res.n ? 'warn' : 'ok');
}

/* ==================================================================== */
/*  Onglet Risque                                                       */
/* ==================================================================== */
async function drawGreeks() {
  setStat('profils de risque...', 'warn');
  const res = await post('greeks_profile', Object.assign(pricerBody(),
    { span: 0.25, n: 141 }));
  const p = res.spot_profile;
  const g = [['delta', C.s1, 'solid'], ['gamma', C.s2, 'solid'],
             ['vega', C.s3, 'dash'], ['theta', C.s4, 'dot']];
  // Une seule echelle : on normalise chaque grecque par son maximum absolu.
  // (Un second axe y serait la pire facon de superposer des grandeurs
  //  d'ordres differents.)
  const traces = g.map(([k, col, dash]) => {
    const mx = Math.max(...p.map(r => Math.abs(r[k]))) || 1;
    return {
      x: p.map(r => r.S), y: p.map(r => r[k] / mx),
      name: k + ' (norme)', type: 'scatter', mode: 'lines',
      line: { color: col, width: 2, dash },
      customdata: p.map(r => r[k]),
      hovertemplate: 'S = %{x:.0f}<br>' + k + ' = %{customdata:.5f}<extra></extra>',
    };
  });
  Plotly.react('plotGreeksS', traces, layout({
    title: { text: 'Grecques en fonction du niveau de l\'indice (chacune normalisee a 1)' },
    xaxis: { title: { text: 'niveau de l\'indice' }, gridcolor: C.grid },
    yaxis: { title: { text: 'valeur relative' }, gridcolor: C.grid, zerolinecolor: C.muted },
  }), CONF);

  const d = res.time_decay;
  Plotly.react('plotDecay', [{
    x: d.map(r => r.dte), y: d.map(r => r.price), name: 'Prix',
    type: 'scatter', mode: 'lines', line: { color: C.s1, width: 2 },
    hovertemplate: '%{x:.0f} j restants<br>prix %{y:.3f} pts<extra></extra>',
  }], layout({
    title: { text: 'Erosion de la valeur a mesure que l\'echeance approche' },
    xaxis: { title: { text: 'jours restants' }, autorange: 'reversed', gridcolor: C.grid },
    yaxis: { title: { text: 'prix (points d\'indice)' }, gridcolor: C.grid },
  }), CONF);
  setStat('profils traces', 'ok');
}

function renderLegs() {
  renderTable($('tblLegs'), S.legs.map((l, i) => Object.assign({ i }, l)), [
    { key: 'i', label: '#', type: 'num', d: 0 },
    { key: 'qty', label: 'Quantite', type: 'num', d: 0, signed: true },
    { key: 'cp', label: 'C/P' },
    { key: 'K', label: 'Strike', type: 'num', d: 0 },
    { key: 'T', label: 'T (ans)', type: 'num', d: 4 },
    { key: 'sigma', label: 'Vol', type: 'pct' },
    { key: 'entry_price', label: 'Prix d\'entree (0 = valeur du jour)', type: 'num' },
    { key: 'i', label: '', render: (v) =>
      `<button class="ghost small" onclick="removeLeg(${v})">retirer</button>` },
  ]);
}
function removeLeg(i) { S.legs.splice(i, 1); renderLegs(); }
window.removeLeg = removeLeg;

async function drawScenario() {
  if (!S.legs.length) { alert('Ajoute au moins une jambe.'); return; }
  setStat('scenarios...', 'warn');
  const res = await post('scenario', {
    S: +$('pS').value, legs: S.legs,
    spot_span: (+$('scSpot').value) / 100, vol_span: (+$('scVol').value) / 100,
    days_forward: +$('scDays').value, n_s: 41, n_v: 21 });
  if (res.error) { setStat(res.error, 'crit'); return; }
  const amp = Math.max(...[].concat(...res.pnl).map(Math.abs)) || 1;
  Plotly.react('plotScenario', [{
    type: 'heatmap', x: res.S, y: res.vol_mult.map(v => 100 * (v - 1)), z: res.pnl,
    colorscale: DIVERGING, zmid: 0, zmin: -amp, zmax: amp,
    colorbar: { title: { text: 'P&L<br>' + res.currency, side: 'right' }, thickness: 12,
                outlinewidth: 0, tickfont: { color: C.text2, size: 10 } },
    hovertemplate: 'indice %{x:.0f}<br>choc de vol %{y:+.0f} %<br>' +
                   'P&L %{z:,.0f} ' + res.currency + '<extra></extra>',
  }], layout({
    title: { text: `P&L a ${res.days_forward} jour(s), en ${res.currency}` },
    xaxis: { title: { text: 'niveau de l\'indice' }, gridcolor: C.grid },
    yaxis: { title: { text: 'choc de volatilite (%)' }, gridcolor: C.grid },
  }), CONF);

  Plotly.react('plotPayoff', [{
    x: res.S, y: res.payoff, type: 'scatter', mode: 'lines',
    line: { color: C.s1, width: 2 }, name: 'a l\'echeance',
    hovertemplate: 'indice %{x:.0f}<br>P&L %{y:,.0f} ' + res.currency + '<extra></extra>',
  }, {
    x: res.S, y: res.pnl[Math.floor(res.vol_mult.length / 2)], type: 'scatter',
    mode: 'lines', line: { color: C.s2, width: 2, dash: 'dash' },
    name: `dans ${res.days_forward} j, vol inchangee`,
    hovertemplate: 'indice %{x:.0f}<br>P&L %{y:,.0f} ' + res.currency + '<extra></extra>',
  }], layout({
    title: { text: 'Profil de gain' },
    xaxis: { title: { text: 'niveau de l\'indice' }, gridcolor: C.grid },
    yaxis: { title: { text: 'P&L (' + res.currency + ')' }, gridcolor: C.grid,
             zerolinecolor: C.muted, zerolinewidth: 1 },
  }), CONF);
  setStat('scenarios calcules', 'ok');
}

/* ==================================================================== */
/*  Onglet Donnees                                                      */
/* ==================================================================== */
async function loadData() {
  const d = await api('/api/data/status');
  $('dataDir').innerHTML = `Dossier surveille : <b class="mono">${d.optionsdx_dir}</b>
    &mdash; ${d.optionsdx_count} fichier(s) detecte(s).
    ${d.yahoo_available ? 'yfinance est installe (source d\'appoint disponible).'
                        : 'yfinance n\'est pas installe : <span class="mono">pip install yfinance</span>'}`;
  renderTable($('tblFiles'), d.optionsdx_files, [
    { key: 'name', label: 'Fichier' },
    { key: 'size_mb', label: 'Taille (Mo)', type: 'num' },
    { key: 'modified', label: 'Modifie le' },
    { key: 'path', label: 'Chemin' },
  ]);
  const idx = await api('/api/indices');
  renderTable($('tblIndices'), idx, [
    { key: 'code', label: 'Code' }, { key: 'name', label: 'Nom' },
    { key: 'currency', label: 'Devise' },
    { key: 'multiplier', label: 'Multiplicateur', type: 'num', d: 0 },
    { key: 'exercise', label: 'Exercice' },
    { key: 'exchange', label: 'Place' },
    { key: 'option_root', label: 'Racine' },
    { key: 'tick_size', label: 'Pas', type: 'num', d: 2 },
    { key: 'typical_div_yield', label: 'Dividende type', type: 'pct' },
    { key: 'yahoo', label: 'Ticker Yahoo' },
    { key: 'notes', label: 'Remarques' },
  ]);
}

/* ==================================================================== */
/*  Cablage                                                             */
/* ==================================================================== */
const LOADED = {};
function switchTab(name) {
  document.querySelectorAll('nav.tabs button').forEach(b =>
    b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab').forEach(t =>
    t.classList.toggle('active', t.id === 'tab-' + name));
  if (LOADED[name]) { window.dispatchEvent(new Event('resize')); return; }
  LOADED[name] = true;
  if (name === 'surfaces') drawSurfaces().catch(e => setStat(e.message, 'crit'));
  if (name === 'smile') drawSmile().catch(e => setStat(e.message, 'crit'));
  if (name === 'signaux') findSignals().catch(e => setStat(e.message, 'crit'));
  if (name === 'arbitrage') findArb().catch(e => setStat(e.message, 'crit'));
  if (name === 'donnees') loadData().catch(e => setStat(e.message, 'crit'));
  if (name === 'pricer') doPrice().catch(e => setStat(e.message, 'crit'));
}

document.querySelectorAll('nav.tabs button').forEach(b =>
  b.onclick = () => switchTab(b.dataset.tab));

$('btnRun').onclick = () => { Object.keys(LOADED).forEach(k => delete LOADED[k]); runAnalysis(false); };
$('btnForce').onclick = () => { Object.keys(LOADED).forEach(k => delete LOADED[k]); runAnalysis(true); };
$('selChainExp').onchange = loadChain;
$('selChainCP').onchange = loadChain;
$('chkOtm').onchange = loadChain;
$('btnPrice').onclick = () => doPrice().catch(e => alert(e.message));
$('btnConv').onclick = () => doConvergence().catch(e => alert(e.message));
$('btnSurf').onclick = () => drawSurfaces().catch(e => alert(e.message));
$('btnSmile').onclick = () => drawSmile().catch(e => alert(e.message));
$('btnSignals').onclick = () => findSignals().catch(e => alert(e.message));
$('btnArb').onclick = () => findArb().catch(e => alert(e.message));
$('btnGreeks').onclick = () => drawGreeks().catch(e => alert(e.message));
$('btnScenario').onclick = () => drawScenario().catch(e => alert(e.message));
$('btnDataRefresh').onclick = async () => {
  await api('/api/data/refresh', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  loadData();
};
$('btnFillAtm').onclick = () => {
  if (!S.spot) return;
  $('pS').value = Math.round(S.spot); $('pK').value = Math.round(S.spot);
  const m = S.maturities && S.maturities.find(r => r.dte >= 80) || (S.maturities || [])[0];
  if (m) { $('pDte').value = Math.round(m.dte);
           if (m.atm_iv) $('pVol').value = (100 * m.atm_iv).toFixed(2);
           $('pR').value = (100 * m.r_implied).toFixed(2);
           $('pQ').value = (100 * m.q_implied).toFixed(2); }
};
$('btnLegAdd').onclick = () => {
  S.legs.push({ qty: 1, cp: $('pCp').value, K: +$('pK').value,
                T: (+$('pDte').value) / 365, sigma: (+$('pVol').value) / 100,
                r: (+$('pR').value) / 100, q: (+$('pQ').value) / 100, entry_price: 0 });
  renderLegs();
};
$('btnLegFromPricer').onclick = $('btnLegAdd').onclick;
$('btnLegFromSignal').onclick = () => {
  if (!S.signals || !S.signals.length) { alert('Lance d\'abord la recherche de signaux.'); return; }
  const r = S.signals[0];
  S.legs.push({ qty: (r.side === 'ACHAT' ? 1 : -1) * (r.contracts || 1), cp: r.cp === 'C' ? 'call' : 'put',
                K: r.strike, T: r.dte / 365, sigma: r.iv_exec,
                r: (+$('pR').value) / 100, q: (+$('pQ').value) / 100,
                entry_price: r.exec_price });
  renderLegs();
};
$('btnUpload').onclick = async () => {
  const f = $('fileUp').files[0];
  if (!f) { alert('Choisis un fichier.'); return; }
  const fd = new FormData(); fd.append('file', f);
  setStat('televersement...', 'warn');
  const r = await fetch('/api/data/upload', { method: 'POST', body: fd }).then(x => x.json());
  setStat(r.ok ? 'fichier ajoute' : r.error, r.ok ? 'ok' : 'crit');
  loadData();
};
$('btnOdxList').onclick = async () => {
  setStat('connexion a OptionsDX...', 'warn');
  const r = await api('/api/data/optionsdx/list', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username: $('odxUser').value, password: $('odxPass').value }) });
  $('odxOut').innerHTML = r.ok
    ? `<div class="note">${r.files.length} fichier(s) disponible(s) :<br>` +
      r.files.map(f => `<span class="mono small">${f.name}</span>`).join('<br>') + '</div>'
    : `<div class="note crit">${r.error}</div>`;
  setStat(r.ok ? 'liste recuperee' : 'echec', r.ok ? 'ok' : 'crit');
};
$('btnOdxGet').onclick = async () => {
  setStat('telechargement...', 'warn');
  const r = await api('/api/data/optionsdx/download', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username: $('odxUser').value, password: $('odxPass').value,
                           contains: $('odxFilter').value, limit: +$('odxLimit').value }) });
  $('odxOut').innerHTML = r.ok
    ? `<div class="note">Telecharge :<br>${r.downloaded.map(p => `<span class="mono small">${p}</span>`).join('<br>')}</div>`
    : `<div class="note crit">${r.error}</div>`;
  setStat(r.ok ? 'telechargement termine' : 'echec', r.ok ? 'ok' : 'crit');
  loadData();
};

window.exportCsv = exportCsv;
runAnalysis(false);
