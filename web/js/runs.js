/*
 * The Simulations tab.
 *
 * One thing on screen: the simulations, as a grid of cards. Everything that
 * acts on a simulation is on its card; everything that makes one is behind the
 * first cell, which opens the settings in a dialog. The settings used to sit
 * permanently beside the list, which meant most of the tab was a form nobody
 * was filling in.
 *
 * The form itself is unchanged and still generated from whatever the backend
 * reports as its defaults, so adding a field to SimConfig only needs a
 * matching input in index.html.
 */
const RunsView = {
  defaults: null,
  runs: [],
  pollTimer: null,
  failedPolls: 0,

  // Runs we have asked to stop but which have not stopped yet. A worker only
  // notices the request between iterations, so on a slow world the button can
  // sit there for many seconds looking as though the click missed. Holding the
  // request here lets the card say so straight away.
  stopping: new Set(),

  // Which config keys a card shows. Kept short on purpose: a card is for
  // telling runs apart at a glance, and the whole dataclass on every card is
  // not a glance. The rest is behind "Settings" in the menu.
  CARD_SETTINGS: [
    ['total_tokens', 'tokens'],
    ['brain_kind', 'brain'],
    ['hidden_layers', 'hidden'],
    ['seed', 'seed']
  ],

  init() {
    this.grid = document.getElementById('simGrid');
    if (!this.grid) return;
    this.form = document.getElementById('newRunForm');
    this.errorEl = document.getElementById('createError');
    this.dialog = document.getElementById('simDialog');

    this.form.addEventListener('submit', e => this.onCreate(e));
    document.getElementById('resetDefaults').addEventListener('click', () => this.applyDefaults());
    document.getElementById('refreshRuns').addEventListener('click', () => this.refresh());
    document.getElementById('newRun').addEventListener('click', () => this.openDialog());
    this.bindTools();
    this.helpify(this.form);
    this.bindTabs();
    document.getElementById('simDialogClose').addEventListener('click', () => this.closeDialog());
    document.getElementById('simDialogCancel').addEventListener('click', () => this.closeDialog());
    document.getElementById('settingsDialogClose')
      .addEventListener('click', () => document.getElementById('settingsDialog').close());

    for (const input of this.form.querySelectorAll('[data-cfg]')) {
      input.addEventListener('input', () => {
        this.syncDependentFields();
        this.updateDerived();
        this.countChanges();
      });
    }
    this.syncDependentFields();

    // Choosing a brain also chooses what that brain needs. Bound to `change`
    // and not `input`, so it fires when a kind is actually picked rather than
    // while the field is being touched.
    const kind = document.getElementById('cfg_brain_kind');
    if (kind) kind.addEventListener('change', () => this.applyBrainPreset(kind.value));

    // One menu open at a time, and a click anywhere else closes it.
    document.addEventListener('click', () => this.closeMenus());
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') this.closeMenus();
    });
  },

  /**
   * Say where the simulation is running.
   *
   * With a server this is one quiet line. Without one the page has to fetch a
   * Python runtime, numpy and networkx before anything can happen, which takes
   * several seconds on a first visit and looks like a hung page if nothing
   * says otherwise.
   */
  showBackend(progress) {
    const el = document.getElementById('backendNotice');
    if (!el) return;
    el.classList.remove('hidden');

    if (!API.runsInBrowser) {
      el.innerHTML = 'Running against your local <b>gol_server.py</b>. '
        + 'Runs are written to disk and survive a reload.';
      return;
    }

    const stage = (progress && progress.stage) || 'idle';
    if (stage === 'ready') {
      el.innerHTML = 'Running <b>in this browser</b>. Runs are stored locally and never leave this machine.';
      this.showStorage(el);
      return;
    }
    const detail = (progress && progress.detail) || 'starting';
    const line = document.createElement('span');
    line.textContent = ` — ${detail}. `;
    el.replaceChildren(
      Object.assign(document.createElement('span'), { className: 'spin' }),
      Object.assign(document.createElement('span'), {
        textContent: 'Setting up the engine in your browser'
      }),
      line,
      Object.assign(document.createElement('span'), {
        textContent: 'This happens once, and the download is cached afterwards.'
      })
    );
  },

  /**
   * How much has been stored, once the browser will say.
   *
   * Written into its own element rather than appended, because the notice is
   * redrawn more than once while a backend settles and every answer that came
   * back late added another copy of the same sentence.
   */
  async showStorage(el) {
    try {
      const info = await API.storage();
      if (!info || !info.usage) return;
      let span = el.querySelector('.backend-storage');
      if (!span) {
        span = document.createElement('span');
        span.className = 'backend-storage';
        el.appendChild(span);
      }
      span.textContent = ` — ${formatBytes(info.usage)} used so far`
        + (info.persisted ? ', kept until you delete it.' : '.');
    } catch (err) {
      /* the browser may simply refuse to say */
    }
  },

  /**
   * Choose a backend and ask it for its defaults — the first time this tab is
   * opened, and not before.
   *
   * This used to run at page load. On a static host there is no server to
   * answer, so it fell through to the in-browser engine and started fetching a
   * Python runtime — several megabytes and a WebAssembly compile — while the
   * front page was trying to lay out five thousand agents and paint them sixty
   * times a second. A visitor who only reads the front page or the explanation
   * now downloads no Python at all.
   */
  async setActive(active) {
    // The page's title arrives out of the machine's digits, every visit.
    if (active) Decoder.decode(document.querySelector('#view-runs .page-head h2'));
    if (!active || this._activated) return;
    this._activated = true;

    await API.choose();
    API.onProgress = (progress) => this.showBackend(progress);
    this.showBackend(API.progress);

    try {
      this.defaults = await API.defaults();
      this.applyDefaults();
      this.showBackend({ stage: 'ready' });
    } catch (err) {
      this.errorEl.textContent = API.runsInBrowser
        ? `The in-browser engine could not start: ${err.message}`
        : `Could not reach the server: ${err.message}`;
    }
    await this.refresh();
  },

  // ---- the settings dialog ---------------------------------------------

  /**
   * A setting as a reader wants it: blank as "auto", a list joined, a flag as
   * yes or no. The run's details and its card each wrote this out.
   */
  settingText(value, separator = ' / ') {
    if (value === null || value === undefined || value === '') return 'auto';
    if (Array.isArray(value)) return value.join(separator);
    if (typeof value === 'boolean') return value ? 'yes' : 'no';
    if (typeof value === 'number') return formatNumber(value);
    if (typeof value === 'object') return this.rulesText(value) || 'none';
    return value;
  },

  /** The pilots' rules a run plays, as gol_plan names them: `came_from, contest=lottery`. */
  rulesText(rules) {
    return Object.keys(rules || {}).sort()
      .map(key => rules[key] === true ? key : `${key}=${rules[key]}`).join(', ');
  },

  /**
   * Open the settings.
   *
   * `config` pre-fills the form, which is what "new simulation with the same
   * settings" is: the same dialog, opened on somebody else's numbers.
   */
  openDialog({ config = null } = {}) {
    if (!this.defaults) return;
    document.getElementById('simDialogTitle').textContent = 'New simulation';
    this.fillForm(config || this.defaults.config);
    document.getElementById('runName').value = '';
    this.errorEl.textContent = '';
    this.errorEl.classList.remove('ok');
    if (this.tabs) this.showTab(this.tabs[0]);
    this.dialog.showModal();
  },

  closeDialog() {
    if (this.dialog.open) this.dialog.close();
  },

  /**
   * Every setting a run was made with, as a list.
   *
   * A card shows four; this shows all of them, in the order the form asks for
   * them, so two runs can be read off against each other. The seed is always a
   * number here — one is drawn and written down when a run is created, so
   * "blank means random" no longer means "nobody will ever know which".
   */
  async showSettings(run, { onRename = null } = {}) {
    const body = document.getElementById('settingsList');
    const heading = document.getElementById('settingsDialogTitle');
    heading.textContent = `Settings — ${RunInfo.shortTitle(run)}`;
    heading.title = run.name;
    const glossary = await this.glossary();

    // The name is the one thing here that can be changed after the fact — it
    // names nothing the engine reads, and a run called "test 3" is a run
    // nobody can identify a month later. Everything below it is what the run
    // was made with and is fixed for the life of the run.
    const rename = document.createElement('section');
    rename.className = 'settings-rename';
    rename.append(Object.assign(document.createElement('h3'), { textContent: 'Name' }));

    const field = document.createElement('div');
    field.className = 'settings-rename-row';
    const input = document.createElement('input');
    input.type = 'text';
    input.value = run.name;
    input.setAttribute('aria-label', 'Simulation name');
    const save = document.createElement('button');
    save.type = 'button';
    save.className = 'ghost small';
    save.textContent = 'Rename';
    const said = document.createElement('span');
    said.className = 'settings-rename-note';

    const commit = async () => {
      const name = input.value.trim();
      if (!name || name === run.name) return;
      save.disabled = true;
      said.textContent = 'Saving…';
      try {
        await API.renameRun(run.id, name);
        run.name = name;
        said.textContent = 'Renamed.';
        heading.textContent = `Settings — ${RunInfo.shortTitle(run)}`;
        heading.title = name;
        if (onRename) onRename(name);
        // The card behind the dialog still shows the old name, so the list is
        // read again rather than left disagreeing with the dialog on top of it.
        await this.refresh();
      } catch (err) {
        said.textContent = `Could not rename: ${err.message}`;
      } finally {
        save.disabled = false;
      }
    };
    save.addEventListener('click', commit);
    input.addEventListener('keydown', e => { if (e.key === 'Enter') commit(); });

    field.append(input, save, said);
    rename.append(field);

    // Each setting with what it means, and the settings this run changed from its
    // baseline marked: a world of the screen differs from B1 in a dozen of them.
    const rows = RunInfo.rows(run, this.settingGroups(), glossary, v => String(this.settingText(v)));
    const groups = rows.map(([title, settings]) => {
      const group = document.createElement('section');
      group.append(Object.assign(document.createElement('h3'), { textContent: title }));
      const list = document.createElement('dl');
      for (const row of settings) {
        const term = Object.assign(document.createElement('dt'), { textContent: row.label });
        if (row.changed) {
          term.classList.add('is-changed');
          term.title = `This run changed it from its baseline, ${run.lab.baseline}`;
        }
        const value = Object.assign(document.createElement('dd'), { textContent: row.value });
        list.append(term, value);
        if (row.meaning) {
          // A second description of the same term, across the whole row.
          const meaning = document.createElement('dd');
          meaning.className = 'setting-meaning';
          meaning.innerHTML = Markdown.inline(row.meaning);
          const more = Object.assign(document.createElement('a'), {
            href: '#', className: 'setting-more', textContent: 'more',
            title: 'What this setting is, in the Research Notebook' });
          more.addEventListener('click', e => {
            e.preventDefault();
            document.getElementById('settingsDialog').close();
            Book.openSetting(row.key);
          });
          meaning.append(' ', more);
          list.append(meaning);
        }
      }
      group.append(list);
      return group;
    });
    body.replaceChildren(rename, ...groups);
    document.getElementById('settingsDialog').showModal();
  },

  /** What every setting means (book/settings.json), read once. */
  async glossary() {
    if (this._glossary === undefined) {
      try {
        const reply = await fetch('book/settings.json');
        this._glossary = reply.ok ? await reply.json() : null;
      } catch (err) {
        this._glossary = null;
      }
    }
    return this._glossary;
  },

  /**
   * Every setting, grouped and named the way the form that makes a run groups
   * and names it: [legend, [[key, label], ...]] per fieldset. Read off the form
   * itself, so a setting the form gains is shown beside every run too — a list
   * of its own here once fell a setting behind.
   */
  settingGroups() {
    return [...this.form.querySelectorAll('fieldset')]
      .map(fieldset => [this.words(fieldset.querySelector('legend')),
                        [...fieldset.querySelectorAll('[data-cfg]')]
                          .map(input => [input.dataset.cfg, this.labelOf(input)])])
      .filter(([, rows]) => rows.length);
  },

  /** What the form calls an input: its label's words, without the hint beside them. */
  labelOf(input) {
    const label = input.closest('label') || this.form.querySelector(`label[for="${input.id}"]`);
    if (!label) return input.dataset.cfg;
    return this.words(label);
  },

  /** An element's own words: without the fields, hints and help buttons set in it. */
  words(el) {
    if (!el) return '';
    const words = el.cloneNode(true);
    words.querySelectorAll('input, select, .hint, .field-help').forEach(node => node.remove());
    return words.textContent.trim();
  },

  /**
   * Every setting's explanation behind a question mark. The words stay in the
   * form, where the run's settings are read from (settingGroups), and are
   * shown beside the mark while the pointer is on it or the keyboard is, and
   * held open by a tap — a touch screen has no hover — until a tap elsewhere
   * or Escape. A fieldset's own note goes behind a mark on its legend.
   */
  helpify(form) {
    let count = 0;
    const attach = (host, text, place, label) => {
      text.id = text.id || `setting-help-${++count}`;
      text.classList.add('field-help-text');
      text.setAttribute('role', 'tooltip');
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'field-help';
      button.textContent = '?';
      button.setAttribute('aria-label', `About ${label}`);
      button.setAttribute('aria-describedby', text.id);
      button.setAttribute('aria-expanded', 'false');
      place(button);
      const show = (open, held = false) => {
        if (!open && host.classList.contains('is-held') && !held) return;
        host.classList.toggle('is-open', open);
        host.classList.toggle('is-held', open && held);
        button.setAttribute('aria-expanded', String(open));
      };
      button.addEventListener('mouseenter', () => show(true));
      button.addEventListener('mouseleave', () => show(false));
      button.addEventListener('focus', () => show(true));
      button.addEventListener('blur', () => show(false, true));
      button.addEventListener('click', event => {
        event.preventDefault();
        show(!host.classList.contains('is-held'), true);
      });
      button.addEventListener('keydown', event => {
        if (event.key === 'Escape' && host.classList.contains('is-open')) {
          event.stopPropagation();            // the dialog stays open; only the help closes
          show(false, true);
        }
      });
    };
    for (const field of form.querySelectorAll('.field')) {
      const text = field.querySelector(':scope > small');
      const label = field.querySelector(':scope > label');
      if (!text || !label) continue;
      field.classList.add('has-help');
      // Beside the label rather than in it: a click inside a checkbox's label
      // would tick the box.
      attach(field, text, button => label.after(button), this.words(label));
    }
    for (const fieldset of form.querySelectorAll('fieldset')) {
      const note = fieldset.querySelector(':scope > .fieldset-note');
      const legend = fieldset.querySelector(':scope > legend');
      if (!note || !legend) continue;
      fieldset.classList.add('has-help');
      attach(fieldset, note, button => legend.append(button), this.words(legend));
    }
    // A tap anywhere else lets go of the one held open.
    document.addEventListener('click', event => {
      if (event.target.closest('.field-help')) return;
      for (const held of form.querySelectorAll('.is-held')) {
        held.classList.remove('is-open', 'is-held');
        held.querySelector('.field-help')?.setAttribute('aria-expanded', 'false');
      }
    });
  },

  fillForm(cfg) {
    for (const input of this.form.querySelectorAll('[data-cfg]')) {
      const value = cfg[input.dataset.cfg];
      if (input.type === 'checkbox') {
        input.checked = Boolean(value);
        // A setting that is on with a table of switches (islands) is carried
        // as it is: a copy of a run keeps the rules it played.
        if (value && typeof value === 'object') input.dataset.rules = JSON.stringify(value);
        else delete input.dataset.rules;
      } else if (input.dataset.cfg === 'proto') {
        // Shown in words, carried as it is: a copy of a run keeps the rules it played.
        input.dataset.rules = JSON.stringify(value || {});
        input.value = this.rulesText(value);
      } else if (Array.isArray(value)) input.value = value.join(', ');
      // A menu for a setting the engine does not send keeps the choice it was
      // written with: blank, it would read as broken, and a blank is sent as
      // "the default" anyway.
      else if (input.tagName === 'SELECT' && (value === null || value === undefined)) {
        input.value = (input.querySelector('option[selected]') || input.options[0])?.value ?? '';
      }
      else input.value = (value === null || value === undefined) ? '' : value;
    }
    this.syncDependentFields();
    this.updateDerived();
    this.countChanges();
  },

  applyDefaults() {
    if (!this.defaults) return;
    this.fillForm(this.defaults.config);
    // What the form holds when every setting is at its default: the tabs count
    // their changed settings against it.
    this.defaultValues = this.formValues();
    this.countChanges();
    this.errorEl.textContent = '';
  },

  // The settings are in tabs, one for each part of a world's life. A tab is a
  // button that shows its panel and hides the others; the arrow keys move along
  // the row, as in any list of tabs.
  bindTabs() {
    this.tabs = [...this.form.querySelectorAll('.config-tab')];
    this.tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => this.showTab(tab));
      tab.addEventListener('keydown', e => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        const next = this.tabs[(i + step + this.tabs.length) % this.tabs.length];
        this.showTab(next);
        next.focus();
      });
    });
    // A field that fails the browser's own check cannot be shown its message
    // while its panel is hidden: open the tab it is on first. `invalid` does
    // not bubble, so it is caught on the way down.
    this.form.addEventListener('invalid', e => {
      const panel = e.target.closest('.config-panel');
      if (panel && panel.hidden) this.showTab(document.getElementById(panel.getAttribute('aria-labelledby')));
    }, true);
  },
  showTab(tab) {
    for (const other of this.tabs) {
      const on = other === tab;
      other.classList.toggle('active', on);
      other.setAttribute('aria-selected', String(on));
      other.tabIndex = on ? 0 : -1;
      document.getElementById(other.getAttribute('aria-controls')).hidden = !on;
    }
    this.form.querySelector('.sim-dialog-body').scrollTop = 0;
  },
  formValues() {
    const values = {};
    for (const input of this.form.querySelectorAll('[data-cfg]')) {
      values[input.dataset.cfg] = input.type === 'checkbox' ? input.checked : String(input.value).trim();
    }
    return values;
  },
  // On each tab, how many of its settings are not at their defaults. A setting
  // that is switched off by another (greyed out) is not counted.
  countChanges() {
    if (!this.defaultValues || !this.tabs) return;
    const now = this.formValues();
    for (const tab of this.tabs) {
      const panel = document.getElementById(tab.getAttribute('aria-controls'));
      let changed = 0;
      for (const input of panel.querySelectorAll('[data-cfg]')) {
        if (!input.disabled && now[input.dataset.cfg] !== this.defaultValues[input.dataset.cfg]) changed += 1;
      }
      const badge = tab.querySelector('.config-tab-count');
      badge.hidden = changed === 0;
      badge.textContent = changed || '';
      badge.title = changed === 1 ? '1 setting on this tab is not at its default'
                                  : `${changed} settings on this tab are not at their defaults`;
    }
  },

  /**
   * Fill in what a brain kind wants, when that kind is chosen.
   *
   * A binary brain is not a float brain with cheaper weights: its units carry
   * a bit each rather than many, so it needs wider layers, and its smallest
   * possible mutation is a whole step, so it needs a gentler rate. Leaving
   * those to be known meant picking "binary" quietly produced a run that
   * mostly died out. The numbers come from the engine, not from here, so the
   * form and the defaults cannot drift apart.
   */
  applyBrainPreset(kind) {
    const preset = (this.defaults && this.defaults.brain_presets || {})[kind];
    if (!preset) return;
    const layers = document.getElementById('cfg_hidden_layers');
    const sparsity = document.getElementById('cfg_mutation_sparsity');
    if (layers && preset.hidden_layers) layers.value = preset.hidden_layers.join(', ');
    if (sparsity && preset.mutation_sparsity !== undefined) {
      sparsity.value = preset.mutation_sparsity;
    }
    this.updateDerived();
  },

  /**
   * Settings that only mean something alongside another one.
   *
   * The pre-pass is a pass that exists to send messages; with messages off it
   * has nothing to do, and the engine rejects the combination outright. Better
   * to make it unaskable than to let it be asked and refused — so the box is
   * disabled and cleared, and the reason is on it.
   */
  syncDependentFields() {
    const messages = document.getElementById('cfg_exchange_messages');
    const prepass = document.getElementById('cfg_message_prepass');
    if (messages && prepass) {
      prepass.disabled = !messages.checked;
      if (prepass.disabled) prepass.checked = false;
      prepass.closest('.field').classList.toggle('disabled', prepass.disabled);
      prepass.title = prepass.disabled
        ? 'Needs "Exchange messages": a pass that only sends messages has nothing to do without them.'
        : '';
    }
    // Who may be a mate means nothing without mixing, and the engine refuses it.
    const mix = document.getElementById('cfg_mix_at_birth');
    const mates = document.getElementById('cfg_mix_mates');
    if (mix && mates) {
      mates.disabled = !mix.checked;
      if (mates.disabled) mates.value = 'any';
      mates.closest('.field').classList.toggle('disabled', mates.disabled);
      mates.title = mates.disabled ? 'Needs "Mix brains at birth".' : '';
    }
    // The last gifts can only be seen where there are gifts.
    const gifting = document.getElementById('cfg_allow_gifting');
    const seeGifts = document.getElementById('cfg_sense_gifts');
    if (gifting && seeGifts) {
      seeGifts.disabled = !gifting.checked;
      if (seeGifts.disabled) seeGifts.checked = false;
      seeGifts.closest('.field').classList.toggle('disabled', seeGifts.disabled);
      seeGifts.title = seeGifts.disabled ? 'Needs "Allow gifting" (Links).' : '';
    }
    // A life past the longest life can only be bought where there is a longest life.
    const age = document.getElementById('cfg_max_age');
    const buy = document.getElementById('cfg_buy_life');
    if (age && buy) {
      buy.disabled = !(Number(age.value) > 0);
      if (buy.disabled) buy.checked = false;
      buy.closest('.field').classList.toggle('disabled', buy.disabled);
      buy.title = buy.disabled ? 'Needs a longest life above 0.' : '';
    }
    // How a search for strangers goes means nothing without a search, and the
    // engine refuses it: the two choices wait, at their defaults, until there is one.
    const search = document.getElementById('cfg_link_search');
    if (!search) return;
    const off = search.value === 'off';
    for (const [id, fallback] of [['cfg_link_steering', 'random'], ['cfg_link_consent', 'mutual']]) {
      const select = document.getElementById(id);
      if (!select) continue;
      select.disabled = off;
      if (off) select.value = fallback;
      select.closest('.field').classList.toggle('disabled', off);
      select.title = off ? 'Needs a search: choose Jump or Walk above.' : '';
    }
  },

  readConfig() {
    const config = {};
    for (const input of this.form.querySelectorAll('[data-cfg]')) {
      const key = input.dataset.cfg;

      if (input.type === 'checkbox') {
        config[key] = input.checked && input.dataset.rules ? JSON.parse(input.dataset.rules) : input.checked;
      } else if (key === 'proto') {
        config[key] = JSON.parse(input.dataset.rules || '{}');
      } else if (key === 'hidden_layers') {
        config[key] = input.value.split(',')
          .map(s => parseInt(s.trim(), 10))
          .filter(n => Number.isFinite(n) && n > 0);
      } else if (input.value === '') {
        // Blank means "use the default"; a blank seed means "random".
        if (key === 'seed') config[key] = null;
      } else {
        const num = Number(input.value);
        config[key] = Number.isFinite(num) ? num : input.value;
      }
    }
    return config;
  },

  async onCreate(event) {
    event.preventDefault();
    this.errorEl.textContent = '';
    try {
      const name = document.getElementById('runName').value;
      await API.createRun(name, this.readConfig());
      this.closeDialog();
      await this.refresh();
    } catch (err) {
      this.errorEl.textContent = err.message;
    }
  },

  /**
   * What the configuration being filled in would build, asked of the engine.
   *
   * This used to be worked out here, in a copy of the engine's arithmetic that
   * fell behind it: with gifting on, which new runs are, it reported 54 inputs
   * and 20 outputs for a brain that has 55 and 26. Answers are drawn only if
   * they are for the latest state of the form, so typing quickly cannot leave
   * an older one on screen.
   */
  async updateDerived() {
    const el = document.getElementById('derivedInfo');
    if (!el) return;
    const asked = (this._described = (this._described || 0) + 1);
    let shape;
    try {
      shape = await API.describe(this.readConfig());
    } catch (err) {
      return;   // a half-typed value; the next keystroke asks again
    }
    if (asked !== this._described) return;
    el.textContent =
      `${formatNumber(shape.inputs)} inputs, ${formatNumber(shape.firstLayer)} first layer, `
      + `${formatNumber(shape.outputs)} outputs, ${formatNumber(shape.weights)} weights per brain `
      + `(≈ ${formatBytes(shape.weights * shape.bytesPerWeight)}). `
      + `Seed graph ${formatNumber(shape.agents)} agents, ${formatNumber(shape.neighbours)} neighbours each. `
      + `The pre-pass, if on, doubles the forward passes per iteration.`;
  },

  // ---- the grid --------------------------------------------------------

  async refresh() {
    try {
      const data = await API.listRuns();
      this.runs = data.runs || [];
      this.failedPolls = 0;
      this.render();
    } catch (err) {
      // A poll that fails is not a poll that should stop. The server going
      // away for a moment — a restart, a slow frame write — used to end the
      // polling for good, so a run carried on in the background while its card
      // sat frozen until the page was reloaded by hand.
      this.failedPolls += 1;
      const p = document.createElement('p');
      p.className = 'sim-empty';
      p.textContent = `Could not load simulations: ${err.message}`;
      this.grid.replaceChildren(p);
    }
    this.schedulePoll();
  },

  /**
   * Poll while something is running, and keep trying after a failure.
   *
   * Backed off as failures pile up, so a server that is gone for good is not
   * asked once a second forever, but never given up on entirely.
   */
  schedulePoll() {
    clearTimeout(this.pollTimer);
    const failed = this.failedPolls;
    if (!failed && !this.runs.some(r => r.running)) return;
    const delay = failed ? Math.min(15000, 1500 * 2 ** (failed - 1)) : 1500;
    this.pollTimer = setTimeout(() => this.refresh(), delay);
  },

  // ---- finding a simulation among many -----------------------------------

  LISTING: 'gol.sims.listing',

  /** What the cards can be grouped by: [value, the words the reader chooses it by]. */
  GROUPS: [['', 'Nothing'], ['experiment', 'Experiment'], ['baseline', 'Baseline'],
           ['status', 'Status'], ['size', 'World size']],

  /** Words looked for, a status, and what the cards are grouped by. */
  listing: { query: '', status: '', group: '' },

  /** Which experiments each run belongs to, from the lab, when there is one. */
  labRuns: null,

  bindTools() {
    this.tools = { query: document.getElementById('simSearch'), status: document.getElementById('simStatus'),
                   group: document.getElementById('simGroup') };
    try {
      const kept = JSON.parse(localStorage.getItem(this.LISTING));
      if (kept && typeof kept === 'object') {
        for (const key of Object.keys(this.listing)) {
          if (typeof kept[key] === 'string') this.listing[key] = kept[key];
        }
      }
    } catch (err) { /* nothing kept, or a private window */ }
    this.tools.group.innerHTML = this.GROUPS.map(([value, words]) =>
      `<option value="${value}">${words}</option>`).join('');
    this.tools.group.value = this.listing.group;
    this.tools.query.value = this.listing.query;
    for (const [key, el] of Object.entries(this.tools)) {
      el.addEventListener(key === 'query' ? 'input' : 'change', () => {
        this.listing = { ...this.listing, [key]: el.value };
        try { localStorage.setItem(this.LISTING, JSON.stringify(this.listing)); } catch (err) { /* not kept */ }
        if (key === 'group' && el.value === 'experiment') this.readLab();
        this.render();
      });
    }
    if (this.listing.group === 'experiment') this.readLab();
  },

  /**
   * Which experiments hold which runs, from the lab's own account of itself.
   * Only a machine with a server has a lab; without one there is nothing to
   * group by, and the groups say so.
   */
  async readLab() {
    if (this._readingLab) return;
    this._readingLab = true;
    try {
      const status = await API.labStatus();
      const map = new Map();
      for (const [name, experiment] of Object.entries(status.experiments || {})) {
        for (const run of experiment.runs || []) {
          const id = typeof run === 'string' ? run : run.id;
          if (!map.has(id)) map.set(id, []);
          map.get(id).push(name);
        }
      }
      this.labRuns = map;
    } catch (err) {
      this.labRuns = new Map();
      this.labMissing = true;
    } finally {
      this._readingLab = false;
    }
    this.render();
  },

  /** The status a card shows, as the filter knows it. */
  stateOf(run) {
    return (run.running && this.stopping.has(run.id)) ? 'stopping' : (run.status || 'idle');
  },

  /** The group a run falls in, as [order, heading]. */
  groupOf(run) {
    const by = this.listing.group;
    if (by === 'experiment') {
      const names = this.labRuns ? (this.labRuns.get(run.id) || []) : [];
      if (!names.length) {
        return ['~', this.labMissing ? 'No lab here to say which experiment' : 'In no experiment'];
      }
      return [names[0], `${names.length > 1 ? 'Experiments' : 'Experiment'} ${names.join(', ')}`];
    }
    if (by === 'baseline') {
      const base = run.lab && run.lab.baseline;
      return base ? [base, `Baseline ${base}`] : ['~', 'Own settings'];
    }
    if (by === 'status') {
      const state = this.stateOf(run);
      return [state, state[0].toUpperCase() + state.slice(1)];
    }
    if (by === 'size') {
      const tokens = Number((run.config || {}).total_tokens) || 0;
      return [String(tokens).padStart(12, '0'), `${formatNumber(tokens)} tokens`];
    }
    return ['', ''];
  },

  /** The runs the reader is looking for: every word in the name, the id or the settings, and the status asked for. */
  shown() {
    const words = this.listing.query.toLowerCase().split(/\s+/).filter(Boolean);
    return this.runs.filter(run => {
      if (this.listing.status && this.stateOf(run) !== this.listing.status) return false;
      const text = `${run.name} ${run.id} ${run.strain || ''} ${(run.lab && run.lab.baseline) || ''}`.toLowerCase();
      return words.every(w => text.includes(w));
    });
  },

  render() {
    const open = this.openMenuFor;          // survive a redraw mid-poll

    // The statuses on offer are the ones there are, so the filter never offers
    // an empty list; one chosen before and gone now is kept, and says so.
    const states = [...new Set(this.runs.map(run => this.stateOf(run)))].sort();
    if (this.listing.status && !states.includes(this.listing.status)) states.push(this.listing.status);
    const status = this.tools.status;
    status.innerHTML = '<option value="">Any</option>' + states.map(s =>
      `<option value="${s}">${s[0].toUpperCase() + s.slice(1)}</option>`).join('');
    status.value = this.listing.status;

    const shown = this.shown();
    const count = document.getElementById('simCount');
    if (count) {
      const total = this.runs.length;
      count.textContent = total === shown.length
        ? `${formatNumber(total)} simulation${total === 1 ? '' : 's'}`
        : `${formatNumber(shown.length)} of ${formatNumber(total)} simulations`;
    }

    if (!shown.length) {
      const p = document.createElement('p');
      p.className = 'sim-empty';
      p.textContent = this.runs.length
        ? 'No simulation matches. Clear the search or the status to see them all.'
        : 'No simulation yet. Make one with New simulation, above.';
      this.grid.replaceChildren(p);
      return;
    }

    const groups = new Map();
    for (const run of shown) {
      const [order, heading] = this.groupOf(run);
      if (!groups.has(order)) groups.set(order, { heading, runs: [] });
      groups.get(order).runs.push(run);
    }
    const sections = [...groups.entries()]
      .sort(([a], [b]) => a.localeCompare(b, 'en', { numeric: true }))
      .map(([, group]) => {
        const section = document.createElement('section');
        section.className = 'sim-group';
        if (group.heading) {
          const head = document.createElement('h3');
          head.className = 'sim-group-head';
          head.append(Object.assign(document.createElement('span'), { textContent: group.heading }),
                      Object.assign(document.createElement('span'),
                                    { className: 'sim-group-count', textContent: String(group.runs.length) }));
          section.append(head);
        }
        const grid = document.createElement('div');
        grid.className = 'sim-grid';
        grid.append(...group.runs.map(run => this.card(run)));
        section.append(grid);
        return section;
      });
    this.grid.replaceChildren(...sections);
    if (open) this.toggleMenu(open, true);
  },

  card(run) {
    const el = document.createElement('article');
    el.className = 'sim-card';
    el.dataset.id = run.id;

    const running = Boolean(run.running);
    // The run has stopped, so forget the request; anything still in the set is
    // a request the worker has yet to act on.
    if (!running) this.stopping.delete(run.id);
    const stopping = running && this.stopping.has(run.id);

    // The backends settle the status, the live fact winning over the stored
    // one; the card once did that itself and showed a green pulsing dot over a
    // button offering to resume what it claimed was already going. The one
    // thing only the card knows is that it has asked this run to stop.
    const state = stopping ? 'stopping' : (run.status || 'idle');

    // ---- name, id, and the menu ----
    const head = document.createElement('header');
    head.className = 'sim-head';

    const title = document.createElement('div');
    title.className = 'sim-title';
    const h3 = document.createElement('h3');
    h3.textContent = RunInfo.shortTitle(run);
    h3.title = run.name;
    title.append(h3);
    if (run.name !== run.id) {
      const id = document.createElement('span');
      id.className = 'sim-id';
      id.textContent = run.id;
      title.append(id);
    }
    // A run an experiment made belongs to the lab, which runs it on the engine
    // it was made with and keeps its record. It is still opened and read from
    // here; it is started and paused from its chapter in the Book.
    if (run.lab) {
      title.append(Object.assign(document.createElement('span'),
                                 { className: 'sim-lab', textContent: 'experiment' }));
    }

    const menuButton = document.createElement('button');
    menuButton.type = 'button';
    menuButton.className = 'icon-button sim-menu-button';
    menuButton.title = 'More';
    menuButton.setAttribute('aria-label', `More actions for ${RunInfo.shortTitle(run)}`);
    menuButton.append(icon('<circle cx="12" cy="5" r="1.6" FILL/>'
                         + '<circle cx="12" cy="12" r="1.6" FILL/>'
                         + '<circle cx="12" cy="19" r="1.6" FILL/>'));
    menuButton.addEventListener('click', (e) => {
      e.stopPropagation();
      this.toggleMenu(run.id);
    });

    head.append(title, menuButton);

    // ---- what it is doing ----
    const status = document.createElement('div');
    status.className = `sim-state sim-state-${state}`;
    const dot = document.createElement('span');
    dot.className = 'sim-dot';
    const word = document.createElement('span');
    word.textContent = state;
    status.append(dot, word);

    // ---- what it has done ----
    const facts = document.createElement('div');
    facts.className = 'sim-facts';
    for (const [label, value] of [
      ['iterations', formatNumber(run.iteration)],
      ['frames', formatNumber(run.frame_count)],
      ['size', formatBytes(run.size_bytes)]
    ]) {
      const cell = document.createElement('div');
      cell.append(
        Object.assign(document.createElement('b'), { textContent: value }),
        Object.assign(document.createElement('i'), { textContent: label })
      );
      facts.append(cell);
    }

    const settings = document.createElement('div');
    settings.className = 'sim-settings';
    for (const [key, label] of this.CARD_SETTINGS) {
      const value = this.settingText((run.config || {})[key], '/');
      const span = document.createElement('span');
      span.append(
        Object.assign(document.createElement('i'), { textContent: label }),
        document.createTextNode(' ' + value)
      );
      settings.append(span);
    }

    el.append(head, status, facts, settings);

    if (run.error) {
      const pre = document.createElement('pre');
      pre.className = 'sim-error';
      pre.textContent = run.error;
      el.append(pre);
    }

    // ---- the two things you actually do with it ----
    const actions = document.createElement('footer');
    actions.className = 'sim-actions';

    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = `sim-run${running ? ' is-running' : ''}`;
    toggle.disabled = stopping;
    if (run.lab) {
      toggle.append(icon('<path d="M5 4h10a4 4 0 0 1 4 4v12H9a4 4 0 0 1-4-4Z"/>'),
                    document.createTextNode('Notebook'));
      toggle.title = 'This run belongs to an experiment: start or pause it from its page in the Research Notebook';
    } else if (stopping) {
      toggle.append(Object.assign(document.createElement('span'), { className: 'spin' }),
                    document.createTextNode('Stopping'));
      toggle.title = 'Waiting for the worker to notice, which it does between iterations';
    } else if (running) {
      // Two bars: the same symbol every player uses for "hold it there".
      toggle.append(icon('<path d="M9 5v14M15 5v14"/>'),
                    document.createTextNode('Pause'));
      toggle.title = 'Pause after the current iteration';
    } else {
      // An arrow. Resume when there is a checkpoint to resume from.
      toggle.append(icon('<path d="M8 5.5 19 12 8 18.5Z" FILL/>'),
                    document.createTextNode(run.has_checkpoint ? 'Resume' : 'Run'));
      toggle.title = run.has_checkpoint
        ? `Continue from iteration ${formatNumber(run.checkpoint_iteration || 0)}`
        : 'Start this simulation';
    }
    toggle.addEventListener('click', () => (run.lab ? App.showView('book')
                                                     : this.toggleRun(run, running)));

    const inspect = document.createElement('button');
    inspect.type = 'button';
    inspect.className = 'sim-inspect';
    inspect.title = 'Open in the Viewer';
    inspect.append(eyeIcon(), document.createTextNode('Inspect'));
    inspect.disabled = !run.frame_count;
    if (!run.frame_count) inspect.title = 'Nothing recorded yet';
    inspect.addEventListener('click', () => {
      App.showView('viewer');
      Viewer.load(run.id);
    });

    actions.append(toggle, inspect);
    el.append(actions, this.menu(run));
    return el;
  },

  /** The three-dot menu. Built with the card, shown only when asked for. */
  menu(run) {
    const menu = document.createElement('div');
    menu.className = 'sim-menu';
    menu.hidden = this.openMenuFor !== run.id;
    menu.addEventListener('click', e => e.stopPropagation());

    const item = (label, hint, handler, className = '') => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = className;
      button.append(Object.assign(document.createElement('b'), { textContent: label }),
                    Object.assign(document.createElement('i'), { textContent: hint }));
      button.addEventListener('click', async () => {
        this.closeMenus();
        try { await handler(); } catch (err) { alert(err.message); }
      });
      menu.append(button);
      return button;
    };

    item('Settings', 'Everything this run was made with',
         () => this.showSettings(run));

    item('Duplicate', 'A copy with all of its recorded data, ready to go its own way',
         async () => { await API.copyRun(run.id); await this.refresh(); });

    item('New from these settings', 'Opens the settings filled in from this one',
         () => this.openDialog({ config: run.config }));

    const remove = item('Delete', 'This and everything it recorded', async () => {
      if (!confirm(`Delete "${run.name}" and all of its recorded data? This cannot be undone.`)) return;
      await API.deleteRun(run.id);
      await this.refresh();
    }, 'danger');
    // Not while the lab is advancing it: pause the lab from the Book first.
    remove.disabled = Boolean(run.lab && run.running);

    return menu;
  },

  toggleMenu(runId, force = false) {
    const wasOpen = this.openMenuFor === runId;
    this.closeMenus();
    if (wasOpen && !force) return;
    this.openMenuFor = runId;
    const card = [...this.grid.querySelectorAll('.sim-card')]
      .find(c => c.dataset.id === runId);
    const menu = card && card.querySelector('.sim-menu');
    if (menu) menu.hidden = false;
    else this.openMenuFor = null;
  },

  closeMenus() {
    this.openMenuFor = null;
    for (const menu of this.grid ? this.grid.querySelectorAll('.sim-menu') : []) {
      menu.hidden = true;
    }
  },

  async toggleRun(run, running) {
    try {
      if (running) {
        // Marked before the request goes out, and redrawn immediately: the
        // point of the cue is to cover the wait, so it cannot wait itself.
        this.stopping.add(run.id);
        this.render();
        await API.stopRun(run.id);
      } else {
        await API.startRun(run.id);
      }
      await this.refresh();
    } catch (err) {
      this.stopping.delete(run.id);
      this.render();
      alert(err.message);
    }
  }
};

/** A small inline icon, from a path drawn on a 24-unit square. */
function icon(body, className = 'sim-icon') {
  const wrap = document.createElement('span');
  wrap.className = className;
  wrap.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" `
    + `stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">`
    + body.replace(/FILL/g, 'fill="currentColor" stroke="none"')
    + `</svg>`;
  return wrap;
}

/**
 * The eye that means "look at this".
 *
 * The same one the Explanation puts behind its two observation steps, from the
 * same definition — an agent looking at its neighbourhood and a person looking
 * at a run are the same verb, and they should not be two different drawings.
 */
function eyeIcon() {
  const wrap = document.createElement('span');
  wrap.className = 'sim-icon';
  wrap.innerHTML = Emblems.svg('eye', { ink: 'currentColor', width: 1.7 });
  return wrap;
}
