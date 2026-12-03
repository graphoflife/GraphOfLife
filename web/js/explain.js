/*
 * The Explanation, as three things at once.
 *
 * On the left a real run, stepped through a stage at a time. In the middle what
 * is happening. On the right the actual script, scrolled to the lines doing it,
 * with everything else dimmed. The whole script is on the page, so it can be
 * copied and run.
 *
 * The run is real and was chosen, not staged: seed 5 from iteration 129, picked
 * by searching for a window where every mechanic fires at least once and the
 * world stays small enough to follow one agent through it. Nothing in the
 * pictures is drawn for effect — each stage is a snapshot the engine handed
 * over while it was running.
 *
 * The code regions are found by searching the script for anchor text rather
 * than by line number, so editing explain_minimal.py cannot silently point a
 * step at the wrong lines. An anchor that stops matching is dropped with a
 * warning rather than lighting something arbitrary — but a warning nobody
 * reads is not much of a guard, so the real one is
 * tests/test_explain_anchors.js, which resolves every step against the actual
 * script in CI.
 */
const Explain = {
  RUN: 'data/explain-run.json',
  SCRIPT: 'py/explain_minimal.py',

  at: 0,
  cycle: 0,          // which recorded iteration the cycle steps are showing
  stages: null,
  script: null,
  lines: [],
  view: null,
  active: false,

  /** The emblem behind each step's words, faint enough to stay a watermark. */
  emblem(name) {
    return name ? Emblems.url(name, { opacity: 0.17 }) : 'none';
  },

  /**
   * The same emblem, large, behind the picture. The one that was there pops
   * out and the new one pops in; a step without an emblem leaves the stage
   * bare. Drawn in the theme's own light, so it shows on every palette.
   */
  bigEmblem(name, { again = false } = {}) {
    const stage = document.getElementById('explainEmblem');
    if (!stage || (name === this._bigEmblem && !again)) return;
    this._bigEmblem = name;
    for (const old of stage.querySelectorAll('.ex-emblem-mark:not(.out)')) {
      old.classList.add('out');
      old.addEventListener('animationend', () => old.remove(), { once: true });
      // A tab in the background runs no animation: do not leave marks piling up.
      setTimeout(() => old.remove(), 1200);
    }
    if (!name) return;
    const mark = document.createElement('div');
    mark.className = 'ex-emblem-mark';
    mark.style.backgroundImage = Emblems.url(name, { ink: Ink.of('accent'), width: 1.1 });
    stage.appendChild(mark);
  },

  /**
   * What the whole project is after, in a sentence, read before the first
   * step's own words and only there. It stood on the front page until the
   * front page became a picture alone.
   */
  LEAD: `An attempt at finding <b>Open Ended Evolution</b> with graph theory,
    evolutionary game theory and neural networks. No optimization &mdash; just
    mutation, evolution and natural selection.`,

  /**
   * The walk-through.
   *
   * `stage` names the recorded snapshot to draw and `effect` the animation laid
   * over it. `code` is a pair of strings found in the script, marking the first
   * and last line to light up — text and not line numbers, so editing
   * explain_minimal.py cannot silently point a step at the wrong place. A step
   * that needs two separate runs of the script gives an array of pairs.
   *
   * Write an anchor with its real leading whitespace: indentation is part of
   * the match when it is there (see `carries`), which is what tells the end of
   * a function from a `return` nested inside it. The end anchor is searched
   * for only after the start one, so it has to be unique in that window rather
   * than in the whole file.
   */
  STEPS: [
    {
      title: 'An Individual Node with a Brain', intro: true,
      stage: 'repro.observe', solo: true, effect: 'brains bare',
      code: ['class Brain:', 'w += mask * np.random.randn'],
      text: `A node is one agent. It holds tokens and a small neural network.
        <p>The network is never trained. It is made at random, copied at a birth
        or a conquest, and changed a little by mutation.</p>`
    },
    {
      title: 'A Network of Individuals', intro: true,
      stage: 'repro.observe', effect: 'brains arrive',
      code: ['# ---- the starting graph ----', 'self.next_id = AGENTS'],
      text: `Agents start in a ring, each linked to its nearest few; a fifth of the
        links are redrawn at random.
        <p>A fixed pile of tokens is shared out. The total never changes: every
        rule only moves tokens.</p>`
    },
    {
      title: 'Start of Simulation Loop', intro: true,
      stage: 'repro.observe', effect: 'brains',
      code: ['    def step(self) -> None:', '        self.game()'],
      text: `One iteration is two phases: reproduction, then the game. Each ends by
        removing the dead.
        <p>The steps below repeat.</p>`
    },

    {
      title: 'Observation — Reproduction Phase', emblem: 'eye',
      stage: 'repro.observe', effect: 'eyes',
      code: ['    def observe(self, u: int', 'return self.brains[u].forward(x)'],
      text: `Each agent reads itself and every neighbour: tokens, links and the last
        messages.
        <p>From this one look its brain decides everything it does in the
        phase, and what it tells each neighbour.</p>`
    },
    {
      title: 'Reproduction and Handover', emblem: 'heart',
      stage: 'repro.born', effect: 'brains inherit',
      code: ['# ---- how much of me goes into a child ----', 'self.unlink(parent, v)'],
      text: `An agent may spend part of its tokens on a child. The child gets exactly
        those tokens, a mutated copy of the brain, and links to the agents the
        parent chooses.
        <p>The parent may also <b>hand over</b> one of its own links to the
        child.</p>
        <p>Newborns and their links are green.</p>`
    },
    {
      title: 'Elimination', emblem: 'skull',
      stage: 'repro.cleanup', effect: 'brains',
      code: ['    def cleanup(self) -> None:', 'self.tokens[random.choice(survivors)] += 1'],
      text: `After each phase the dead are removed: first every agent with no tokens,
        then every piece cut off from the largest one.
        <p>Their tokens go to random survivors.</p>`
    },
    {
      title: 'Observation — Game Phase', emblem: 'eye',
      stage: 'game.observe', effect: 'eyes',
      code: ['    def game(self) -> None:', 'y = self.observe(u, targets)'],
      text: `The game starts with the same look.
        <p>The network has changed since the first one: children were born, and
        the dead are gone.</p>`
    },
    {
      title: 'Colonel Blotto Game', emblem: 'swords', emblemAfter: 'flag',
      stage: 'game.stake', effect: 'brains stakes conquer',
      code: [['# ---- everyone stakes at once ----', 'self.unlink(a, b)'],
             ['def resolve(staked: dict', '    return hegemon']],
      text: `Every agent stakes all its tokens on itself and its neighbours. A node
        keeps everything staked on it.
        <p>The largest staker, the <b>hegemon</b>, takes the node, unless
        smaller stakers who marked their stake as revolt together outweigh it;
        then one of them takes it.</p>
        <p>The winner's brain is copied into the node. Links that carried no
        tokens are cut.</p>`
    },
    {
      title: 'Elimination', emblem: 'skull',
      stage: 'game.cleanup', effect: 'brains',
      code: ['    def cleanup(self) -> None:', 'self.tokens[random.choice(survivors)] += 1'],
      text: `The same two removals.
        <p>Cut links are what usually strand an agent: with no link left it is
        outside the largest piece.</p>`
    },
    {
      title: 'Mutation', emblem: 'dna',
      stage: 'game.mutate', effect: 'brains mutate',
      code: ['# ---- everyone mutates ----', 'brain.mutate()'],
      text: `Every surviving brain is changed a little, in every iteration. It is the
        only source of variation.
        <p>Then the loop starts again.</p>`
    }
  ]
};

Object.assign(Explain, {
  init() {
    this.canvas = document.getElementById('explainCanvas');
    if (!this.canvas) return;
    this.textEl = document.getElementById('explainText');
    this.noteEl = document.querySelector('.ex-note');
    this.codeEl = document.getElementById('explainCode');
    this.countEl = document.getElementById('explainCount');

    document.getElementById('explainPrev').addEventListener('click', () => this.go(-1));
    document.getElementById('explainNext').addEventListener('click', () => this.go(1));
    document.addEventListener('keydown', e => {
      if (!this.active) return;
      const tag = document.activeElement && document.activeElement.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowLeft') { this.go(-1); e.preventDefault(); }
      if (e.key === 'ArrowRight') { this.go(1); e.preventDefault(); }
    });

    // Another palette, another light: draw the emblem on the stage again in it.
    window.addEventListener('themechange', () => this.bigEmblem(this._bigEmblem, { again: true }));
    const query = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    this.calm = !!(query && query.matches);
    query?.addEventListener?.('change', event => { this.calm = event.matches; });
  },

  setActive(active) {
    this.active = active;
    if (active && !this.stages && !this._loading) this.load();
  },

  async load() {
    this._loading = true;
    try {
      const [run, script] = await Promise.all([
        fetch(this.RUN).then(r => r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))),
        fetch(this.SCRIPT).then(r => r.ok ? r.text() : Promise.reject(new Error(`HTTP ${r.status}`)))
      ]);

      this.script = script;
      this.lines = script.split('\n');
      this.stages = run.stages;

      // Stages in the order they happened, grouped by iteration, so a step can
      // ask for "game.stake in the third recorded iteration".
      this.byIteration = new Map();
      for (const stage of this.stages) {
        if (!this.byIteration.has(stage.iteration)) this.byIteration.set(stage.iteration, {});
        this.byIteration.get(stage.iteration)[stage.step] = stage;
      }
      this.iterations = [...this.byIteration.keys()].sort((a, b) => a - b);

      // The staking and the conquest are one step to a reader — the tokens
      // move, and where they land is who won — but the engine notes them
      // separately, and it is the staking's snapshot that still has the piles
      // as they stood. Carry who took what back onto it.
      for (const stages of this.byIteration.values()) {
        const stake = stages['game.stake'], conquer = stages['game.conquer'];
        if (stake && conquer) stake.marks.taken = conquer.marks.taken || [];
      }

      this.renderCode();
      this.view = StepView.create(this.canvas);

      // One scale for the green dots across the whole walk-through. The
      // richest holding in each stage, at the 95th percentile of those: a
      // single freak pile in one stage should not shrink every other step's
      // ring, and a step where nobody is rich should not inflate it.
      const peaks = this.stages
        .map(stage => Math.max(0, ...stage.tokens))
        .sort((a, b) => a - b);
      this.view.tokenRef = peaks.length
        ? peaks[Math.min(peaks.length - 1, Math.floor(peaks.length * 0.95))]
        : 1;

      this.showStep(0, { carry: false });
    } catch (err) {
      this.textEl.innerHTML =
        `<h3 class="ex-title">The walk-through could not be loaded</h3>` +
        `<p>${err.message}</p>`;
      console.warn('explanation:', err.message);
    } finally {
      this._loading = false;
    }
  },

  /**
   * The whole script, one line per row, so a region can be lit up by adding a
   * class rather than by re-rendering the text.
   */
  renderCode() {
    const coloured = this.colour(this.lines);
    this.codeEl.innerHTML = coloured.map((html, i) =>
      `<div class="explain-line" data-line="${i}">` +
      `<span class="explain-no">${i + 1}</span>` +
      `<span class="explain-src">${html || '&nbsp;'}</span></div>`).join('');
    this.lineEls = [...this.codeEl.querySelectorAll('.explain-line')];
  },

  /**
   * Colour the script, one line at a time, carrying state between them.
   *
   * Written here rather than pulled in: a highlighter is a few dozen lines for
   * the subset of Python this one file uses, and a dependency for the rest.
   *
   * It has to work line by line, because each line is its own row so that a
   * region can be lit. That makes one thing essential — remembering which
   * lines are inside a docstring. Most sections of the script open with one,
   * and a highlighter that loses track starts colouring the prose as code and
   * the code as prose and never recovers.
   */
  colour(lines) {
    const KEYWORDS = new Set(['and', 'as', 'assert', 'async', 'await', 'break',
      'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally',
      'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal',
      'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
      'True', 'False', 'None']);
    const BUILTINS = new Set(['abs', 'all', 'any', 'bool', 'dict', 'enumerate',
      'float', 'int', 'len', 'list', 'max', 'min', 'object', 'print', 'range',
      'round', 'set', 'sorted', 'str', 'sum', 'tuple', 'zip', 'isinstance',
      'super', 'type', 'open']);

    const tag = (cls, text) => `<span class="${cls}">${Markdown.escape(text)}</span>`;
    const TRIPLES = ['"""', "'''"];
    const out = [];
    let triple = null;              // the delimiter we are inside, if any

    for (const line of lines) {
      let html = '';
      let i = 0;

      if (triple) {
        const end = line.indexOf(triple);
        if (end < 0) { out.push(tag('tok-str', line)); continue; }
        html += tag('tok-str', line.slice(0, end + 3));
        i = end + 3;
        triple = null;
      }

      while (i < line.length) {
        const ch = line[i];
        const rest = line.slice(i);

        if (ch === '#') { html += tag('tok-com', rest); break; }

        const three = line.slice(i, i + 3);
        if (TRIPLES.includes(three)) {
          const end = line.indexOf(three, i + 3);
          if (end < 0) { html += tag('tok-str', rest); triple = three; break; }
          html += tag('tok-str', line.slice(i, end + 3));
          i = end + 3;
          continue;
        }

        if (ch === '"' || ch === "'") {
          let j = i + 1;
          while (j < line.length && line[j] !== ch) {
            if (line[j] === '\\') j++;
            j++;
          }
          html += tag('tok-str', line.slice(i, Math.min(j + 1, line.length)));
          i = j + 1;
          continue;
        }

        if (ch === '@' && /[A-Za-z_]/.test(line[i + 1] || '')) {
          const word = /^@[\w.]+/.exec(rest)[0];
          html += tag('tok-dec', word);
          i += word.length;
          continue;
        }

        if (/[0-9]/.test(ch) && !/\w/.test(line[i - 1] || '')) {
          const num = /^[0-9][\w.]*/.exec(rest)[0];
          html += tag('tok-num', num);
          i += num.length;
          continue;
        }

        if (/[A-Za-z_]/.test(ch)) {
          const word = /^[A-Za-z_]\w*/.exec(rest)[0];
          let cls = null;
          if (KEYWORDS.has(word)) cls = 'tok-kw';
          else if (word === 'self' || word === 'cls') cls = 'tok-self';
          else if (/\b(def|class)\s+$/.test(line.slice(0, i))) cls = 'tok-def';
          else if (BUILTINS.has(word)) cls = 'tok-bi';
          html += cls ? tag(cls, word) : Markdown.escape(word);
          i += word.length;
          continue;
        }

        html += Markdown.escape(ch);
        i++;
      }
      out.push(html);
    }
    return out;
  },

  /**
   * Does this line carry this anchor?
   *
   * Indentation counts when the anchor has any. An anchor written with four
   * leading spaces is naming a line at that depth, and a plain substring test
   * throws that away — `'    return hegemon'` then matches a `return hegemon`
   * eight columns in just as happily. It did: the Blotto step's second region
   * ended at an early return inside `resolve` instead of at the end of it, and
   * stopped short of the mob walk the step's own words describe. Anchors with
   * no leading space are naming a fragment of a line and still match anywhere
   * in one.
   */
  carries(line, anchor) {
    return /^\s/.test(anchor) ? line.startsWith(anchor) : line.includes(anchor);
  },

  /**
   * The lines a step is about, found by searching for its anchors.
   *
   * By text and not by line number, so editing the script cannot quietly point
   * a step at the wrong place. A step usually names one run of the script, but
   * not always: the game stakes in one place and works out who won in another,
   * with the whole cleanup sitting between them. Naming both is better than
   * lighting the hundred and forty lines from the first to the last.
   *
   * An anchor that finds nothing is dropped and reported to the console, and
   * the step lights whatever else it named. Silence here is what let a wrong
   * region ship: see tests/test_explain_anchors.js, which resolves every step
   * against the real script and fails on an anchor that has drifted, gone
   * ambiguous, or grown a region too long to read.
   */
  regions(step) {
    const pairs = Array.isArray(step.code[0]) ? step.code : [step.code];
    const found = [];
    for (const [head, tail] of pairs) {
      const from = this.lines.findIndex(l => this.carries(l, head));
      if (from < 0) { this.lost(step, 'start', head); continue; }
      const rest = this.lines.slice(from);
      const offset = rest.findIndex((l, i) => i > 0 && this.carries(l, tail));
      if (offset < 0) { this.lost(step, 'end', tail); continue; }
      found.push({ from, to: from + offset });
    }
    return found;
  },

  /** Say that an anchor stopped matching, rather than quietly lighting less. */
  lost(step, which, anchor) {
    console.warn(`explanation: "${step.title}" names a region whose ${which} `
               + `anchor is no longer in explain_minimal.py: ${JSON.stringify(anchor)}`);
  },

  go(by) {
    let next = this.at + by;
    // Past the last step, round again on the next recorded iteration.
    const firstCycle = this.STEPS.findIndex(s => !s.intro);
    if (next >= this.STEPS.length) {
      next = firstCycle;
      this.cycle = (this.cycle + 1) % Math.max(1, this.iterations.length);
    } else if (next < 0) {
      next = 0;
    }
    this.showStep(next);
  },

  /**
   * One agent on its own, for the opening step.
   *
   * Cut from the real recording rather than invented: the busiest agent in the
   * first stage, with its links dropped. What is being introduced is a node, so
   * the picture is a node.
   */
  soloStage(stage) {
    let best = 0;
    stage.tokens.forEach((t, i) => { if (t > stage.tokens[best]) best = i; });
    return {
      step: stage.step,
      iteration: stage.iteration,
      ids: [stage.ids[best]],
      tokens: [stage.tokens[best]],
      edges: [],
      marks: {}
    };
  },

  showStep(index, { carry = true } = {}) {
    if (!this.stages) return;
    this.at = Math.max(0, Math.min(this.STEPS.length - 1, index));
    const step = this.STEPS[this.at];

    // The title and where you are sit at the top of the explanation itself,
    // not in a bar above all three panes: they belong to the words.
    const first = this.STEPS.findIndex(s => !s.intro);
    const where = step.intro
      ? 'Before the loop'
      : `Step ${this.at - first + 1} / ${this.STEPS.length - first}`;
    this.textEl.innerHTML =
      (this.at === 0 ? `<p class="ex-lead">${this.LEAD}</p>` : '') +
      `<h3 class="ex-title">${step.title}</h3>` +
      `<p class="ex-step">${where}</p>` +
      `<p>${step.text}</p>`;
    // The title arrives as the front page's does, out of the machine's digits.
    Decoder.decode(this.textEl.querySelector('.ex-title'));
    this.noteEl.style.backgroundImage = this.emblem(step.emblem);
    this._shownEmblem = step.emblem;
    this.bigEmblem(step.emblem);
    // Only the emblem needs the room it takes; a step without one gets its
    // full width back — padding and the footer's pull against it together,
    // which is why it is a class and not a style set here.
    this.noteEl.classList.toggle('bare', !step.emblem);
    this.noteEl.scrollTop = 0;
    // The bar keeps only how far through the whole walk you are; the step's own
    // number lives with its words.
    this.countEl.textContent = `${this.at + 1} of ${this.STEPS.length}`;

    // ---- the code ----
    const regions = this.regions(step);
    this.lineEls.forEach((el, i) => {
      el.classList.toggle('lit', regions.some(r => i >= r.from && i <= r.to));
    });
    if (regions.length) {
      // Measured against the scroller itself. offsetTop is counted from the
      // nearest positioned ancestor, which is not this panel, so the lit lines
      // were being scrolled to a position belonging to some other box — they
      // landed wherever that box happened to put them.
      const box = this.codeEl.getBoundingClientRect();
      const first = this.lineEls[regions[0].from].getBoundingClientRect();
      const last = this.lineEls[regions[0].to].getBoundingClientRect();
      const top = first.top - box.top + this.codeEl.scrollTop;
      const tall = last.bottom - first.top;
      // Centred when it fits, and started from the top when it does not:
      // centring a region taller than the panel hides the beginning of it.
      const want = tall < box.height
        ? top - (box.height - tall) / 2
        : top - 24;
      this.codeEl.scrollTo({
        top: Math.max(0, want),
        behavior: this._firstScrollDone ? 'smooth' : 'auto'
      });
      this._firstScrollDone = true;
    }

    // ---- the picture ----
    const iteration = this.iterations[this.cycle];
    let stage = (this.byIteration.get(iteration) || {})[step.stage];
    if (stage && step.solo) stage = this.soloStage(stage);
    if (stage) StepView.show(this.view, stage, { effect: step.effect || null });
  },

  /**
   * One animation frame, handed over by App while the explanation is shown.
   * Stepped at most a twentieth of a second at a time, so a slow frame slows
   * the picture rather than making it jump.
   */
  tick(elapsed, now) {
    const dt = Math.min(0.05, elapsed);
    if (this.view) this.view.calm = this.calm;
    if (this.view && this.stages) {
      StepView.tick(this.view, dt);
      StepView.gaze(this.view, now / 1000);
      StepView.mutating(this.view);
      StepView.draw(this.view, now / 1000, dt);

      // A step with two halves wears the emblem of the half being shown: the
      // game is swords while the tokens are crossing and a flag once the
      // brains start moving.
      const step = this.STEPS[this.at];
      const want = (step.emblemAfter && this.view._conquest)
        ? step.emblemAfter : step.emblem;
      if (want !== this._shownEmblem) {
        this._shownEmblem = want;
        this.noteEl.style.backgroundImage = this.emblem(want);
        this.bigEmblem(want);
      }
    }
  }
});
