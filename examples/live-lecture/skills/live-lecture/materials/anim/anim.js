/* CS1501 动画知识库 · 共享播放器 (Stepper)
 *
 * 统一的「单步 / 自动播放」控制器。每个动画只需定义一组 step：
 *   { caption: "这一步在讲什么(可含 <b> <code>)", apply(stage, ctx){ ...改变 DOM 类/属性... } }
 * Stepper 负责：注入控制条、进度、字幕、键盘(←/→/空格)、prefers-reduced-motion、自动播放。
 *
 * 用法：
 *   import 不需要——直接 <script src="../shared/anim.js"></script>，然后：
 *   CS.mount({
 *     stage: '#stage',
 *     steps: [ {caption:'…', apply(st){…}}, … ],
 *     autoplayDelay: 1600,          // 可选，自动播放每步间隔(ms)
 *     loop: false                   // 可选，自动播放到末尾是否回到开头
 *   });
 *
 * 约定：apply(stage, ctx) 必须是「幂等」的——给定 step 索引，能从任何状态正确渲染该步的最终画面，
 * 这样前进/后退/跳转都正确。不要在 apply 里做相对增量（除非自己处理回退）。
 */
(function () {
  const prefersReduced = window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  class Stepper {
    constructor(opts) {
      this.stage = typeof opts.stage === 'string' ? document.querySelector(opts.stage) : opts.stage;
      this.steps = opts.steps || [];
      this.autoplayDelay = opts.autoplayDelay || 1700;
      this.loop = !!opts.loop;
      this.ctx = opts.ctx || {};
      this.i = -1;
      this.playing = false;
      this._timer = null;
      this._build();
      this._ensureVisibleSvgs();
      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => this._ensureVisibleSvgs());
      }
      // 支持 ?step=N 深链到指定步（从1开始，便于截图/分享），?autoplay=1 自动播放
      let start = 0;
      try {
        const p = new URLSearchParams(location.search);
        const s = parseInt(p.get('step'), 10);
        if (!isNaN(s)) start = Math.max(0, Math.min(this.steps.length - 1, s - 1));
        this.go(start);
        if (p.get('autoplay') === '1') this.play();
        else return;
      } catch (e) { /* ignore */ }
      this.go(start);
    }

    _build() {
      // 字幕区
      this.captionEl = document.createElement('div');
      this.captionEl.className = 'anim-caption';
      this.captionEl.setAttribute('aria-live', 'polite');

      // 控制条
      const bar = document.createElement('div');
      bar.className = 'anim-controls';
      bar.innerHTML = `
        <button class="anim-btn" data-act="restart" title="重新开始 (R)" aria-label="重新开始">↺</button>
        <button class="anim-btn" data-act="prev" title="上一步 (←)" aria-label="上一步">‹ 上一步</button>
        <button class="anim-btn anim-btn-primary" data-act="play" title="播放/暂停 (空格)" aria-label="播放">▶ 播放</button>
        <button class="anim-btn" data-act="next" title="下一步 (→)" aria-label="下一步">下一步 ›</button>
        <div class="anim-progress" role="progressbar" aria-label="进度"><div class="anim-progress-bar"></div></div>
        <span class="anim-step-count"></span>`;
      this.bar = bar;
      this.barEl = {
        restart: bar.querySelector('[data-act=restart]'),
        prev: bar.querySelector('[data-act=prev]'),
        play: bar.querySelector('[data-act=play]'),
        next: bar.querySelector('[data-act=next]'),
        progress: bar.querySelector('.anim-progress-bar'),
        count: bar.querySelector('.anim-step-count'),
      };

      const card = this.stage.closest('.anim-card') || this.stage.parentElement;
      card.appendChild(this.captionEl);
      card.appendChild(bar);

      this.barEl.restart.addEventListener('click', () => { this.pause(); this.go(0); });
      this.barEl.prev.addEventListener('click', () => { this.pause(); this.prev(); });
      this.barEl.next.addEventListener('click', () => { this.pause(); this.next(); });
      this.barEl.play.addEventListener('click', () => this.toggle());

      document.addEventListener('keydown', (e) => {
        if (e.target.matches('input,textarea')) return;
        if (e.key === 'ArrowLeft') { this.pause(); this.prev(); }
        else if (e.key === 'ArrowRight') { this.pause(); this.next(); }
        else if (e.key === ' ') { e.preventDefault(); this.toggle(); }
        else if (e.key.toLowerCase() === 'r') { this.pause(); this.go(0); }
      });
    }

    _ensureVisibleSvgs() {
      if (!this.stage) return;
      this.stage.querySelectorAll('svg:not(.links)').forEach((svg) => {
        const rect = svg.getBoundingClientRect();
        if (rect.width <= 0 || rect.height >= 20) return;
        const vb = (svg.getAttribute('viewBox') || '').trim().split(/[\s,]+/).map(Number);
        const ratio = vb.length === 4 && vb[2] > 0 && vb[3] > 0 ? vb[2] / vb[3] : 16 / 9;
        const targetHeight = Math.max(280, Math.min(460, Math.round(rect.width / ratio)));
        const parent = svg.parentElement;
        if (parent && parent !== this.stage && parent.getBoundingClientRect().height < 20) {
          parent.style.height = `${targetHeight}px`;
        } else {
          svg.style.height = `${targetHeight}px`;
        }
      });
    }

    go(idx) {
      if (idx < 0 || idx >= this.steps.length) return;
      this.i = idx;
      const step = this.steps[idx];
      try { step.apply && step.apply(this.stage, this.ctx); }
      catch (err) { console.error('[CS animation] step', idx, 'failed:', err); }
      this.captionEl.innerHTML = step.caption || '';
      const pct = this.steps.length <= 1 ? 100 : (idx / (this.steps.length - 1)) * 100;
      this.barEl.progress.style.width = pct + '%';
      this.barEl.count.textContent = `${idx + 1} / ${this.steps.length}`;
      this.barEl.prev.disabled = idx === 0;
      this.barEl.next.disabled = idx === this.steps.length - 1 && !this.loop;
    }

    next() {
      if (this.i < this.steps.length - 1) this.go(this.i + 1);
      else if (this.loop) this.go(0);
      else this.pause();
    }
    prev() { if (this.i > 0) this.go(this.i - 1); }

    toggle() { this.playing ? this.pause() : this.play(); }
    play() {
      if (this.i >= this.steps.length - 1 && !this.loop) this.go(0);
      this.playing = true;
      this.barEl.play.innerHTML = '❚❚ 暂停';
      const tick = () => {
        if (!this.playing) return;
        if (this.i >= this.steps.length - 1 && !this.loop) { this.pause(); return; }
        this.next();
        if (this.playing) this._timer = setTimeout(tick, this.autoplayDelay);
      };
      this._timer = setTimeout(tick, prefersReduced ? this.autoplayDelay * 0.6 : this.autoplayDelay);
    }
    pause() {
      this.playing = false;
      this.barEl.play.innerHTML = '▶ 播放';
      clearTimeout(this._timer);
    }
  }

  // 便捷工厂
  function mount(opts) { return new Stepper(opts); }

  // 小工具：批量切换类
  function setClass(el, cls, on) { el && el.classList.toggle(cls, !!on); }
  function clearAll(nodeList, ...cls) {
    nodeList.forEach(el => cls.forEach(c => el.classList.remove(c)));
  }

  window.CS = { Stepper, mount, setClass, clearAll, prefersReduced };
})();
