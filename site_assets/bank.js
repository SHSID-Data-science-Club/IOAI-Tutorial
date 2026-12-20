// Progressive enhancement. Without JS the links and all topic tables still work.
(() => {
  function mount() {
    const bar = document.querySelector('#practice-filters');
    if (!bar || bar.dataset.ready) return;
    bar.dataset.ready = '1';
    const key = 'ioai-practice-v1';
    let done = new Set();
    let saved = true;
    try { done = new Set(JSON.parse(localStorage.getItem(key) || '[]')); }
    catch { saved = false; }
    const q = bar.querySelector('input[type=search]');
    const level = bar.querySelector('#practice-level');
    const mode = bar.querySelector('#practice-mode');
    const status = bar.querySelector('output');
    const tables = [...bar.closest('article').querySelectorAll('table')];
    const ids = JSON.parse(document.getElementById('practice-ids').textContent);
    const rows = tables.flatMap(table => [...table.tBodies[0].rows]);
    if (rows.length !== ids.length) return;
    const entries = rows.map((row,i) => {
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = done.has(ids[i]);
      box.setAttribute('aria-label', 'Solved ' + row.cells[2].textContent);
      box.addEventListener('change', () => {
        if (box.checked) done.add(ids[i]);
        else done.delete(ids[i]);
        try { localStorage.setItem(key, JSON.stringify([...done])); }
        catch { saved = false; }
        filter();
      });
      row.cells[0].prepend(box, ' ');
      return {row, box, text:row.textContent.toLowerCase(),
        lv:row.cells[0].textContent.trim().replace('~',''),
        solution:!!row.cells[3].querySelector('a')};
    });
    function filter() {
      const terms = q.value.toLowerCase().trim().split(/\s+/);
      let count = 0;
      for (const e of entries) {
        const show = terms.every(t => e.text.includes(t))
          && (!level.value || e.lv === level.value)
          && (mode.value !== 'todo' || !e.box.checked)
          && (mode.value !== 'done' || e.box.checked)
          && (mode.value !== 'link' || e.solution);
        e.row.hidden = !show;
        if (show) count++;
      }
      for (const t of tables) t.hidden = !t.querySelector('tbody tr:not([hidden])');
      status.textContent = count + ' shown · ' + entries.filter(e => e.box.checked).length +
        ' solved' + (saved ? ' on this device' : ' · session only');
    }
    bar.hidden = false;
    bar.addEventListener('input', filter);
    bar.querySelector('button').onclick = () => {q.value = level.value = mode.value = ''; filter();};
    filter();
  }
  if (typeof document$ !== 'undefined') document$.subscribe(mount);
  else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded',mount);
  else mount();
})();
