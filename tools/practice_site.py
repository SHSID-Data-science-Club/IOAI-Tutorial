"""Practice section of the static study site."""
import json
import shutil
import problem_bank as bank

PAGES = {
    'Practice/singapore.md':'practice/singapore.md',
    'Practice/baselines.md':'practice/baselines.md',
    'Practice/astana.md':'practice/astana.md',
    'Practice/sources.md':'practice/sources.md',
    'Practice/math.md':'practice/math.md',
    'Practice/fieldwork.md':'practice/fieldwork.md',
    'Practice/problems.csv':'practice/problems.csv',
}
CONTROLS = """<div id="practice-filters" hidden>
<label>Search <input type="search" placeholder="e.g. China NOAI 2026"></label>
<label>Level <select id="practice-level"><option value="">All</option>
<option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select></label>
<label>Show <select id="practice-mode"><option value="">All</option>
<option value="link">Linked help</option><option value="todo">Unsolved</option>
<option value="done">Solved</option></select></label>
<button type="button">Clear filters</button><output aria-live="polite"></output>
</div>"""

def register(mapping):
    mapping.update(PAGES)
    mapping["IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf"] = "practice/aiic-paper.pdf"
    mapping["IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf"] = "practice/aiic-notes.pdf"
    for nb in (bank.ROOT/'Old Documents').rglob('*.ipynb'):
        number = nb.parent.name.split()[0].rstrip('.')
        if number.startswith(('1.2.', '1.3.', '1.4.')):
            mapping[nb.relative_to(bank.ROOT).as_posix()] = f"practice/math/{number}.ipynb"
            md = nb.with_suffix('.md')
            if md.is_file():
                mapping[md.relative_to(bank.ROOT).as_posix()] = f"practice/math/{number}.txt"
    for p in (bank.ROOT/'Practice/code').glob('*.py'):
        mapping['Practice/code/'+p.name]='practice/code/'+p.name

def build(out, linker, convert):
    for src,dst in linker.mapping.items():
        if not dst.startswith("practice/"):
            continue
        page=out/dst
        page.parent.mkdir(parents=True,exist_ok=True)
        if dst.endswith('.md'):
            content=convert((bank.ROOT/src).read_text(encoding='utf8'))
            page.write_text(linker.rewrite(content,'Practice',dst,src),encoding='utf8')
        else:
            shutil.copyfile(bank.ROOT/src,page)
    rows=bank.load()
    page='practice/index.md'
    ids=[r['id'] for r in bank.ordered(rows)]
    data=json.dumps(ids).replace('<',r'\u003c')
    content=linker.rewrite(bank.render(rows),'',page,'README.md')
    content=content.replace('## Problem bank','# Problem bank').replace('### ','## ')
    content=content.replace('GitHub README','catalogue')
    content=content.replace('## Theory',CONTROLS+f'\n<script type="application/json" id="practice-ids">{data}</script>\n\n## Theory',1)
    (out/page).write_text(content,encoding='utf8')
