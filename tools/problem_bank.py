"""Render the root index and the website from the same offline catalogue."""
import csv
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlsplit, unquote
import sys

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT/'Practice/problems.csv'
START, END = '<!-- problem-bank -->', '<!-- /problem-bank -->'
TOPICS = {
    'Theory':'Check your answers by varying one assumption.',
    'Tabular':'Fit a simple baseline and inspect individual errors before tuning.',
    'Vision':'Plot the image and its label after applying every transformation.',
    'Language':'Check the tokens, the mask and the scoring unit on a short string.',
    'Signals':'Split by source or time before creating overlapping windows.',
    'Audio':'Listen to a clip, check its sample rate and inspect its spectrogram.',
    'Agents':'Simulate a single episode by hand and record which information is visible.',
    'Multimodal':'Test one input channel at a time to see what it contributes.',
    'Algorithms':'Solve a small instance by hand before optimizing the implementation.',
}

def load():
    with BANK.open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    seen=set()
    for r in rows:
        key=r['id']
        assert key and key not in seen and r['topic'] in TOPICS, key
        seen.add(key)
        assert r['level'] in ('1','2','3','4','5') and r['rating'] in ('Guide','Artix','Estimate'),key
        assert r['contest'] and r['title'] and r['task'],key
        assert bool(r['answer']) == (r['kind'] not in ('','See source','Solved notebook')),key
        assert bool(r['extra'])==bool(r['kind2']),key
        for field in ('task','answer','extra','guide'):
            url=r[field]
            if not url: continue
            u=urlsplit(url)
            if u.scheme:
                assert u.scheme=='https' and u.hostname and ' ' not in url, url
            else:
                path=(ROOT/unquote(u.path)).resolve()
                assert path.is_relative_to(ROOT) and path.is_file(),url
    return rows

def link(text,url):
    if not url.startswith('https://'):
        url=quote(url,safe='/#')
    url=url.replace('(','%28').replace(')','%29')
    return f'[{text}]({url})'

def ordered(rows):
    order = {t: i for i, t in enumerate(TOPICS)}
    return sorted(rows, key=lambda r: (order[r['topic']], r['level'], r['contest'], r['title']))

def render(rows):
    rows = ordered(rows)
    counts=Counter(r['topic'] for r in rows)
    lines=[START,'## Problem bank','',
        f'**{len(rows)} entries** across nine topics. Pick a topic, then work down from level 1 to 5. '
        'Search this page for `China NOAI`, `Singapore NOAI`, `AICC`, `AIIC` or an event year. '
        'One row can represent a whole theory paper. Reused tasks can appear in separate rounds.',
        '', ' · '.join(f'[{t} ({counts[t]})](#{t.lower()})' for t in TOPICS),'',
        '**1** single skill · **2** standard baseline · **3** combine techniques · **4** custom modelling · **5** research challenge. '
        'Ratings are for practice, never official scores. **~** marks provisional estimates. '
        'The [source notes](Practice/sources.md) explain coverage, attribution, data access and [CSV](Practice/problems.csv) updates.','',
        'Open a title for the statement or archive card. **See source** means the index lists solution material on the linked page. '
        'A dash means we have no separate solution link. **Hint** is the official GAITE hint. '
        'Some competition platforms require a login or acceptance of their rules.','']
    for topic,tip in TOPICS.items():
        lines.extend(['### '+topic,'',tip,'','| Level | Event | Problem | After trying |','|---:|---|---|---|'])
        group=(r for r in rows if r['topic']==topic)
        for r in group:
            def plain(x):return x.replace('|','\\|').replace('$','&#36;').replace('<','&lt;')
            refs=[]
            if r['guide']:refs.append(link('Guide',r['guide']))
            for label,dest in [('kind','answer'),('kind2','extra')]:
                if r[dest]:refs.append(link(r[label],r[dest]))
                elif r[label]:refs.append(r[label])
            lv=('~' if r['rating']=='Estimate' else '')+r['level']
            lines.append('| '+' | '.join([lv,plain(r['contest']),link(plain(r['title']),r['task']),' · '.join(refs) or '—'])+' |')
        lines.extend(['','[Back to topics](#problem-bank)',''])
    return '\n'.join(lines+[END])

def update(check=False):
    readme=ROOT/'README.md'
    old=readme.read_text('utf8')
    before,rest=old.split(START)
    _,after=rest.split(END)
    new=before+render(load())+after
    if new!=old:
        if check:raise SystemExit('Outdated README. Run python tools/problem_bank.py')
        readme.write_text(new,encoding='utf8',newline='\n')

if __name__=='__main__':
    update('--check' in sys.argv)
