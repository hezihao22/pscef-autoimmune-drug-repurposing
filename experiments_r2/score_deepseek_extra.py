"""Score the ~2,460 delta items for hub_penalized, budget_1path, and budget_5paths
so R3 §2.5 retrieval robustness comparisons have full 3-expert DeepSeek + PSCEF + RRF numbers.
"""
from pathlib import Path
import os, json, time, hashlib, threading, concurrent.futures
import requests

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parent / 'work'
V3 = ROOT / 'experiments_v3'

v3_items = json.loads((V3 / 'work/full_items.json').read_text(encoding='utf-8'))
v3_texts = {x['text'] for x in v3_items.values()}
existing = json.loads((WORK / 'r2_deepseek_scores.json').read_text(encoding='utf-8'))

extra_needed = {}
for name in ['main6_hub_penalized', 'main6_budget_1path', 'main6_budget_5paths']:
    ds = json.loads((WORK / f'{name}.json').read_text(encoding='utf-8'))
    for x in ds.values():
        t = x['text']
        if t not in v3_texts:
            tid = hashlib.sha256(t.encode('utf-8')).hexdigest()[:20]
            if tid not in existing:
                extra_needed[tid] = t

print(f'Extra retrieval sensitivity items to score: {len(extra_needed)}', flush=True)
SYSTEM_PROMPT = json.loads((ROOT / 'configs/deepseek_baseline_prompt.json').read_text(encoding='utf-8'))['system']
API_KEY = os.environ['DEEPSEEK_API_KEY']
HEADERS = {'Authorization': f'Bearer {API_KEY}', 'Content-Type': 'application/json'}
OUT_EXTRA = WORK / 'r2_deepseek_extra.json'

done = {}
lock = threading.Lock()

def score_batch(batch_tids):
    payload = [{'id': i, 'evidence': extra_needed[tid]} for i, tid in enumerate(batch_tids)]
    content = json.dumps(payload, ensure_ascii=False)
    for attempt in range(5):
        try:
            r = requests.post('https://api.deepseek.com/chat/completions', headers=HEADERS, json={
                'model': 'deepseek-flash',
                'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': content}],
                'temperature': 0,
                'thinking': {'type': 'disabled'},
                'max_tokens': 1024,
                'response_format': {'type': 'json_object'},
            }, timeout=120)
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            parsed = {int(x['id']): float(x['score']) for x in json.loads(j['choices'][0]['message']['content'])['items']}
            saved = {}
            for i, tid in enumerate(batch_tids):
                s = parsed.get(i)
                if s is not None and 0.0 <= s <= 100.0:
                    saved[tid] = {'tid': tid, 'score': s, 'model': j.get('model'), 'request_id': j.get('id')}
            if len(saved) < len(batch_tids) and attempt < 4:
                continue
            with lock:
                done.update(saved)
            return
        except Exception:
            time.sleep(1.5 * (2 ** attempt))

tids = sorted(extra_needed.keys())
batches = [tids[i : i + 20] for i in range(0, len(tids), 20)]
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(score_batch, batches))

still = sorted(set(tids) - set(done.keys()))
if still:
    mb = [still[i : i + 4] for i in range(0, len(still), 4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(score_batch, mb))

assert len(done) == len(extra_needed), f'{len(done)} != {len(extra_needed)}'
OUT_EXTRA.write_text(json.dumps(done), encoding='utf-8')
rb = requests.get('https://api.deepseek.com/user/balance', headers=HEADERS, timeout=15)
print('Extra complete:', len(done), '| Balance:', rb.text.strip(), flush=True)
