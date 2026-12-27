"""Resumable batch scorer for all 36,175 unique R2 texts via DeepSeek API (deepseek-flash).
Uses identical prompt, temperature=0, thinking=disabled, 16-item JSON batches as R1 score_full.py.
Never stores API keys on disk.
"""
from pathlib import Path
import os, json, time, threading, concurrent.futures
import requests

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parent / 'work'
NEEDED = json.loads((WORK / 'deepseek_needed_texts.json').read_text(encoding='utf-8'))
OUT_JSONL = WORK / 'r2_deepseek_scores.jsonl'
OUT_JSON = WORK / 'r2_deepseek_scores.json'
LEDGER = WORK / 'r2_deepseek_usage.jsonl'

SYSTEM_PROMPT = json.loads((ROOT / 'configs/deepseek_baseline_prompt.json').read_text(encoding='utf-8'))['system']
API_KEY = os.environ['DEEPSEEK_API_KEY']
BASE_URL = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
MODEL = os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash')
HEADERS = {'Authorization': f'Bearer {API_KEY}', 'Content-Type': 'application/json'}

done = {}
if OUT_JSONL.exists():
    for line in OUT_JSONL.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rec = json.loads(line)
            done[rec['tid']] = rec

remaining = sorted(set(NEEDED.keys()) - set(done.keys()))
print(f'DeepSeek R2 needed: {len(NEEDED)} | Already cached: {len(done)} | Remaining: {len(remaining)}', flush=True)

try:
    rb = requests.get(f'{BASE_URL}/user/balance', headers=HEADERS, timeout=15)
    if rb.status_code == 200:
        (WORK / 'r2_deepseek_balance_before.json').write_text(rb.text, encoding='utf-8')
        print('Balance before:', rb.text.strip(), flush=True)
except Exception:
    pass

lock = threading.Lock()
spent_cny = 0.0

def score_batch(batch_tids):
    global spent_cny
    payload_items = [{'id': i, 'evidence': NEEDED[tid]} for i, tid in enumerate(batch_tids)]
    content = json.dumps(payload_items, ensure_ascii=False)
    for attempt in range(5):
        try:
            body = {
                'model': MODEL,
                'messages': [
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': content},
                ],
                'temperature': 0,
                'max_tokens': 1024,
                'response_format': {'type': 'json_object'},
            }
            if 'deepseek.com' in BASE_URL:
                body['thinking'] = {'type': 'disabled'}
            r = requests.post(f'{BASE_URL}/chat/completions', headers=HEADERS, json=body, timeout=150)
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            u = j.get('usage', {})
            charge = (u.get('prompt_tokens', 0) * 2.0 + u.get('completion_tokens', 0) * 8.0) / 1e6
            resp_txt = j['choices'][0]['message']['content']
            parsed = {int(x['id']): float(x['score']) for x in json.loads(resp_txt)['items']}
            saved = []
            for i, tid in enumerate(batch_tids):
                s = parsed.get(i)
                if s is not None and 0.0 <= s <= 100.0:
                    saved.append({'tid': tid, 'score': s, 'model': j.get('model'), 'request_id': j.get('id')})
            if len(saved) < len(batch_tids) and attempt < 4:
                time.sleep(1.0)
                continue
            with lock:
                spent_cny += charge
                with open(OUT_JSONL, 'a', encoding='utf-8') as f:
                    for rec in saved:
                        f.write(json.dumps(rec) + '\n')
                        done[rec['tid']] = rec
                with open(LEDGER, 'a', encoding='utf-8') as lf:
                    lf.write(json.dumps({'n': len(saved), 'usage': u, 'cny_est': charge, 'model': j.get('model'), 'ts': time.time()}) + '\n')
                if len(done) % 512 < 16 or len(done) == len(NEEDED):
                    print(f'DeepSeek scored: {len(done)}/{len(NEEDED)} | est_CNY={spent_cny:.3f}', flush=True)
            return
        except Exception as e:
            if attempt == 4:
                print(f'Batch error ({batch_tids[0]}): {type(e).__name__}: {str(e)[:120]}', flush=True)
                return
            time.sleep(1.5 * (2 ** attempt))

if remaining:
    batches = [remaining[i : i + 20] for i in range(0, len(remaining), 20)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(score_batch, batches))

# Retry any single missing items individually if a batch partially parsed
still_missing = sorted(set(NEEDED.keys()) - set(done.keys()))
if still_missing:
    print(f'Retrying {len(still_missing)} remaining items in 4-item microbatches...', flush=True)
    mbatches = [still_missing[i : i + 4] for i in range(0, len(still_missing), 4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(score_batch, mbatches))

try:
    ra = requests.get(f'{BASE_URL}/user/balance', headers=HEADERS, timeout=15)
    if ra.status_code == 200:
        (WORK / 'r2_deepseek_balance_after.json').write_text(ra.text, encoding='utf-8')
        print('Balance after:', ra.text.strip(), flush=True)
except Exception:
    pass

assert len(done) == len(NEEDED), f'Scored {len(done)} / {len(NEEDED)} items'
OUT_JSON.write_text(json.dumps(done), encoding='utf-8')
print(f'COMPLETE r2_deepseek_scores.json: {len(done)} items', flush=True)
