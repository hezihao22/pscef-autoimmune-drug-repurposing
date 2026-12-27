"""Batch embed all unique new R2 strings via SiliconFlow Qwen/Qwen3-Embedding-8B.
Resumable per-batch .npz cache; never stores API keys on disk.
"""
from pathlib import Path
import os, json, time, threading, concurrent.futures
import requests
import numpy as np

WORK = Path(__file__).resolve().parent / 'work'
CACHE = WORK / 'sf_embed_cache'
CACHE.mkdir(parents=True, exist_ok=True)

unique_texts = json.loads((WORK / 'unique_new_texts.json').read_text(encoding='utf-8'))
tids = sorted(unique_texts.keys())
BATCH_SIZE = 32
URL = 'https://api.siliconflow.cn/v1/embeddings'
MODEL = 'Qwen/Qwen3-Embedding-8B'
API_KEY = os.environ['EMBEDDING_API_KEY']

# Check already cached
done_ids = set()
for f in CACHE.glob('batch_*.npz'):
    z = np.load(f)
    done_ids.update(str(k) for k in z['ids'])

remaining = [tid for tid in tids if tid not in done_ids]
print(f'Total unique new texts: {len(tids)} | Already cached: {len(done_ids)} | Remaining: {len(remaining)}', flush=True)

lock = threading.Lock()
completed = 0
failed = []

def embed_batch(b_idx):
    global completed
    batch_ids = remaining[b_idx : b_idx + BATCH_SIZE]
    out_file = CACHE / f'batch_{b_idx}_{batch_ids[0]}.npz'
    if out_file.exists():
        return
    inputs = [unique_texts[tid] for tid in batch_ids]
    for attempt in range(6):
        try:
            r = requests.post(
                URL,
                headers={'Authorization': f'Bearer {API_KEY}', 'Content-Type': 'application/json'},
                json={'model': MODEL, 'input': inputs, 'encoding_format': 'float'},
                timeout=120,
            )
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            arr = np.array([d['embedding'] for d in sorted(j['data'], key=lambda x: x['index'])], dtype='float32')
            assert arr.shape == (len(batch_ids), 4096), f'Unexpected shape {arr.shape}'
            np.savez_compressed(out_file, ids=np.array(batch_ids), embedding=arr)
            with lock:
                completed += len(batch_ids)
                with open(WORK / 'sf_embedding_usage.jsonl', 'a', encoding='utf-8') as uf:
                    uf.write(json.dumps({'n': len(batch_ids), 'usage': j.get('usage'), 'ts': time.time()}) + '\n')
                if completed % 1024 < BATCH_SIZE or completed == len(remaining):
                    print(f'SiliconFlow embedded: {completed}/{len(remaining)}', flush=True)
            return
        except Exception as e:
            if attempt == 5:
                with lock:
                    failed.append((b_idx, type(e).__name__, str(e)[:120]))
                    print(f'FAILED batch {b_idx}: {type(e).__name__}', flush=True)
                return
            time.sleep(1.5 * (2 ** attempt))

if remaining:
    starts = list(range(0, len(remaining), BATCH_SIZE))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(embed_batch, starts))

assert not failed, f'Some embedding batches failed: {failed[:5]}'

# Consolidate into a single dictionary-aligned NPZ
all_map = {}
for f in sorted(CACHE.glob('batch_*.npz')):
    z = np.load(f)
    for k, vec in zip(z['ids'], z['embedding']):
        all_map[str(k)] = vec

assert len(all_map) == len(tids), f'Consolidated {len(all_map)} != expected {len(tids)}'
np.savez_compressed(
    WORK / 'r2_new_embeddings.npz',
    ids=np.array(tids),
    embedding=np.array([all_map[tid] for tid in tids], dtype='float32'),
)
print(f'CONSOLIDATED r2_new_embeddings.npz: {len(tids)} x 4096', flush=True)
