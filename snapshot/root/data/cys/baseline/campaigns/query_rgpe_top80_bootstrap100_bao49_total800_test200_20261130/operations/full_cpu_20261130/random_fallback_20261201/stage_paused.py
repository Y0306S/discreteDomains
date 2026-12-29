"""Prepare the two failed proposal batches without executing SQL."""
import hashlib
import json
import os
import pickle
import sqlite3
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
OP = OUT.parent
ROOT = OP.parents[1]
sys.path[:0] = [str(ROOT), str(OP)]
from common import *
sys.path.insert(0, str(TOOLS))
import runner
import rgpe_random_fallback as fallback
from client_recovery import resilient_client


def measurements(db):
    return hashlib.sha256(pickle.dumps(list(db.execute(
        "SELECT key,value FROM kv WHERE key LIKE 'measurement/%' ORDER BY key")), protocol=4)).hexdigest()


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0, {91})
    cfg = dict(verify_files(), vae_pool=str(OP / 'vae_pool.json'))
    runner.ROOT = ROOT
    runner.recipe = lambda: cfg
    results = {}
    for task in ['CEB_10A65', 'CEB_11A6']:
        lease = lock(ROOT / 'runs' / task / 'task.lock')
        dbpath = ROOT / 'runs' / task / 'runtime.sqlite'
        with sqlite3.connect('file:' + str(dbpath) + '?mode=ro', uri=True) as db:
            identity = pickle.loads(db.execute("SELECT value FROM kv WHERE key='identity'").fetchone()[0])
        journal = runner.Journal(dbpath, identity)
        client = None
        try:
            before = measurements(journal.db)
            state = journal.get('lolbo_state')
            number = len(state['rounds']) + 1
            for key, raw in journal.db.execute("SELECT key,value FROM kv WHERE key LIKE 'measurement/%'"):
                assert pickle.loads(raw)['status'] == 'complete', key
            count = min(cfg['batch_size'], cfg['total_observations'] - len(state['rows']))
            vae = runner.QueryVAEBackend(cfg['vae_pool'], task,
                                        runner.valid_fallback(task, state['rows']), seed=cfg['seed'])
            assert (ROOT / 'task_pauses' / (task + '.json')).exists()
            original = journal.get('proposal/%s' % number)
            assert original['status'] == 'started'
            assert not list(journal.db.execute("SELECT key FROM kv WHERE key LIKE ?", ('measurement/%s/%%' % number,)))
            atomic(OUT / (task + '_prior_uncommitted_proposal.json'), dict(
                task=task, round=number, prior_argument=original['argument'],
                original_attempts_exhausted=200, prior_partial_candidates_persisted=False,
                recovery='replace exhausted uncommitted batch with random valid plans', at=time.time()))
            batch = journal.once('proposal/%s' % number, dict(task=task, round=number, batch_size=count),
                lambda: fallback.fill(runner,task,state,vae,number,cfg,[],[],
                    dict(prior_latent_attempts_exhausted=200, prior_partial_candidates_persisted=False,
                         recovery='random_valid_replacements_for_pre_amendment_exhausted_batch'),[]))
            assert len(batch['items']) == count
            assert measurements(journal.db) == before
            assert pickle.dumps(journal.get('lolbo_state'), protocol=4) == pickle.dumps(state, protocol=4)
            results[task] = dict(round=number, batch_size=count,
                                 random_fallback_count=batch['fit'].get('random_fallback_count', 0),
                                 measurements_unchanged=True, sql_calls=0, at=time.time())
            atomic(OUT / 'staged.json', dict(tasks=results, at=time.time()))
            print(json.dumps(dict(task=task, **results[task])), flush=True)
        finally:
            if client is not None:
                client.close()
            journal.close()
            lease.close()
    atomic(OUT / 'staging_complete.json', dict(tasks=results, sql_calls=0, at=time.time()))


if __name__ == '__main__':
    main()
