"""Native VAE80/FSBO adapter for bounded, canonical-plan-first acquisition."""
import numpy as np
import torch
from adaptive_fsbo_policy import prepare_region, search
from query_data import canonicalize, plan_key


def encode_cached(backend, plans):
    missing = {}
    for plan in plans:
        if plan_key(plan) not in backend.encodings:
            missing.setdefault(plan_key(plan), plan)
    missing = list(missing.values())
    for offset in range(0, len(missing), 512):
        chunk = missing[offset:offset+512]
        z = np.asarray(backend.vae.encode(chunk), dtype=np.float32)
        if z.shape != (len(chunk), 64) or not np.isfinite(z).all():
            raise ValueError('Invalid canonical VAE encoding')
        backend.encodings.update((plan_key(p), v.tolist()) for p, v in zip(chunk, z))
    return np.asarray([backend.encodings[plan_key(p)] for p in plans], dtype=np.float32)


def propose(backend, rows, seed, count, excluded):
    settings = backend.adaptive_settings
    if not hasattr(backend, 'adaptive_region'):
        raise ValueError('Adaptive proposals require journal-bound region state')
    region = prepare_region(backend.adaptive_region, rows, settings, plan_key)
    observed = [r for r in rows if not r['censored']]
    if not observed:
        raise ValueError('No uncensored FSBO observations')
    features = encode_cached(backend, [r['plan'] for r in observed])
    center_index = next(i for i,r in enumerate(observed) if plan_key(r['plan']) == region['center_key'])
    center = torch.as_tensor(features[center_index])
    fit = backend.model.request('fit', x=backend.q.normalized(features, backend.cfg),
        score=np.asarray([-r['runtime'] for r in observed]), seed=seed % (2**31-1))
    seen = {plan_key(r['plan']) for r in rows} | {plan_key(p) for p in excluded}
    posterior = []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed % (2**63-1))
        unit = torch.quasirandom.SobolEngine(64, scramble=True).draw(settings.pool_size)
        mask = torch.rand(settings.pool_size, 64) <= 20/64
        empty = torch.where(mask.sum(dim=1) == 0)[0]
        mask[empty, torch.randint(0, 64, (len(empty),))] = True

        def decode(length):
            points = center.expand(settings.pool_size, -1).clone()
            perturbations = center + (unit*2-1)*(4*length)
            points[mask] = perturbations[mask]
            decoded = []
            # Same latent directions/masks AND decoder seeds across radius probes.
            for offset in range(0, len(points), 128):
                chunk = points[offset:offset+128].tolist()
                batch = backend.vae.decode(chunk, seed=(seed+offset) % (2**31-1))
                if len(batch) != len(chunk):
                    raise ValueError('VAE returned misaligned decoder rows')
                decoded.extend(dict(record, proposed_z=point, source_length=length)
                               for record, point in zip(batch, chunk))
            return decoded

        def validate(plan):
            plan = canonicalize(backend.task, plan)
            plan = canonicalize(backend.task, plan, strict=True)
            if backend.crossjoin(plan):
                raise ValueError('Decoded plan contains a cross join')
            return plan

        def rank(plans, take):
            canonical_features = encode_cached(backend, plans)
            sample = backend.model.request('sample',
                candidates=backend.q.normalized(canonical_features, backend.cfg),
                count=take, seed=(seed+104729) % (2**31-1))
            draws = np.asarray(sample['draws'], dtype=np.float64)
            if draws.shape != (take, len(plans)) or not np.isfinite(draws).all():
                raise ValueError('Invalid canonical-plan posterior samples')
            posterior.append(sample.get('info', {}))
            # Joint correlated draws across candidates, one draw per selection.
            # Select row IDs so equal feature vectors cannot alias plan identity.
            available = np.ones(len(plans), dtype=bool)
            chosen = []
            for draw in draws:
                index = int(np.where(available, draw, -np.inf).argmax())
                chosen.append(index)
                available[index] = False
            return chosen

        result = search(region, count, settings, seen, decode, validate, plan_key, rank)
    for record in result['diagnostics']['accepted_decodes']:
        record['canonical_z'] = backend.encodings[plan_key(record['plan'])]
    result['diagnostics'].update(fit=fit, posterior=posterior,
        representation=backend.cfg.get('representation'),
        vae_sha256=backend.cfg['vae_sha256'],
        fsbo_weights_sha256=backend.cfg['fsbo_weights_sha256'])
    return result
