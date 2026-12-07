"""Replay one archived optimizer update, then compare the same first-position attention heads."""
import argparse
import json
import math
import os
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.loop import accumulated_train_step
from scaffolds.transformer.training.state import create_state


class FirstTokens:
    def __init__(self):
        self.value, self.raw, self.output = [], [], []

    def before_norm(self, q, k, v, z, operands, gain, x):
        self.value.append(v[:, 0].astype(jnp.float32))
        self.raw.append(z[:, 0].astype(jnp.float32))
        return z

    def after_norm(self, y):
        self.output.append(y[:, 0].astype(jnp.float32))
        return y


def first_token_forward(graph):
    @jax.jit
    def forward(params, inputs):
        trace = FirstTokens()
        marker = head_output_probe.set(trace)
        try:
            nnx.merge(graph, params)(inputs, deterministic=True)
        finally:
            head_output_probe.reset(marker)
        return tuple(jnp.stack(x) for x in (trace.value, trace.raw, trace.output))
    return forward


def capture(forward, params, batch):
    collected = [[], [], []]
    for microbatch in batch:
        rows = jax.device_get(forward(params, microbatch[:, :-1]))
        for buffers, values in zip(collected, rows, strict=True):
            buffers.append(values)
    return [np.concatenate(buffers, axis=1) for buffers in collected]


def describe(pre, post, floor, tokens, target):
    def stats(arrays):
        v, z, y = [a.astype(np.float64) for a in arrays]
        vv = np.sum(v*v, axis=-1)
        weight = np.divide(np.sum(v*z, axis=-1), vv, where=vv>0, out=np.full_like(vv, np.nan))
        return weight, np.sqrt(np.mean(z*z, axis=-1)), y
    w0, r0, y0 = stats(pre)
    w1, r1, y1 = stats(post)
    norms = np.linalg.norm(y0, axis=-1)*np.linalg.norm(y1, axis=-1)
    cos = np.divide(np.sum(y0*y1, axis=-1), norms, where=norms>0, out=np.full_like(norms,np.nan))
    delta = np.sqrt(np.mean((y1-y0)**2, axis=-1))
    valid = np.isfinite(w0) & np.isfinite(w1)
    crossing = valid & (w0*w1 < 0)
    def entry(idx):
        layer, seq, head = (int(k) for k in idx)
        def val(a):
            f = float(a[idx])
            return f if math.isfinite(f) else None
        return dict(layer=layer, sequence_in_batch=seq, head=head, first_token_id=int(tokens[seq]),
                    weight_before=val(w0), weight_after=val(w1), rms_before=val(r0), rms_after=val(r1),
                    normalized_cosine=val(cos), normalized_change_rms=val(delta))
    groups = {}
    for factor in (0., 1., 3., 10.):
        subset = valid & (r0 >= factor*floor) & (r1 >= factor*floor)
        flips = subset & crossing
        example = None
        if np.any(flips):
            idx = np.unravel_index(np.argmax(np.where(flips, np.minimum(r0,r1), -np.inf)),r0.shape)
            example = entry(idx)
        groups[str(factor)] = dict(eligible=int(subset.sum()), crossings=int(flips.sum()), example=example,
                                  unique_flipping_token_layer_heads=len(set(
                                      zip(*(np.where(flips)[0],tokens[np.where(flips)[1]],np.where(flips)[2])))))
    return dict(rows_total=w0.size, state_axes=['layer','sequence','head'], valid=int(valid.sum()),
                zero_weights=int(np.count_nonzero(valid & ((w0==0)|(w1==0)))),
                cosine_negative_count=int(np.count_nonzero(cos<0)), floor_rms=floor,
                resolved_sign='sign of dot(z,v) on the native kernel forward, over nonzero v',
                groups=groups, target=entry(tuple(target))), dict(weight_before=w0,weight_after=w1,
                rms_before=r0,rms_after=r1,normalized_cosine=cos,normalized_change_rms=delta)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    parent=args.parent.resolve()
    output=args.output.resolve()
    step=5117
    target=(1,73,10)
    eventdir=parent/'checkpoints'/'gradient_events'/str(step)
    event=json.loads((eventdir/'event.json').read_text())
    config=load_config(parent/'config.yaml')
    device=jax.devices()[0]
    if device.platform!='gpu' or 'H100' not in device.device_kind or jax.device_count()!=1:
        raise ValueError(str(jax.devices()))
    rng=jax.random.PRNGKey(config.train.seed)
    state=create_state(config,rng)
    print(f'device={device.device_kind} restore event checkpoint',flush=True)
    with ocp.StandardCheckpointer() as checkpointer:
        state=checkpointer.restore(eventdir/str(step-1)/'default',target={'state':state})['state']
    assert int(state.step)==step-1
    state_hash=state_sha256(state)
    assert state_hash==event['pre_update_state_sha256'],state_hash
    path=Path(config.data.train_manifest).resolve()
    batch=next(PackedBatchIterator(path,batch_size=config.data.batch_size,sequence_length=config.data.sequence_length,
        start_sequence=event['sequences']['first'],validated_manifest=(path,json.loads(path.read_text()))))
    micro=event['microbatch_layout']['global_micro_batch_size']
    batch=np.asarray(batch).reshape(-1,micro,batch.shape[-1])
    step_rng=jax.random.fold_in(rng,step)
    assert state_sha256(batch)==event['batch_sha256']
    assert state_sha256(step_rng)==event['rng_sha256']
    inputs=jnp.asarray(batch)
    forward=first_token_forward(state.graphdef)
    print('Restored complete state and matched packed batch hash. Capturing pre-update rows.',flush=True)
    before=capture(forward,state.params,inputs)
    print('Applying the archived optimizer to the original full batch.',flush=True)
    result=accumulated_train_step(state,inputs,jax.random.split(step_rng,batch.shape[0]),check_all_gradients=True,
                                  collect_telemetry=True,query_gradient_dynamics=True)
    after_state,loss,numerical,telemetry,coordinates=result
    loss=float(loss); raw_norm=float(numerical[1]); updated_param_norm=float(numerical[2])
    print(f'replayed loss={loss} norm={raw_norm} ref_loss={event["loss"]} ref_norm={event["gradient_norm_pre_clip"]}',flush=True)
    inputs_match = {}
    coord=np.asarray(coordinates)
    for archive in sorted(parent.glob('query_dynamics_updates_*.npz')):
        if int(archive.stem.rsplit('_',1)[-1])<step:continue
        with np.load(archive) as a:
            rows=np.where(a['steps']==step)[0]
            if not len(rows):continue
            for i,name in enumerate(('bias_grad','bias_delta','amplitude_grad','amplitude_delta','kernel_grad_l2','kernel_delta_l2')):
                ref=a[name][int(rows[0])]
                diff=coord[i].astype(np.float64)-ref
                inputs_match[name]=dict(exact=bool(np.array_equal(coord[i],ref)),
                     max_abs=float(np.max(np.abs(diff))),rel_l2=float(np.linalg.norm(diff)/np.linalg.norm(ref)))
        break
    assert len(inputs_match)==6
    print('coordinate agreement:',inputs_match,flush=True)
    print('Capturing identical packed inputs after the in-memory update.',flush=True)
    after=capture(forward,after_state.params,inputs)
    first_ids=batch.reshape(-1,batch.shape[-1])[:,0]
    summary,arrays=describe(before,after,math.sqrt(config.model.rms_norm_eps),first_ids,target)
    with np.load(parent/'query_dynamics_queries_005117.npz') as a:
        candidate_z=a['train_rows_bias_z'][1,6,0].astype(float)
        assert (int(a['train_rows_bias_layer'][1,6,0]),int(a['train_rows_bias_sequence'][1,6,0]),
                int(a['train_rows_bias_head'][1,6,0]))==target
        summary['archived_query_probe_target_native_rms']=float(np.sqrt(np.mean(candidate_z**2)))
        summary['target_native_z_max_abs_delta_vs_probe']=float(abs(before[1][target]-candidate_z).max())
    summary.update(source_commit='f5f392e6f824a761d3fd02223bc3817e18c6a271',slurm_job=os.environ.get('SLURM_JOB_ID'),
                   device=device.device_kind,parent=parent.name,step=step,
                   pre_state_sha256=state_hash,batch_sha256=event['batch_sha256'],identical_batch_rng=True,
                   loss=loss,logged_loss=event['loss'],gradient_norm=raw_norm,logged_gradient_norm=event['gradient_norm_pre_clip'],
                   updated_parameter_norm=updated_param_norm,logged_updated_parameter_norm=event['updated_parameter_norm'],
                   clip_scale=config.optim.grad_clip_norm/raw_norm,logged_clip_scale=event['gradient_clip_scale'],coord_comparison=inputs_match)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'rows.npz',first_token_id=first_ids,v_before=before[0],z_before=before[1],y_before=before[2],
                        v_after=after[0],z_after=after[1],y_after=after[2],**arrays)
    print(json.dumps(summary,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
