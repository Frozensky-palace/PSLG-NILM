"""Read-only verified access to activity replay and separate research suggestions.

This interface does not read continuous datasets, modify annotations, or silently
turn candidate partitions into accepted labels. Bundle paths are relative to the
workspace so that a byte-identical workspace copy can be checked after relocation.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import numpy as np

SCHEMA='C1_RESOURCE_BUNDLE_1'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

class ResourceBundle:
    def __init__(self,manifest,workspace,expected_manifest_sha256=None):
        self.root=Path(workspace).resolve();self.manifest_path=Path(manifest).resolve()
        if expected_manifest_sha256 is not None and digest(self.manifest_path)!=expected_manifest_sha256:
            raise ValueError('bundle manifest identity mismatch')
        self.manifest=json.loads(self.manifest_path.read_text(encoding='utf-8'))
        if self.manifest.get('schema')!=SCHEMA:raise ValueError('unsupported bundle schema')
        self._source_cache={}

    def _path(self,record):
        rel=Path(record['path'])
        if rel.is_absolute():raise ValueError('bundle entries must be relative')
        p=(self.root/rel).resolve()
        if not p.is_relative_to(self.root):raise ValueError('bundle path escapes workspace')
        if p.suffix.lower() in {'.h5','.hdf','.hdf5'} or 'datasets' in {x.lower() for x in rel.parts}:
            raise ValueError('continuous datasets are not bundle inputs')
        return p

    def _verified(self,record):
        p=self._path(record)
        if digest(p)!=record['sha256']:raise ValueError('resource identity mismatch: '+str(p))
        return p

    def source_ids(self):return sorted(self.manifest['sources'])

    def _load(self,source):
        if source not in self.manifest['sources']:raise KeyError(source)
        if source in self._source_cache:return self._source_cache[source]
        spec=self.manifest['sources'][source];files=spec['files']
        paths={k:self._verified(v) for k,v in files.items()}
        activities=json.loads(paths['activities'].read_text(encoding='utf-8'))
        segments=json.loads(paths['segments'].read_text(encoding='utf-8'))
        atlas=json.loads(paths['candidates'].read_text(encoding='utf-8'))
        with np.load(paths['waveforms'],allow_pickle=False) as z:
            power=z['power_w'].copy();offsets=z['offsets'].copy()
        if power.ndim!=1 or not np.isfinite(power).all() or (power<0).any():raise ValueError('invalid power array')
        if offsets.ndim!=1 or not np.issubdtype(offsets.dtype,np.integer):raise ValueError('invalid offset array')
        if len(offsets)!=len(segments)+1 or offsets[0]!=0 or offsets[-1]!=len(power) or (np.diff(offsets)<=0).any():raise ValueError('invalid packed coverage')
        for i,s in enumerate(segments):
            if (s['offset_start'],s['offset_end'])!=(offsets[i],offsets[i+1]):raise ValueError('segment offset disagreement')
        lookup={a['id']:a for a in activities}
        if len(lookup)!=len(activities) or len(lookup)!=spec['activities']:raise ValueError('activity identity/count')
        position=0;segment_index=0
        for a in activities:
            x,y=a['packed_start'],a['packed_end'];p=power[x:y]
            if x!=position or y<=x or len(p)!=a['n_cells']:raise ValueError('activity packed coverage')
            if hashlib.sha256(p.astype('<f8').tobytes()).hexdigest()!=a['power_sha256']:raise ValueError('activity waveform fingerprint')
            cursor=0
            for s in a['segments']:
                if s['start']!=cursor or not cursor<s['end']<=len(p):raise ValueError('candidate partition gap/overlap')
                if segment_index>=len(segments):raise ValueError('missing flat segment')
                flat=segments[segment_index]
                if any(flat[k]!=s[k] for k in ('start','end','state_id')) or flat['activity_id']!=a['id']:
                    raise ValueError('flat/activity segment identity disagreement')
                if (flat['offset_start'],flat['offset_end'])!=(x+s['start'],x+s['end']):
                    raise ValueError('flat/activity segment offset disagreement')
                segment_index+=1
                cursor=s['end']
            if cursor!=len(p):raise ValueError('candidate partition incomplete')
            if not isinstance(a['start_ns'],int) or not np.isfinite(a['step_s']) or a['step_s']<=0:raise ValueError('grid identity')
            position=y
        if position!=len(power):raise ValueError('unclaimed power cells')
        if segment_index!=len(segments):raise ValueError('unclaimed flat segments')
        if atlas['source']!=source or atlas.get('replaces_partition') is not False:raise ValueError('suggestion identity')
        proposals={a:[] for a in lookup}
        for q in atlas['candidates']:
            aid=q['activity_id']
            if aid not in lookup:raise ValueError('candidate outside activity list')
            a=lookup[aid];parent=a['segments'][q['parent_index']]
            if q['parent_index']<0 or parent['state_id']!='h0':raise ValueError('candidate parent is not h0')
            if not parent['start']<=q['start']<q['end']<=parent['end']:raise ValueError('candidate outside parent')
            if (q['packed_start'],q['packed_end'])!=(a['packed_start']+q['start'],a['packed_start']+q['end']):raise ValueError('candidate offset disagreement')
            if q['accepted_boundary'] is not None or q['human_confirmed']:raise ValueError('unexpected promotion in suggestion layer')
            proposals[aid].append(q)
        power.flags.writeable=False
        loaded=dict(activities=lookup,power=power,proposals=proposals,files=paths)
        self._source_cache[source]=loaded
        return loaded

    def activity_ids(self,source):return list(self._load(source)['activities'])

    def replay_activity(self,source,activity_id):
        data=self._load(source);a=data['activities'][activity_id]
        wave=data['power'][a['packed_start']:a['packed_end']].copy();wave.flags.writeable=False
        return dict(source=source,activity_id=activity_id,power_w=wave,grid_start_ns=a['start_ns'],
                    step_s=a['step_s'],energy_wh=float(wave.sum()*a['step_s']/3600),
                    waveform_sha256=a['power_sha256'],
                    semantics='recorded grid-mean activity replay; no generated waveform or accepted state partition')

    def candidate_partition(self,source,activity_id):
        a=self._load(source)['activities'][activity_id]
        return dict(source=source,activity_id=activity_id,status='research_candidate_not_human_confirmed',
                    functional_labels=False,segments=deepcopy(a['segments']))

    def candidate_suggestions(self,source,activity_id):
        return dict(source=source,activity_id=activity_id,status='unaccepted_suggestions',
                    candidates=deepcopy(self._load(source)['proposals'][activity_id]))

    def verify_all(self):
        result={}
        for sid in self.source_ids():
            data=self._load(sid)
            # Recheck files even when immutable arrays have already been cached.
            for entry in self.manifest['sources'][sid]['files'].values():self._verified(entry)
            result[sid]=dict(activities=len(data['activities']),cells=len(data['power']),
                            candidate_suggestions=sum(map(len,data['proposals'].values())),
                            accepted_new_boundaries=0)
        return result
