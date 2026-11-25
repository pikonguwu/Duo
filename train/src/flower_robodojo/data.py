"""Official RoboDojo LeRobot v2.1 video export; no custom JPEG decoding.

Training consumes official converted RGB video directly via PyAV. HDF5 JPEG
conversion, if ever needed, belongs to XPolicyLab's decode_image_bit helper.
"""
import argparse
import bisect
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .protocol import CAMERAS, atomic_json, digest, sha256


class Normalizer:
    def __init__(self, stats):
        self.low = np.asarray(stats['q01'], dtype=np.float32)
        self.high = np.asarray(stats['q99'], dtype=np.float32)
        if self.low.shape != (14,) or self.high.shape != (14,) or not np.isfinite([self.low,self.high]).all():
            raise ValueError('Invalid 14D normalization statistics')
        self.width = self.high - self.low
        self.dead = self.width < 1e-6
        if (self.width < 0).any():
            raise ValueError('Reversed quantiles')

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        y = 2*(x-self.low)/np.where(self.dead,1,self.width)-1
        return np.where(self.dead,0,np.clip(y,-1,1)).astype(np.float32)

    def inverse(self, x):
        x = np.asarray(x, dtype=np.float32)
        return np.where(self.dead,self.low,(x+1)*self.width/2+self.low).astype(np.float32)


def resize_rgb(x, size=224):
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f'Expected decoded HWC uint8 RGB, got {x.dtype}, {x.shape}')
    return np.ascontiguousarray(np.asarray(Image.fromarray(x).resize((size,size),Image.Resampling.BILINEAR)).transpose(2,0,1))


def _jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def prepare(root, output, expected_episodes=3500, expected_tasks=35, hash_videos=True):
    """Validate training-only export and materialize small numeric arrays on shared training storage."""
    import pyarrow.parquet as pq
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refuse to overwrite prepared data: {output}')
    info = json.loads((root/'meta/info.json').read_text())
    if not str(info['codebase_version']).startswith('v2.1'):
        raise ValueError('Use official LeRobot v2.1 export; v3 offsets require a different reader')
    eps = sorted(_jsonl(root/'meta/episodes.jsonl'), key=lambda x:x['episode_index'])
    tasks = {int(x['task_index']): x['task'] for x in _jsonl(root/'meta/tasks.jsonl')}
    if len(eps) != expected_episodes or len(tasks) != expected_tasks:
        raise ValueError(f'Training dataset identity mismatch: {len(eps)} episodes, {len(tasks)} tasks')
    if info['total_episodes'] != len(eps) or info['total_tasks'] != len(tasks):
        raise ValueError('Metadata counts disagree')
    if len({x['episode_index'] for x in eps}) != len(eps):
        raise ValueError('Duplicate training episode')
    fps = float(info['fps'])
    if fps <= 0: raise ValueError('Invalid dataset frequency')
    states, actions, stamps, task_ids, episodes, sources = [], [], [], [], [], {}
    offset = 0
    for ep in eps:
        eid = int(ep['episode_index'])
        kwargs = dict(episode_index=eid, episode_chunk=eid//int(info['chunks_size']))
        parquet = root/info['data_path'].format(**kwargs)
        columns = ['observation.state','action','timestamp','task_index','episode_index','frame_index']
        rows = pq.read_table(parquet, columns=columns).to_pydict()
        state = np.asarray(rows['observation.state'],dtype=np.float32)
        action = np.asarray(rows['action'],dtype=np.float32)
        ts = np.asarray(rows['timestamp'],dtype=np.float64)
        n = len(state)
        if state.shape != (n,14) or action.shape != (n,14) or n != ep['length'] or n < 2:
            raise ValueError(f'Bad episode dimensions/length: {eid}')
        if rows['frame_index'] != list(range(n)) or set(rows['episode_index']) != {eid}:
            raise ValueError(f'Broken frame/episode index: {eid}')
        if not np.isfinite(state).all() or not np.isfinite(action).all() or not np.isfinite(ts).all():
            raise ValueError(f'Nonfinite training values: {eid}')
        if not np.allclose(np.diff(ts),1/fps,atol=1e-4):
            raise ValueError(f'Timestamp/frequency mismatch: {eid}')
        # The export preserves the final recorded action; no following observation is present.
        # Only nonterminal rows can be checked against the next observed state.
        if not np.allclose(action[:-1],state[1:],atol=1e-4,rtol=1e-4):
            raise ValueError(f'Official next-frame absolute-action alignment failed: {eid}')
        for ids in (state[:,[6,13]],action[:,[6,13]]):
            if ids.min() < -1e-4 or ids.max() > 1.0001: raise ValueError('Gripper values must be continuous [0,1]')
        if not set(rows['task_index']) <= tasks.keys(): raise ValueError('Unknown task index')
        videos = {}
        for camera in CAMERAS:
            key = 'observation.images.'+camera
            if key not in info['features']: raise ValueError(f'Missing official camera {key}')
            video = root/info['video_path'].format(video_key=key,**kwargs)
            if not video.is_file(): raise FileNotFoundError(video)
            videos[camera] = str(video.relative_to(root))
            sources[str(video.relative_to(root))] = {'bytes':video.stat().st_size,'sha256':sha256(video) if hash_videos else None}
        sources[str(parquet.relative_to(root))] = {'bytes':parquet.stat().st_size,'sha256':sha256(parquet)}
        episodes.append(dict(episode_index=eid,start=offset,end=offset+n,videos=videos))
        states.append(state); actions.append(action); stamps.append(ts); task_ids.extend(rows['task_index']); offset+=n
    state, action = np.concatenate(states), np.concatenate(actions)
    if offset != info['total_frames']: raise ValueError('Frame count mismatch')
    norm = {k:dict(zip(['q01','q99'],np.quantile(a,[.01,.99],axis=0).tolist())) for k,a in [('state',state),('action',action)]}
    output.mkdir(parents=True,exist_ok=True)
    for name, values in [('state',state),('action',action),('timestamps',np.concatenate(stamps)),('task_ids',np.asarray(task_ids,dtype=np.int32))]:
        np.save(output/(name+'.npy'),values)
    for path in (root/'meta').glob('*.json*'):
        sources[str(path.relative_to(root))] = {'bytes':path.stat().st_size,'sha256':sha256(path)}
    payload = dict(format_version=1,dataset_root=str(root),dataset_format='official_lerobot_v2.1_video',
        fps=fps,episodes=episodes,tasks={str(k):v for k,v in tasks.items()},total_frames=offset,norm=norm,source_files=sources,
        video_hashes_complete=hash_videos,arrays={p.name:sha256(p) for p in sorted(output.glob('*.npy'))})
    payload['identity'] = digest(payload)
    atomic_json(output/'manifest.json',payload)
    return payload


class RoboDojoDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, chunk=50, image_size=224):
        self.path = Path(manifest)
        self.meta = json.loads(self.path.read_text())
        check = {k:v for k,v in self.meta.items() if k!='identity'}
        if digest(check) != self.meta['identity']: raise ValueError('Prepared-data manifest was changed')
        self.root = Path(self.meta['dataset_root'])
        self.chunk,self.image_size = chunk,image_size
        self.state = np.load(self.path.parent/'state.npy',mmap_mode='r')
        self.action = np.load(self.path.parent/'action.npy',mmap_mode='r')
        self.timestamps = np.load(self.path.parent/'timestamps.npy',mmap_mode='r')
        self.task_ids = np.load(self.path.parent/'task_ids.npy',mmap_mode='r')
        self.ends = [e['end'] for e in self.meta['episodes']]
        self.state_norm,self.action_norm = Normalizer(self.meta['norm']['state']),Normalizer(self.meta['norm']['action'])
        self._videos = OrderedDict()

    def close(self):
        # Close readers before removing temporary files on CPFS/FUSE.
        videos=getattr(self,'_videos',{})
        for container in videos.values():container.close()
        videos.clear()
        for name in ('state','action','timestamps','task_ids'):
            mapping=getattr(getattr(self,name,None),'_mmap',None)
            if mapping is not None and not mapping.closed:mapping.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass

    def __len__(self): return len(self.state)

    def verify(self, full_sources=False):
        for name,expected in self.meta['arrays'].items():
            if sha256(self.path.parent/name)!=expected:raise ValueError(f'Changed cached array: {name}')
        if full_sources:
            for name,record in self.meta['source_files'].items():
                file=self.root/name
                if file.stat().st_size!=record['bytes'] or sha256(file)!=record['sha256']:
                    raise ValueError(f'Changed training source: {name}')
        if len(self.state)!=self.meta['total_frames']:raise ValueError('Dataset size changed')

    def valid_steps(self, indices):
        return np.minimum(np.asarray(self.ends)[np.searchsorted(self.ends,indices,side='right')]-indices,self.chunk)

    def image(self, path, timestamp):
        import av
        path = str(path)
        if path not in self._videos:
            self._videos[path] = av.open(path)
            if len(self._videos)>12:
                _,old=self._videos.popitem(last=False);old.close()
        container=self._videos[path];self._videos.move_to_end(path)
        stream=container.streams.video[0]
        container.seek(max(0,int(timestamp/float(stream.time_base))),stream=stream,backward=True)
        tolerance=.51/self.meta['fps']
        for frame in container.decode(stream):
            if frame.time is None: raise ValueError('Video frame has no timestamp')
            if frame.time >= timestamp-tolerance:
                if abs(frame.time-timestamp)>tolerance:raise ValueError('Video/state timestamp misalignment')
                return resize_rgb(frame.to_ndarray(format='rgb24'),self.image_size)
        raise EOFError(f'No RGB frame at {timestamp}: {path}')

    def __getitem__(self, index):
        index=int(index)
        ep=self.meta['episodes'][bisect.bisect_right(self.ends,index)]
        n=min(self.chunk,ep['end']-index)
        actions=self.action_norm(self.action[index:index+n])
        if n<self.chunk:actions=np.concatenate([actions,np.repeat(actions[-1:],self.chunk-n,axis=0)])
        cams={dst:torch.from_numpy(self.image(self.root/ep['videos'][src],self.timestamps[index]))
              for src,dst in zip(CAMERAS,['rgb_static','rgb_gripper','rgb_third'])}
        return dict(**cams,proprio=torch.from_numpy(self.state_norm(self.state[index])),actions=torch.from_numpy(actions),
                    action_mask=torch.arange(self.chunk)<n,lang_text=self.meta['tasks'][str(int(self.task_ids[index]))],index=index)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    result=prepare(a.root,a.output)
    print(json.dumps({'identity':result['identity'],'episodes':len(result['episodes']),'frames':result['total_frames']}))


if __name__=='__main__':main()
