"""Commit out-of-order candidate seeds as the ordered prefix of valid trials."""
from datetime import datetime
import fcntl
import json
from pathlib import Path
import time


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


class EpisodeLedger:
    def __init__(self, directory, progress_path):
        self.directory = Path(directory)
        self.progress_path = Path(progress_path)

    def initialize(self, task, split, tests, resumed, first_seed=100000):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        path = self.directory / 'state.json'
        if not path.exists():
            completed = resumed.get('completed', 0)
            success = resumed.get('success', 0)
            last_seed = resumed['seed'] if completed else first_seed - 1
            assert 0 <= success <= completed <= tests
            state = dict(task_name=task, split=split, test_num=tests, completed=completed,
                         success=success, seed=last_seed, base_seed=last_seed,
                         next_seed=last_seed + 1, pending={})
            atomic_json(path, state)
        state = self.state()
        assert (state['task_name'], state['split'], state['test_num']) == (task, split, tests)
        # A process can die between persisting a candidate and committing its prefix.
        if state['completed'] < tests:
            for record in sorted(self.directory.glob('[0-9]*.json'), key=lambda p: int(p.stem)):
                if int(record.stem) >= state['next_seed']:
                    self.record(**json.loads(record.read_text()))
        self._publish(self.state())

    def state(self):
        return json.loads((self.directory / 'state.json').read_text())

    def _publish(self, state):
        row = {key: state[key] for key in ('task_name', 'split', 'test_num', 'completed', 'success', 'seed')}
        if not row['completed']:
            row['seed'] = state['base_seed'] + 1
        row['updated_at'] = datetime.now().isoformat()
        atomic_json(self.progress_path, row)

    def record(self, seed, valid, success):
        assert type(seed) is int and type(valid) is bool and type(success) is bool
        assert valid or not success
        row = dict(seed=seed, valid=valid, success=success)
        with (self.directory / 'commit.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.state()
            assert seed > state['base_seed']
            path = self.directory / f'{seed}.json'
            if path.exists():
                assert json.loads(path.read_text()) == row, 'Conflicting result for one candidate seed'
            else:
                atomic_json(path, row)
            if seed >= state['next_seed'] and state['completed'] < state['test_num']:
                state['pending'][str(seed)] = row
                while str(state['next_seed']) in state['pending'] and state['completed'] < state['test_num']:
                    candidate = state['pending'].pop(str(state['next_seed']))
                    if candidate['valid']:
                        state['completed'] += 1
                        state['success'] += int(candidate['success'])
                        state['seed'] = state['next_seed']
                    state['next_seed'] += 1
            atomic_json(self.directory / 'state.json', state)
            self._publish(state)

    def candidates(self, shard, shards):
        assert 0 <= shard < shards
        state = self.state()
        seed = state['base_seed'] + 1 + shard
        while True:
            state = self.state()
            if state['completed'] == state['test_num']:
                return
            path = self.directory / f'{seed}.json'
            if path.exists():
                self.record(**json.loads(path.read_text()))
                seed += shards
                continue
            # Bound speculative work while an earlier candidate is still running.
            if seed >= state['next_seed'] + 4 * shards:
                time.sleep(0.5)
                continue
            yield seed
            seed += shards
