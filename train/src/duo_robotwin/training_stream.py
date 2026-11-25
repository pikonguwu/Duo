"""Restartable training-data cursor, measured in consumed micro-batches."""

class Stream:
    """Restartable micro-batch iterator that remembers its (epoch, batch) cursor.

    A resume must continue the same presentation order. DistributedSampler with a
    fixed base_seed and shuffle=True reproduces an identical permutation for a given
    set_epoch(epoch), so restarting at epoch 0 rewinds the stream to the beginning
    and re-trains on already-consumed samples.
    """

    def __init__(self, loader, sampler):
        self.loader = loader
        self.sampler = sampler
        self.epoch = 0
        self.offset = 0
        self.iterator = iter(loader)

    def set_epoch(self, epoch):
        self.epoch, self.offset = epoch, 0
        self.sampler.set_epoch(epoch)
        self.iterator = iter(self.loader)
        return self

    def fast_forward(self, count):
        for _ in range(count):
            try:
                next(self.iterator)
            except StopIteration:
                self.set_epoch(self.epoch + 1)
                next(self.iterator)
            self.offset += 1
        return self

    def __next__(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.set_epoch(self.epoch + 1)
            batch = next(self.iterator)
        self.offset += 1
        return batch

    def state_dict(self):
        return {"epoch": self.epoch, "offset": self.offset}

    def load_state_dict(self, state):
        epoch, offset = int(state["epoch"]), int(state["offset"])
        if epoch < 0 or not 0 <= offset <= len(self.loader):
            raise ValueError(f"Invalid stream cursor: epoch={epoch}, offset={offset}, batches={len(self.loader)}")
        # set_epoch resets offset to zero; fast_forward counts skipped batches once.
        # Assigning the saved offset first would count it twice on every resume.
        return self.set_epoch(epoch).fast_forward(offset)

    @property
    def seen(self):
        return self.epoch * len(self.loader) + self.offset
