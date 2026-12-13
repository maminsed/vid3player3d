"""Training-only side sampling for launch-X-sorted offline previews."""
import numpy as np
import torch


class IncomingBallCurriculum:
    def __init__(self, previews, config):
        y = float(config.get('intercept_y', -13.0))
        threshold = float(config.get('side_threshold', 1.0))
        if not np.isfinite([y, threshold]).all() or threshold <= 0:
            raise ValueError('Expected finite intercept_y and positive finite side_threshold')

        schedule = config.get('distribution_schedule')
        if not schedule:
            raise ValueError('Incoming ball distribution_schedule must be nonempty')
        self.epochs = []
        self.weights = []
        for entry in schedule:
            epoch = entry['epoch']
            if type(epoch) is not int or epoch < 0 or (self.epochs and epoch <= self.epochs[-1]):
                raise ValueError('Incoming ball epochs must be strictly increasing nonnegative integers')
            weights = np.asarray(entry['weights'], dtype=float)
            if (weights.shape != (3,) or not np.isfinite(weights).all()
                    or (weights < 0).any() or not np.isclose(weights.sum(), 1.0)):
                raise ValueError('Expected three nonnegative left/center/right probabilities summing to one')
            self.epochs.append(epoch)
            self.weights.append(weights)
        self.weights = np.stack(self.weights)
        self.set_epoch(0)

        # Match validation's nearest preview frame and baseline tolerance.
        self.size = len(previews)
        side = np.full(self.size, -1, dtype=np.int8)
        for start in range(0, self.size, 8192):
            chunk = previews[start:start+8192].numpy()
            nearest = np.abs(chunk[:, :, 1] - y).argmin(axis=1)
            points = chunk[np.arange(len(chunk)), nearest]
            valid = np.isfinite(chunk).all(axis=(1, 2)) & (np.abs(points[:, 1] - y) < .75)
            x = points[:, 0]
            side[start:start+len(chunk)] = np.where(valid, 1 + (x > threshold) - (x < -threshold), -1)
        self.rows = [torch.from_numpy(np.flatnonzero(side == i)) for i in range(3)]
        for i, rows in enumerate(self.rows):
            if not len(rows) and self.weights[:, i].any():
                raise ValueError(f'No eligible incoming previews for side {("left", "center", "right")[i]}')

    def set_epoch(self, epoch):
        """Interpolate at completed epochs and hold outside the milestones."""
        self.probabilities = torch.tensor([np.interp(epoch, self.epochs, column)
                                           for column in self.weights.T], dtype=torch.float64)

    def sample(self, count, start_pos=None):
        if not count:
            return torch.empty(0, dtype=torch.long)
        sides = torch.multinomial(self.probabilities, count, replacement=True)
        indices = torch.empty_like(sides)
        for i, rows in enumerate(self.rows):
            selected = torch.where(sides == i)[0]
            if not len(selected):
                continue
            offsets = torch.randint(len(rows), (len(selected),))
            if start_pos is not None:
                # Keep the original +/-1000 row launch window within the chosen
                # side. If empty, retain the uniform draw on that side.
                pos = start_pos[selected]
                rally = pos[:, 1] > 0
                center = ((pos[rally, 0] + 4) / 8 * self.size).long().clamp(0, self.size - 1)
                lo = torch.searchsorted(rows, center - 1000)
                hi = torch.searchsorted(rows, center + 1000)
                local = lo + (torch.rand(len(lo)) * (hi - lo)).long()
                offsets[rally] = torch.where(hi > lo, local, offsets[rally])
            indices[selected] = rows[offsets]
        return indices
