"""Learning-rate schedules indexed by absolute training epoch."""
from bisect import bisect_right
import math


class PiecewiseLinearScheduler:
    """Interpolate (epoch, LR) knots and hold the endpoint rates outside them.

    No mutable step counter is needed: restoring the training epoch restores
    the schedule, even when rl_games calls update once per minibatch.
    """

    def __init__(self, points):
        if len(points) < 2:
            raise ValueError('lr_schedule_points requires at least two [epoch, lr] pairs')
        self.epochs = []
        self.rates = []
        for epoch, rate in points:
            rate = float(rate)
            if epoch < 0 or int(epoch) != epoch:
                raise ValueError('LR schedule epochs must be nonnegative integers')
            if self.epochs and epoch <= self.epochs[-1]:
                raise ValueError('LR schedule epochs must be strictly increasing')
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError('LR schedule rates must be finite and positive')
            self.epochs.append(int(epoch))
            self.rates.append(rate)

    def rate_at(self, epoch):
        index = bisect_right(self.epochs, epoch)
        if index == 0:
            return self.rates[0]
        if index == len(self.epochs):
            return self.rates[-1]
        fraction = (epoch - self.epochs[index - 1]) / (self.epochs[index] - self.epochs[index - 1])
        return self.rates[index - 1] + fraction * (self.rates[index] - self.rates[index - 1])

    def update(self, current_lr, entropy_coef, epoch, frames, kl_dist, **kwargs):
        return self.rate_at(epoch), entropy_coef
