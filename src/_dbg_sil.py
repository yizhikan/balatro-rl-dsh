import torch
from prnt.train import RolloutBuffer

b = RolloutBuffer(4, 2)
b.ep_won_step[0, 0] = True
flat = b.ep_won_step.reshape(8)
print('flat_ep_won sum =', int(flat.sum()), 'any =', bool(flat.any()))
perm = torch.randperm(8)
for start in range(0, 8, 4):
    idx = perm[start:start + 4]
    print('mb', start, 'has_won =', bool(flat[idx].any()), 'idx=', idx.tolist())
