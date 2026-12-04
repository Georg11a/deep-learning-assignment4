"""Hard forward in BOTH training and evaluation. No RL reward in this round."""
import math
import torch
import torch.nn.functional as F


def uniform_actions(mask, k):
    n = mask.sum(-1)
    return torch.floor((torch.arange(k, device=mask.device)[None] + .5) * n[:, None] / k).long()


def hard_forward(model, h, mask, selector='learned', stochastic=False, tau=1., actions=None):
    if model.kind != 'recurrent' or model.k != 4:
        raise ValueError('Round 1 requires the existing four-step recurrent architecture.')
    if not mask.any(-1).all():
        raise ValueError('Empty utterance')
    v = model.features(h, mask)
    state = torch.zeros(len(h), model.dim, device=h.device)
    states, chosen, probabilities = [], [], []
    if selector == 'uniform':
        actions = uniform_actions(mask, model.k)
    elif selector != 'learned':
        raise ValueError(selector)
    for i in range(model.k):
        scores = torch.einsum('bd,btd->bt', state + model.queries[i], v) / math.sqrt(model.dim)
        scores = scores.masked_fill(~mask, -1e9)
        probabilities.append(scores.softmax(-1))
        if actions is not None:
            action = actions[:, i]
            take = v[torch.arange(len(h), device=h.device), action]
        elif stochastic:
            # Exactly one selected contextual frame in the forward pass; biased
            # straight-through gradients through the soft Gumbel relaxation.
            weights = F.gumbel_softmax(scores, tau=tau, hard=True, dim=-1)
            action = weights.argmax(-1)
            take = (weights[:, :, None] * v).sum(1)
        else:
            action = scores.argmax(-1)
            take = v[torch.arange(len(h), device=h.device), action]
        state = model.cell(take, state)
        states.append(model.norm(state)); chosen.append(action)
    z = torch.stack(states, 1)
    logits, readout = model.readout(z)
    return dict(logits=logits, z=z, actions=torch.stack(chosen, 1),
                frame_attention=torch.stack(probabilities, 1), readout=readout)


def supervised_loss(logits, target, teacher_logits, temperature, kd_weight):
    ce = F.cross_entropy(logits, target)
    kd = logits.new_zeros(())
    if kd_weight:
        kd = temperature**2 * F.kl_div(F.log_softmax(logits / temperature, -1),
                  F.softmax(teacher_logits.detach() / temperature, -1), reduction='batchmean')
    return ce + kd_weight * kd, ce, kd
