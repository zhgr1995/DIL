"""DIL的关系质量拟合、教师缩放和类别对偏差估计。"""
import math
from fractions import Fraction

import numpy as np
import torch

CALIBRATION_SCHEMA = 'pesd_shared_relation_quality_v1'
QUALITY_FEATURES = ['absolute_margin', 'winner_rank_fraction', 'loser_rank_fraction',
                    'log_winner_train_count', 'log_loser_train_count']


def class_balanced_weights(counts):
    """按训练频次的倒数加权，使每类的平均贡献相同。"""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    if counts.ndim != 1 or len(counts) < 2 or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('Every class needs a positive finite training count')
    # 式(10)的w_y=N/(C*n_y)，满足sum(pi_c*w_c)=1，只用于下界损失。
    return (counts.sum() / (len(counts)*counts)).float()


def sampling_prior(counts, sampling='source'):
    counts = torch.as_tensor(counts, dtype=torch.float64)
    class_balanced_weights(counts)
    if sampling not in ('source', 'balanced'):
        raise ValueError('Unknown teacher sampling distribution')
    return ((counts/counts.sum()) if sampling == 'source' else
            torch.full_like(counts, 1/len(counts))).tolist()


def relation_prior(counts, prior=None):
    prior = torch.as_tensor(sampling_prior(counts) if prior is None else prior, dtype=torch.float64)
    if (prior.shape != (len(counts),) or not torch.isfinite(prior).all() or (prior <= 0).any() or
            not torch.isclose(prior.sum(), torch.tensor(1., dtype=torch.float64), atol=1e-8, rtol=0)):
        raise ValueError('Teacher prior must be a positive normalized class distribution')
    return prior


def relation_features(calibrated, winner, loser, counts):
    """质量模型使用间隔、双方排名和双方训练频次，共五个特征。"""
    counts = torch.as_tensor(counts, dtype=torch.float64, device=calibrated.device)
    # 式(12)的xi_ij：绝对间隔、归一化排名、两类的log样本数；排名从0开始。
    ranks = calibrated.argsort(dim=1,descending=True,stable=True).argsort(dim=1,stable=True)
    margin = (calibrated.gather(1,winner)-calibrated.gather(1,loser)).abs().double()
    return torch.stack((margin, ranks.gather(1,winner).double()/(len(counts)-1),
        ranks.gather(1,loser).double()/(len(counts)-1), counts[winner].log(), counts[loser].log()),dim=-1)


def quality_model_arrays(model):
    try:
        mean, scale, coef = [np.asarray(model[k],dtype=np.float64)
                            for k in ('mean','scale','coefficients')]
        intercept = float(model['intercept'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Incomplete shared quality model') from exc
    if (any(a.shape != (5,) or not np.isfinite(a).all() for a in (mean,scale,coef)) or
        (scale <= 0).any() or not math.isfinite(intercept)):
        raise ValueError('Invalid shared quality coefficients or feature normalization')
    return mean, scale, coef, intercept


def fit_quality_model(features, outcomes, weights, l2):
    """用带L2正则的逻辑回归拟合q，输入按校准样本加权标准化。"""
    x, y, w = [np.asarray(a,dtype=np.float64) for a in (features,outcomes,weights)]
    if (x.shape != (len(y),5) or w.shape != y.shape or not len(y) or
        not all(np.isfinite(a).all() for a in (x,y,w)) or (w <= 0).any() or
        set(np.unique(y)) != {0.,1.} or not math.isfinite(l2) or l2 <= 0):
        raise ValueError('Quality fitting requires finite features, positive weights and both outcomes')
    w = w/w.sum()
    mean = (w[:,None]*x).sum(0)
    scale = np.sqrt((w[:,None]*(x-mean)**2).sum(0))
    scale[scale < 1e-12] = 1.
    design = np.column_stack((np.ones(len(y)),(x-mean)/scale))
    theta = np.zeros(6)
    rate = float(w@y)
    theta[0] = math.log(rate/(1-rate))
    penalty = np.diag([0.]+[l2]*5)
    def objective(t):
        z = design@t
        return float(w@(np.logaddexp(0,z)-y*z)+.5*t@penalty@t)
    for _ in range(100):
        z = design@theta
        q = np.exp(-np.logaddexp(0,-z))
        gradient = design.T@(w*(q-y))+penalty@theta
        if np.max(np.abs(gradient)) < 1e-8:
            break
        hessian = design.T@((w*q*(1-q))[:,None]*design)+penalty
        step = np.linalg.solve(hessian,gradient)
        rate, loss = 1., objective(theta)
        for _ in range(30):
            candidate = theta-rate*step
            if objective(candidate) <= loss-1e-4*rate*float(gradient@step):
                theta = candidate
                break
            rate *= .5
        else:
            raise RuntimeError('Shared quality fit line search did not converge')
    else:
        raise RuntimeError('Shared quality fit did not converge')
    return dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=theta[1:].tolist(),
                intercept=float(theta[0]))


def quality_scores(features, model):
    mean, scale, coef, intercept = quality_model_arrays(model)
    z = (np.asarray(features,dtype=np.float64)-mean)/scale@coef+intercept
    return np.exp(-np.logaddexp(0,-z))


def quality_metrics(q, y, weights, rows):
    """按图像等权计算关系预测指标。"""
    if not len(y):
        return dict(relations=0,images=0,brier=None,log_loss=None,ece=None,
                    mean_quality=None,direction_correctness=None,reliability_bins=[])
    q, y, w = [np.asarray(a,dtype=np.float64) for a in (q,y,weights)]
    w = w/w.sum()
    safe = np.clip(q,1e-12,1-1e-12)
    bins, ece = [], 0.
    for b in range(10):
        mask = np.minimum((q*10).astype(int),9) == b
        if not mask.any():
            continue
        mass = float(w[mask].sum())
        predicted, actual = float(w[mask]@q[mask]/mass), float(w[mask]@y[mask]/mass)
        ece += mass*abs(predicted-actual)
        bins.append(dict(lower=b/10,upper=(b+1)/10,relations=int(mask.sum()),
                         mean_quality=predicted,direction_correctness=actual))
    return dict(relations=len(y),images=len(np.unique(rows)),brier=float(w@(q-y)**2),
        log_loss=float(-w@(y*np.log(safe)+(1-y)*np.log1p(-safe))),ece=ece,
        mean_quality=float(w@q),direction_correctness=float(w@y),reliability_bins=bins)


@torch.no_grad()
def fit_relation_calibration(logits, labels, counts, k=5, alpha=.99347748571098, teacher_prior=None,
                             sample_ids=None, seed=42, folds=5, l2=.01):
    """按图像划分验证折，拟合并固定关系质量模型。"""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    class_balanced_weights(counts)
    logits, labels = torch.as_tensor(logits).detach().float().cpu(), torch.as_tensor(labels).long().cpu()
    classes = len(counts)
    if (logits.ndim != 2 or logits.shape != (len(labels), classes) or not len(labels) or
        not torch.isfinite(logits).all() or (labels < 0).any() or (labels >= classes).any() or
        not 1 <= k < classes or not math.isfinite(alpha) or alpha < 0):
        raise ValueError('Invalid relation calibration inputs')
    ids = np.arange(len(labels)) if sample_ids is None else np.asarray(sample_ids)
    if (ids.shape != (len(labels),) or not np.issubdtype(ids.dtype,np.integer) or
        (ids < 0).any() or len(np.unique(ids)) != len(ids) or type(folds) is not int or folds < 2 or
        np.bincount(labels.numpy(),minlength=classes)[np.bincount(labels.numpy(),minlength=classes) > 0].min() < folds):
        raise ValueError('Require unique image IDs and at least folds images per class')
    prior = relation_prior(counts, teacher_prior)
    calibrated = logits-alpha*prior.log().float()
    margin = calibrated.gather(1,labels[:,None])-calibrated
    truth = labels[:,None].expand_as(margin)
    other = torch.arange(classes)[None,:].expand_as(truth)
    winner, loser = torch.where(margin > 0,truth,other), torch.where(margin > 0,other,truth)
    ranks = calibrated.argsort(dim=1,descending=True,stable=True).argsort(dim=1,stable=True)
    # 去掉胜出类别后，较低分一方的排名不超过K，才属于候选关系。
    candidate = (other != truth) & (margin != 0) & (ranks.gather(1,loser) <= k)
    features = relation_features(calibrated,winner,loser,counts)[candidate].numpy()
    rows = torch.arange(len(labels))[:,None].expand_as(margin)[candidate].numpy()
    # q的监督标签是“分数较高的一方是否为真值类”，学习的是类对排序的可靠程度。
    outcomes = (winner == truth)[candidate].numpy().astype(float)
    # 每张图像的关系权重合计为1，避免候选关系多的图像占更大权重。
    weights = 1/np.bincount(rows,minlength=len(labels))[rows]
    # 同一图像产生的关系放进同一折，避免拟合和验证共享图像。
    fold_ids = np.empty(len(labels),dtype=int)
    rng = np.random.default_rng(seed)
    for cls in range(classes):
        group = np.flatnonzero(labels.numpy() == cls)
        group = group[np.argsort(ids[group])]
        rng.shuffle(group)
        fold_ids[group] = np.arange(len(group)) % folds
    predictions, fold_models = np.empty(len(rows)), []
    for fold in range(folds):
        held = fold_ids[rows] == fold
        model = fit_quality_model(features[~held],outcomes[~held],weights[~held],l2)
        predictions[held] = quality_scores(features[held],model)
        fold_models.append(model)
    few = counts[winner[candidate]].numpy() < 20
    metrics = {name:quality_metrics(predictions[mask],outcomes[mask],weights[mask],rows[mask])
               for name,mask in [('all',np.ones(len(rows),dtype=bool)),('Few_winner',few)]}
    return dict(schema=CALIBRATION_SCHEMA,k=k,alpha=alpha,counts=counts.tolist(),
        teacher_prior=prior.tolist(),feature_names=QUALITY_FEATURES,
        model=fit_quality_model(features,outcomes,weights,l2),
        fit=dict(l2=l2,image_count=len(labels),eligible_images=len(np.unique(rows)),
                 relations=len(rows),positive_relations=int(outcomes.sum()),
                 negative_relations=int(len(rows)-outcomes.sum())),
        cross_validation=dict(seed=seed,folds=folds,sample_ids=ids.tolist(),fold_ids=fold_ids.tolist(),
            fold_models=fold_models,metrics=metrics,
            scope='Held-out images; features normalized on fitting fold only; each eligible image total weight one.'))


def quantile_rank(views, delta):
    if type(views) is not int or views < 1 or not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('Require positive view count and 0 < uncertainty_delta < 1')
    # 式(13)的顺序统计量位置r=ceil((V+1)*(1-delta))，用于缓存视图的偏差半径。
    rank = math.ceil((views+1)*(1-Fraction(str(delta))))
    if rank > views:
        raise ValueError('Insufficient views for a finite radius at the requested coverage')
    return rank


def fit_prior_temperature(logits, labels, log_prior):
    from scipy.optimize import minimize
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    if z.ndim == 3:
        y = y[:, None].expand(-1, z.shape[1]).reshape(-1)
        z = z.reshape(-1, z.shape[-1])
    prior = torch.as_tensor(log_prior, dtype=torch.float64)

    # 第3.4节：在校准输出上联合拟合T_cal=exp(x[0])与tau_T=x[1]。
    def nll(x):
        q = (z-x[1]*prior)/math.exp(x[0])
        return float((torch.logsumexp(q, 1)-q.gather(1, y[:, None])[:, 0]).mean())
    result = minimize(nll, x0=np.array([0., 1.]), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9))
    if not result.success or not (-3 < result.x[0] < 3 and -1 < result.x[1] < 3):
        raise ValueError(f'Prior/temperature fit failed: {result}')
    return dict(temperature=math.exp(result.x[0]), prior_tau=float(result.x[1]), nll=float(result.fun),
                nll_identity=nll(np.array([0., 0.])), nll_unit_prior=nll(np.array([0., 1.])))


def pair_bias(s, y, prior_sd=.65, iters=30):
    C = s.shape[1]
    idx = [torch.nonzero(y == k).flatten() for k in range(C)]
    a, b = torch.triu_indices(C, C, 1)
    pairs = [torch.cat((idx[i], idx[j])) for i, j in zip(a.tolist(), b.tolist())]
    width = max(len(r) for r in pairs)
    rows = torch.stack([torch.cat((r, r.new_zeros(width-len(r)))) for r in pairs])
    mask = torch.stack([torch.arange(width) < len(r) for r in pairs]).double()
    mm = s[rows, a[:, None]]-s[rows, b[:, None]]
    o = (y[rows] == a[:, None]).double()
    x = torch.zeros(len(a), dtype=torch.float64)
    for _ in range(iters):
        q = torch.sigmoid(mm+x[:, None])
        # 式(4)的梯度和曲率；prior_sd=sigma_0，将证据较弱的偏差收缩到0附近。
        g = ((q-o)*mask).sum(1)+x/prior_sd**2
        h = (q*(1-q)*mask).sum(1)+1/prior_sd**2
        x = torch.where(g.abs() < 1e-9, x, x-g/h)
    q = torch.sigmoid(mm+x[:, None])*mask
    bias = torch.zeros(C, C, dtype=torch.float64); se = torch.full((C, C), prior_sd, dtype=torch.float64)
    se.fill_diagonal_(0.)
    # 式(4)-(5)：b_ba=-b_ab，s_ba=s_ab；估计尺度取目标曲率的倒平方根。
    bias[a, b], bias[b, a] = x, -x
    se[a, b] = se[b, a] = 1/((q*(1-q)).sum(1)+1/prior_sd**2).sqrt()
    return bias, se


def pair_map(s, y, prior_sd, iters=30):
    C = s.shape[1]
    bias = torch.zeros(C, C, dtype=torch.float64); se = torch.full((C, C), prior_sd, dtype=torch.float64)
    se.fill_diagonal_(0.)
    has = [(y == c).any().item() for c in range(C)]
    for a in range(C):
        for b in range(a+1, C):
            # 校准集中缺任一类时保持b=0、s=sigma_0，这一类对不能通过偏差幅度门槛。
            if not (has[a] and has[b]):
                continue
            mask = (y == a) | (y == b)
            mm, o = s[mask, a]-s[mask, b], (y[mask] == a).double()
            x = torch.zeros((), dtype=torch.float64)
            for _ in range(iters):
                q = torch.sigmoid(mm+x)
                g = (q-o).sum()+x/prior_sd**2
                x = x-g/((q*(1-q)).sum()+1/prior_sd**2)
                if g.abs() < 1e-9:
                    break
            q = torch.sigmoid(mm+x)
            bias[a, b], bias[b, a] = x, -x
            se[a, b] = se[b, a] = 1/((q*(1-q)).sum()+1/prior_sd**2).sqrt()
    return bias, se


def eb_sigma(bml, I):
    grid = np.linspace(.05, 1.5, 291)
    ll = np.array([float((-.5*torch.log(s**2+1/I)-.5*bml**2/(s**2+1/I)).sum()) for s in grid])
    ok = grid[ll >= ll.max()-1.92]
    return float(grid[ll.argmax()]), float(ok.min()), float(ok.max())


def top_margin(logits, labels, temperature, log_prior, alpha):
    """真值类别相对最强竞争类的校正间隔，在增强视图上取平均。"""
    z = torch.as_tensor(logits, dtype=torch.float64)
    z = z[:, None, :] if z.ndim == 2 else z
    q = z/temperature-alpha*torch.as_tensor(log_prior, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)[:, None, None].expand(-1, q.shape[1], 1)
    true = q.gather(2, y)[..., 0]
    rival = q.scatter(2, y, -torch.inf).max(2).values
    return (true-rival).mean(1)


def spread(logits, temperature):
    """每张图像的logit离散程度，在增强视图上取平均。"""
    z = torch.as_tensor(logits, dtype=torch.float64)
    z = (z[:, None, :] if z.ndim == 2 else z)/temperature
    return (z-z.mean(-1, keepdim=True)).square().mean(-1).sqrt().mean(1)


def inflation(train_logits, train_labels, cal_logits, cal_labels, temperature, log_prior, alpha, classes, groups):
    """用校准集与训练集的logit离散程度之比估计kappa。"""
    train_labels, cal_labels = np.asarray(train_labels), np.asarray(cal_labels)

    def per_class(values, labels):
        return np.array([values[labels == c].mean() if (labels == c).any() else np.nan for c in range(classes)])

    def listed(v):
        return [None if np.isnan(x) else float(x) for x in v]
    s_train = per_class(spread(train_logits, temperature).numpy(), train_labels)
    s_cal = per_class(spread(cal_logits, temperature).numpy(), cal_labels)
    m_train = per_class(top_margin(train_logits, train_labels, temperature, log_prior, alpha).numpy(), train_labels)
    m_cal = per_class(top_margin(cal_logits, cal_labels, temperature, log_prior, alpha).numpy(), cal_labels)
    present = ~np.isnan(s_cal)
    # 第3.4节：在同一组可校准类别上等权平均，再取校准/训练离散程度之比。
    kappa = float(s_cal[present].mean()/s_train[present].mean())
    by_group = {}
    for name, ids in groups.items():
        ids = [i for i in ids if present[i]]
        if ids:
            by_group[name] = dict(train_spread=float(s_train[ids].mean()), calibration_spread=float(s_cal[ids].mean()),
                                  spread_ratio=float(s_train[ids].mean()/s_cal[ids].mean()),
                                  train_margin=float(m_train[ids].mean()), calibration_margin=float(m_cal[ids].mean()))
    return dict(kappa=kappa, train_class_spread=listed(s_train), calibration_class_spread=listed(s_cal),
                train_class_margin=listed(m_train), calibration_class_margin=listed(m_cal), groups=by_group,
                classes_without_calibration=[int(c) for c in np.flatnonzero(~present)])
