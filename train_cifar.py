"""CIFAR-LT training and evaluation: train_cifar.py c100_if100 --output RESULT_DIR."""
import argparse
import hashlib
import json
import pickle
import random
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from calibration import sampling_prior
from dil import DILLoss

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'configs' / 'main_hyperparams.json'
MEAN = (.5071, .4867, .4408)
STD = (.2675, .2565, .2761)



def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, is_last=False):
        super(BasicBlock, self).__init__()
        self.is_last = is_last
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        preact = out
        out = F.relu(out)
        if self.is_last:
            return (out, preact)
        else:
            return out

class ResNet(nn.Module):

    def __init__(self, depth, num_filters, block_name='BasicBlock', num_classes=10):
        super(ResNet, self).__init__()
        if block_name.lower() == 'basicblock':
            assert (depth - 2) % 6 == 0, 'When use basicblock, depth should be 6n+2, e.g. 20, 32, 44, 56, 110, 1202'
            n = (depth - 2) // 6
            block = BasicBlock
        else:
            raise ValueError('Only the adopted BasicBlock CIFAR architecture is supported')
        self.inplanes = num_filters[0]
        self.conv1 = nn.Conv2d(3, num_filters[0], kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters[0])
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, num_filters[1], n)
        self.layer2 = self._make_layer(block, num_filters[2], n, stride=2)
        self.layer3 = self._make_layer(block, num_filters[3], n, stride=2)
        self.avgpool = nn.AvgPool2d(8)
        self.fc = nn.Linear(num_filters[3] * block.expansion, num_classes)
        self.stage_channels = num_filters
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(planes * block.expansion))
        layers = list([])
        layers.append(block(self.inplanes, planes, stride, downsample, is_last=blocks == 1))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, is_last=i == blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        f0 = x
        x, f1_pre = self.layer1(x)
        f1 = x
        x, f2_pre = self.layer2(x)
        f2 = x
        x, f3_pre = self.layer3(x)
        f3 = x
        x = self.avgpool(x)
        avg = x.reshape(x.size(0), -1)
        out = self.fc(avg)
        feats = {}
        feats['feats'] = [f0, f1, f2, f3]
        feats['preact_feats'] = [f0, f1_pre, f2_pre, f3_pre]
        feats['pooled_feat'] = avg
        return (out, feats)

def resnet32(**kwargs):
    return ResNet(32, [16, 16, 32, 64], 'basicblock', **kwargs)


class NormedLinear(nn.Module):
    """LDAM-DRW 官方归一化分类头；这里直接输出 s·cos，s 只在此处乘一次。"""

    def __init__(self, in_features, out_features, s):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features))
        self.weight.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)
        self.s = float(s)

    def forward(self, x):
        return self.s*F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))


def ldam_margins(counts, max_m):
    m = 1/np.sqrt(np.sqrt(np.asarray(counts, dtype=np.float64)))
    return torch.tensor(m*(max_m/m.max()), dtype=torch.float32)


def drw_weights(counts, beta):
    # effective number 权重，按类别平均值归一为 1（官方为总和归一为 C）
    w = (1-beta)/(1-np.power(beta, np.asarray(counts, dtype=np.float64)))
    return torch.tensor(w/w.sum()*len(counts), dtype=torch.float32)


def drw_active(cfg, epoch):
    # epoch 从 1 起计；官方 idx=epoch0//160 即第 161 轮起加权
    return bool(cfg.get('drw_start')) and epoch >= cfg['drw_start']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_class(manifest):
    from torchvision.datasets import CIFAR100, CIFAR10
    base = CIFAR10 if manifest['dataset'] == 'CIFAR-10-LT' else CIFAR100
    if manifest.get('supplement_path'):
        classes = 10 if base is CIFAR10 else 100

        class SupplementedCIFAR(base):
            extra_files = [Path(manifest['supplement_path']), Path(manifest['supplement_provenance'])]

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if self.train:
                    with np.load(self.extra_files[0], allow_pickle=False) as extra:
                        images, labels = extra['images'], extra['labels']
                    if images.shape != (len(labels), 32, 32, 3) or images.dtype != np.uint8 or not np.isin(labels, np.arange(classes)).all():
                        raise ValueError('Invalid independently sourced CIFAR supplement')
                    self.data = np.concatenate([self.data, images])
                    self.targets.extend(labels.tolist())

        SupplementedCIFAR.__name__ = 'Supplemented' + base.__name__
        return SupplementedCIFAR
    return base


def source_hash(root, dataset):
    paths = [Path(root) / dataset.base_folder / name for name, _ in dataset.train_list]
    paths.extend(getattr(dataset, 'extra_files', []))
    if len(paths) == 1:
        return sha256(paths[0])
    return hashlib.sha256(''.join(sha256(path) for path in paths).encode()).hexdigest()


class IndexedImages(Dataset):
    def __init__(self, source, indices, augment=False):
        from torchvision import transforms
        from torchvision.datasets import CIFAR100, CIFAR10
        self.source = source
        self.indices = indices
        steps = ([transforms.RandomCrop(32, padding=4),
                  transforms.RandomHorizontalFlip()] if augment else [])
        self.transform = transforms.Compose(steps + [transforms.ToTensor(),
                                                      transforms.Normalize((.4914,.4822,.4465) if isinstance(source,CIFAR10) and not isinstance(source,CIFAR100) else MEAN, (.247,.243,.261) if isinstance(source,CIFAR10) and not isinstance(source,CIFAR100) else STD)])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        image, label = self.source[index]
        return self.transform(image), label, index


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_loader(source, indices, batch_size, training=False, class_balanced=False):
    sampler = None
    if class_balanced:
        if not training:
            raise ValueError('Class-balanced sampling is only for teacher training')
        labels = np.asarray(source.targets)[indices]
        counts = np.bincount(labels)
        if (counts <= 0).any():
            raise ValueError('Balanced teacher sampling requires every class')
        sampler = torch.utils.data.WeightedRandomSampler(1/counts[labels],len(indices),replacement=True)
    return torch.utils.data.DataLoader(IndexedImages(source, indices, augment=training),
        batch_size=batch_size, shuffle=training and sampler is None, sampler=sampler, num_workers=0,
        pin_memory=torch.cuda.is_available(), drop_last=False)


def load_source(manifest):
    root = Path(manifest['root'])
    dataset = dataset_class(manifest)
    if manifest.get('source_train_sha256') and source_hash(root, dataset) != manifest['source_train_sha256']:
        raise ValueError('CIFAR training source changed')
    if manifest.get('source_meta_sha256') and sha256(root/dataset.base_folder/dataset.meta['filename']) != manifest['source_meta_sha256']:
        raise ValueError('CIFAR class metadata changed')
    source = dataset(str(root), train=True, download=False)
    validate_indices(manifest, source.targets)
    return source


def validate_indices(manifest, labels):
    indices = manifest['indices']
    all_ids = [i for values in indices.values() for i in values]
    if (len(set(all_ids)) != len(all_ids) or
            any(type(i) is not int or i < 0 or i >= len(labels) for i in all_ids)):
        raise ValueError('Dataset partitions overlap or contain invalid indices')
    if not indices.get('train'):
        raise ValueError('Separate train and validation partitions are required')
    counts = np.bincount(np.asarray(labels)[indices['train']], minlength=len(manifest['counts']))
    if counts.tolist() != manifest['counts'] or (counts <= 0).any():
        raise ValueError('Manifest counts do not match gradient-training data')
    validation_counts = np.bincount(np.asarray(labels)[indices['val']], minlength=len(counts))
    if len(indices['val']) and (validation_counts <= 0).any():
        raise ValueError('Validation must contain every class for balanced accuracy')
    if manifest.get('validation_counts') is not None and validation_counts.tolist() != manifest['validation_counts']:
        raise ValueError('Manifest validation counts do not match validation data')
    protocols = {'cifar100_train400_tail4_balanced_validation':(100,400,4),
                 'cifar10_train4000_tail40_balanced_validation':(10,4000,40)}
    if manifest.get('split_protocol') in protocols:
        classes, maximum, minimum = protocols[manifest['split_protocol']]
        if len(counts) != classes or counts[0] != maximum or counts[-1] != minimum or counts.max()/counts.min() != 100:
            raise ValueError('CIFAR strict protocol requires every class and actual IF100')
        if not (validation_counts == validation_counts[0]).all():
            raise ValueError('The 400/4 protocol requires balanced validation counts')


def class_metrics(z, y, groups):
    z, y = np.asarray(z), np.asarray(y)
    classes = z.shape[1]
    pred = z.argmax(1)
    cm = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    support, predicted, hits = cm.sum(1), cm.sum(0), np.diag(cm)
    recall = np.divide(hits, support, out=np.zeros(classes), where=support > 0)
    f1 = np.divide(2*hits, support+predicted, out=np.zeros(classes), where=support+predicted > 0)
    return dict(accuracy=float((pred == y).mean()), balanced_accuracy=float(recall[support > 0].mean()),
                macro_f1=float(f1.mean()), confusion_matrix=cm.tolist(), per_class_recall=recall.tolist(),
                per_class_f1=f1.tolist(),
                groups={name: dict(classes=list(ids), accuracy=float(recall[ids].mean()), macro_f1=float(f1[ids].mean()))
                        for name, ids in groups.items()})


def count_groups(manifest):
    counts = np.asarray(manifest['counts'])
    groups = dict(Many=np.flatnonzero(counts > 100).tolist(),
                  Medium=np.flatnonzero((counts >= 20) & (counts <= 100)).tolist(),
                  Few=np.flatnonzero(counts < 20).tolist())
    if not groups['Few']:
        a, b = (3, 7) if len(counts) == 10 else (33, 67)
        groups = dict(Many=list(range(a)), Medium=list(range(a, b)), Few=list(range(b, len(counts))))
    return groups


def make_criterion(counts, evidence, table, bias, cfg, combo):
    criterion = DILLoss(counts, evidence, table, bias, k=cfg['k'], alpha=cfg['alpha'],
                        kd_weight=combo['kd'], interval_weight=combo['interval_weight'],
                        kd_temperature=combo['t'], z_thr=combo['z'], b_min=combo['b_min'],
                        interval_scale=cfg['interval_scale'], lower_weight=cfg['lower_weight'],
                        uncertainty_delta=cfg['uncertainty_delta'],
                        mask=combo['delete'] == 'pos', bound=combo['bound'] == 'lower',
                        plain_ce=combo['plain_ce'], sync_prior_alpha=cfg.get('sync_prior_alpha'))
    # 第3.4节：质量模型使用K_q=5拟合，学生选择竞争类使用本组实验的K。
    criterion.k = combo['K']
    return criterion


def batch_loss(criterion, student_logits, teacher_logits, labels, views, log_prior, alpha,
               cls_weight=None, margins=None):
    # 式(1)的LA-CE覆盖所有类别，被KD屏蔽的竞争类仍接受标签监督。
    # cls_weight 是 DRW 权重，只作用于标签监督；下界项已有自己的类别权重。
    if margins is None:
        ce = F.cross_entropy(student_logits+alpha*log_prior, labels, weight=cls_weight)
    else:
        # LDAM：只在真值类减去 s·m_y；KD 与下界接收未减边距的 s·cos。
        shift = margins[labels][:, None]*F.one_hot(labels, student_logits.shape[1])
        ce = F.cross_entropy(student_logits-shift, labels, weight=cls_weight)
    # kd已经包含加权后的条件KD和下界损失，与ce相加就是式(15)的总损失。
    kd, info = criterion(student_logits, teacher_logits, labels, view_logits=views)
    return ce+kd, ce, kd, info


@torch.no_grad()
def collect_logits(model, source, ids, batch_size, device):
    model.eval()
    logits, labels = [], []
    for x, y, _ in make_loader(source, ids, batch_size):
        logits.append(model(x.to(device))[0].float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('setting', choices=('c100_if100', 'c100_if50', 'c100_if10',
                                       'c10_if100', 'c10_if50', 'c10_if10'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--artifacts', type=Path)
    ap.add_argument('--data-root', type=Path)
    ap.add_argument('--pair-bias', type=Path)
    ap.add_argument('--seed', type=int, default=42)
    # sup：只保留标签监督分支（分类损失由 cfg 的 cls/ce_alpha/drw_start 决定）
    ap.add_argument('--method', choices=('dil', 'kd', 'mask', 'lower', 'la', 'ce', 'sup'), default='dil')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--resume', action='store_true', help='从 output/latest.pt 核验后续训')
    ap.add_argument('--smoke-batches', type=int, default=0, help='只跑第 1 轮前 N 个批次，不做测试评估')
    ap.add_argument('--no-eval', action='store_true', help='工程测试用：训练结束后不评估 test')
    args = ap.parse_args()
    raw_cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if 'cifar' in raw_cfg and args.setting in raw_cfg['cifar']:
        shared = raw_cfg['shared']
        s = raw_cfg['cifar'][args.setting]
        cfg = dict(
            student=s['backbone'], classes=s['classes'], epochs=s['epochs'],
            batch_size=s['batch_size'], eval_batch_size=256, lr=s['lr'],
            momentum=s['momentum'], weight_decay=s['weight_decay'],
            lr_milestones=s['lr_milestones'], lr_gamma=s['lr_gamma'],
            warmup_epochs=s.get('warmup_epochs', 0), k=shared['quality_k'],
            alpha=shared['alpha'], interval_scale=shared['interval_scale'],
            lower_weight=shared['lower_weight'], uncertainty_delta=shared['uncertainty_delta'],
        )
        combo = dict(
            kd=s['lambda_kd'], interval_weight=s['lambda_low'], z=s['gamma'],
            b_min=shared['b_min'], t=s['t'], K=s['K'],
            delete='pos', bound='lower', plain_ce=False,
        )
        recorded = dict(artifacts=None, data_root=None)
    else:
        recorded = raw_cfg[args.setting]
        cfg, combo = recorded['training'], recorded['method'].copy()
    root = args.artifacts or (Path(recorded['artifacts']) if recorded.get('artifacts') else None)
    if root is None:
        raise ValueError('Specify --artifacts pointing to the frozen teacher/calibration directory')
    cls = cfg.get('cls', 'la')
    if cls not in ('la', 'ldam'):
        raise ValueError(f'Unknown classification loss {cls}')
    if args.method == 'ce' and (cls != 'la' or 'ce_alpha' in cfg or cfg.get('drw_start')):
        raise ValueError('plain_ce cannot be combined with custom supervised loss overrides')
    if args.method in ('kd', 'lower', 'la', 'ce', 'sup'):
        combo['delete'] = 'none'
    if args.method in ('kd', 'mask', 'la', 'ce', 'sup'):
        combo['bound'] = 'none'
    if args.method in ('la', 'ce', 'sup'):
        combo['kd'], combo['interval_weight'] = 0., 0.
    combo['plain_ce'] = args.method == 'ce'
    if (root/'machine_classpair.json').exists():
        machine = json.loads((root/'machine_classpair.json').read_text(encoding='utf-8'))
        old_root = PureWindowsPath(machine['manifest']).parent
        resources = {key: root.joinpath(*PureWindowsPath(machine[key]).relative_to(old_root).parts)
                     for key in ('manifest', 'teacher', 'quality', 'cache', 'initialization_reference') if key in machine}
    else:
        resources = {
            'manifest': root/'manifest.json',
            'teacher': root/'teacher'/'latest.pt' if (root/'teacher'/'latest.pt').exists() else root/'teacher_training'/'latest.pt',
            'quality': root/'relation_quality.json' if (root/'relation_quality.json').exists() else root/'frozen'/'relation_quality.json',
            'cache': root/'teacher_views.pt' if (root/'teacher_views.pt').exists() else root/'frozen'/'teacher_views.pt',
        }
    for key in ('manifest', 'teacher', 'quality', 'cache'):
        if cfg.get(key+'_sha256') and sha256(resources[key]) != cfg[key+'_sha256']:
            raise ValueError(f'{key} does not match the adopted experiment')
    manifest = json.loads(resources['manifest'].read_text(encoding='utf-8'))
    data_root = args.data_root or recorded.get('data_root')
    if data_root is None:
        raise ValueError('Specify --data-root pointing to the CIFAR dataset directory')
    manifest['root'] = str(data_root)
    if manifest['indices']['val']:
        raise ValueError('These six adopted CIFAR settings use final-epoch evaluation without a validation split')
    source = load_source(manifest)
    counts, device = manifest['counts'], args.device
    record = torch.load(resources['teacher'], map_location='cpu', weights_only=True)
    teacher = resnet32(num_classes=len(counts)).to(device)
    teacher.load_state_dict(record['model'])
    teacher.eval().requires_grad_(False)
    sampling = record['contract']['arguments'].get('teacher_sampling', 'source')
    quality = json.loads(resources['quality'].read_text(encoding='utf-8'))
    evidence = quality['relation'] if 'relation' in quality else quality
    table = torch.load(root/'classpair_table.pt', map_location='cpu', weights_only=True)
    bias_path = args.pair_bias or (Path(combo['pairbias']) if combo.get('pairbias') else root/'pairbias_table.pt')
    bias = torch.load(bias_path, map_location='cpu', weights_only=True)
    criterion = make_criterion(counts, evidence, table, bias, cfg, combo).to(device)
    cache = torch.load(resources['cache'], map_location='cpu', weights_only=True)
    cache_ids, views = cache['ids'], cache['logits']
    expected_ids = torch.tensor(sorted(manifest['indices']['train']), dtype=torch.long)
    if not torch.equal(cache_ids, expected_ids):
        raise ValueError('Teacher-view image IDs differ from training')
    if not torch.equal(cache['labels'], torch.tensor(source.targets)[cache_ids]):
        raise ValueError('Teacher-view labels differ from training')
    train = make_loader(source, manifest['indices']['train'], cfg['batch_size'], training=True)
    seed_all(args.seed)
    student = resnet32(num_classes=cfg['classes']).to(device)
    initial_hash = state_hash(student)
    if args.seed == 42 and cfg.get('expected_initial_model_sha256_seed42'):
        assert initial_hash == cfg['expected_initial_model_sha256_seed42']
        if 'initialization_reference' in resources and resources['initialization_reference'].exists():
            reference = torch.load(resources['initialization_reference'], map_location='cpu', weights_only=True)
            assert all(torch.equal(v.cpu(), reference['model'][k]) for k, v in student.state_dict().items())
    margins = None
    if cls == 'ldam':
        # 先建标准网络并通过初始化核验，再换头：主干初始化与 LA/CE 运行逐位相同
        s = cfg['ldam_s']
        student.fc = NormedLinear(student.fc.in_features, cfg['classes'], s).to(device)
        margins = (s*ldam_margins(counts, cfg['ldam_max_m'])).to(device)
    drw = drw_weights(counts, cfg['drw_beta']).to(device) if cfg.get('drw_start') else None
    out = args.output
    optimizer = torch.optim.SGD(student.parameters(), lr=cfg['lr'], momentum=cfg['momentum'],
                                weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, cfg['lr_milestones'], cfg['lr_gamma'])
    log_prior = torch.tensor(sampling_prior(counts, sampling), device=device, dtype=torch.float32).log()
    contract = dict(method=args.method, seed=args.seed, config=cfg, variant_combo=combo,
                    initial_model_sha256=initial_hash, student_head='normed' if cls == 'ldam' else 'linear',
                    initial_student_sha256=state_hash(student), source_config=str(args.config))
    history, start, n_train, first = [], time.perf_counter(), sum(counts), 1
    if args.resume:
        ckpt = torch.load(out/'latest.pt', map_location='cpu', weights_only=True)
        if json.loads(json.dumps(ckpt['contract'])) != json.loads(json.dumps(contract)):
            raise ValueError('Checkpoint contract differs from this run')
        # epoch == epochs 表示训练已完成但评估前中断，续训时直接进入评估
        if len(ckpt['history']) != ckpt['epoch'] or ckpt['epoch'] > cfg['epochs']:
            raise ValueError('Checkpoint history is inconsistent')
        student.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        history, first = ckpt['history'], ckpt['epoch']+1
        print(f'resumed from epoch {ckpt["epoch"]}', flush=True)
    else:
        out.mkdir(parents=True, exist_ok=False)
        save_json(out/'contract.json', contract)
        save_json(out/'variant_combo.json', combo)
        torch.save(dict(model={k: v.detach().cpu().clone() for k, v in student.state_dict().items()}), out/'initialization.pt')
    for epoch in range(first, cfg['epochs']+1):
        # 沿用原实验的逐轮种子，保持采样和随机增强顺序。
        seed_all(args.seed*10000+epoch)
        warmup = cfg.get('warmup_epochs', 0)
        if warmup and epoch <= warmup+1:
            # 逐轮线性预热（LDAM-DRW 等 CIFAR-LT 常用配方），预热结束恢复基础学习率
            for group in optimizer.param_groups:
                group['lr'] = cfg['lr']*min(1., epoch/warmup)
        cls_weight = drw if drw_active(cfg, epoch) else None
        student.train()
        seen, totals = np.zeros(len(counts), dtype=np.int64), np.zeros(5)
        for batch, (x, y, ids) in enumerate(train):
            if args.smoke_batches and batch == args.smoke_batches:
                break
            seen += np.bincount(y.numpy(), minlength=len(counts))
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            # 算法1：师生接收同一增强视图，梯度只更新学生。
            z = student(x)[0]
            with torch.no_grad():
                t = teacher(x)[0]
            positions = torch.searchsorted(cache_ids, ids)
            assert torch.equal(cache_ids[positions], ids)
            # alpha 同时绑定离线关系校准，只能单独改学生 LA-CE 的强度
            loss, ce, kd, info = batch_loss(criterion, z, t, y, views[positions], log_prior,
                                            cfg.get('ce_alpha', cfg['alpha']), cls_weight, margins)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(v.grad is None or torch.isfinite(v.grad).all() for v in student.parameters())
            optimizer.step()
            totals += np.array([loss.item(), ce.item(), kd.item(),
                                criterion.kd_weight*info['kd'].item(),
                                criterion.interval_weight*info['interval'].item()])*len(y)
        if args.smoke_batches:
            n_train = int(seen.sum())
        else:
            assert seen.tolist() == counts
        # kd 列沿用原定义（加权 KD + 加权下界）；kd_term / lb_term 为拆分后的两项
        row = dict(epoch=epoch, loss=float(totals[0]/n_train), ce=float(totals[1]/n_train),
                   kd=float(totals[2]/n_train), kd_term=float(totals[3]/n_train),
                   lb_term=float(totals[4]/n_train), drw=cls_weight is not None,
                   lr=optimizer.param_groups[0]['lr'])
        history.append(row)
        if args.smoke_batches:
            print(json.dumps(row), flush=True)
            return
        scheduler.step()
        # 先写临时文件再替换，断电时不会留下半个 checkpoint
        torch.save(dict(model={k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
                        architecture=cfg['student'], epoch=epoch, contract=contract, history=history,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), out/'latest.pt.tmp')
        (out/'latest.pt.tmp').replace(out/'latest.pt')
        save_json(out/'history.json', history)
        print(f'{args.setting} {args.method} seed{args.seed} {epoch}/{cfg["epochs"]} '
              f'CE={row["ce"]:.5f} KD={row["kd_term"]:.5f} LB={row["lb_term"]:.5f} DRW={int(row["drw"])}', flush=True)
        # 外部强杀 GPU 进程曾导致同机其他训练 cudaErrorIllegalAddress，调度器改用停止标记
        if (out/'stop.flag').exists():
            print('stopped by stop.flag', flush=True)
            return
    if args.no_eval:
        return
    test = dataset_class(manifest)(manifest['root'], train=False, download=False)
    z, y = collect_logits(student, test, list(range(len(test))), cfg['eval_batch_size'], device)
    groups = count_groups(manifest)
    lp = np.log(np.asarray(counts, dtype=np.float64) / float(sum(counts)))

    def score_logits(logits):
        pred = logits.argmax(1)
        recall = np.array([(pred[y == k] == k).mean() for k in range(len(counts))])
        return dict(acc=float(100 * recall.mean()), **{k: float(100 * recall[v].mean()) for k, v in groups.items()})

    # Select inference adjustment tau on deduplicated held-out validation split disjoint from train/calibration/test.
    labels_all = np.asarray(source.targets)
    train_set = set(manifest['indices']['train'])
    cal_set = set(quality.get('indices', []))
    assert not (train_set & cal_set)
    digest = lambda img: hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest()
    hs = [digest(img) for img in source.data]
    excluded = {hs[i] for i in (train_set | cal_set)}
    for fn, _ in source.test_list:
        with (Path(manifest['root']) / source.base_folder / fn).open('rb') as f:
            pixels = pickle.load(f, encoding='bytes')[b'data']
        excluded.update(digest(img) for img in pixels.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
    reps, bad = {}, set()
    for i, h in enumerate(hs):
        if h in excluded:
            continue
        if h not in reps:
            reps[h] = i
        elif labels_all[i] != labels_all[reps[h]]:
            bad.add(h)
    val_ids = np.array(sorted(i for h, i in reps.items() if h not in bad), dtype=np.int64)
    val_counts = np.bincount(labels_all[val_ids], minlength=len(counts))
    present = np.flatnonzero(val_counts)
    assert set(val_ids).isdisjoint(train_set | cal_set)

    zv, yv = collect_logits(student, source, val_ids.tolist(), cfg['eval_batch_size'], device)
    taus = np.round(np.arange(-1.0, 2.0001, 0.05), 2)
    curve = []
    for tau_val in taus:
        pred_v = present[(zv[:, present] - tau_val * lp[present]).argmax(1)]
        rec_p = [float((pred_v[yv == j] == j).mean()) for j in present]
        curve.append(dict(tau=float(tau_val), score=float(100.0 * np.mean(rec_p))))
    best = max(curve, key=lambda r: r['score'])
    tau_star = float(best['tau'])

    metrics_raw = class_metrics(z, y, groups)
    score_raw = score_logits(z)
    score_adj = score_logits(z - tau_star * lp)
    save_json(out/'test_metrics.json', dict(
        epoch=cfg['epochs'], tau=tau_star, tau_selected_on='deduplicated held-out val',
        val_images=int(len(val_ids)), val_present_classes=int(len(present)),
        val_best=best, test_at_0=score_raw, test_at_tau=score_adj, raw=metrics_raw,
    ))
    np.savez_compressed(out/'val_logits.npz', indices=val_ids, labels=yv, logits=zv)
    np.savez_compressed(out/'test_logits.npz', logits=z, labels=y)
    save_json(out/'complete.json', dict(passed=True, epochs=cfg['epochs'], minutes=(time.perf_counter()-start)/60))
    print(f'raw: {score_raw}')
    print(f'adjusted (tau={tau_star:.2f}): {score_adj}')


if __name__ == '__main__':
    main()
