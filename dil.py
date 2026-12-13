"""DIL：选择正偏差关系，重归一化KD，并保留单侧下界。"""
import math

import torch
import torch.nn.functional as F

from calibration import (CALIBRATION_SCHEMA, QUALITY_FEATURES, class_balanced_weights,
                         quality_model_arrays, quantile_rank, relation_features,
                         relation_prior)


class DILLoss(torch.nn.Module):
    def __init__(self, counts, calibration, table, pair_bias, *, k=5,
                 alpha=0.99347748571098, kd_weight=1., interval_weight=.3,
                 kd_temperature=4., prior_tau=None, z_thr=1.5, b_min=.3,
                 interval_scale=1., lower_weight=.55, uncertainty_delta=.4,
                 mask=True, bound=True, plain_ce=False, sync_prior_alpha=None):
        super().__init__()
        counts = torch.as_tensor(counts, dtype=torch.float64)
        weights = class_balanced_weights(counts)
        if not 1 <= k < len(counts):
            raise ValueError('Require 1 <= K < classes')
        if not (0 <= interval_scale <= 1 and math.isfinite(alpha) and alpha >= 0
                and 0 < lower_weight <= 1 and 0 < uncertainty_delta < 1):
            raise ValueError('Invalid DIL parameters')
        if (calibration.get('schema') != CALIBRATION_SCHEMA or calibration.get('k') != k
                or calibration.get('alpha') != alpha or calibration.get('counts') != counts.tolist()
                or calibration.get('feature_names') != QUALITY_FEATURES):
            raise ValueError('Relation calibration does not match the training configuration')
        mean, scale, coef, intercept = quality_model_arrays(calibration['model'])
        for name, value in [('quality_mean', mean), ('quality_scale', scale),
                            ('quality_coef', coef), ('quality_intercept', intercept)]:
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float64))
        self.register_buffer('train_counts', counts)
        self.register_buffer('class_weight', weights)
        self.register_buffer('log_prior', relation_prior(counts, calibration.get('teacher_prior')).log().float())
        self.register_buffer('pair_bias', pair_bias['bias'].float())
        self.register_buffer('pair_bias_se', pair_bias['se'].float())
        self.register_buffer('ce_log_prior', (counts/counts.sum()).log().float())
        self.k, self.alpha = k, alpha
        self.interval_scale, self.lower_weight = interval_scale, lower_weight
        self.uncertainty_delta = uncertainty_delta
        self.cp_tau, self.cp_T, self.cp_kappa = float(table['tau']), float(table['T']), float(table['kappa'])
        self.prior_tau = self.cp_tau if prior_tau is None else float(prior_tau)
        self.kd_temperature = float(kd_temperature)
        self.kd_weight, self.interval_weight = float(kd_weight), float(interval_weight)
        self.z_thr, self.b_min = z_thr, b_min
        self.mask, self.bound, self.plain_ce = mask, bound, plain_ce
        self.sync_prior_alpha = None if sync_prior_alpha is None else float(sync_prior_alpha)
        self.spec = dict(base='kd', delete='pos' if mask else 'none',
                         bound='lower' if bound else 'none', plain_ce=plain_ce, eps='full',
                         sync_prior_alpha=self.sync_prior_alpha)

    def target(self, teacher, labels):
        # 式(2)的v_i用于KD；prior_tau对应教师校准系数tau_T。
        # 若启用同步先验坐标系 sync_prior_alpha，则平移 (1 - alpha_sup) * log_prior 使三项驻点严格对齐。
        tau_eff = self.prior_tau if self.sync_prior_alpha is None else self.prior_tau - (1.0 - self.sync_prior_alpha)
        balanced = teacher.detach().float() - tau_eff * self.log_prior
        return F.softmax(balanced/self.kd_temperature, 1)

    def teacher_relations(self, teacher, labels, view_logits=None):
        # 式(2)-(3)：calibrated=a_i，competitors=J_i。
        # 按去先验后的分数选Top-K竞争类，真值类始终保留。
        calibrated = teacher.detach().float()-self.alpha*self.log_prior
        if not torch.isfinite(calibrated).all():
            raise ValueError('Non-finite teacher logits')
        ranking = calibrated.clone().scatter(1, labels[:, None], -torch.inf)
        competitors = ranking.argsort(dim=1, descending=True, stable=True)[:, :self.k]
        raw_center = calibrated.gather(1, labels[:, None])-calibrated.gather(1, competitors)
        # 这里只要求a_iy>a_ij，即当前类对排序正确；不要求教师整张图预测正确。
        direction = raw_center > 0
        truth = labels[:, None].expand_as(competitors)
        winner, loser = torch.where(direction, truth, competitors), torch.where(direction, competitors, truth)
        features = relation_features(calibrated, winner, loser, self.train_counts)
        # 式(12)：q估计当前类对排序的可靠程度，模型参数在校准后固定。
        # q随当前视图重算；q越低，质量项给出的容差越大。它只参与容差计算。
        quality = torch.sigmoid(((features-self.quality_mean)/self.quality_scale)@self.quality_coef+
                                self.quality_intercept).float()
        # 式(3)：image_target=m_ij=(kappa/T_cal)*(v_iy-v_ij)。
        s = self.cp_kappa*(teacher.detach().float()-self.cp_tau*self.log_prior)/self.cp_T
        image_target = s.gather(1, labels[:, None])-s.gather(1, competitors)
        target = image_target+self.pair_bias[truth, competitors]
        # 式(6)的两条方向条件：a_iy>a_ij且m+b>0。
        # m+b在这里用于筛选，实际施加给学生的下界在forward中计算。
        valid = direction & (target > 0)
        center = torch.where(valid, target, 0.)
        base_epsilon = self.interval_scale*(1-quality)*center
        # pair_bias_se是式(5)的估计尺度s_yj，1.2816对应式(11)中的zeta。
        radius = 1.2816*self.pair_bias_se[truth, competitors]
        if view_logits is not None:
            v = self.cp_kappa*(view_logits.detach().to(teacher).float()-self.cp_tau*self.log_prior)/self.cp_T
            nv = v.shape[1]
            mv = v.gather(2, labels[:, None, None].expand(-1, nv, 1))-v.gather(2, competitors[:, None, :].expand(-1, nv, -1))
            # 式(13)：同一图像、同一类对的缓存间隔与当前m比较，取第r小的绝对偏差。
            rank = quantile_rank(nv, self.uncertainty_delta)
            radius = torch.maximum(radius, (mv-image_target[:, None, :]).abs().kthvalue(rank, dim=1).values)
        radius = torch.where(valid, radius, 0.)
        # 式(11)：epsilon=max{(1-q)(m+b), zeta*s, R_view}；主实验interval_scale=1。
        # 任一信号提示参考不够可靠，就放宽下界；三项不累加。
        epsilon = torch.maximum(base_epsilon, radius)
        return dict(competitors=competitors, center=center, raw_center=raw_center, view_center=target,
                    rho=quality, quality=quality, epsilon=epsilon, valid=valid,
                    lower=center-epsilon, upper=center+epsilon,
                    base_epsilon=base_epsilon, uncertainty_radius=radius,
                    teacher_correct=calibrated.argmax(-1).eq(labels))

    def forward(self, student, teacher, labels, view_logits=None):
        state = self.teacher_relations(teacher, labels, view_logits=view_logits)
        z = student.float()
        comp = state['competitors']
        truth = labels[:, None].expand_as(comp)
        b, se = self.pair_bias[truth, comp], self.pair_bias_se[truth, comp]
        # 式(6)：selected=A_i；z_thr和b_min分别对应gamma和beta。
        selected = state['valid'] & (b.abs()/se >= self.z_thr) & (b.abs() >= self.b_min)
        # drop_rel=U_i，只取A_i中b>0的部分；其余竞争类继续接受KD。
        # 正偏差表示校准拟合倾向于提高真值类的相对分数，因此解除这部分精确匹配。
        drop_rel = selected & (b > 0) if self.mask else torch.zeros_like(selected)
        drop = torch.zeros_like(z, dtype=torch.bool).scatter(1, comp, drop_rel)

        # 式(7)-(8)：两侧都在S_i=C\U_i上归一化，保留其中的教师概率比例。
        # p_s存教师的条件分布，log_q存学生条件分布的对数。
        t = self.kd_temperature
        p_t = self.target(teacher, labels)
        p_s = p_t*(~drop).float()
        p_s = p_s/p_s.sum(1, keepdim=True)
        log_q = F.log_softmax((z/t).masked_fill(drop, -torch.inf), 1)
        kd = (p_s*(torch.log(p_s.clamp_min(1e-12))-log_q.masked_fill(drop, 0.))).sum(1).mean()*t*t

        # relation是式(10)的d^S_ij，用学生原始logits相减。
        relation = z.gather(1, labels[:, None])-z.gather(1, comp)
        # 式(10)-(11)：view_center=m+b，先取回m，再用ell=m-epsilon约束学生。
        # 只惩罚d^S<ell的部分；达到下界后，这一项的损失和梯度都为0。
        m = state['view_center']-b
        if self.sync_prior_alpha is not None:
            shift_delta = 1.0 - self.sync_prior_alpha
            m = m + shift_delta * (self.ce_log_prior[truth] - self.ce_log_prior[comp])
        if self.bound:
            penalty = (b > 0).float()*self.lower_weight*F.relu(m-state['epsilon']-relation).square()
        else:
            penalty = torch.zeros_like(relation)
        # 式(10)：求和范围是U_i，分母是max(|A_i|,1)，包括A_i中的负偏差关系。
        # class_weight=w_y=N/(C*n_y)，只加权下界项；lower_weight对应eta。
        n = selected.sum(1)
        interval = ((penalty*selected).sum(1)/n.clamp_min(1)*self.class_weight[labels]).mean()
        # 式(15)：这里返回lambda_KD*L_cKD + lambda_low*L_low；训练入口再加L_sup。
        loss = self.kd_weight*kd+self.interval_weight*interval
        if self.plain_ce:
            loss = loss+F.cross_entropy(z, labels)-F.cross_entropy(z+self.alpha*self.ce_log_prior, labels)
        state['biased_fraction'] = selected.float().mean()
        return loss, dict(**state, relation=relation.detach(), kd=kd.detach(), interval=interval.detach())
