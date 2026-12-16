"""네 후보의 학습 설정과 배치 순서."""
import torch
from torch.utils.data import DataLoader

from .dataset import SEED
from .experiments import BASE
from .feature_sets import matched
from .models import MLP

NAMES = {'B0': 'Baseline MLP (76)', 'Main': 'Residual MLP (76)',
         'G': 'Residual MLP + Gap (83)', 'AG': 'Residual MLP + Gap + Dynamics (87)'}
SEEDS = (1730, 1731)
WIDTHS = {'B0': 76, 'Main': 76, 'G': 83, 'AG': 87}


def settings(key, fold, seed, *, smoke=False):
    """fit_monitor가 fold 번호를 더하므로 잔차 모델은 미리 그만큼 뺀다."""
    if key not in NAMES or not 1 <= fold <= 5:
        raise ValueError('모델 이름 또는 분할 번호를 확인하세요.')
    epochs = 2 if smoke else 100
    if key == 'B0':
        if seed is not None:
            raise ValueError('기본 MLP는 1729 + fold를 사용합니다.')
        return dict(mode='cv', features=76, epochs=epochs, hidden=64, batch=256,
                    lr=.001, dropout=0., seed=SEED, device='cpu', weight_decay=.0001,
                    patience=8, min_delta=.001, clip=1., loss='BCEWithLogitsLoss')
    if seed not in SEEDS:
        raise ValueError('잔차 모델의 초기값을 확인하세요.')
    return dict(BASE, features=WIDTHS[key], hidden=[64]*3, activation='gelu',
                residual=True, placement='all', dropout=.3, optimizer='adam',
                lr=.0015, seed=seed-fold, epochs=epochs, trace_fit_ap=True)


def fixed_batches(n, epochs):
    """기본 MLP의 배치 순서를 모든 후보에 재사용한다."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEEDS[0])
        loader = DataLoader(range(n), batch_size=BASE["batch"], shuffle=True)
        MLP(76,64)
        # 모델 초기화와 DataLoader 순회 순서가 난수 생성에 영향을 준다.
        order = []
        for _ in range(epochs):
            idx = torch.cat(list(loader))
            if not torch.equal(torch.sort(idx).values, torch.arange(n)):
                raise ValueError("Fit 표본 중복 또는 누락")
            order.append(idx)
    return torch.stack(order)


def batch_order(n, epochs):
    order = fixed_batches(n, epochs)

    def batches(epoch, size, batch):
        if size != n:
            raise ValueError('Fit 크기가 달라졌습니다.')
        return order[epoch-1].split(batch)
    return order, batches


def residual_options(names, original, batches):
    return dict(batch_order=batches, model_factory=matched(names, original))
