from torch import nn


class MLP(nn.Module):
    """BCEWithLogitsLoss가 sigmoid를 적용하므로 logit을 그대로 반환한다."""

    def __init__(self, inputs, hidden=64, dropout=0.0, activation="relu", batch_norm=False):
        super().__init__()
        widths = [hidden] if isinstance(hidden, int) else list(hidden)
        if not widths or min(widths) <= 0:
            raise ValueError("은닉층 너비를 확인하세요.")
        act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "leaky_relu": nn.LeakyReLU}[activation]
        layers = []
        for width in widths:
            layers.append(nn.Linear(inputs, width))
            if batch_norm:
                layers.append(nn.BatchNorm1d(width))
            layers.extend([act(), nn.Dropout(dropout)])
            inputs = width
        self.layers = nn.Sequential(*layers, nn.Linear(inputs, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


class SkipNet(MLP):
    """첫 은닉층 출력을 세 번째 활성화 직전에 더한다. BN은 선형층 뒤에 적용한다."""
    def __init__(self,*args,placement="all"):
        super().__init__(*args)
        self.step=4 if isinstance(self.layers[1],nn.BatchNorm1d) else 3
        if placement=="mid":
            self.layers[self.step-1].p=0.
            self.layers[3*self.step-1].p=0.
        elif placement!="all":
            raise ValueError(placement)

    def forward(self,x):
        h=None
        for i,layer in enumerate(self.layers):
            if i==3*self.step-2:
                x=x+h
            x=layer(x)
            if i==self.step-1:
                h=x
        return x.squeeze(-1)
