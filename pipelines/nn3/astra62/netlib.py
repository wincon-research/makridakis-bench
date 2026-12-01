import torch
from torch import nn
class ResNet(nn.Module):
    def __init__(self,d,patch):
        super().__init__()
        self.p=nn.Sequential(nn.Linear(patch,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(.25),nn.Linear(32,16))
        self.net=nn.Sequential(nn.Linear(d+16,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.18),nn.Linear(64,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.18),nn.Linear(48,1))
        self.lin=nn.Linear(d,1,bias=False)
        nn.init.zeros_(self.lin.weight);nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,pa):
        return (self.lin(x)+self.net(torch.cat([x,self.p(pa)],dim=1))).flatten()
